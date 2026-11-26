// Virtual input devices for ATS, commanded over 127.0.0.1:45891 (JSON lines). See ../README.md.
// v2: the semantical device also offers pedals (aforward, abackward) and buttons (gear, saves, menu keys).
// Sign: steering commands are left-positive (INTERFACES.md).
// Sockets live on a worker thread. The game thread only try_locks, so it never waits; every watchdog runs on
// the game thread against its own copy of the last command. The same library also implements a tiny telemetry
// client (speed, parking brake, gear, pause) so that the fail-safe can park only at a standstill.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET sock_t;
#define CLOSESOCK closesocket
#define BAD_SOCK INVALID_SOCKET
#define API extern "C" __declspec(dllexport)
static bool would_block() { return WSAGetLastError() == WSAEWOULDBLOCK; }
static void set_nonblock(sock_t s) { u_long one = 1; ioctlsocket(s, FIONBIO, &one); }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
typedef int sock_t;
#define CLOSESOCK ::close
#define BAD_SOCK (-1)
#define API extern "C" __attribute__((visibility("default")))
static bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }
static void set_nonblock(sock_t s) { fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK); }
#endif
#include "scssdk_input.h"
#include "scssdk_telemetry.h"
#include "amtrucks/scssdk_ats.h"
#include "amtrucks/scssdk_input_ats.h"
#include "amtrucks/scssdk_telemetry_ats.h"
#include "common/scssdk_telemetry_truck_common_channels.h"

#define PLUGIN_VERSION "0.2.2"
static const double STALE = 0.2;      // s without a valid command
static const double FADE = 0.3;       // s for full steering fade in or out
static const double DEF_SLEW = 4.0;   // full-scale units per s
static const double PED_RATE = 1.0;   // pedal rise per s (release is immediate)
static const double GAP = 1.0;        // s without frames while armed: drop out
static const double MAX_FDT = 1.0 / 30;  // most a single active frame adds to a pulse's held time
static const double PARK_STILL = 0.05, PARK_HOLD = 0.3, PARK_WAIT = 120.0, PARK_VERIFY = 1.5;
static const size_t MAX_CLIENTS = 4, MAX_LINE = 4096, MAX_REC = 600;
// Button pulses: at least MIN_DOWN active frames down, then at least MIN_UP active frames up before the next
// press of the same button. Up to PRESS_Q presses per button wait in a queue (beyond that: "busy", retry).
enum { MIN_DOWN = 2, MIN_UP = 2, PRESS_Q = 4 };

enum { SEM = 0, GEN = 1 };
enum { DISARMED, ARMED, RELEASING };
static const char *const ROUTE[] = {"semantical", "generic"};
static const char *const STATE[] = {"disarmed", "armed", "releasing"};

// Semantical inputs map to game mixes of the same name. Index 0 must stay steering (generic has only that).
static const char *const IN_NAME[] = {"steering", "aforward", "abackward", "parkingbrake", "gearreverse",
    "geardrive", "gear0", "quicksave", "quickload", "pause", "activate", "back", "j_up", "j_down", "j_left",
    "j_right", "menu", "gearup", "geardown", "drive", "reverse"};
static const char *const IN_SHOWN[] = {"Steering", "Throttle", "Brake", "Parking brake", "Gear reverse",
    "Gear drive", "Gear neutral", "Quick save", "Quick load", "Pause", "Activate", "Back", "Up", "Down", "Left",
    "Right", "Menu", "Gear up", "Gear down", "Drive", "Reverse"};
enum { N_IN = 21, I_STEER = 0, I_PED = 1, N_PED = 2, I_BTN = 3, N_BTN = N_IN - I_BTN, B_PARK = 0 };
static_assert(N_IN <= 32, "input masks are 32 bit");
static const char *const PARK_STATE[] = {"idle", "waiting", "pressed", "engaged", "timeout", "no_telemetry",
    "not_confirmed", "cancelled"};
enum { P_IDLE, P_WAIT, P_PRESSED, P_ENGAGED, P_TIMEOUT, P_NOTEL, P_UNCONF, P_CANCEL };

static double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static double clamp(double v, double lo, double hi) { return std::min(hi, std::max(lo, v)); }

// Written by the worker, copied by the game thread.
struct Cmd {
  unsigned arm_seq = 0, disarm_seq = 0, arm_dis = 0;  // arm_dis: disarm_seq when armed
  double arm_t = 0;
  int route = SEM;
  bool invert = false, steer = true, repeat = false;
  double slew = DEF_SLEW;  // <=0: off
  double max_pedal = 0.5, pulse = 0.12;
  bool scripted = false, sine = false;
  double human = 0, expert = 0, lam = 0, hz = 0, t0 = 0;
  double last_h = 0, last_e = 0, last_any = 0;
  double ped[N_PED] = {0, 0}, last_p[N_PED] = {-1e9, -1e9};
  bool ped_on[N_PED] = {false, false};
  // Counters that survive a new arm, so that an old request is never replayed.
  unsigned press_seq[N_BTN] = {}, park_seq = 0, lost_seq = 0, arm_press[N_BTN] = {};
  double press_len[N_BTN][PRESS_Q] = {};  // press number s uses slot s % PRESS_Q
};
struct Rec { long long wall_us; int state; double out, human, expert, lam, fwd, back; };

static std::mutex mtx;  // guards cmd and recs; only ever held for a few copies
static Cmd cmd;
static std::deque<Rec> recs;
static std::atomic<bool> want_recs(false), running(false);
static std::atomic<int> a_state(DISARMED), a_route(SEM), a_park(P_IDLE), a_nin(0), a_gear(0);
static std::atomic<double> a_call[2], a_out(0.0), a_ped[N_PED], a_speed(0.0), a_tel_t(-1e9);
static std::atomic<bool> a_reg[2], a_steer(false), a_ped_on[N_PED], a_parking(false), a_tel(false);
static std::atomic<unsigned> a_btn_down(0), a_arm_seen(0), a_press_seen[N_BTN], a_dropped(0);
static std::atomic<unsigned> a_held[2], a_unconf[2];
static std::atomic<float> a_seen[2][N_IN];
static std::thread worker;

// What the game has been given, per device and input (game thread). Kept across a plugin re-init, so that a
// value left non-zero is still released on the next active frame.
static float seen[2][N_IN];
static unsigned unconf[2];  // bit i: the last value given was a 0 while the game was paused; re-sent after

struct Ev { unsigned idx; bool is_bool; float v; };
enum { PH_IDLE, PH_DOWN, PH_GAP };
struct Pulse { int phase = PH_IDLE, frames = 0; double held = 0, len = 0; };
// Game-thread state machine.
struct Game {
  Cmd c;
  unsigned arm_seen = 0, disarm_seen = 0, lost_seen = 0, park_seen = 0, press_seen[N_BTN] = {}, dropped = 0;
  int state = DISARMED, route = SEM;
  bool invert = false, steer = true, alive = false, used_pedals = false, lost = false;
  double trust = 0, htrust = 0, out = 0, last = 0;
  bool ped_claim[N_PED] = {false, false};
  double ped_out[N_PED] = {0, 0};
  Pulse pulse[N_BTN];
  int park = P_IDLE;
  double park_deadline = 0, still_since = -1, park_verify = 0;
  double last_frame[2] = {-1e9, -1e9};
  bool trusted[2] = {true, true}, touched[2][N_IN] = {};
  Ev q[2][2 * N_IN + 8];
  int qn[2] = {0, 0}, qi[2] = {0, 0};
};
static Game g;
// Telemetry seen by this plugin (game thread).
struct Tel {
  double speed = 0, t = -1e9; bool parking = false, has_park = false, paused = true, inited = false; int gear = 0;
};
static Tel tel;

static bool tel_ok(double now) { return now - tel.t < 0.5 && tel.has_park; }
static double toward(double v, double target, double step) {
  return v < target ? std::min(target, v + step) : std::max(target, v - step);
}
static int n_inputs(int dev) { return dev == SEM ? (int)a_nin : 1; }
static bool is_bool(int dev, int i) { return dev == SEM && i >= I_BTN; }
// Inputs the plugin is driving on purpose right now. Everything else must rest at 0 in the game.
static bool held(int dev, int i) {
  if (i == I_STEER) return g.state != DISARMED && g.steer && g.route == dev;
  if (dev != SEM) return false;
  if (i < I_BTN) return g.ped_claim[i - I_PED];
  return g.pulse[i - I_BTN].phase == PH_DOWN;
}
static void emit(int dev, unsigned idx, double v) {
  // A full queue drops the event; `seen` then still shows the old value and the next frame's sweep retries.
  if (g.qn[dev] < (int)(sizeof g.q[0] / sizeof g.q[0][0])) {
    g.q[dev][g.qn[dev]++] = Ev{idx, is_bool(dev, (int)idx), (float)v};
    g.touched[dev][idx] = true;
  }
}
static void publish_inputs() {
  unsigned m = 0;
  for (int b = 0; b < N_BTN; ++b) if (g.pulse[b].phase == PH_DOWN) m |= 1u << b;
  a_btn_down = m;
  for (int d = 0; d < 2; ++d) {
    unsigned h = 0;
    for (int i = 0; i < n_inputs(d); ++i) if (held(d, i)) h |= 1u << i;
    a_held[d] = h; a_unconf[d] = unconf[d];
  }
  a_dropped = g.dropped;
}
static void set_state(int s) {
  g.state = s; a_state = s; a_out = g.out; a_steer = s != DISARMED && g.steer;
  if (s == DISARMED) g.alive = false;
}
static void set_park(int p) { g.park = p; a_park = p; }
static void start_park(double now) {
  if (g.park == P_WAIT || g.park == P_PRESSED) return;
  g.park_deadline = now + PARK_WAIT; g.still_since = -1;
  set_park(P_WAIT);
}
// Pedals and buttons back to rest. The zeros themselves go out in sweep(), on the device's next active frame.
static void release_sem() {
  for (int i = 0; i < N_PED; ++i) {
    g.ped_claim[i] = false; g.ped_out[i] = 0;
    a_ped_on[i] = false; a_ped[i] = 0;
  }
  for (auto &p : g.pulse) if (p.phase == PH_DOWN) { p.phase = PH_GAP; p.frames = 0; }
  publish_inputs();
}
static void drop() {  // cannot fade (device not polled, game paused): neutral as soon as the device is polled
  g.trust = g.htrust = g.out = 0;
  release_sem();
  set_state(DISARMED);
  publish_inputs();
}
// Release sweep: every input not driven on purpose whose last given value is non-zero gets a 0 now. A 0 given
// while the game was paused is given again on the first frame after it resumes.
static void sweep(int dev) {
  for (int i = 0; i < n_inputs(dev); ++i) {
    if (g.touched[dev][i] || held(dev, i)) continue;
    if (seen[dev][i] != 0 || ((unconf[dev] >> i & 1) && g.trusted[dev])) emit(dev, i, 0);
  }
}
static void start_pulse(int b, double len) {
  Pulse &p = g.pulse[b];
  p.phase = PH_DOWN; p.frames = 0; p.held = 0; p.len = len;
}

// Builds this frame's events for device `dev` into g.q[dev].
static void frame(int dev, double now, bool first_after_activation) {
  g.qn[dev] = g.qi[dev] = 0;
  for (auto &t : g.touched[dev]) t = false;
  // Pulse time advances only over active frames, and a stall counts as one frame at most.
  const double fdt = first_after_activation ? 0 : clamp(now - g.last_frame[dev], 0, MAX_FDT);
  g.last_frame[dev] = now;
  g.trusted[dev] = !(tel.inited && tel.paused);
  a_call[dev] = now;
  {
    std::unique_lock<std::mutex> l(mtx, std::try_to_lock);
    if (l.owns_lock()) g.c = cmd;  // else keep the previous copy for one frame
  }
  const bool sem = dev == SEM && a_nin > 1;
  if (sem && g.c.park_seq != g.park_seen) { g.park_seen = g.c.park_seq; start_park(now); }
  if (g.state == DISARMED && dev == g.c.route && g.c.arm_seq != g.arm_seen) {
    g.arm_seen = g.c.arm_seq; a_arm_seen = g.arm_seen;
    if (now - g.c.arm_t <= STALE && g.c.disarm_seq == g.c.arm_dis) {  // else old or cancelled
      g.disarm_seen = g.c.arm_dis;
      g.lost_seen = g.c.lost_seq;
      for (int b = 0; b < N_BTN; ++b) g.press_seen[b] = g.c.arm_press[b];  // later presses count
      g.route = dev; a_route = dev;
      g.invert = g.c.invert; g.steer = g.c.steer;
      g.trust = g.htrust = g.out = 0;
      g.last = now;
      g.used_pedals = g.lost = false;
      if (g.park == P_WAIT || g.park == P_PRESSED) set_park(P_CANCEL);
      g.alive = true;
      set_state(ARMED);
    }
  }
  if (g.state != DISARMED && dev == g.route) {
    if (now - g.last > GAP) {
      drop();  // the sweep below sends the zeros in this same frame
    } else {
      const double dt = clamp(now - g.last, 0, 0.1);
      g.last = now;
      if (g.c.disarm_seq != g.disarm_seen) { g.disarm_seen = g.c.disarm_seq; set_state(RELEASING); }
      if (g.c.lost_seq != g.lost_seen) { g.lost_seen = g.c.lost_seq; g.lost = true; }
      const bool rel = g.state == RELEASING;
      bool done;
      double hu = 0, ex = 0, lam = 0;
      if (g.steer) {
        const bool h_ok = !rel && now - g.c.last_h <= STALE;
        const bool e_ok = h_ok && now - g.c.last_e <= STALE;  // no expert-only driving
        g.htrust = toward(g.htrust, h_ok ? 1 : 0, dt / FADE);
        g.trust = toward(g.trust, e_ok ? 1 : 0, dt / FADE);
        const double pi = 3.14159265358979323846;
        ex = g.c.sine ? g.c.expert * std::sin(2 * pi * g.c.hz * (now - g.c.t0)) : g.c.expert;
        lam = g.c.lam * g.trust; hu = g.c.human * g.htrust;
        double want = lam * ex + (1 - lam) * hu;
        if (!std::isfinite(want)) want = 0;
        want = clamp(want, -1, 1);
        g.out = g.c.slew > 0 ? toward(g.out, want, g.c.slew * dt) : want;
        // Fully faded: hand steering back and require a new explicit arm.
        done = !h_ok && g.htrust <= 0 && g.trust <= 0 && std::fabs(g.out) < 1e-3;
        if (done) g.out = 0;
        a_out = g.out;
        emit(dev, I_STEER, g.invert ? -g.out : g.out);
        g.alive = h_ok;
      } else {
        g.alive = !rel && now - g.c.last_any <= STALE;
        done = !g.alive;
      }
      if (sem) {
        for (int i = 0; i < N_PED; ++i) {
          const bool fresh = g.alive && g.c.ped_on[i] && now - g.c.last_p[i] <= STALE;
          if (fresh) {
            const double target = clamp(g.c.ped[i], 0, g.c.max_pedal);
            g.ped_out[i] = target < g.ped_out[i] ? target : toward(g.ped_out[i], target, PED_RATE * dt);
            g.ped_claim[i] = true; g.used_pedals = true;
            emit(SEM, I_PED + i, g.ped_out[i]);
          } else {
            g.ped_claim[i] = false; g.ped_out[i] = 0;  // released by the sweep
          }
          a_ped_on[i] = g.ped_claim[i]; a_ped[i] = g.ped_out[i];
        }
        if (!g.alive) release_sem();  // client gone or stopping: nothing stays pressed
      }
      if (want_recs) {
        using namespace std::chrono;
        const long long us = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
        std::unique_lock<std::mutex> l(mtx, std::try_to_lock);
        if (l.owns_lock()) {
          if (recs.size() >= MAX_REC) recs.pop_front();
          recs.push_back(Rec{us, g.state, g.out, hu, ex, lam, g.ped_out[0], g.ped_out[1]});
        }
      }
      if (done) {
        // Abnormal end (watchdog or lost client) after driving the pedals: park once stopped.
        if ((g.lost || !rel) && g.used_pedals && sem) start_park(now);
        if (sem) release_sem();
        set_state(DISARMED);
      }
    }
  }
  if (sem) {
    // Fail-safe parking: only at a standstill, and only if telemetry says the brake is off (it is a toggle).
    if (g.park == P_WAIT) {
      if (!tel_ok(now)) set_park(P_NOTEL);
      else if (tel.parking) set_park(P_ENGAGED);
      else if (now > g.park_deadline) set_park(P_TIMEOUT);
      else if (std::fabs(tel.speed) < PARK_STILL) {
        if (g.still_since < 0) g.still_since = now;
        if (now - g.still_since >= PARK_HOLD && g.pulse[B_PARK].phase == PH_IDLE) {
          start_pulse(B_PARK, std::max(g.c.pulse, 0.1));
          g.park_verify = now + PARK_VERIFY;
          set_park(P_PRESSED);
        }
      } else g.still_since = -1;
    } else if (g.park == P_PRESSED) {
      if (tel_ok(now) && tel.parking) set_park(P_ENGAGED);
      else if (now > g.park_verify) set_park(P_UNCONF);
    }
    // Button pulses, counted in active frames: down >= MIN_DOWN frames and pulse length, then up >= MIN_UP frames
    // (with the 0 delivered outside a pause) before the next queued press of the same button starts.
    const bool session = g.state == ARMED && g.route == SEM && g.alive;
    for (int b = 0; b < N_BTN; ++b) {
      Pulse &p = g.pulse[b];
      const int i = I_BTN + b;
      if (p.phase == PH_DOWN && p.frames >= MIN_DOWN && p.held >= p.len - 1e-9) {
        p.phase = PH_GAP; p.frames = 0;
      } else if (p.phase == PH_GAP && seen[SEM][i] == 0 && !(unconf[SEM] >> i & 1) && ++p.frames >= MIN_UP) {
        p.phase = PH_IDLE;
      }
      if (session && p.phase == PH_IDLE && g.c.press_seq[b] != g.press_seen[b]) {
        ++g.press_seen[b];
        start_pulse(b, g.c.press_len[b][g.press_seen[b] % PRESS_Q]);
      }
      if (!session && g.c.press_seq[b] != g.press_seen[b]) {  // session over: queued presses are void
        g.dropped += g.c.press_seq[b] - g.press_seen[b];
        g.press_seen[b] = g.c.press_seq[b];
      }
      a_press_seen[b] = g.press_seen[b];
      if (p.phase == PH_DOWN) {
        if (p.frames > 0) p.held += fdt;
        ++p.frames;
        if (g.c.repeat || p.frames == 1 || seen[SEM][i] == 0) emit(SEM, i, 1);
      }
    }
  }
  sweep(dev);
  publish_inputs();
}

// ---- network thread -------------------------------------------------------
// Strict flat JSON object of numbers, strings and booleans. NaN, Infinity, overflow, nesting,
// duplicates and trailing text are all errors.
struct Val { char t; double n; std::string s; };
typedef std::map<std::string, Val> Obj;
struct Parser {
  const char *p, *e;
  void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\r')) ++p; }
  bool eat(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
  bool str(std::string &o) {
    if (!eat('"')) return false;
    while (p < e && *p != '"') {
      if (*p == '\\' || (unsigned char)*p < 0x20) return false;  // no field needs escapes
      o += *p++;
    }
    return p < e && *p++ == '"';
  }
  bool digits() { const char *b = p; while (p < e && *p >= '0' && *p <= '9') ++p; return p > b; }
  bool number(double &v) {
    const char *b = p;
    if (p < e && *p == '-') ++p;
    if (p < e && *p == '0') ++p;
    else if (!digits()) return false;
    if (p < e && *p == '.') { ++p; if (!digits()) return false; }
    if (p < e && (*p == 'e' || *p == 'E')) {
      ++p;
      if (p < e && (*p == '+' || *p == '-')) ++p;
      if (!digits()) return false;
    }
    std::istringstream is(std::string(b, p));  // locale independent, unlike strtod
    is.imbue(std::locale::classic());
    is >> v;
    return !is.fail() && std::isfinite(v);
  }
  bool value(Val &v) {
    ws();
    if (p >= e) return false;
    if (*p == '"') { v.t = 's'; return str(v.s); }
    for (int b = 0; b < 2; ++b) {
      const char *w = b ? "true" : "false";
      size_t n = strlen(w);
      if ((size_t)(e - p) >= n && !strncmp(p, w, n)) { p += n; v.t = 'b'; v.n = b; return true; }
    }
    v.t = 'n';
    return number(v.n);
  }
  bool object(Obj &o) {
    if (!eat('{')) return false;
    do {
      std::string k; Val v{0, 0, ""};
      if (!str(k) || !eat(':') || !value(v) || !o.emplace(k, v).second) return false;
    } while (eat(','));
    if (!eat('}')) return false;
    ws();
    return p == e;
  }
};

struct Client { sock_t s; unsigned id; std::string buf; bool sub, dead; };
static unsigned owner;  // client id holding the arm; worker thread only

static void send_line(Client &c, const std::string &s) {
  if (c.dead) return;
  int flags = 0;
#ifdef MSG_NOSIGNAL
  flags = MSG_NOSIGNAL;
#endif
  int r = (int)send(c.s, s.data(), (int)s.size(), flags);
  if (r == (int)s.size() || (r < 0 && would_block())) return;  // a full buffer drops the line
  c.dead = true;                                               // partial line or error
}
static void error(Client &c, const char *why) {
  send_line(c, std::string("{\"t\":\"error\",\"error\":\"") + why + "\"}\n");
}
static const char *tf(bool b) { return b ? "true" : "false"; }
static void status(Client &c) {
  const double n = now_s();
  std::string btns;
  const unsigned m = a_btn_down;
  for (int b = 0; b < N_BTN; ++b)
    if (m & (1u << b)) { if (!btns.empty()) btns += ','; btns += std::string("\"") + IN_NAME[I_BTN + b] + "\""; }
  char b[1400];
  snprintf(b, sizeof b,
      "{\"t\":\"status\",\"version\":\"" PLUGIN_VERSION "\",\"state\":\"%s\",\"owner\":%s,\"route\":\"%s\","
      "\"out_milli\":%d,\"steer\":%s,\"inputs\":%d,"
      "\"pedals\":{\"aforward\":%d,\"abackward\":%d},\"buttons_down\":[%s],\"park\":\"%s\","
      "\"telemetry\":{\"ok\":%s,\"speed_milli\":%d,\"parking\":%s,\"gear\":%d},"
      "\"semantical\":{\"registered\":%s,\"polled\":%s},\"generic\":{\"registered\":%s,\"polled\":%s}}\n",
      STATE[a_state], tf(owner == c.id), ROUTE[a_route], (int)std::lround(a_out * 1000), tf(a_steer), (int)a_nin,
      a_ped_on[0] ? (int)std::lround(a_ped[0] * 1000) : -1, a_ped_on[1] ? (int)std::lround(a_ped[1] * 1000) : -1,
      btns.c_str(), PARK_STATE[a_park], tf(a_tel && n - a_tel_t < 0.5), (int)std::lround(a_speed * 1000),
      tf(a_parking), (int)a_gear, tf(a_reg[SEM]), tf(n - a_call[SEM] < 0.5), tf(a_reg[GEN]),
      tf(n - a_call[GEN] < 0.5));
  // What the game was last given, per input, and what is still to be released (see README "Releases").
  std::string out(b);
  out.resize(out.size() - 2);  // reopen the object: drop "}\n"
  std::string seen_s = ",\"seen_milli\":{\"semantical\":{", hld, pend;
  bool clean = true;
  for (int d = 0; d < 2; ++d) {
    if (d) seen_s += "},\"generic\":{";
    const unsigned h = a_held[d], u = a_unconf[d];
    for (int i = 0; i < n_inputs(d); ++i) {
      const float v = a_seen[d][i];
      const std::string nm = std::string(d ? "generic." : "") + IN_NAME[i];
      seen_s += std::string(i ? "," : "") + "\"" + IN_NAME[i] + "\":" + std::to_string((int)std::lround(v * 1000));
      const bool is_h = h >> i & 1, is_p = (!is_h && v != 0) || (u >> i & 1);
      if (is_h) hld += (hld.empty() ? "\"" : ",\"") + nm + "\"";
      if (is_p) pend += (pend.empty() ? "\"" : ",\"") + nm + "\"";
      if (is_h || is_p || v != 0) clean = false;
    }
  }
  std::string q;
  {
    std::lock_guard<std::mutex> l(mtx);
    for (int k = 0; k < N_BTN; ++k) {
      const unsigned w = cmd.press_seq[k] - a_press_seen[k];
      if (w) q += std::string(q.empty() ? "\"" : ",\"") + IN_NAME[I_BTN + k] + "\":" + std::to_string(w);
    }
  }
  out += seen_s + "}},\"held\":[" + hld + "],\"pending_release\":[" + pend + "],\"all_released\":" + tf(clean) +
         ",\"press_queue\":{" + q + "},\"press_dropped\":" + std::to_string((unsigned)a_dropped) + "}\n";
  send_line(c, out);
}
static bool only(const Obj &o, std::initializer_list<const char *> keys) {
  for (auto &k : o)
    if (std::none_of(keys.begin(), keys.end(), [&](const char *x) { return k.first == x; })) return false;
  return true;
}
// Missing: default. Present but wrong type: failure.
static bool get(const Obj &o, const char *k, char t, Val &v) {
  auto i = o.find(k);
  if (i == o.end()) return true;
  if (i->second.t != t) return false;
  v = i->second;
  return true;
}
static void disarm() { std::lock_guard<std::mutex> l(mtx); ++cmd.disarm_seq; owner = 0; }
static int button(const std::string &s) {
  for (int b = 0; b < N_BTN; ++b) if (s == IN_NAME[I_BTN + b]) return b;
  return -1;
}
// Armed (or arm pending) on the semantical device. Worker thread, under mtx.
static bool sem_session() {
  return cmd.route == SEM && a_nin > 1 && (a_state == ARMED || (a_state == DISARMED && a_arm_seen != cmd.arm_seq));
}

static void handle(Client &c, const std::string &line) {
  Obj o;
  Parser ps{line.data(), line.data() + line.size()};
  if (!ps.object(o)) return error(c, "malformed");
  const double now = now_s();
  auto ci = o.find("cmd");
  // The game thread ends the session on a timeout; mirror that here.
  if (owner && a_state == DISARMED) {
    std::lock_guard<std::mutex> l(mtx);
    if (now - cmd.arm_t > STALE) owner = 0;  // past the window in which an arm can be honoured
  }
  if (ci == o.end()) {  // live data
    Val h{'n', 0, ""}, e = h, lam = h, f = h, bk = h;
    const bool hh = o.count("human"), he = o.count("expert"), hl = o.count("lam");
    const bool hf = o.count("aforward"), hb = o.count("abackward");
    if (!only(o, {"human", "expert", "lam", "aforward", "abackward"}) || !get(o, "human", 'n', h) ||
        !get(o, "expert", 'n', e) || !get(o, "lam", 'n', lam) || !get(o, "aforward", 'n', f) ||
        !get(o, "abackward", 'n', bk) || he != hl || !(hh || he || hf || hb))
      return error(c, "bad data message");
    if (owner != c.id) return error(c, "not armed by this client");
    std::lock_guard<std::mutex> l(mtx);
    if ((hh || he) && !cmd.steer) return error(c, "steering not claimed: arm with steer true");
    if ((hf || hb) && (cmd.route != SEM || a_nin < 3)) return error(c, "pedals need the semantical device");
    cmd.last_any = now;
    if ((hh || he) && cmd.scripted) { cmd.scripted = cmd.sine = false; cmd.human = cmd.expert = cmd.lam = 0; }
    if (hh) { cmd.human = clamp(h.n, -1, 1); cmd.last_h = now; }
    if (he) { cmd.expert = clamp(e.n, -1, 1); cmd.lam = clamp(lam.n, 0, 1); cmd.last_e = now; }
    if (hf) { cmd.ped[0] = clamp(f.n, 0, 1); cmd.last_p[0] = now; cmd.ped_on[0] = true; }
    if (hb) { cmd.ped[1] = clamp(bk.n, 0, 1); cmd.last_p[1] = now; cmd.ped_on[1] = true; }
    return;
  }
  if (ci->second.t != 's') return error(c, "malformed");
  const std::string &k = ci->second.s;
  if (k == "disarm" && only(o, {"cmd"})) { disarm(); return status(c); }  // any client may stop it
  if (k == "status" && only(o, {"cmd"})) return status(c);
  if (k == "subscribe" && only(o, {"cmd"})) { c.sub = true; want_recs = true; return status(c); }
  if (k == "park" && only(o, {"cmd"})) {  // any client: parking brake on once the truck stands still
    if (a_nin < I_BTN + 1) return error(c, "parkingbrake input not registered");
    { std::lock_guard<std::mutex> l(mtx); ++cmd.park_seq; }
    return status(c);
  }
  if (k == "arm") {
    Val r{'s', 0, "semantical"}, inv{'b', 0, ""}, sl{'n', DEF_SLEW, ""}, st{'b', 1, ""}, mp{'n', 0.5, ""},
        pu{'n', 120, ""}, rp{'b', 0, ""};
    if (!only(o, {"cmd", "route", "invert", "slew", "steer", "max_pedal", "pulse_ms", "repeat"}) ||
        !get(o, "route", 's', r) || !get(o, "invert", 'b', inv) || !get(o, "slew", 'n', sl) ||
        !get(o, "steer", 'b', st) || !get(o, "max_pedal", 'n', mp) || !get(o, "pulse_ms", 'n', pu) ||
        !get(o, "repeat", 'b', rp) || (r.s != ROUTE[0] && r.s != ROUTE[1]) ||
        (sl.n != 0 && (sl.n < 0.5 || sl.n > 100)) || mp.n < 0 || mp.n > 1 || pu.n < 20 || pu.n > 2000)
      return error(c, "bad arm (slew: 0 = off, else 0.5-100; max_pedal 0-1; pulse_ms 20-2000)");
    const int route = r.s == ROUTE[GEN];
    if (route == GEN && st.n == 0) return error(c, "the generic device only steers");
    if (owner || a_state != DISARMED) return error(c, "already armed or releasing");
    if (!a_reg[route]) return error(c, "game refused to register this device");
    if (now - a_call[route] > 0.5) return error(c, "game is not polling this device");
    owner = c.id;
    std::lock_guard<std::mutex> l(mtx);
    Cmd keep = cmd;
    cmd = Cmd();
    cmd.arm_seq = keep.arm_seq + 1; cmd.disarm_seq = cmd.arm_dis = keep.disarm_seq;
    cmd.park_seq = keep.park_seq; cmd.lost_seq = keep.lost_seq;
    for (int b = 0; b < N_BTN; ++b) cmd.press_seq[b] = cmd.arm_press[b] = keep.press_seq[b];
    cmd.arm_t = cmd.last_h = cmd.last_e = cmd.last_any = now;
    cmd.route = route; cmd.invert = inv.n != 0; cmd.slew = sl.n;
    cmd.steer = st.n != 0; cmd.max_pedal = mp.n; cmd.pulse = pu.n / 1000; cmd.repeat = rp.n != 0;
    return send_line(c, "{\"t\":\"armed\"}\n");
  }
  static const char *const KNOWN[] = {"ping", "constant", "sine", "blend", "press", "release"};
  if (std::none_of(std::begin(KNOWN), std::end(KNOWN), [&](const char *x) { return k == x; }))
    return error(c, "unknown command");
  if (owner != c.id) return error(c, "not armed by this client");
  if (k == "ping") {  // keeps scripted modes and steer-less sessions alive; does not refresh live data
    if (!only(o, {"cmd"})) return error(c, "bad ping");
    std::lock_guard<std::mutex> l(mtx);
    cmd.last_any = now;
    if (cmd.scripted) cmd.last_h = cmd.last_e = now;
    return;
  }
  if (k == "press") {
    Val in{'s', 0, ""}, ms{'n', -1, ""};
    if (!only(o, {"cmd", "input", "ms"}) || !get(o, "input", 's', in) || !get(o, "ms", 'n', ms) ||
        (ms.n != -1 && (ms.n < 20 || ms.n > 2000)))
      return error(c, "bad press (ms 20-2000)");
    const int b = button(in.s);
    if (b < 0) return error(c, "unknown button");
    std::lock_guard<std::mutex> l(mtx);
    if (!sem_session()) return error(c, "buttons need an armed semantical session");
    // A press during a pulse of the same button waits its turn. Only a full queue is refused (retryable).
    const unsigned waiting = cmd.press_seq[b] - a_press_seen[b];
    if (waiting >= PRESS_Q) return error(c, "busy: press queue full, retry");
    cmd.last_any = now;
    ++cmd.press_seq[b];
    cmd.press_len[b][cmd.press_seq[b] % PRESS_Q] = ms.n < 0 ? cmd.pulse : ms.n / 1000;
    const unsigned ahead = waiting + ((a_btn_down >> b & 1) ? 1 : 0);
    return send_line(c, "{\"t\":\"pressed\",\"input\":\"" + in.s + "\",\"ahead\":" + std::to_string(ahead) + "}\n");
  }
  if (k == "release") {
    Val in{'s', 0, ""};
    if (!only(o, {"cmd", "input"}) || !get(o, "input", 's', in)) return error(c, "bad release");
    int i = in.s == "aforward" ? 0 : in.s == "abackward" ? 1 : -1;
    if (i < 0 && in.s != "pedals") return error(c, "release takes aforward, abackward or pedals");
    std::lock_guard<std::mutex> l(mtx);
    cmd.last_any = now;
    for (int j = 0; j < N_PED; ++j) if (i < 0 || i == j) cmd.ped_on[j] = false;
    return;
  }
  const bool constant = k == "constant";
  Val v{'n', constant ? 0 : 0.2, ""}, hz{'n', 0.1, ""}, hu{'n', 0, ""};
  if (constant ? !(only(o, {"cmd", "value"}) && o.count("value") && get(o, "value", 'n', v))
               : !(only(o, {"cmd", "amp", "hz", k == "blend" ? "human" : "hz"}) && get(o, "amp", 'n', v) &&
                   get(o, "hz", 'n', hz) && get(o, "human", 'n', hu)))
    return error(c, "bad script");
  if (hz.n <= 0 || hz.n > 2) return error(c, "hz must be in (0, 2]");
  std::lock_guard<std::mutex> l(mtx);
  if (!cmd.steer) return error(c, "steering not claimed: arm with steer true");
  cmd.scripted = true; cmd.sine = !constant; cmd.hz = hz.n; cmd.t0 = now;
  cmd.expert = clamp(v.n, -1, 1); cmd.human = clamp(hu.n, -1, 1); cmd.lam = k == "blend" ? 0.5 : 1;
  cmd.last_h = cmd.last_e = cmd.last_any = now;
}

static void read_client(Client &c) {
  char b[2048];
  int r = (int)recv(c.s, b, sizeof b, 0);
  if (r == 0 || (r < 0 && !would_block())) { c.dead = true; return; }
  if (r < 0) return;
  c.buf.append(b, r);
  size_t n;
  while (!c.dead && (n = c.buf.find('\n')) != std::string::npos) {
    std::string line = c.buf.substr(0, n);
    c.buf.erase(0, n + 1);
    if (line.size() > MAX_LINE) { c.dead = true; return; }
    handle(c, line);
  }
  if (c.buf.size() > MAX_LINE) c.dead = true;
}
static void publish(std::vector<Client> &cs) {
  std::deque<Rec> r;
  { std::lock_guard<std::mutex> l(mtx); r.swap(recs); }
  for (auto &x : r) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{\"t\":\"out\",\"wall_us\":" << x.wall_us << ",\"state\":\"" << STATE[x.state] << "\",\"out\":" << x.out
      << ",\"human\":" << x.human << ",\"expert\":" << x.expert << ",\"lam\":" << x.lam
      << ",\"aforward\":" << x.fwd << ",\"abackward\":" << x.back << "}\n";
    for (auto &c : cs) if (c.sub) send_line(c, o.str());
  }
}
static void serve(sock_t lst) {
  std::vector<Client> cs;
  unsigned next = 0;
  while (running) {
    try {
      fd_set f; FD_ZERO(&f); FD_SET(lst, &f);
      sock_t top = lst;
      for (auto &c : cs) { FD_SET(c.s, &f); top = std::max(top, c.s); }
      timeval tv = {0, 20000};
      if (select((int)top + 1, &f, nullptr, nullptr, &tv) < 0) FD_ZERO(&f);
      for (auto &c : cs) if (FD_ISSET(c.s, &f)) read_client(c);
      if (FD_ISSET(lst, &f)) {
        sock_t s = accept(lst, nullptr, nullptr);
        bool fits = s != BAD_SOCK && cs.size() < MAX_CLIENTS;
#ifndef _WIN32
        fits = fits && s < FD_SETSIZE;
#endif
        if (fits) {
          int one = 1;
          set_nonblock(s);
          setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
#ifdef SO_NOSIGPIPE
          setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, (const char *)&one, sizeof one);
#endif
          cs.push_back(Client{s, ++next, "", false, false});
        } else if (s != BAD_SOCK) CLOSESOCK(s);
      }
      if (want_recs) publish(cs);
    } catch (...) {  // out of memory or similar: stop steering rather than crash the game
      disarm();
    }
    bool sub = false;
    for (size_t i = 0; i < cs.size();) {
      if (cs[i].dead) {
        if (owner == cs[i].id) {  // lost the driving client: release, and park if it was driving the pedals
          { std::lock_guard<std::mutex> l(mtx); ++cmd.lost_seq; }
          disarm();
        }
        CLOSESOCK(cs[i].s);
        cs.erase(cs.begin() + i);
      } else { sub = sub || cs[i].sub; ++i; }
    }
    want_recs = sub;
  }
  for (auto &c : cs) CLOSESOCK(c.s);
  CLOSESOCK(lst);
}
static bool start_net(int port) {
#ifdef _WIN32
  WSADATA w; if (WSAStartup(MAKEWORD(2, 2), &w)) return false;
#endif
  sock_t s = socket(AF_INET, SOCK_STREAM, 0);
  bool ok = s != BAD_SOCK;
  if (ok) {
    int one = 1;
#ifdef _WIN32
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&one, sizeof one);
#else
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#endif
    sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((unsigned short)port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ok = !bind(s, (sockaddr *)&a, sizeof a) && !listen(s, 4);
    set_nonblock(s);
  }
  if (ok) {
    running = true;
    try { worker = std::thread(serve, s); } catch (...) { running = false; ok = false; }
  }
  if (!ok) {
    if (s != BAD_SOCK) CLOSESOCK(s);
#ifdef _WIN32
    WSACleanup();
#endif
  }
  return ok;
}

// ---- game callbacks: input -------------------------------------------------
SCSAPI_VOID on_active(const scs_u8_t active, const scs_context_t ctx) {
  const int dev = (int)(size_t)ctx;
  // The game stops polling an inactive device, so nothing can be sent now. Every input left non-zero is released
  // by the sweep on the device's first active frame (whatever the state then is).
  if (active) return;
  if (g.state != DISARMED && g.route == dev) drop();
  else if (dev == SEM) release_sem();  // e.g. a park pulse in progress
}
SCSAPI_RESULT on_event(scs_input_event_t *const ev, const scs_u32_t flags, const scs_context_t ctx) {
  const int dev = (int)(size_t)ctx;
  if (flags & SCS_INPUT_EVENT_CALLBACK_FLAG_first_in_frame)
    frame(dev, now_s(), (flags & SCS_INPUT_EVENT_CALLBACK_FLAG_first_after_activation) != 0);
  // Silent unless something is claimed or still to be released, so an idle plugin cannot override the keyboard.
  if (g.qi[dev] >= g.qn[dev]) return SCS_RESULT_not_found;
  const Ev &e = g.q[dev][g.qi[dev]++];
  ev->input_index = e.idx;
  if (e.is_bool) ev->value_bool.value = e.v != 0;
  else ev->value_float.value = e.v;
  // Only what is actually handed over counts as seen by the game.
  const float v = e.is_bool ? (e.v != 0 ? 1.f : 0.f) : e.v;
  seen[dev][e.idx] = v; a_seen[dev][e.idx] = v;
  const unsigned bit = 1u << e.idx;
  unconf[dev] = v == 0 && !g.trusted[dev] ? unconf[dev] | bit : unconf[dev] & ~bit;
  a_unconf[dev] = unconf[dev];
  return SCS_RESULT_ok;
}
static scs_result_t reg_sem(const scs_input_init_params_v100_t *p, int n) {
  static scs_input_device_input_t in[N_IN];
  for (int i = 0; i < n; ++i) {
    memset(&in[i], 0, sizeof in[i]);
    in[i].name = IN_NAME[i]; in[i].display_name = IN_SHOWN[i];
    in[i].value_type = i < I_BTN ? SCS_VALUE_TYPE_float : SCS_VALUE_TYPE_bool;
  }
  scs_input_device_t d; memset(&d, 0, sizeof d);
  d.name = "cdl_steer_sem"; d.display_name = "CDL Semantical";
  d.type = SCS_INPUT_DEVICE_TYPE_semantical;
  d.input_count = n; d.inputs = in;
  d.callback_context = (scs_context_t)(size_t)SEM;
  d.input_active_callback = on_active; d.input_event_callback = on_event;
  return p->register_device(&d);
}
API SCSAPI_RESULT scs_input_init(const scs_u32_t version, const scs_input_init_params_t *const params) {
  if (version != SCS_INPUT_VERSION_1_00) return SCS_RESULT_unsupported;
  if (running) return SCS_RESULT_generic_error;
  auto *p = (const scs_input_init_params_v100_t *)params;
  scs_log_t log = p->common.log;
  if (strcmp(p->common.game_id, SCS_GAME_ID_ATS)) {
    log(SCS_LOG_TYPE_error, "[cdl_input] not ATS");
    return SCS_RESULT_unsupported;
  }
  { std::lock_guard<std::mutex> l(mtx); cmd = Cmd(); recs.clear(); }
  g = Game(); owner = 0; want_recs = false; a_state = DISARMED; a_out = 0; a_park = P_IDLE; a_btn_down = 0;
  a_arm_seen = 0; a_dropped = 0;
  for (int k = 0; k < N_BTN; ++k) a_press_seen[k] = 0;
  // seen[] and unconf[] deliberately survive a re-init: whatever was left non-zero is released on the first frame.
  for (int i = 0; i < N_PED; ++i) { a_ped[i] = 0; a_ped_on[i] = false; }
  a_call[SEM] = a_call[GEN] = -1e9;
  char b[128];
  // All inputs first; if the game refuses (e.g. an unknown mix), fall back to steering only.
  scs_result_t r = reg_sem(p, N_IN);
  a_nin = r == SCS_RESULT_ok ? N_IN : 0;
  snprintf(b, sizeof b, "[cdl_input] semantical device (%d inputs): register result %d", N_IN, (int)r);
  log(r ? SCS_LOG_TYPE_warning : SCS_LOG_TYPE_message, b);
  if (r != SCS_RESULT_ok) {
    r = reg_sem(p, 1);
    a_nin = r == SCS_RESULT_ok ? 1 : 0;
    snprintf(b, sizeof b, "[cdl_input] semantical device (steering only): register result %d", (int)r);
    log(r ? SCS_LOG_TYPE_warning : SCS_LOG_TYPE_message, b);
  }
  a_reg[SEM] = r == SCS_RESULT_ok;
  {
    static const scs_input_device_input_t in = {"steering", "Steering", SCS_VALUE_TYPE_float
#if (SCS_CPU_BITNESS == 64)
        , 0
#endif
    };
    scs_input_device_t d; memset(&d, 0, sizeof d);
    d.name = "cdl_steer"; d.display_name = "CDL Steering";
    d.type = SCS_INPUT_DEVICE_TYPE_generic;
    d.input_count = 1; d.inputs = &in;
    d.callback_context = (scs_context_t)(size_t)GEN;
    d.input_active_callback = on_active; d.input_event_callback = on_event;
    r = p->register_device(&d);
    a_reg[GEN] = r == SCS_RESULT_ok;
    snprintf(b, sizeof b, "[cdl_input] generic device: register result %d", (int)r);
    log(r ? SCS_LOG_TYPE_warning : SCS_LOG_TYPE_message, b);
  }
  const char *pe = getenv("CDL_INPUT_PORT");  // tests only, so they can never reach a live game
  const int port = pe && atoi(pe) > 0 && atoi(pe) < 65536 ? atoi(pe) : 45891;
  if ((!a_reg[0] && !a_reg[1]) || !start_net(port)) {
    log(SCS_LOG_TYPE_error, "[cdl_input] no device registered or cannot listen on 127.0.0.1");
    return SCS_RESULT_generic_error;
  }
  log(SCS_LOG_TYPE_message, "[cdl_input] " PLUGIN_VERSION " on 127.0.0.1:45891, inactive until armed");
  return SCS_RESULT_ok;
}
static void stop() {
  running = false;
  if (!worker.joinable()) return;
  worker.join();  // returns within ~20 ms: every socket is non-blocking
#ifdef _WIN32
  WSACleanup();
#endif
}
API SCSAPI_VOID scs_input_shutdown(void) { stop(); }

// ---- game callbacks: telemetry (only what the fail-safe needs) -------------
enum { T_SPEED, T_PARK, T_GEAR };
SCSAPI_VOID on_channel(const scs_string_t, const scs_u32_t, const scs_value_t *const v, const scs_context_t c) {
  const int k = (int)(size_t)c;
  const double now = now_s();
  if (k == T_SPEED) {
    if (!v) { tel.t = -1e9; a_tel = false; return; }
    tel.speed = v->value_float.value; tel.t = now; a_speed = tel.speed; a_tel_t = now; a_tel = true;
  } else if (k == T_PARK) {
    tel.has_park = v != nullptr;
    tel.parking = v && v->value_bool.value; a_parking = tel.parking;
  } else if (v) {
    tel.gear = v->value_s32.value; a_gear = tel.gear;
  }
}
SCSAPI_VOID on_pause(const scs_event_t e, const void *const, const scs_context_t) {
  tel.paused = e == SCS_TELEMETRY_EVENT_paused;
  if (tel.paused && g.state != DISARMED) drop();  // all-release on pause; zeros sent while paused are re-sent after
}
API SCSAPI_RESULT scs_telemetry_init(const scs_u32_t version, const scs_telemetry_init_params_t *const params) {
  if (version != SCS_TELEMETRY_VERSION_1_01 && version != SCS_TELEMETRY_VERSION_1_00) return SCS_RESULT_unsupported;
  auto *p = (const scs_telemetry_init_params_v100_t *)params;
  tel = Tel(); a_tel = false;
  tel.inited = true;
  const scs_u32_t fl = SCS_TELEMETRY_CHANNEL_FLAG_each_frame | SCS_TELEMETRY_CHANNEL_FLAG_no_value;
  const bool ok =
      !p->register_for_channel(SCS_TELEMETRY_TRUCK_CHANNEL_speed, SCS_U32_NIL, SCS_VALUE_TYPE_float, fl, on_channel,
                               (scs_context_t)(size_t)T_SPEED) &&
      !p->register_for_channel(SCS_TELEMETRY_TRUCK_CHANNEL_parking_brake, SCS_U32_NIL, SCS_VALUE_TYPE_bool, fl,
                               on_channel, (scs_context_t)(size_t)T_PARK);
  p->register_for_channel(SCS_TELEMETRY_TRUCK_CHANNEL_engine_gear, SCS_U32_NIL, SCS_VALUE_TYPE_s32, fl, on_channel,
                          (scs_context_t)(size_t)T_GEAR);
  p->register_for_event(SCS_TELEMETRY_EVENT_paused, on_pause, nullptr);
  p->register_for_event(SCS_TELEMETRY_EVENT_started, on_pause, nullptr);
  p->common.log(ok ? SCS_LOG_TYPE_message : SCS_LOG_TYPE_warning,
                ok ? "[cdl_input] fail-safe telemetry ok" : "[cdl_input] fail-safe telemetry unavailable: no parking");
  return SCS_RESULT_ok;  // input works without it; the fail-safe then reports no_telemetry
}
API SCSAPI_VOID scs_telemetry_shutdown(void) { tel = Tel(); a_tel = false; }

// If the process exits without scs_input_shutdown, a joinable std::thread would abort it.
static struct ExitGuard {
  ~ExitGuard() {
#ifdef _WIN32
    if (worker.joinable()) { running = false; worker.detach(); }  // joining under the loader lock deadlocks
#else
    stop();
#endif
  }
} exit_guard;
