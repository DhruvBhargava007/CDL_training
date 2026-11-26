// ATS telemetry -> newline-delimited JSON over TCP, bound to 127.0.0.1:45890.
// All game callbacks run on the main thread; sockets live on a worker thread so a
// slow client can never stall a frame (the queue is bounded, oldest frames drop).
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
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
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
typedef int sock_t;
#define CLOSESOCK ::close
#define BAD_SOCK (-1)
#define API extern "C" __attribute__((visibility("default")))
#endif
#include "scssdk_telemetry.h"
#include "amtrucks/scssdk_ats.h"
#include "amtrucks/scssdk_telemetry_ats.h"
#include "common/scssdk_telemetry_common_configs.h"
#include "common/scssdk_telemetry_common_gameplay_events.h"

#define PLUGIN_VERSION "0.1.0"
static const unsigned short PORT = 45890;
static const size_t MAX_QUEUE = 600;
static const double TAU = 6.283185307179586;

struct Spec { const char *name; scs_value_type_t type; unsigned count; double scale, offset; };
static const Spec SPECS[] = {
#include "channels.inc"
};
struct Slot { const Spec *spec; bool has; scs_value_t value; };

static std::vector<Slot> slots;  // sized once before registration: pointers stay stable
static scs_log_t game_log;
static bool paused = true;
static scs_telemetry_frame_start_t frame;
static unsigned long long seq;

static std::mutex mtx;
static std::condition_variable cv;
static std::deque<std::string> queue_;
static std::string hello;
static std::map<std::string, std::string> configs;
static unsigned long long dropped;
static bool has_client;
static std::atomic<bool> running(false);
static std::thread worker;

static void num(std::string &o, double v, const char *fmt) {
  if (!std::isfinite(v)) { o += "null"; return; }
  char b[40]; snprintf(b, sizeof b, fmt, v); o += b;
}
static void str(std::string &o, const char *s) {
  o += '"';
  for (; *s; ++s) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
    else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += (char)c;
  }
  o += '"';
}
template <class V> static void vec(std::string &o, const V &v, double s, const char *f) {
  num(o, v.x * s, f); o += ','; num(o, v.y * s, f); o += ','; num(o, v.z * s, f);
}
static void euler(std::string &o, const scs_value_euler_t &e) {
  num(o, e.heading * TAU, "%.9g"); o += ','; num(o, e.pitch * TAU, "%.9g"); o += ','; num(o, e.roll * TAU, "%.9g");
}
// Placements are [x,y,z,heading,pitch,roll]; vectors [x,y,z].
static void val(std::string &o, const scs_value_t &v, double s, double off) {
  switch (v.type) {
    case SCS_VALUE_TYPE_bool: o += v.value_bool.value ? "true" : "false"; break;
    case SCS_VALUE_TYPE_s32: num(o, v.value_s32.value * s + off, "%.17g"); break;
    case SCS_VALUE_TYPE_u32: num(o, v.value_u32.value * s + off, "%.17g"); break;
    case SCS_VALUE_TYPE_u64: o += std::to_string((unsigned long long)v.value_u64.value); break;
    case SCS_VALUE_TYPE_s64: o += std::to_string((long long)v.value_s64.value); break;
    case SCS_VALUE_TYPE_float: num(o, v.value_float.value * s + off, "%.9g"); break;
    case SCS_VALUE_TYPE_double: num(o, v.value_double.value * s + off, "%.15g"); break;
    case SCS_VALUE_TYPE_fvector: o += '['; vec(o, v.value_fvector, s, "%.9g"); o += ']'; break;
    case SCS_VALUE_TYPE_dvector: o += '['; vec(o, v.value_dvector, s, "%.15g"); o += ']'; break;
    case SCS_VALUE_TYPE_euler: o += '['; euler(o, v.value_euler); o += ']'; break;
    case SCS_VALUE_TYPE_fplacement: o += '['; vec(o, v.value_fplacement.position, s, "%.9g"); o += ','; euler(o, v.value_fplacement.orientation); o += ']'; break;
    case SCS_VALUE_TYPE_dplacement: o += '['; vec(o, v.value_dplacement.position, s, "%.15g"); o += ','; euler(o, v.value_dplacement.orientation); o += ']'; break;
    case SCS_VALUE_TYPE_string: str(o, v.value_string.value); break;
    default: o += "null";
  }
}
static std::string attrs(const char *type, const char *id, const scs_named_value_t *a) {
  std::string o = "{\"t\":"; str(o, type); o += ",\"id\":"; str(o, id); o += ",\"attrs\":{";
  bool first = true;
  for (; a->name; ++a) {
    if (!first) o += ',';
    first = false;
    std::string key = a->name;
    if (a->index != SCS_U32_NIL) key += "[" + std::to_string(a->index) + "]";
    str(o, key.c_str()); o += ':'; val(o, a->value, 1, 0);
  }
  return o + "}}\n";
}
static void push(std::string s) {
  { std::lock_guard<std::mutex> l(mtx);
    if (!has_client) return;
    if (queue_.size() >= MAX_QUEUE) { queue_.pop_front(); ++dropped; }
    queue_.push_back(std::move(s)); }
  cv.notify_one();
}

// ---- network thread -------------------------------------------------------
static bool readable(sock_t s, int ms) {
  fd_set f; FD_ZERO(&f); FD_SET(s, &f);
  timeval tv = {0, ms * 1000};
  return select((int)s + 1, &f, nullptr, nullptr, &tv) > 0;
}
static bool send_all(sock_t c, const std::string &s) {
  size_t n = 0;
  int flags = 0;
#ifdef MSG_NOSIGNAL
  flags = MSG_NOSIGNAL;
#endif
  while (n < s.size()) {  // SO_SNDTIMEO bounds each call, so shutdown cannot hang
    int r = (int)send(c, s.data() + n, (int)(s.size() - n), flags);
    if (r <= 0) return false;
    n += r;
  }
  return true;
}
static void serve(sock_t lst) {
  while (running) {
    if (!readable(lst, 100)) continue;
    sock_t c = accept(lst, nullptr, nullptr);
    if (c == BAD_SOCK) continue;
    int one = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
#ifdef SO_NOSIGPIPE
    setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, (const char *)&one, sizeof one);
#endif
#ifdef _WIN32
    DWORD to = 500;
#else
    timeval to = {0, 500000};
#endif
    setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to, sizeof to);
    std::string first;
    { std::lock_guard<std::mutex> l(mtx);
      first = hello;
      for (auto &k : configs) first += k.second;
      queue_.clear(); dropped = 0; has_client = true; }
    bool ok = send_all(c, first);
    while (ok && running) {
      std::string batch;
      { std::unique_lock<std::mutex> l(mtx);
        cv.wait_for(l, std::chrono::milliseconds(100), [] { return !queue_.empty() || !running; });
        for (auto &q : queue_) batch += q;
        queue_.clear(); }
      if (!batch.empty()) ok = send_all(c, batch);
      else if (readable(c, 0)) { char b; if (recv(c, &b, 1, 0) <= 0) ok = false; }
    }
    { std::lock_guard<std::mutex> l(mtx); has_client = false; queue_.clear(); }
    CLOSESOCK(c);
  }
  CLOSESOCK(lst);
}
static bool start_net() {
#ifdef _WIN32
  WSADATA w; if (WSAStartup(MAKEWORD(2, 2), &w)) return false;
#endif
  sock_t s = socket(AF_INET, SOCK_STREAM, 0);
  if (s == BAD_SOCK) return false;
#ifndef _WIN32
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#endif
  sockaddr_in a; memset(&a, 0, sizeof a);
  a.sin_family = AF_INET; a.sin_port = htons(PORT); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(s, (sockaddr *)&a, sizeof a) || listen(s, 1)) { CLOSESOCK(s); return false; }
  running = true;
  worker = std::thread(serve, s);
  return true;
}

// ---- game callbacks -------------------------------------------------------
SCSAPI_VOID on_channel(const scs_string_t, const scs_u32_t, const scs_value_t *const v, const scs_context_t c) {
  Slot *s = (Slot *)c;
  s->has = v != nullptr;
  if (v) s->value = *v;
}
SCSAPI_VOID on_frame_start(const scs_event_t, const void *const i, const scs_context_t) {
  frame = *(const scs_telemetry_frame_start_t *)i;
}
SCSAPI_VOID on_frame_end(const scs_event_t, const void *const, const scs_context_t) {
  ++seq;
  unsigned long long drop;
  { std::lock_guard<std::mutex> l(mtx); if (!has_client) return; drop = dropped; }
  using namespace std::chrono;
  std::string o; o.reserve(8192);
  o = "{\"t\":\"frame\",\"seq\":" + std::to_string(seq);
  o += ",\"wall_us\":" + std::to_string((long long)duration_cast<microseconds>(system_clock::now().time_since_epoch()).count());
  o += ",\"render_us\":" + std::to_string((unsigned long long)frame.render_time);
  o += ",\"sim_us\":" + std::to_string((unsigned long long)frame.simulation_time);
  o += ",\"paused_sim_us\":" + std::to_string((unsigned long long)frame.paused_simulation_time);
  o += ",\"timer_restart\":"; o += (frame.flags & SCS_TELEMETRY_FRAME_START_FLAG_timer_restart) ? "true" : "false";
  o += ",\"paused\":"; o += paused ? "true" : "false";
  o += ",\"dropped\":" + std::to_string(drop) + ",\"ch\":{";
  bool first = true;
  for (size_t i = 0; i < slots.size();) {
    const Spec *sp = slots[i].spec;
    size_t n = sp->count ? sp->count : 1, last = 0;
    for (size_t k = 0; k < n; ++k) if (slots[i + k].has) last = k + 1;
    if (last) {  // unavailable channels are omitted
      if (!first) o += ',';
      first = false;
      str(o, sp->name); o += ':';
      if (sp->count) o += '[';
      for (size_t k = 0; k < last; ++k) {
        if (k) o += ',';
        if (slots[i + k].has) val(o, slots[i + k].value, sp->scale, sp->offset); else o += "null";
      }
      if (sp->count) o += ']';
    }
    i += n;
  }
  o += "}}\n";
  push(std::move(o));
}
SCSAPI_VOID on_pause(const scs_event_t e, const void *const, const scs_context_t) {
  paused = e == SCS_TELEMETRY_EVENT_paused;
  push(std::string("{\"t\":\"state\",\"paused\":") + (paused ? "true" : "false") + "}\n");
}
SCSAPI_VOID on_config(const scs_event_t, const void *const i, const scs_context_t) {
  auto *c = (const scs_telemetry_configuration_t *)i;
  std::string s = attrs("config", c->id, c->attributes);
  { std::lock_guard<std::mutex> l(mtx); configs[c->id] = s; }
  push(s);
}
SCSAPI_VOID on_gameplay(const scs_event_t, const void *const i, const scs_context_t) {
  auto *c = (const scs_telemetry_gameplay_event_t *)i;
  push(attrs("event", c->id, c->attributes));
}

API SCSAPI_RESULT scs_telemetry_init(const scs_u32_t version, const scs_telemetry_init_params_t *const params) {
  if (version != SCS_TELEMETRY_VERSION_1_01) return SCS_RESULT_unsupported;
  auto *p = (const scs_telemetry_init_params_v101_t *)params;
  game_log = p->common.log;
  if (p->register_for_event(SCS_TELEMETRY_EVENT_frame_start, on_frame_start, nullptr) ||
      p->register_for_event(SCS_TELEMETRY_EVENT_frame_end, on_frame_end, nullptr) ||
      p->register_for_event(SCS_TELEMETRY_EVENT_paused, on_pause, nullptr) ||
      p->register_for_event(SCS_TELEMETRY_EVENT_started, on_pause, nullptr) ||
      p->register_for_event(SCS_TELEMETRY_EVENT_configuration, on_config, nullptr)) {
    game_log(SCS_LOG_TYPE_error, "[cdl] event registration failed");
    return SCS_RESULT_generic_error;
  }
  p->register_for_event(SCS_TELEMETRY_EVENT_gameplay, on_gameplay, nullptr);
  slots.clear(); configs.clear(); paused = true; seq = 0; memset(&frame, 0, sizeof frame);
  for (auto &s : SPECS)
    for (unsigned k = 0; k < (s.count ? s.count : 1); ++k) slots.push_back(Slot{&s, false, scs_value_t()});
  std::string failed;
  for (size_t i = 0; i < slots.size(); ++i) {
    const Spec *s = slots[i].spec;
    size_t first = i;
    while (first > 0 && slots[first - 1].spec == s) --first;
    scs_result_t r = p->register_for_channel(s->name, s->count ? (scs_u32_t)(i - first) : SCS_U32_NIL, s->type,
        SCS_TELEMETRY_CHANNEL_FLAG_each_frame | SCS_TELEMETRY_CHANNEL_FLAG_no_value, on_channel, &slots[i]);
    if (r && i == first) {  // index>0 may legitimately be absent
      if (!failed.empty()) failed += ',';
      str(failed, s->name);
      game_log(SCS_LOG_TYPE_warning, (std::string("[cdl] channel unavailable: ") + s->name).c_str());
    }
  }
  hello = "{\"t\":\"hello\",\"plugin_version\":\"" PLUGIN_VERSION "\",\"game_id\":";
  str(hello, p->common.game_id); hello += ",\"game_name\":"; str(hello, p->common.game_name);
  hello += ",\"telemetry_game_version\":\"" + std::to_string(SCS_GET_MAJOR_VERSION(p->common.game_version)) + "." +
           std::to_string(SCS_GET_MINOR_VERSION(p->common.game_version)) + "\",\"unavailable\":[" + failed + "]}\n";
  if (!start_net()) {
    game_log(SCS_LOG_TYPE_error, "[cdl] cannot listen on 127.0.0.1:45890");
    return SCS_RESULT_generic_error;
  }
  game_log(SCS_LOG_TYPE_message, "[cdl] telemetry " PLUGIN_VERSION " on 127.0.0.1:45890");
  return SCS_RESULT_ok;
}
API SCSAPI_VOID scs_telemetry_shutdown(void) {
  running = false;
  cv.notify_all();
  if (worker.joinable()) worker.join();
#ifdef _WIN32
  WSACleanup();
#endif
}
