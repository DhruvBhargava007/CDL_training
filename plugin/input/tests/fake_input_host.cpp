// Loads the real plugin like ATS would and polls it at 60 Hz. Prints one JSON line per event:
//   {"dev":type,"i":input index,"n":"input name","v":value,"b":1 if bool,"t":time}
// If the plugin exports the telemetry API, it is fed truck.speed, truck.brake.parking and truck.engine.gear
// every frame; a true event on "parkingbrake" toggles the parking brake, as the game's toggle does.
// stdin: a = activate, i = deactivate, r = shutdown+init, p = print callback timing, m = moving (1 m/s),
//        s = stopped, x = telemetry stops, P = pause event, U = unpause event, k = print parking state,
//        EOF or q = quit.
// argv[2] (optional): "nosem" refuses the semantical device; "nomulti" refuses devices with > 1 input.
#include <dlfcn.h>
#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "scssdk_input.h"
#include "scssdk_telemetry.h"
#include "amtrucks/scssdk_ats.h"
struct Dev { scs_input_device_t d; std::vector<std::string> names; std::vector<scs_value_type_t> types; };
static std::vector<Dev> devs;
struct Chan { std::string name; scs_value_type_t type; scs_telemetry_channel_callback_t cb; scs_context_t ctx; };
static std::vector<Chan> chans;
static scs_telemetry_event_callback_t ev_cb[8];

static bool nosem, nomulti;
SCSAPI_VOID lg(const scs_log_type_t t, const scs_string_t m) { fprintf(stderr, "log%d %s\n", t, m); }
SCSAPI_RESULT reg(const scs_input_device_t *const d) {
  if (nosem && d->type == SCS_INPUT_DEVICE_TYPE_semantical) return SCS_RESULT_unsupported;
  if (nomulti && d->input_count > 1) return SCS_RESULT_invalid_parameter;
  if (d->input_count < 1 || d->inputs[0].value_type != SCS_VALUE_TYPE_float) return SCS_RESULT_invalid_parameter;
  Dev x{*d, {}, {}};
  for (scs_u32_t i = 0; i < d->input_count; ++i) {
    auto t = d->inputs[i].value_type;
    if (t != SCS_VALUE_TYPE_float && t != SCS_VALUE_TYPE_bool) return SCS_RESULT_invalid_parameter;
    x.names.push_back(d->inputs[i].name);  // the structure is "fully processed during the call"
    x.types.push_back(t);
  }
  x.d.inputs = nullptr;
  devs.push_back(x);
  return SCS_RESULT_ok;
}
SCSAPI_RESULT reg_event(const scs_event_t e, const scs_telemetry_event_callback_t cb, const scs_context_t) {
  if (e >= 8) return SCS_RESULT_unsupported;
  ev_cb[e] = cb;
  return SCS_RESULT_ok;
}
SCSAPI_RESULT unreg_event(const scs_event_t) { return SCS_RESULT_ok; }
SCSAPI_RESULT reg_chan(const scs_string_t name, const scs_u32_t, const scs_value_type_t type, const scs_u32_t,
                       const scs_telemetry_channel_callback_t cb, const scs_context_t ctx) {
  chans.push_back(Chan{name, type, cb, ctx});
  return SCS_RESULT_ok;
}
SCSAPI_RESULT unreg_chan(const scs_string_t, const scs_u32_t, const scs_value_type_t) { return SCS_RESULT_ok; }
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int ac, char **av) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  nosem = ac > 2 && !strcmp(av[2], "nosem");
  nomulti = ac > 2 && !strcmp(av[2], "nomulti");
  void *h = dlopen(av[1], RTLD_NOW);
  if (!h) { fprintf(stderr, "%s\n", dlerror()); return 1; }
  auto init = (scs_result_t(*)(scs_u32_t, const scs_input_init_params_t *))dlsym(h, "scs_input_init");
  auto stop = (void (*)())dlsym(h, "scs_input_shutdown");
  auto tinit = (scs_result_t(*)(scs_u32_t, const scs_telemetry_init_params_t *))dlsym(h, "scs_telemetry_init");
  auto tstop = (void (*)())dlsym(h, "scs_telemetry_shutdown");
  scs_input_init_params_v100_t p; memset((void *)&p, 0, sizeof p);
  p.common.game_name = "Fake"; p.common.game_id = "ats"; p.common.game_version = SCS_MAKE_VERSION(1, 0);
  p.common.log = lg; p.register_device = reg;
  if (init(SCS_MAKE_VERSION(9, 0), &p) != SCS_RESULT_unsupported) return 1;
  if (init(SCS_INPUT_VERSION_1_00, &p)) return 1;
  bool tel = false;
  if (tinit) {
    scs_telemetry_init_params_v101_t tp; memset((void *)&tp, 0, sizeof tp);
    tp.common = p.common;
    tp.register_for_event = reg_event; tp.unregister_from_event = unreg_event;
    tp.register_for_channel = reg_chan; tp.unregister_from_channel = unreg_chan;
    tel = tinit(SCS_TELEMETRY_VERSION_1_01, &tp) == SCS_RESULT_ok;
    if (tel && ev_cb[SCS_TELEMETRY_EVENT_started]) ev_cb[SCS_TELEMETRY_EVENT_started](SCS_TELEMETRY_EVENT_started, nullptr, nullptr);
  }
  int inputs = 0;
  for (auto &d : devs) if (d.d.type == SCS_INPUT_DEVICE_TYPE_semantical) inputs = (int)d.names.size();
  printf("{\"ready\":%d,\"tel\":%d,\"sem_inputs\":%d}\n", (int)devs.size(), tel ? 1 : 0, inputs);
  bool active = true, fresh = true, tel_on = tel, parking = false, park_prev = false;
  double speed = 0, worst = 0;
  for (;;) {
    pollfd pf = {0, POLLIN, 0};
    while (poll(&pf, 1, 0) > 0) {
      char c;
      if (read(0, &c, 1) <= 0 || c == 'q') goto out;
      if (c == 'p') printf("{\"worst_ms\":%g}\n", worst * 1e3);
      if (c == 'k') printf("{\"parking\":%d}\n", parking ? 1 : 0);
      if (c == 'm') speed = 1.0;
      if (c == 's') speed = 0.0;
      if (c == 'x') tel_on = false;
      if ((c == 'P' || c == 'U') && tel) {
        scs_event_t e = c == 'P' ? SCS_TELEMETRY_EVENT_paused : SCS_TELEMETRY_EVENT_started;
        if (ev_cb[e]) ev_cb[e](e, nullptr, nullptr);
      }
      if (c == 'a' || c == 'i') {
        active = fresh = c == 'a';
        for (auto &d : devs) d.d.input_active_callback(active, d.d.callback_context);
      }
      if (c == 'r') {
        double t = now();
        stop(); devs.clear(); fresh = true;
        if (init(SCS_INPUT_VERSION_1_00, &p)) return 1;
        printf("{\"reinit_ms\":%g}\n", (now() - t) * 1e3);
      }
    }
    if (tel_on)
      for (auto &ch : chans) {
        scs_value_t v; memset(&v, 0, sizeof v); v.type = ch.type;
        if (ch.name == "truck.speed") v.value_float.value = (float)speed;
        else if (ch.name == "truck.brake.parking") v.value_bool.value = parking;
        else if (ch.name == "truck.engine.gear") v.value_s32.value = 1;
        else continue;
        ch.cb(ch.name.c_str(), SCS_U32_NIL, &v, ch.ctx);
      }
    if (active)
      for (auto &d : devs) {
        scs_u32_t flags = 1 | (fresh ? 2 : 0);
        for (int n = 0;; ++n) {
          scs_input_event_t e; memset(&e, 0, sizeof e);
          double t = now();
          scs_result_t r = d.d.input_event_callback(&e, flags, d.d.callback_context);
          worst = std::max(worst, now() - t);
          flags = 0;
          if (r == SCS_RESULT_not_found) break;
          if (r || e.input_index >= d.names.size() || n > 100) return 3;
          const bool b = d.types[e.input_index] == SCS_VALUE_TYPE_bool;
          const double v = b ? e.value_bool.value : e.value_float.value;
          if (b && d.names[e.input_index] == "parkingbrake") {
            if (v && !park_prev) parking = !parking;
            park_prev = v != 0;
          }
          printf("{\"dev\":%d,\"i\":%u,\"n\":\"%s\",\"v\":%g,\"b\":%d,\"t\":%.6f}\n", d.d.type, e.input_index,
                 d.names[e.input_index].c_str(), v, b ? 1 : 0, t);
        }
      }
    fresh = false;
    usleep(16667);
  }
out:
  if (tstop && tel) tstop();
  stop();
  return dlclose(h);
}
