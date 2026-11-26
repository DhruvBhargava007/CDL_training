// Loads the real plugin like ATS would and feeds a reversing truck at 60 Hz.
// Usage: fake_host PLUGIN SECONDS
#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "scssdk_telemetry.h"
#include "amtrucks/scssdk_ats.h"
#include "common/scssdk_telemetry_common_configs.h"
struct Reg { std::string n; scs_u32_t i; scs_value_type_t t; scs_telemetry_channel_callback_t cb; scs_context_t c; };
static std::vector<Reg> regs;
static std::map<scs_event_t, scs_telemetry_event_callback_t> ev;
SCSAPI_VOID lg(const scs_log_type_t t, const scs_string_t m) { fprintf(stderr, "log%d %s\n", t, m); }
SCSAPI_RESULT re(const scs_event_t e, const scs_telemetry_event_callback_t c, const scs_context_t) { ev[e] = c; return 0; }
SCSAPI_RESULT ue(const scs_event_t) { return 0; }
SCSAPI_RESULT rc(const scs_string_t n, const scs_u32_t i, const scs_value_type_t t, const scs_u32_t, const scs_telemetry_channel_callback_t cb, const scs_context_t c) {
  if (!strcmp(n, "truck.adblue")) return SCS_RESULT_not_found;
  regs.push_back({n, i, t, cb, c}); return 0; }
SCSAPI_RESULT uc(const scs_string_t, const scs_u32_t, const scs_value_type_t) { return 0; }
static scs_named_value_t fv(const char *n, unsigned i, float z) {
  scs_named_value_t v; memset(&v, 0, sizeof v); v.name = n; v.index = i; v.value.type = SCS_VALUE_TYPE_fvector; v.value.value_fvector.z = z; return v; }
static scs_named_value_t bv(const char *n, unsigned i, bool b) {
  scs_named_value_t v = fv(n, i, 0); v.value.type = SCS_VALUE_TYPE_bool; v.value.value_bool.value = b; return v; }
int main(int ac, char **av) {
  if (ac < 3) return 2;
  void *h = dlopen(av[1], RTLD_NOW);
  if (!h) { fprintf(stderr, "%s\n", dlerror()); return 1; }
  auto init = (scs_result_t(*)(scs_u32_t, const scs_telemetry_init_params_t *))dlsym(h, "scs_telemetry_init");
  auto stop = (void (*)())dlsym(h, "scs_telemetry_shutdown");
  scs_telemetry_init_params_v101_t p; memset((void *)&p, 0, sizeof p);
  p.common.game_name = "Fake \"ATS\""; p.common.game_id = "ats"; p.common.game_version = SCS_MAKE_VERSION(1, 6); p.common.log = lg;
  p.register_for_event = re; p.unregister_from_event = ue; p.register_for_channel = rc; p.unregister_from_channel = uc;
  if (init(SCS_TELEMETRY_VERSION_1_01, &p)) return 1;
  const unsigned N = SCS_U32_NIL;
  scs_named_value_t tr[] = {fv("hook.position", N, 2.0f), fv("wheel.position", 0, -3.0f), fv("wheel.position", 1, 3.0f),
    bv("wheel.steerable", 0, true), bv("wheel.steerable", 1, false), {}};
  scs_named_value_t tl[] = {fv("hook.position", N, -6.0f), fv("wheel.position", 0, 6.0f), {}};
  scs_telemetry_configuration_t c = {"truck", tr}; ev[5](5, &c, nullptr);
  c = {"trailer.0", tl}; ev[5](5, &c, nullptr);
  ev[4](4, nullptr, nullptr);
  int n = (int)(atof(av[2]) * 60);
  // Absolute deadlines: a relative sleep overshoots by ~3 ms on macOS (timer coalescing), giving ~51 Hz.
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  for (int k = 0; k < n; ++k) {
    double t = k / 60.0;
    scs_telemetry_frame_start_t f = {k == 0, 0, (scs_timestamp_t)(t * 1e6), (scs_timestamp_t)(t * 1e6), (scs_timestamp_t)(t * 1e6)};
    ev[1](1, &f, nullptr);
    for (auto &r : regs) {
      scs_value_t v; memset(&v, 0, sizeof v); v.type = r.t; const scs_value_t *pv = &v;
      if (r.i != N && r.i > 1) pv = nullptr;
      if (r.n == "truck.world.placement") { v.value_dplacement.position.z = 10000.123456 + t; v.value_dplacement.orientation.heading = 0.25f; }
      else if (r.n == "trailer.world.placement") { v.value_dplacement.position.z = 10008 + t; v.value_dplacement.orientation.heading = 0.375f; }
      else if (r.n == "truck.speed") v.value_float.value = -1;
      else if (r.n == "truck.engine.gear") v.value_s32.value = -1;
      else if (r.n == "truck.effective.steering") v.value_float.value = (float)sin(t);
      else if (r.n == "truck.wheel.steering") v.value_float.value = 0.05f;
      else if (r.n == "truck.local.velocity.angular") v.value_fvector.y = 0.5f;
      else if (r.n == "truck.engine.rpm") v.value_float.value = NAN;
      else if (r.n == "trailer.connected") v.value_bool.value = 1;
      r.cb(r.n.c_str(), r.i, pv, r.c);
    }
    ev[2](2, nullptr, nullptr);
    std::this_thread::sleep_until(t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>((k + 1) / 60.0)));
  }
  stop(); dlclose(h); return 0;
}
