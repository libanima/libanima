// SPDX-License-Identifier: MPL-2.0
// This extension uses the installed C ABI without linking to libanima or Eigen.
#include <anima/motion_plugin_abi.h>
#include <cstdio>
#include <cstring>
#include <limits>
namespace {
int32_t ANIMA_PLUGIN_CALL offset(const AnimaMotionV1 *m, const char *p, char *error,
                                 uint64_t capacity) {
  if (m->struct_bytes < sizeof(AnimaMotionV1))
    return 1;
  for (uint64_t f = 0; f < m->frames; ++f)
    for (uint64_t j = 0; j < m->joints; ++j)
      if (m->parents[j] < 0)
        m->local[f * m->joints + j].translation[0] += .25;
  if (std::strstr(p, "reject")) {
    std::snprintf(error, static_cast<size_t>(capacity), "requested rejection");
    return 1;
  }
  if (std::strstr(p, "invalid"))
    m->local[0].scale[0] = std::numeric_limits<double>::quiet_NaN();
  if (std::strstr(p, "morph"))
    for (uint64_t i = 0; i < m->morph_tracks_count; ++i) {
      const auto &track = m->morph_tracks[i];
      for (uint64_t f = 0; f < m->frames; ++f)
        for (uint64_t j = 0; j < track.targets; ++j)
          track.weights[f * track.targets + j] += double(10 * f + j);
    }
  return 0;
}
} // namespace
ANIMA_PLUGIN_ENTRY {
#ifdef ANIMA_TEST_BAD_ABI
  static const AnimaMotionPluginV1 api{99, sizeof(AnimaMotionPluginV1), "offset", offset};
#else
  static const AnimaMotionPluginV1 api{1, sizeof(AnimaMotionPluginV1), "offset", offset};
#endif
  return &api;
}
