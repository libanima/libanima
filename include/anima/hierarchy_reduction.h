// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "clip_edit.h"
namespace anima {
struct JointReductionOptions {
  double position_tolerance = .001, radius = .05;
};
struct HierarchyReductionOptions {
  KeyReductionOptions local;
  JointReductionOptions world;
  std::map<int, JointReductionOptions> joints; // Overrides for important joints/attachments.
};
template <class S> struct HierarchyReductionT {
  MotionClipT<S> clip;
  std::vector<std::size_t> retained_frames; // Shared source frame indices for all channels.
  std::size_t source_keys = 0, retained_keys = 0;
  double max_world_error = 0;
  bool within_tolerance = true; // Final source-time check, including floating-point effects.
};
/// Adaptive interval splitting retains shared key times. Each candidate is checked
/// against local TRS/morph tolerances and world-space probes at each joint origin
/// plus radius along its three local axes. This accounts for ancestor errors and
/// terminal orientation/scale. Per-joint overrides change radius and world tolerance.
/// Bounds hold at source sample times, not continuously or over a full skinned mesh.
/// Common times favor simple synchronized tracks over minimal per-channel key count.
template <class S>
HierarchyReductionT<S> reduce_keys_hierarchy(const SampledMotionT<S> &motion,
                                             const HierarchyReductionOptions &options = {});
using HierarchyReduction = HierarchyReductionT<double>;
} // namespace anima
