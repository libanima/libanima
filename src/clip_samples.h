// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/clip.h>
namespace anima::detail {
// For internal loops that have already validated the clip.
template <class S> PoseT<S> sample_validated(const MotionClipT<S> &, double);
// Includes the events visible on the sample grid. Authored keys after its last frame are allowed.
template <class S>
bool matches_sampled_motion(const MotionClipT<S> &clip, const SampledMotionT<S> &motion);
} // namespace anima::detail
