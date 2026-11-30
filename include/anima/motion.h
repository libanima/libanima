// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
namespace anima {
enum class Boundary { Clamp, Loop };
enum class EventPolicy { First, Second, Merge, Drop };
/// Time is in seconds on the motion's absolute timeline.
template <class S>
PoseT<S> sample(const SampledMotionT<S> &motion, double time, Boundary boundary = Boundary::Clamp);
template <class S>
void sample(const SampledMotionT<S> &motion, double time, PoseT<S> &output,
            Boundary boundary = Boundary::Clamp);
enum class SamplingEndpoint { KeepRate, IncludeEnd };
/// IncludeEnd adjusts the uniform interval to land on both ends. The requested rate
/// is a minimum in that mode. KeepRate retains the requested interval.
template <class S>
SampledMotionT<S> resample(const SampledMotionT<S> &, double fps, SamplingEndpoint);
/// Output samples lie on the requested rate. A non-grid-aligned last instant is
/// not appended, because that would violate uniform sampling.
template <class S> SampledMotionT<S> resample(const SampledMotionT<S> &motion, double fps);
/// Crop sample indices [first,last), retaining the original absolute time base.
template <class S>
SampledMotionT<S> crop(const SampledMotionT<S> &motion, std::size_t first, std::size_t last);
/// Positive speed: 2 plays twice as fast. Remaps event intervals around start.
template <class S> SampledMotionT<S> retime(const SampledMotionT<S> &motion, double speed);
template <class S> SampledMotionT<S> reverse(const SampledMotionT<S> &motion);
/// Gaussian translation/scale and tangent-space quaternion smoothing. Edges use
/// truncated normalized kernels. Input is unchanged; radius is in frames.
template <class S>
SampledMotionT<S> smooth(const SampledMotionT<S> &motion, int radius = 2, S sigma = S(1));
/// Weights in [0,1], optional per-joint mask. Motion grids must match.
template <class S>
PoseT<S> blend(const PoseT<S> &a, const PoseT<S> &b, S weight, const std::vector<S> &mask = {});
/// Selected event times retain their fractional frame positions on the first motion's grid.
template <class S>
SampledMotionT<S> blend(const SampledMotionT<S> &a, const SampledMotionT<S> &b, S weight,
                        EventPolicy events, const std::vector<S> &mask = {});
/// Parent-frame translation and postmultiplied joint-local rotation offset.
/// Applies to [first,last); default last means the complete motion.
template <class S>
SampledMotionT<S> offset_joint(const SampledMotionT<S> &motion, int joint,
                               const Vec3<S> &translation, const Quat<S> &rotation,
                               std::size_t first = 0,
                               std::size_t last = static_cast<std::size_t>(-1));
template <class S>
std::vector<Vec3<S>> joint_velocities(const SampledMotionT<S> &motion, int joint);
template <class S> void quaternion_continuity(SampledMotionT<S> &motion);
} // namespace anima
