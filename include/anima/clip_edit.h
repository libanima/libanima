// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "curves.h"
#include "time_map.h"
namespace anima {
/// Change the clip clock without resampling independently keyed channels.
template <class S> MotionClipT<S> retime(MotionClipT<S> clip, double speed);
/// Restrict the authored timeline to inclusive times. Channel and event clocks stay absolute.
template <class S> MotionClipT<S> crop(const MotionClipT<S> &clip, double first, double last);
/// Reflect independent key clocks and exchange incoming/outgoing spline derivatives.
template <class S> MotionClipT<S> reverse(const MotionClipT<S> &clip);
/// Piecewise affine clock change, retaining source keys and splitting segments at map knots.
template <class S> MotionClipT<S> time_warp(const MotionClipT<S> &clip, const TimeMap &map);
/// Repeat reset-root playback. The period includes the interval back to the first pose.
template <class S>
MotionClipT<S> repeat(const MotionClipT<S> &clip, std::size_t count, double period);
/// Linear keyed channels at every source sample, including morph weights.
/// Gaussian smoothing on authored curves. Tap spacing is in seconds and sigma in taps.
template <class S>
MotionClipT<S> smooth(const MotionClipT<S> &, int radius, double interval, S sigma = S(1),
                      double tolerance = 1e-4, std::size_t max_transforms = 10000000);
/// Match the initial pose using a cubic correction from blend_start to the authored endpoint.
template <class S>
MotionClipT<S> make_loop(const MotionClipT<S> &, double blend_start, double tolerance = 1e-4,
                         std::size_t max_transforms = 10000000);
template <class S> MotionClipT<S> to_clip(const SampledMotionT<S> &motion);
template <class S>
MotionClipT<S> insert_key(const MotionClipT<S> &clip, std::size_t channel, double time,
                          const std::vector<S> &value, const std::vector<S> &incoming = {},
                          const std::vector<S> &outgoing = {});
template <class S>
MotionClipT<S> erase_key(const MotionClipT<S> &clip, std::size_t channel, std::size_t key);
template <class S>
MotionClipT<S> set_tangents(const MotionClipT<S> &clip, std::size_t channel, std::size_t key,
                            const std::vector<S> &incoming, const std::vector<S> &outgoing);
struct KeyReductionOptions {
  double position_tolerance = 1e-4, angular_tolerance = 1e-3, scale_tolerance = 1e-4,
         morph_tolerance = 1e-4;
};
/// Independent channel reduction. Error is bounded at the source sample times
/// in local coordinates, not continuously or in world space. Endpoints remain.
template <class S>
MotionClipT<S> reduce_keys(const SampledMotionT<S> &motion,
                           const KeyReductionOptions &options = {});
} // namespace anima
