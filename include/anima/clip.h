// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "motion.h"
namespace anima {
enum class ChannelProperty { Translation, Rotation, Scale, MorphWeights };
enum class Interpolation { Step, Linear, CubicSpline };
/// Rotation values/tangents use x,y,z,w. Cubic tangents are derivatives per second.
template <class S> struct AnimationChannelT {
  int joint = -1;
  ChannelProperty property = ChannelProperty::Translation;
  Interpolation interpolation = Interpolation::Linear;
  std::vector<double> times;
  Matrix<S> values, in_tangents, out_tangents;
};
/// Independent channel times. Unanimated properties come from the rest pose.
/// Channels clamp to their own endpoints; looping applies to the clip timeline.
template <class S> struct MotionClipT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::string name;
  double start = 0, end = 0;
  std::vector<AnimationChannelT<S>> channels;
  std::map<int, std::vector<S>> morph_defaults;
  std::vector<Event> events;
};
template <class S> void validate(const MotionClipT<S> &clip);
template <class S>
PoseT<S> sample(const MotionClipT<S> &clip, double time, Boundary boundary = Boundary::Clamp);
template <class S> SampledMotionT<S> resample(const MotionClipT<S> &clip, double fps);
template <class S>
SampledMotionT<S> resample(const MotionClipT<S> &clip, double fps, std::size_t max_transforms,
                           SamplingEndpoint endpoint = SamplingEndpoint::KeepRate);
using AnimationChannel = AnimationChannelT<double>;
using MotionClip = MotionClipT<double>;
using AnimationChannelf = AnimationChannelT<float>;
using MotionClipf = MotionClipT<float>;
} // namespace anima
