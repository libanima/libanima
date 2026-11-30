// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "motion.h"
#include <array>
namespace anima {
enum class RootRotation { None, Heading, Full };
enum class RootReference { Absolute, Initial, Rest };
struct RootExtractionOptions {
  std::array<bool, 3> translation_axes = {true, false, true}; // World-coordinate X, Y, Z.
  RootRotation rotation = RootRotation::Heading;
  RootReference reference = RootReference::Absolute;
  Eigen::Vector3d up = Eigen::Vector3d::UnitY(), forward = Eigen::Vector3d::UnitZ();
};
template <class S> struct RootMotionT {
  int joint = -1;
  double start = 0, interval = 1. / 30.;
  std::vector<TransformT<S>> transforms; // Selected rigid placement, in world coordinates.
  bool all_roots = false;
};
template <class S> struct RootMotionSplitT {
  SampledMotionT<S> in_place;
  RootMotionT<S> root;
};
/// A top-level root is required. Y-up heading is projected from its forward +Z.
/// Vertical forward directions have undefined yaw and are explicitly rejected.
template <class S>
RootMotionSplitT<S> extract_root_motion(const SampledMotionT<S> &motion, int root);
/// Select translation axes and no rotation, heading, or full rotation. Initial/rest
/// references extract H(t) * inverse(H(reference)); absolute extracts H(t).
/// With all_roots, remove/apply that placement on every top-level joint. Defaults
/// preserve the original XZ/yaw, absolute, selected-root-only behavior.
template <class S>
RootMotionSplitT<S> extract_root_motion(const SampledMotionT<S> &motion, int root,
                                        const RootExtractionOptions &options,
                                        bool all_roots = false);
template <class S>
SampledMotionT<S> apply_root_motion(const SampledMotionT<S> &in_place, const RootMotionT<S> &root);
using RootMotion = RootMotionT<double>;
using RootMotionSplit = RootMotionSplitT<double>;
} // namespace anima
