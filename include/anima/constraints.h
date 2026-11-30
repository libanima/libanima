// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
namespace anima {
/// Swing cone and signed twist interval about a unit axis in the rest-local frame.
/// Set max_swing=0 for a hinge with the specified signed angular interval.
struct JointLimit {
  int joint = -1;
  Eigen::Vector3d axis = Eigen::Vector3d::UnitY();
  double max_swing = 3.141592653589793;
  double min_twist = -3.141592653589793, max_twist = 3.141592653589793;
};
/// Explicit projection, including initially out-of-limit joints.
template <class S>
PoseT<S> enforce_joint_limits(const PoseT<S> &pose, const std::vector<JointLimit> &limits);
} // namespace anima
