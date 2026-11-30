// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "constraints.h"
#include "motion.h"
#include <optional>
namespace anima {
/// target_to_source[t] = source joint, or -1 to retain target rest-local transform.
struct SkeletonMap {
  std::vector<int> target_to_source;
};
template <class S> SkeletonMap map_by_name(const SkeletonT<S> &source, const SkeletonT<S> &target);
enum class ChainRotationMode { Full, Twist };
struct RotationChain {
  std::vector<int> source, target; // Ancestor-ordered chains, at least two nodes each.
  // Empty uses normalized reference arc length, or uniform spacing for zero-length segments.
  // Explicit cumulative parameters start at 0, end at 1, and increase strictly.
  std::vector<double> source_parameters, target_parameters;
  ChainRotationMode mode = ChainRotationMode::Full;
  // Twist axis in the source chain root's reference-local frame. Empty infers root-to-tip.
  std::optional<Eigen::Vector3d> source_axis;
};
enum class RetargetScaleMode { RelativeLocal, TargetRest };
struct RetargetOptions {
  double root_scale = 1;
  int source_root = -1, target_root = -1; // Both -1 leaves target translations at rest.
  Eigen::Quaterniond world_alignment = Eigen::Quaterniond::Identity();
  std::vector<JointLimit> limits;
  std::vector<RotationChain> rotation_chains; // Optional explicit redistribution before limits.
  // RelativeLocal multiplies target rest scale by the mapped source's local
  // sample/reference ratio, component by component in corresponding local axes.
  // TargetRest leaves target scale unchanged. Unmapped target scales stay at rest.
  RetargetScaleMode scale_mode = RetargetScaleMode::RelativeLocal;
};
template <class S> struct RetargetResultT {
  SampledMotionT<S> motion;
  std::vector<int> unmapped_target_joints;
  std::vector<std::string> warnings;
};
/// Rest-world rotation-channel delta, with explicit world alignment and root
/// displacement scale. Orientations use forward_rotations(); positions use affine
/// FK, including inherited scale/shear. RelativeLocal needs nonzero mapped source
/// reference scales. A motion root below a singular target parent is rejected.
/// Nonroot translations stay at target rest. Morph channels are remapped by node.
template <class S>
RetargetResultT<S> retarget(const SampledMotionT<S> &source,
                            std::shared_ptr<const SkeletonT<S>> target, const SkeletonMap &map,
                            const RetargetOptions &options = {});
using RetargetResult = RetargetResultT<double>;
} // namespace anima
