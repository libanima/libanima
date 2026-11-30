// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "ik.h"
#include <array>
namespace anima {
/// Unit axis from joint to child, in that joint's rest-local frame. An omitted
/// child is inferred only when unique. A supplied axis takes precedence.
template <class S>
Vec3<S> bone_axis(const SkeletonT<S> &skeleton, int joint, int child = -1,
                  const std::optional<Vec3<S>> &axis = {});
/// Construct a swing/twist limit about the inferred bone axis. Angular bounds
/// remain caller decisions; they are not inferred from geometry or motion extrema.
template <class S>
JointLimit bone_joint_limit(const SkeletonT<S> &skeleton, int joint, double max_swing,
                            double min_twist, double max_twist, int child = -1,
                            const std::optional<Vec3<S>> &axis = {});
template <class S> struct LimbSetupHintsT {
  std::optional<std::array<int, 3>>
      chain;                   // Consecutive root, middle, tip; overrides ancestry lookup.
  std::optional<Vec3<S>> pole; // Explicit world point; overrides calibration bend.
  S bend_tolerance = S(1e-4);  // Perpendicular distance / total length.
};
template <class S> struct LimbSetupT {
  std::array<int, 3> chain;
  S upper_length = 0, lower_length = 0;
  std::optional<Vec3<S>> pole; // Captured world point; recapture when the limb placement changes.
  bool supplied_pole = false;
  std::vector<std::string> messages;
};
/// Uses the tip and its two immediate ancestors unless a chain is supplied.
/// Requires unit pose scales and nonzero segments. An almost straight or folded
/// calibration without a unique root-to-tip direction leaves pole unresolved.
/// Supplied poles must define a nondegenerate bend plane at calibration.
template <class S>
LimbSetupT<S> setup_limb(const PoseT<S> &calibration, int tip,
                         const LimbSetupHintsT<S> &hints = {});
/// Select TwoBone and fill chain/pole, retaining other caller settings.
/// Throws if the bend plane is unresolved; supply a pole or a bent calibration pose.
template <class S> IKOptions two_bone_options(const LimbSetupT<S> &limb, IKOptions options = {});
using LimbSetup = LimbSetupT<double>;
using LimbSetupHints = LimbSetupHintsT<double>;
} // namespace anima
