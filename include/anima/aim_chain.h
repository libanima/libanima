// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "constraints.h"
#include <optional>
namespace anima {
struct AimChainOptions {
  std::vector<int> joints;        // Ancestor order, e.g. spine, neck, head; helpers may be skipped.
  std::vector<double> weights;    // Nonnegative relative shares; empty means equal shares.
  std::vector<double> max_angles; // Per-joint correction bounds in radians; empty means pi.
  Eigen::Vector3d local_forward = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d local_origin = Eigen::Vector3d::Zero(); // Eye/muzzle point on terminal joint.
  double weight = 1, angular_tolerance = 1e-4;
  // Optional roll alignment at the terminal joint, about the pivot-to-target axis.
  // This preserves the target intersection of the offset aiming ray before limits.
  std::optional<Eigen::Vector3d> world_up;
  Eigen::Vector3d local_up = Eigen::Vector3d::UnitY();
  double up_weight = 1;
  std::vector<JointLimit> limits;
};
template <class S> struct AimChainResultT {
  PoseT<S> pose;
  Vec3<S> origin = Vec3<S>::Zero(), direction = Vec3<S>::UnitZ();
  S angular_error = 0;
  std::vector<int> skipped_joints; // No forward offset-ray solution about this pivot.
  bool reached = false, coincident = false;
};
/// Distribute aim from proximal to distal joints, recomputing the terminal ray
/// after every correction. Each relative share consumes that fraction of the
/// remaining correction. Supports arbitrary terminal eye/muzzle offsets without
/// assuming the aiming ray starts at the joint center. Local translations/scales
/// stay fixed. Corrections are solved in each parent's affine coordinate frame;
/// singular parents are reported as skipped. Bounds use local rotation angles.
/// Weight blends local solved rotations, then
/// limits are projected. Limits are also projected on the input pose.
/// Targets inside an offset ray's reachable sphere can leave skipped corrections;
/// final angular error/reached describe the final pose. No anatomical limits,
/// balance, or collision avoidance are inferred from an unlabeled skeleton.
template <class S>
AimChainResultT<S> aim_chain(const PoseT<S> &pose, const Vec3<S> &target,
                             const AimChainOptions &options);
using AimChainResult = AimChainResultT<double>;
} // namespace anima
