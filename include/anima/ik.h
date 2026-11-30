// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "constraints.h"
#include "ik_terms.h"
#include <Eigen/Cholesky>
#include <optional>
namespace anima {
template <class S> struct IKTargetT {
  int joint = -1;
  std::optional<Vec3<S>> position;    // World metres.
  std::optional<Quat<S>> orientation; // World rotation-channel product, independent of scales.
  // Positive squared-error coefficients. Chain methods update position then
  // tip orientation; weights set their objective and iterative best-pose selection.
  S position_weight = 1, orientation_weight = 1;
};
enum class IKMethod { DampedLeastSquares, CCD, FABRIK, TwoBone };
struct IKCapabilities {
  const char *name;
  bool multiple_targets, position, orientation, pole, limits, joint_weights, pose_preference,
      active_joints;
};
IKCapabilities ik_capabilities(IKMethod method);
struct IKOptions {
  int max_iterations = 80;
  double damping = .05, position_tolerance = 1e-4, orientation_tolerance = 1e-4,
         max_step_radians = .25;
  std::vector<JointLimit> limits;
  std::vector<int> active_joints; // DLS/CCD; empty uses supported rotational joints.
  IKMethod method = IKMethod::DampedLeastSquares;
  std::vector<int>
      chain; // CCD/FABRIK: consecutive root-to-tip joints; TwoBone: three ancestor-ordered joints.
  std::optional<Eigen::Vector3d> pole_target; // World point; TwoBone only.
  std::vector<double> joint_weights; // Skeleton-size mobility factors [0,1]; zero locks rotation.
  std::vector<Eigen::Quaterniond> reference_rotations; // Local rotation preferences; DLS only.
  double reference_weight = 0; // Soft squared angular penalty; may trade target accuracy for pose.
  // TwoBone only: soften_ratio=1 preserves hard reach. Smaller values start an
  // exponential approach to full extension at ratio * total limb length.
  double soften_ratio = 1, twist_angle = 0, two_bone_weight = 1;
  bool warm_start = false; // Reuse active, mobile rotations on compatible skeletons.
  bool record_trace = false; // Opt-in full pose snapshots; memory grows with iterations * joints.
};
template <class S>
void set_reference_pose(IKOptions &options, const PoseT<S> &pose, double weight) {
  validate(pose);
  options.reference_rotations.clear();
  for (const auto &t : pose.local)
    options.reference_rotations.push_back(t.rotation.template cast<double>());
  options.reference_weight = weight;
}
enum class SolverStatus { Converged, IterationLimit, Stalled };
template<class S> struct IKIterationT {
  int iteration = 0;
  bool final = false; // The final record is exactly the returned pose, including best-pose rollback.
  PoseT<S> pose;
  double objective = 0;
  std::vector<S> position_residuals, orientation_residuals, limit_residuals;
  std::vector<int> active_joints;
  std::vector<IKTermReport> custom_terms;
};
template <class S> struct IKResultT {
  PoseT<S> pose;
  SolverStatus status = SolverStatus::IterationLimit;
  int iterations = 0;
  // One entry per target; metres/radians, unweighted, zero when absent.
  std::vector<S> position_residuals, orientation_residuals;
  std::vector<S> limit_residuals; // Angular distance to projected rotation, one per supplied limit.
  S reference_residual = 0; // RMS local angular distance over active joints, when prior enabled.
  double objective = 0;     // Sum of weighted squared target errors and DLS rotation-prior errors.
  IKMethod method = IKMethod::DampedLeastSquares;
  bool used_warm_start = false;
  /// Initial and post-update iterates, followed by a final record. DLS rejected
  /// line-search trials are not stored. Chain iterates need not decrease the cost.
  std::vector<IKIterationT<S>> trace;
  std::vector<IKTermReport> custom_terms;
};
/// Optional caller-owned buffers and last pose. reset() clears history while
/// retaining numerical storage. Separate state objects are required per thread.
template <class S> struct IKStateT {
  std::optional<PoseT<S>> previous_pose;
  PoseT<S> candidate;
  std::vector<Mat4<S>> globals, candidate_globals;
  std::vector<Vec3<S>> positions;
  std::vector<S> lengths;
  std::vector<int> active;
  Matrix<S> jacobian, normal;
  Eigen::Matrix<S, Eigen::Dynamic, 1> error, candidate_error, delta, rhs;
  Eigen::LDLT<Matrix<S>> factorization;
  void reset() { previous_pose.reset(); }
};
/// TwoBone accepts helper joints between its three selected nodes. Their local
/// transforms stay fixed. twist_angle rotates the input/pole bend around the
/// root-to-target direction. two_bone_weight blends the input and solved rotations,
/// then reapplies limits. Softening/partial weight intentionally leave requested
/// target residuals; status and residuals describe the final pose, not a softened goal.
/// Local translations and scales stay fixed. DLS accepts finite signed and zero
/// scale channels and supports simultaneous position and orientation targets.
/// Orientations use forward_rotations(), the product of local rotation channels,
/// rather than a rotation extracted from a scaled or sheared affine matrix.
/// Chain methods require unit scales and accept one positional target with optional
/// tip orientation. Unsupported target/joint controls throw, never change methods.
/// Limits project the initial pose and solver updates. TwoBone projects its
/// analytic solution; constrained optimality is not claimed. FABRIK reconstructs
/// local rotations after positional passes, with step and joint-limit projection.
/// Converged means target tolerances are met; it does not prove optimality. Other
/// statuses do not prove unreachability. Existing calls retain DLS defaults.
template <class S>
IKResultT<S> solve_ik(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                      const IKOptions &options = {});
template <class S>
IKResultT<S> solve_ik(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                      IKStateT<S> &state, const IKOptions &options = {});
template <class S> struct IKMultiStartT {
  IKResultT<S> best;
  std::vector<double> objectives;
  std::size_t selected = 0; // Zero is the supplied pose, subsequent entries are the seeds.
};
/// Try the input pose and alternative rotations on the permitted joints. Preserve
/// the input translations, scales, morphs, and locked joints. A feasible solution
/// ranks first, then the smallest objective. Seeds and input must share a rig.
template <class S>
IKMultiStartT<S>
solve_ik_multistart(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                    const std::vector<PoseT<S>> &seeds, const IKOptions &options = {});
/// Use the requested chain solver on unit-scale poses and the supplied numerical
/// configuration on scaled poses. The result identifies the solver actually used.
template <class S>
IKResultT<S> solve_ik_scale_aware(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                                  const IKOptions &preferred, const IKOptions &numerical = {});
/// Extend DLS with caller-defined residuals and analytic Jacobians. Ordinary
/// targets may be empty when terms are present. Chain solvers reject custom
/// terms. Convergence requires every target and custom tolerance; a weighted
/// objective does not guarantee feasibility. Existing solve_ik calls are unchanged.
template<class S>IKResultT<S> solve_ik_custom(const PoseT<S>&,
    const std::vector<IKTargetT<S>>&,const std::vector<IKTermT<S>>&,const IKOptions& = {});
template<class S>IKResultT<S> solve_ik_custom(const PoseT<S>&,
    const std::vector<IKTargetT<S>>&,const std::vector<IKTermT<S>>&,IKStateT<S>&,const IKOptions& = {});
template <class S> struct PoseConstraintsT {
  std::vector<IKTargetT<S>> targets;
  std::vector<JointLimit> limits;
};
template <class S>
IKResultT<S> solve_constraints(const PoseT<S> &pose, const PoseConstraintsT<S> &constraints,
                               IKOptions options = {}) {
  options.limits = constraints.limits;
  return solve_ik(pose, constraints.targets, options);
}
using PoseConstraints = PoseConstraintsT<double>;
using IKTarget = IKTargetT<double>;
using IKTargetf = IKTargetT<float>;
using IKResult = IKResultT<double>;
using IKResultf = IKResultT<float>;
using IKState = IKStateT<double>;
using IKStatef = IKStateT<float>;
} // namespace anima
