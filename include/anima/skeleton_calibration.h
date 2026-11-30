// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion_fitting.h"
#include <limits>

namespace anima {
enum class SkeletonCalibrationMode { Offset, Length };
struct SkeletonCalibrationJoint {
  int joint = -1;
  SkeletonCalibrationMode mode = SkeletonCalibrationMode::Offset;
  // Absolute parent-local rest offsets in metres, for Offset mode.
  Eigen::Vector3d minimum = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  Eigen::Vector3d maximum = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  // Length mode keeps the reference rest-offset direction. Nonzero reference
  // offsets are required; equal bounds lock a selected parameter.
  double minimum_length = 0, maximum_length = std::numeric_limits<double>::infinity();
};
struct SkeletonCalibrationOptions {
  // nullopt selects all nonroot offsets. An explicit empty list locks the rig.
  std::optional<std::vector<SkeletonCalibrationJoint>> joints;
  double offset_weight = .01; // Sum of squared changes from reference rest offsets.
  int max_iterations = 40;
  double damping = 1e-8, relative_tolerance = 1e-8, gradient_tolerance = 1e-8;
  double rank_tolerance = 1e-6, max_offset_step = .1;
};
struct SkeletonCalibrationReport {
  std::size_t degrees_of_freedom = 0, data_rank = 0, position_count = 0;
  // Descending singular values of the confidence-weighted position design,
  // before robust reweighting or the bone prior. Conditional on given poses.
  std::vector<double> singular_values;
  std::vector<int> unobserved_joints;
  bool rank_deficient = false;
  // Position observation objective plus bone prior (not pose/temporal terms).
  double initial_objective = 0, final_objective = 0, bone_prior_objective = 0;
};
template <class S> struct SkeletonCalibrationResultT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  SampledMotionT<S> motion;
  SkeletonCalibrationReport report;
  std::vector<double> objective_history;
  SolverStatus status = SolverStatus::Converged;
  int iterations = 0;
};
/// Estimate one constant parent-local offset correction per selected nonroot
/// joint from the entire sequence, with fixed rotations and root translations.
/// Length mode estimates a scalar along the reference bone direction. Existing
/// per-frame nonroot translation animation is preserved as an additive residual.
/// Initial offsets must satisfy bounds; roots cannot be calibration variables.
/// Position confidence, weights, scales, and loss follow MotionFitOptions;
/// orientation observations and pose/temporal priors do not change in this solve.
/// The returned rig and recording are copies. Character meshes/inverse binds are
/// not changed: an associated character needs explicit rebinding after calibration.
template <class S>
SkeletonCalibrationResultT<S> calibrate_skeleton(const SampledMotionT<S> &initial,
                                                 const MotionObservationsT<S> &observations,
                                                 const SkeletonCalibrationOptions &options = {},
                                                 const MotionFitOptions &fitting = {});
/// Keep a stable bone prior when continuing or alternating calibration. Reference
/// topology, names, rest rotations/scales, and root rest translations must agree.
template <class S>
SkeletonCalibrationResultT<S> calibrate_skeleton(const SampledMotionT<S> &initial,
                                                 std::shared_ptr<const SkeletonT<S>> reference,
                                                 const MotionObservationsT<S> &observations,
                                                 const SkeletonCalibrationOptions &options = {},
                                                 const MotionFitOptions &fitting = {});

struct CalibratedMotionFitOptions {
  MotionFitOptions fitting;
  SkeletonCalibrationOptions calibration;
  int max_iterations = 8; // Alternating pose and geometry rounds.
  double relative_tolerance = 1e-6;
};
template <class S> struct CalibratedMotionFitResultT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  SampledMotionT<S> motion;
  MotionFitEvaluation before, after;
  SkeletonCalibrationReport calibration;
  // Actual observation + fixed-reference pose/temporal + bone-prior objective.
  std::vector<double> objective_history;
  double bone_prior_objective = 0;
  SolverStatus status = SolverStatus::Converged;
  int iterations = 0;
};
/// Alternate pose fitting and shared geometry calibration against one objective.
/// The original motion remains the rotation/root prior and its rig remains the
/// bone prior. Nonroot per-frame translation fitting is rejected. Fixed frames
/// keep their rotations/root translations; their common bone geometry may change.
/// As in fit_motion, the initial poses are projected to limits before the first
/// objective-history entry; the original unprojected recording remains the prior.
/// Rank diagnostics condition on final poses and do not imply jointly unique
/// pose/shape recovery, particularly with sparse or uncertain observations.
template <class S>
CalibratedMotionFitResultT<S>
fit_motion_with_calibration(const SampledMotionT<S> &initial,
                            const MotionObservationsT<S> &observations,
                            const CalibratedMotionFitOptions &options = {});

using SkeletonCalibrationResult = SkeletonCalibrationResultT<double>;
using CalibratedMotionFitResult = CalibratedMotionFitResultT<double>;
} // namespace anima
