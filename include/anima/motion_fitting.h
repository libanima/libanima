// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "whole_body.h"
namespace anima {
enum class FittingLoss { Squared, Huber, Cauchy };
/// One observation addresses a stored frame. Omit missing entries, or set
/// confidence to zero. Zero-confidence measurements are not evaluated and may
/// contain unavailable/nonfinite targets. Frame and point/joint must remain valid.
template <class S> struct PositionObservationT {
  std::size_t frame = 0;
  SkinPointT<S> point;
  Vec3<S> position = Vec3<S>::Zero();
  double confidence = 1;
  std::string name;
};
template <class S> struct OrientationObservationT {
  std::size_t frame = 0;
  int joint = -1;
  Quat<S> orientation = Quat<S>::Identity(); // World rotation-channel product; see forward_rotations.
  double confidence = 1;
  std::string name;
};
template <class S> struct MotionObservationsT {
  std::vector<PositionObservationT<S>> positions;
  std::vector<OrientationObservationT<S>> orientations;
};
/// Convenience for an observed joint origin; use PositionObservationT directly
/// for a joint-local or blended surface marker.
template <class S>
PositionObservationT<S> joint_position_observation(std::size_t frame, int joint,
                                                   const Vec3<S> &position, double confidence = 1) {
  return {frame, joint_point<S>(joint), position, confidence, {}};
}
struct MotionFitOptions {
  WholeBodyOptions solver; // Variables, limits, bounds, and increment caps.
  int max_iterations = 60;
  FittingLoss loss = FittingLoss::Huber;
  double position_scale = .05, orientation_scale = .15;
  double position_weight = 1, orientation_weight = 1;
  // Priors are dt times squared residual sums. Rotations use radians, local
  // translations use metres, and derivative terms use seconds.
  double pose_weight = .001, translation_weight = .001;
  double velocity_weight = 0, acceleration_weight = .0001;
  double linear_velocity_weight = 0, linear_acceleration_weight = .001;
  double damping = .001, relative_tolerance = 1e-7, gradient_tolerance = 1e-7;
  bool pin_endpoints = false;
  std::vector<std::size_t> fixed_frames;
};
struct MotionObservationReport {
  std::size_t frame = 0;
  std::string name;
  bool orientation = false, used = false;
  double confidence = 0, residual = 0, robust_weight = 0, objective = 0;
};
struct MotionFitFrameReport {
  std::size_t position_count = 0, orientation_count = 0;
  double position_rms = 0, orientation_rms = 0;
};
struct MotionFitMeasures {
  std::size_t position_count = 0, orientation_count = 0, skipped_count = 0;
  double position_rms = 0, orientation_rms = 0;
  double observation_objective = 0, regularization_objective = 0, objective = 0;
};
struct MotionFitEvaluation {
  MotionFitMeasures measures;
  std::vector<MotionObservationReport> observations;
  std::vector<MotionFitFrameReport> frames;
};
struct MotionVariableObservability {
  int joint = -1;
  // Fraction of the parameter block in the local observation nullspace.
  // Zero means constrained in the linearization; one means entirely unobserved.
  double rotation_unobserved = 0, translation_unobserved = 0;
};
struct MotionObservability {
  std::size_t frame = 0, observations = 0;
  int movable_dofs = 0, rank = 0, nullity = 0;
  bool prescribed_frame = false;
  std::vector<MotionVariableObservability> variables;
};
/// Local linear observability of the supplied measurements at each pose, after
/// configured movable-axis restrictions. Confidence and measurement scales weight
/// rows; pose/temporal priors are excluded. A prescribed frame is marked separately.
/// This diagnoses missing constraints, not statistical confidence or global uniqueness.
/// Add orientation/surface observations or explicit joint restrictions to resolve
/// identified freedoms; priors choose a solution without adding observed evidence.
template <class S>
std::vector<MotionObservability> motion_observability(const SampledMotionT<S> &motion,
                                                      const MotionObservationsT<S> &observations,
                                                      const MotionFitOptions &options = {});
template <class S> struct MotionFitResultT {
  SampledMotionT<S> motion;
  // before/history begin after projecting free initial samples into supplied
  // limits. Fixed samples that violate limits are rejected, never projected.
  MotionFitMeasures before, after;
  std::vector<double> objective_history;
  std::vector<MotionObservationReport> observations;
  std::vector<MotionFitFrameReport> frames;
  SolverStatus status = SolverStatus::Converged;
  int iterations = 0;
};
/// Actual robust objective, not its IRLS quadratic surrogate. Each 3D observation
/// uses confidence * weight * scale^2 * rho(||residual||/scale): rho is z^2,
/// 2z-1 above unit Huber residual (z^2 below), or log(1+z^2) for Cauchy.
/// RMS reports use unweighted observed residuals; zero counts mean no evidence.
/// Confidence must be in [0,1]; data weights and scales are explicit options.
/// Observation reports list positions first, then orientations, in input order.
/// robust_weight is the loss derivative alone, excluding confidence/data weight.
template <class S>
MotionFitEvaluation evaluate_motion_fit(const SampledMotionT<S> &motion,
                                        const SampledMotionT<S> &reference,
                                        const MotionObservationsT<S> &observations,
                                        const MotionFitOptions &options = {});
/// Jointly fit every free sample with sparse Gauss-Newton/IRLS steps, bounded
/// increments, limit projection, and line search on the actual robust objective.
/// Observations are soft goals, not hard constraints. Missing frames are governed
/// by temporal and initial-motion priors. Finite signed and zero scale channels
/// stay fixed at each sample. Shortest interframe rotation branches are used.
/// Local translations vary only when
/// selected, and nonroot selections change bone offsets. Fixed frames are exact.
/// Events, morphology tracks, and the supplied skeleton are preserved. A local
/// minimum or small residual does not establish unique recovery of unseen motion.
/// Converged denotes a small gradient or objective change, not zero residual.
template <class S>
MotionFitResultT<S> fit_motion(const SampledMotionT<S> &initial,
                               const MotionObservationsT<S> &observations,
                               const MotionFitOptions &options = {});
/// Explicit reference priors, useful when continuing a fit or alternating with
/// skeleton calibration. Initial/reference recordings must share the same rig,
/// frame count, time grid, and fixed (unselected) local translations/scales.
template <class S>
MotionFitResultT<S> fit_motion(const SampledMotionT<S> &initial, const SampledMotionT<S> &reference,
                               const MotionObservationsT<S> &observations,
                               const MotionFitOptions &options = {});
/// Build a uniform rest-pose recording, align each movable root's translation
/// from usable position observations in that tree, and fit. Missing root offsets
/// are interpolated from observed frames. Returns the same diagnostics as above.
/// Supply an initial motion to choose plausible branches for ambiguous limbs.
template <class S>
MotionFitResultT<S> fit_motion(std::shared_ptr<const SkeletonT<S>> skeleton, std::size_t frames,
                               double interval, const MotionObservationsT<S> &observations,
                               const MotionFitOptions &options = {}, double start = 0);
using PositionObservation = PositionObservationT<double>;
using OrientationObservation = OrientationObservationT<double>;
using MotionObservations = MotionObservationsT<double>;
using MotionFitResult = MotionFitResultT<double>;
} // namespace anima
