// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "priority_ik.h"
#include "temporal.h"
#include <optional>
namespace anima {
/// Increment order: XYZ local right rotations, then XYZ parent-frame translations.
/// Empty lists explicitly lock those variables. Local bone offsets vary only when a
/// nonroot translation is selected. Morphs and scales are never optimization variables.
/// Nonuniform ancestor scales can change world bone lengths as joints rotate.
struct PoseVariables {
  std::vector<int> rotations, translations;
};
struct TranslationBounds {
  int joint = -1;
  Eigen::Vector3d minimum = Eigen::Vector3d::Constant(-1e6);
  Eigen::Vector3d maximum = Eigen::Vector3d::Constant(1e6);
};
/// Default: non-end-site rotations and each root's translation, for any hierarchy.
template <class S> PoseVariables whole_body_variables(const SkeletonT<S> &);
template <class S> void validate(const PoseVariables &, const PoseT<S> &);
template <class S>
Matrix<S> whole_body_jacobian(const PoseT<S> &, int joint, const PoseVariables &,
                              const Vec3<S> &local = Vec3<S>::Zero());
template <class S>
Matrix<S> whole_body_point_jacobian(const PoseT<S> &, const SkinPointT<S> &, const PoseVariables &);
/// Applies an unconstrained increment. Used by algorithms and derivative checks;
/// limit projection is a separate, explicit solver operation.
template <class S>
PoseT<S> apply_pose_increment(const PoseT<S> &, const PoseVariables &,
                              const Eigen::Matrix<S, Eigen::Dynamic, 1> &);
struct WholeBodyOptions {
  std::optional<PoseVariables> variables; // nullopt selects whole_body_variables().
  int max_iterations = 80;
  double damping = .01, position_tolerance = 1e-4, orientation_tolerance = 1e-4;
  double max_rotation_step = .2, max_translation_step = .05, rank_tolerance = 1e-6;
  std::vector<JointLimit> limits;
  std::vector<TranslationBounds> translation_bounds;
};
/// Joint root/body solve using the same priority constraints as rotation-only IK.
/// Finite signed and zero scales stay fixed while selected rotations/translations vary.
/// Orientation targets use the product of local rotation channels.
/// Each completed priority protects achieved residuals, as in solve_ik_prioritized.
/// Translation bounds are in each joint's parent frame. Nonconvergence does not
/// establish infeasibility. Unit-scale rotation-only calls retain their behavior.
/// Custom terms need translation_jacobian when translations are active.
template <class S>
PriorityIKResultT<S> solve_whole_body(const PoseT<S> &, const std::vector<IKPriorityT<S>> &,
                                      const WholeBodyOptions & = {});
enum class TemporalDerivativeSpace { WorldPosition, LocalRotation };
struct TemporalDerivativeLimit {
  int joint = -1;
  TemporalDerivativeSpace space = TemporalDerivativeSpace::WorldPosition;
  int order = 2; // 1: interval velocity; 2: difference of consecutive velocities.
  double maximum = 1, tolerance = 1e-5;
};
struct TemporalDerivativeReport {
  TemporalDerivativeLimit limit;
  std::size_t frame = 0; // End of velocity interval, or acceleration centre.
  double peak = 0, excess = 0;
  bool satisfied = true;
};
/// Measure requested sampled velocity/acceleration bounds without changing motion.
/// Requires at least three samples. Uses the same finite differences as refinement;
/// reports refer to this motion's sampling grid, including any inserted samples.
template <class S>
std::vector<TemporalDerivativeReport>
measure_temporal_limits(const SampledMotionT<S> &, const std::vector<TemporalDerivativeLimit> &);
enum class TemporalBoundStatus { WithinLimit, ExceedsLimit, Unresolved };
struct TemporalIntervalReport {
  TemporalDerivativeLimit limit;
  TemporalBoundStatus status = TemporalBoundStatus::WithinLimit;
  double upper = 0, largest_velocity_jump = 0;
  std::size_t witness_frame = 0;
};
/// Conservative joint-origin/world or joint-local rotation derivative bounds on
/// the library's piecewise TRS sampler. A velocity jump at an interior knot
/// precludes finite continuous acceleration. Excess of a conservative upper
/// bound without a measured violation yields Unresolved.
template <class S>
std::vector<TemporalIntervalReport>
continuous_temporal_limits(const SampledMotionT<S> &motion,
                           const std::vector<TemporalDerivativeLimit> &limits);
struct WholeBodyTemporalOptions {
  WholeBodyOptions solver;
  // Explicit bounds on sampled finite differences, in metres or radians per
  // second (order 1) or second squared (order 2). Not a continuous acceleration
  // guarantee for piecewise interpolation. Feasibility is sought before pose
  // optimization, while preserving contact priorities and fixed samples.
  std::vector<TemporalDerivativeLimit> derivative_limits;
  int max_iterations = 20;
  double pose_weight = 1, velocity_weight = 0, acceleration_weight = .001;
  double translation_weight = 1, linear_velocity_weight = 0, linear_acceleration_weight = .001;
  double damping = 1e-6, relative_tolerance = 1e-6;
  bool pin_endpoints = true;
  std::vector<std::size_t> fixed_frames;
  // Optional world-space joint acceleration objective (metres/s^2). Empty
  // world_joints selects every joint when the weight is positive. Unlike local
  // angular penalties, this also measures motion produced by ancestor rotation.
  double world_acceleration_weight = 0;
  std::vector<int> world_joints;
};
struct WholeBodyTemporalMeasures {
  TemporalMeasures angular;
  double translation_rms = 0, linear_speed_rms = 0, linear_acceleration_rms = 0;
  double objective = 0;
  double world_acceleration_rms = 0, world_acceleration_max = 0;
};
template <class S> struct WholeBodyTemporalResultT {
  SampledMotionT<S> initialized, motion;
  WholeBodyTemporalMeasures before, after;
  // May rise while restoring derivative feasibility; otherwise accepted steps
  // decrease the objective while protecting the requested bounds.
  std::vector<double> objective_history;
  std::vector<std::vector<IKPriorityReportT<S>>> constraints;
  SolverStatus status = SolverStatus::Converged;
  bool constraints_satisfied = true;
  bool derivative_limits_satisfied = true;
  std::vector<TemporalDerivativeReport> derivative_reports;
  int iterations = 0;
};
/// Sparse coupled trajectory refinement. Joint/root rotation and selected local
/// translations vary together. Weights multiply dt times squared residual sums:
/// radians, radians/s, radians/s^2 and metres, metres/s, metres/s^2 respectively.
/// Constraints are initialized per frame, then their achieved bounds are protected
/// during sequence optimization. Fixed frames remain exact. Requires >=3 samples
/// and shortest interframe rotation branches. Scale channels retain their input values
/// at every sample, including animated signed and zero scales. Events/morphs are retained.
template <class S>
WholeBodyTemporalResultT<S> refine_whole_body(const SampledMotionT<S> &,
                                              const FrameConstraintsT<S> & = {},
                                              const WholeBodyTemporalOptions & = {});
using WholeBodyTemporalResult = WholeBodyTemporalResultT<double>;
} // namespace anima
