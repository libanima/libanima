// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
#include <type_traits>

using namespace anima;
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Expected invalid request rejection");
}
template <class S> PoseT<S> scaled_pose() {
  std::vector<JointT<S>> joints(4);
  for (int j = 0; j < 4; ++j)
    joints[j].name = std::to_string(j);
  joints[1].parent = 0;
  joints[2].parent = 1;
  joints[1].rest.translation = {S(.8), S(.15), S(-.1)};
  joints[2].rest.translation = {S(.7), S(-.12), S(.2)};
  joints[0].rest.scale = {S(-1.3), S(.7), S(1.2)};
  joints[1].rest.scale = {S(.9), S(1.1), S(.5)};
  joints[2].rest.scale = {S(1.4), S(.8), S(1.3)};
  joints[0].rest.rotation = rotation_exp<S>({S(.2), S(.1), S(.3)});
  joints[1].rest.rotation = rotation_exp<S>({S(.2), S(-.1), S(.05)});
  return rest_pose(std::make_shared<const SkeletonT<S>>(joints));
}
template <class S> void preserve_scales(const PoseT<S> &a, const PoseT<S> &b) {
  for (std::size_t j = 0; j < a.local.size(); ++j)
    require(a.local[j].scale == b.local[j].scale, "Fixed scale channels changed");
}
template <class S> void check_derivatives(PoseT<S> p) {
  const PoseVariables variables{{2, 0, 1, 3}, {1, 0, 3}};
  const auto point = joint_point<S>(2, {S(.13), S(-.21), S(.17)});
  const auto jacobian = whole_body_jacobian(p, 2, variables, point.influences[0].local);
  SkinPointT<S> skin{{{2, {S(.13), S(-.21), S(.17)}, S(.7)},
                       {1, {S(-.18), S(.12), S(.1)}, S(.3)}}};
  const auto skin_jacobian = whole_body_point_jacobian(p, skin, variables);
  const S h = std::is_same_v<S, float> ? S(.001) : S(.000001);
  const S tolerance = std::is_same_v<S, float> ? S(.001) : S(3e-8);
  Eigen::Matrix<S, Eigen::Dynamic, 1> delta =
      Eigen::Matrix<S, Eigen::Dynamic, 1>::Zero(jacobian.cols());
  for (int k = 0; k < jacobian.cols(); ++k) {
    delta[k] = h;
    auto a = apply_pose_increment(p, variables, delta);
    delta[k] = -h;
    auto b = apply_pose_increment(p, variables, delta);
    delta[k] = 0;
    const Vec3<S> derivative = (skin_point(a, point) - skin_point(b, point)) / (2 * h);
    const Vec3<S> skin_derivative = (skin_point(a, skin) - skin_point(b, skin)) / (2 * h);
    const auto qa = forward_rotations(a), qb = forward_rotations(b);
    const Vec3<S> angular = rotation_log<S>(normalized<S>(qa[2] * qb[2].conjugate())) / (2 * h);
    require((derivative - jacobian.col(k).template head<3>()).norm() < tolerance,
            "Affine positional Jacobian differs from central differences");
    require((skin_derivative - skin_jacobian.col(k)).norm() < tolerance,
            "Affine blended surface Jacobian differs from central differences");
    require((angular - jacobian.col(k).template tail<3>()).norm() < tolerance,
            "Rotation-channel Jacobian differs from central differences");
    preserve_scales(a, p);
    preserve_scales(b, p);
  }
}
template <class S> void check_solvers() {
  const auto input = scaled_pose<S>();
  auto desired = input;
  desired.local[1].rotation = normalized<S>(desired.local[1].rotation *
                                           rotation_exp<S>({S(.07), S(-.1), S(.08)}));
  IKTargetT<S> target;
  target.joint = 2;
  target.position = joint_positions(desired)[2];
  target.orientation = forward_rotations(desired)[2];
  SampledMotionT<S> linear;
  linear.skeleton = input.skeleton;
  linear.interval = 1;
  for (int f = 0; f < 3; ++f) {
    auto p = input;
    p.local[0].translation = Vec3<S>(S(f), 0, 0);
    linear.local.insert(linear.local.end(), p.local.begin(), p.local.end());
  }
  TemporalDerivativeLimit velocity{0, TemporalDerivativeSpace::WorldPosition, 1, 1.01, 0};
  TemporalDerivativeLimit acceleration{0, TemporalDerivativeSpace::WorldPosition, 2, .01, 0};
  auto measured = continuous_temporal_limits(linear, {velocity, acceleration});
  require(measured[0].status == TemporalBoundStatus::WithinLimit &&
              measured[1].status == TemporalBoundStatus::WithinLimit,
          "Linear root rate bound failed");
  linear.frame(2)[0].translation.x() = S(3);
  auto cusp = continuous_temporal_limits(linear, {acceleration}).front();
  require(cusp.status == TemporalBoundStatus::ExceedsLimit && cusp.largest_velocity_jump == 1,
          "Piecewise velocity jump was certified as bounded acceleration");
  IKOptions requested;
  requested.method = IKMethod::TwoBone;
  auto scaled = solve_ik_scale_aware(input, {target}, requested);
  require(scaled.method == IKMethod::DampedLeastSquares, "Scaled chain did not select affine DLS");
  auto trials = solve_ik_multistart(input, {target}, {desired});
  require(trials.objectives.size() == 2 && trials.best.objective <= trials.objectives.front() &&
              trials.best.status == SolverStatus::Converged,
          "IK seeds lost a feasible result");
  preserve_scales(trials.best.pose, input);
  IKOptions options;
  options.active_joints = {1};
  options.damping = .01;
  options.max_iterations = 120;
  options.position_tolerance = options.orientation_tolerance =
      std::is_same_v<S, float> ? 4e-4 : 1e-6;
  const auto solved = solve_ik(input, std::vector<IKTargetT<S>>{target}, options);
  require(solved.status == SolverStatus::Converged, "Scaled DLS did not reach feasible target");
  require((joint_positions(solved.pose)[2] - *target.position).norm() < options.position_tolerance,
          "Scaled DLS positional result");
  require(angular_distance(forward_rotations(solved.pose)[2], *target.orientation) <
              options.orientation_tolerance,
          "Scaled DLS orientation result");
  preserve_scales(solved.pose, input);
  IKPriorityT<S> level;
  level.targets = {target};
  PriorityIKOptions priority;
  priority.active_joints = {1};
  priority.position_tolerance = priority.orientation_tolerance = options.position_tolerance;
  const auto prioritized = solve_ik_prioritized(input, std::vector<IKPriorityT<S>>{level}, priority);
  require(prioritized.status == SolverStatus::Converged,
          "Scaled priority IK did not reach feasible target");
  preserve_scales(prioritized.pose, input);

  const auto point = joint_point<S>(2, {S(.1), S(.2), S(-.1)});
  const auto goal = skin_point(desired, point);
  IKTermT<S> term;
  term.name = "scaled surface point";
  term.unit = "m";
  term.rows = 3;
  term.tolerance = options.position_tolerance;
  term.evaluate = [point, goal](const PoseT<S> &pose, const std::vector<int> &active) {
    IKTermEvaluationT<S> evaluation;
    evaluation.residual = skin_point(pose, point) - goal;
    evaluation.jacobian = skin_point_jacobian(pose, point, active);
    return evaluation;
  };
  const auto derivative = check_ik_term_derivative(term, input, options.active_joints);
  require(derivative.max_absolute_error < (std::is_same_v<S, float> ? .001 : 1e-7),
          "Scaled custom term derivative");
  const auto custom = solve_ik_custom(input, std::vector<IKTargetT<S>>{},
                                     std::vector<IKTermT<S>>{term}, options);
  require(custom.status == SolverStatus::Converged, "Scaled custom IK target solve");
  preserve_scales(custom.pose, input);

  // A parent-frame translation must pass through the parent's full affine map.
  level.targets[0].orientation.reset();
  level.targets[0].position = joint_positions(input)[2] + Vec3<S>(S(.08), S(-.03), S(.04));
  WholeBodyOptions body;
  body.variables = PoseVariables{{}, {1}};
  body.position_tolerance = options.position_tolerance;
  const auto translated = solve_whole_body(input, std::vector<IKPriorityT<S>>{level}, body);
  require(translated.status == SolverStatus::Converged, "Scaled parent-frame translation solve");
  require((joint_positions(translated.pose)[2] - *level.targets[0].position).norm() <
              body.position_tolerance,
          "Scaled parent-frame translation result");
  preserve_scales(translated.pose, input);

  // A collapsed axis is valid input; an unreachable spatial target must be
  // reported through solver status rather than an invalid-scale exception.
  auto collapsed = input;
  collapsed.local[0].scale.setZero();
  level.targets[0].position = Vec3<S>(1, 0, 0);
  const auto blocked = solve_ik(collapsed, level.targets, options);
  require(blocked.status != SolverStatus::Converged && std::isfinite(blocked.objective),
          "Collapsed-axis infeasibility reporting");
  preserve_scales(blocked.pose, collapsed);
  target.position.reset();
  const auto oriented = solve_ik(collapsed, std::vector<IKTargetT<S>>{target}, options);
  require(oriented.status == SolverStatus::Converged,
          "Channel orientation solve on collapsed spatial transform");

  // Geometric chain solvers retain their explicitly documented rigid-bone domain.
  for (auto method : {IKMethod::CCD, IKMethod::FABRIK, IKMethod::TwoBone}) {
    IKOptions chain;
    chain.method = method;
    chain.chain = {0, 1, 2};
    rejects([&] { solve_ik(input, level.targets, chain); });
  }
}
template <class S> void check_temporal() {
  const auto p = scaled_pose<S>();
  SampledMotionT<S> motion;
  motion.skeleton = p.skeleton;
  motion.interval = .1;
  for (int f = 0; f < 7; ++f) {
    auto q = p;
    q.local[0].scale.y() = S(.6 + .04 * f);
    q.local[1].scale.z() = f == 2 ? S(0) : S(.7);
    q.local[1].rotation = normalized<S>(q.local[1].rotation *
                                       rotation_exp<S>({f == 3 ? S(.18) : S(0), S(0), S(0)}));
    motion.local.insert(motion.local.end(), q.local.begin(), q.local.end());
  }
  WholeBodyTemporalOptions body;
  body.solver.variables = PoseVariables{{1}, {}};
  body.acceleration_weight = .03;
  const auto refined = refine_whole_body(motion, FrameConstraintsT<S>{}, body);
  require(refined.after.angular.angular_acceleration_rms < refined.before.angular.angular_acceleration_rms,
          "Scaled whole-body temporal smoothing");
  TemporalOptions temporal;
  temporal.solver.active_joints = {1};
  temporal.acceleration_weight = .03;
  const auto rotations = refine_temporal(motion, FrameConstraintsT<S>{}, temporal);
  require(rotations.after.angular_acceleration_rms < rotations.before.angular_acceleration_rms,
          "Scaled rotational temporal smoothing");
  for (std::size_t i = 0; i < motion.local.size(); ++i) {
    require(refined.motion.local[i].scale == motion.local[i].scale &&
                rotations.motion.local[i].scale == motion.local[i].scale,
            "Temporal solve changed animated scale channels");
  }
}
template <class S> void check_fitting() {
  const auto pose = scaled_pose<S>();
  SampledMotionT<S> initial;
  initial.skeleton = pose.skeleton;
  initial.interval = .1;
  MotionObservationsT<S> observations;
  for (int f = 0; f < 3; ++f) {
    auto input = pose;
    input.local[0].scale.y() = S(.6 + .05 * f);
    if (f == 1)
      input.local[0].scale.x() = 0;
    initial.local.insert(initial.local.end(), input.local.begin(), input.local.end());
    auto desired = input;
    desired.local[1].rotation = normalized<S>(desired.local[1].rotation *
        rotation_exp<S>({S(.08), S(-.06), S(.1)}));
    desired.local[1].translation += Vec3<S>(S(.04), S(.02), S(-.03));
    observations.positions.push_back(
        joint_position_observation<S>(f, 2, joint_positions(desired)[2]));
    observations.orientations.push_back({std::size_t(f), 2, forward_rotations(desired)[2]});
  }
  MotionFitOptions options;
  options.solver.variables = PoseVariables{{1}, {1}};
  options.loss = FittingLoss::Squared;
  options.pose_weight = options.translation_weight = 0;
  options.acceleration_weight = options.linear_acceleration_weight = 0;
  options.relative_tolerance = 1e-12;
  options.gradient_tolerance = 1e-10;
  const auto result = fit_motion(initial, observations, options);
  const double tolerance = std::is_same_v<S, float> ? .001 : 1e-6;
  require(result.after.position_rms < tolerance && result.after.orientation_rms < tolerance,
          "Scaled motion fitting position and channel orientation");
  for (std::size_t i = 0; i < initial.local.size(); ++i)
    require(initial.local[i].scale == result.motion.local[i].scale,
            "Motion fitting changed animated scale channels");
}
template <class S> void check_calibration() {
  const auto pose = scaled_pose<S>();
  const Vec3<S> correction(S(.05), S(-.03), S(.04));
  SampledMotionT<S> initial;
  initial.skeleton = pose.skeleton;
  initial.interval = .1;
  MotionObservationsT<S> observations;
  for (int f = 0; f < 3; ++f) {
    auto input = pose;
    input.local[0].rotation = normalized<S>(input.local[0].rotation *
        rotation_exp<S>({S(.07 * f), S(.03 * f), S(-.04 * f)}));
    if (f == 1)
      input.local[0].scale.y() = 0;
    initial.local.insert(initial.local.end(), input.local.begin(), input.local.end());
    auto desired = input;
    desired.local[1].translation += correction;
    observations.positions.push_back(
        joint_position_observation<S>(f, 2, joint_positions(desired)[2]));
  }
  SkeletonCalibrationJoint joint;
  joint.joint = 1;
  SkeletonCalibrationOptions options;
  options.joints = std::vector<SkeletonCalibrationJoint>{joint};
  options.offset_weight = 0;
  options.damping = 1e-10;
  options.relative_tolerance = 1e-12;
  options.gradient_tolerance = 1e-10;
  MotionFitOptions fitting;
  fitting.loss = FittingLoss::Squared;
  const auto result = calibrate_skeleton(initial, observations, options, fitting);
  const double tolerance = std::is_same_v<S, float> ? .0001 : 1e-7;
  require((result.skeleton->joints()[1].rest.translation -
           initial.skeleton->joints()[1].rest.translation - correction).norm() < tolerance,
          "Scaled calibration did not recover shared local offset");
  require(result.report.data_rank == 3 && !result.report.rank_deficient,
          "Scaled calibration observability");
  for (std::size_t i = 0; i < initial.local.size(); ++i)
    require(initial.local[i].scale == result.motion.local[i].scale,
            "Calibration changed fixed scale channels");
  const auto evaluated = evaluate_motion_fit(result.motion, result.motion, observations, fitting);
  require(evaluated.measures.position_rms < tolerance, "Scaled calibrated marker residual");
}
template <class S> void check() {
  auto pose = scaled_pose<S>();
  check_derivatives(pose);
  std::vector<Mat4<S>> matrices;
  for (const auto &t : pose.local)
    matrices.push_back(t.matrix());
  matrices[1](0, 1) += S(.35);
  const auto recovered = affine_locals(*pose.skeleton, affine_globals(*pose.skeleton, matrices));
  for (std::size_t j = 0; j < matrices.size(); ++j)
    require(recovered[j].isApprox(matrices[j], S(2e-5)), "Affine joint shear lost");
  pose.local[0].scale.x() = S(0);
  check_derivatives(pose);
  check_solvers<S>();
  check_temporal<S>();
  check_fitting<S>();
  check_calibration<S>();
}
int main() {
  try {
    check<float>();
    check<double>();
    std::cout << "Affine IK and temporal checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
