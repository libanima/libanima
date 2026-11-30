// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void require(bool v, const char *m) {
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool yes = false;
  try {
    f();
  } catch (const std::exception &) {
    yes = true;
  }
  require(yes, "Expected rejection");
}
template <class S> void run() {
  JointT<S> root, tip;
  root.name = "root";
  tip.name = "tip";
  tip.parent = 0;
  tip.rest.translation = {1, 0, 0};
  auto skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root, tip});
  auto pose = rest_pose(skeleton);
  const Vec3<S> target(.8, .6, 0);
  const double tolerance = std::is_same_v<S, float> ? 3e-4 : 1e-7;
  IKTermT<S> term;
  term.name = "Endpoint";
  term.unit = "m";
  term.rows = 3;
  term.tolerance = tolerance;
  term.evaluate = [target](const PoseT<S> &p, const std::vector<int> &active) {
    IKTermEvaluationT<S> e;
    e.residual = Vec3<S>(forward_kinematics(p)[1].template block<3, 1>(0, 3)) - target;
    e.jacobian = pose_jacobian(p, 1, active).topRows(3);
    return e;
  };
  pose.local[0].rotation = rotation_exp<S>(Vec3<S>(.2, -.3, .1));
  require(check_ik_term_derivative(term, pose, {1, 0}).max_absolute_error <
              (std::is_same_v<S, float> ? 1e-4 : 1e-8),
          "Right increment derivative/order");
  auto wrong = term;
  wrong.evaluate = [term](const auto &p, const auto &a) {
    auto e = term.evaluate(p, a);
    e.jacobian = -e.jacobian;
    return e;
  };
  require(check_ik_term_derivative(wrong, pose, {0}).max_absolute_error > .5,
          "Derivative check missed wrong sign");
  pose = rest_pose(skeleton);
  IKOptions options;
  options.active_joints = {0};
  options.position_tolerance = tolerance;
  options.record_trace = true;
  options.damping = .01;
  auto result = solve_ik_custom<S>(pose, {}, {term}, options);
  require(result.status == SolverStatus::Converged && result.custom_terms[0].satisfied,
          "Custom-only solve");
  require(result.custom_terms[0].residual < tolerance &&
              result.trace.back().custom_terms[0].satisfied,
          "Term and trace report");
  require(angular_distance(pose.local[0].rotation, Quat<S>::Identity()) == 0, "Input mutation");
  auto original = solve_ik<S>(pose, {{1, target, {}}}, options);
  auto empty = solve_ik_custom<S>(pose, {{1, target, {}}}, {}, options);
  require(angular_distance(original.pose.local[0].rotation, empty.pose.local[0].rotation) < S(1e-6),
          "Empty custom list changed existing solve");
  auto malformed = term;
  malformed.rows = 2;
  rejects([&] { solve_ik_custom<S>(pose, {}, {malformed}, options); });
  malformed = term;
  malformed.weight = -1;
  rejects([&] { solve_ik_custom<S>(pose, {}, {malformed}, options); });
  malformed = term;
  malformed.evaluate = [](const auto &, const auto &) {
    IKTermEvaluationT<S> e;
    e.residual = Eigen::Matrix<S, 3, 1>::Constant(std::numeric_limits<S>::quiet_NaN());
    e.jacobian = Matrix<S>::Zero(3, 3);
    return e;
  };
  rejects([&] { solve_ik_custom<S>(pose, {}, {malformed}, options); });
  auto chain = options;
  chain.method = IKMethod::CCD;
  chain.chain = {0, 1};
  rejects([&] { solve_ik_custom<S>(pose, {{1, target, {}}}, {term}, chain); });
  // Conflict remains reported; weight does not promise exact satisfaction.
  IKTargetT<S> conflict{1, Vec3<S>(.8, -.6, 0), {}};
  auto incompatible = solve_ik_custom<S>(pose, {conflict}, {term}, options);
  require(incompatible.status != SolverStatus::Converged && !incompatible.custom_terms[0].satisfied,
          "Conflicting constraints hidden");
  IKPriorityT<S> high;
  high.custom_terms = {term};
  IKPriorityT<S> low;
  low.targets = {conflict};
  PriorityIKOptions priority;
  priority.active_joints = {0};
  priority.position_tolerance = tolerance;
  auto hierarchy = solve_ik_prioritized<S>(pose, {high, low}, priority);
  require(hierarchy.levels[0].custom_terms[0].residual < tolerance * 2 &&
              hierarchy.levels[1].position_residuals[0] > S(1),
          "Custom high-priority residual not protected");
  IKRequestT<S> request;
  request.initial = pose;
  request.options = options;
  request.custom_terms = {term};
  require(make_ik_method<S>(IKMethod::DampedLeastSquares)(request).result.custom_terms[0].satisfied,
          "Adapter custom dispatch");
  rejects([&] { make_ik_method<S>(IKMethod::CCD)(request); });
  // The temporal solver shares the priority linearization and reports pinned violations.
  SampledMotionT<S> motion;
  motion.skeleton = skeleton;
  motion.interval = .1;
  for (int f = 0; f < 3; ++f)
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  FrameConstraintsT<S> constraints(3, std::vector<IKPriorityT<S>>{high});
  TemporalOptions temporal;
  temporal.solver.active_joints = {0};
  temporal.pin_endpoints = false;
  temporal.max_iterations = 2;
  auto refined = refine_temporal(motion, constraints, temporal);
  require(refined.constraints_satisfied && refined.constraints[1][0].custom_terms[0].satisfied,
          "Temporal custom constraint");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Custom terms, derivatives, DLS, priority, and temporal checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
