// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/anima.h>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Malformed priority IK request accepted");
}
template <class S> void run() {
  std::vector<JointT<S>> joints(4);
  for (int j = 0; j < 4; ++j) {
    joints[j].name = "joint" + std::to_string(j);
    joints[j].parent = j - 1;
    if (j)
      joints[j].rest.translation = Vec3<S>(1, 0, 0);
  }
  auto p = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  p.morph_weights[0] = {S(.7)};
  IKTargetT<S> first, second;
  first.joint = second.joint = 0;
  first.orientation = rotation_exp<S>(Vec3<S>(0, 0, S(.4)));
  second.orientation = rotation_exp<S>(Vec3<S>(0, 0, S(-.8)));
  IKPriorityT<S> high, low;
  high.targets = {first};
  low.targets = {second};
  PriorityIKOptions options;
  options.position_tolerance = options.orientation_tolerance = 1e-4;
  options.active_joints = {0};
  auto result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high, low}, options);
  const double tolerance = std::is_same<S, float>::value ? 1.05e-4 : 1.001e-4;
  check(result.levels[0].orientation_residuals[0] < tolerance,
        "Lower priority displaced primary orientation");
  check(result.levels[1].orientation_residuals[0] > S(1.19), "Conflict was hidden");
  check(result.status != SolverStatus::Converged, "Conflicting tasks reported convergence");
  auto reversed = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{low, high}, options);
  check(reversed.levels[0].orientation_residuals[0] < tolerance, "Priority order ignored");
  check(reversed.levels[1].orientation_residuals[0] > S(1.19), "Reverse conflict hidden");
  check(result.pose.morph_weights == p.morph_weights, "IK changed morphs");
  for (std::size_t j = 0; j < p.local.size(); ++j) {
    check(result.pose.local[j].translation == p.local[j].translation, "IK changed bone length");
    if (j)
      check(result.pose.local[j].rotation.coeffs() == p.local[j].rotation.coeffs(),
            "IK changed an inactive joint");
  }
  // A lower-priority tip orientation has a true independent degree of freedom.
  high.targets[0].joint = 0;
  low.targets[0].joint = 3;
  options.active_joints = {0, 3};
  result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high, low}, options);
  check(result.status == SolverStatus::Converged, "Independent lower priority not solved");
  check(result.levels[1].orientation_residuals[0] < S(1e-4), "Null-space orientation residual");
  IKPriorityT<S> third;
  auto third_target = first;
  third_target.joint = 2;
  third_target.orientation = rotation_exp<S>(Vec3<S>(S(.2), S(.1), 0));
  third.targets = {third_target};
  options.active_joints = {0, 2, 3};
  result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high, low, third}, options);
  check(result.status == SolverStatus::Converged, "Three independent priority levels failed");
  // Nonlinear positional task, compared to a separate one-level solve.
  auto desired = p;
  desired.local[0].rotation = rotation_exp<S>(Vec3<S>(0, S(.3), S(.2)));
  desired.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.8)));
  auto globals = forward_kinematics(desired);
  IKTargetT<S> reach;
  reach.joint = 3;
  reach.position = globals[3].template block<3, 1>(0, 3);
  high.targets = {reach};
  low.targets.clear();
  for (const auto &t : p.local)
    low.reference_rotations.push_back(t.rotation);
  options.active_joints.clear();
  options.max_iterations = 160;
  auto primary = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, options);
  result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high, low}, options);
  check(primary.levels[0].satisfied, "Reachable primary position not reached");
  check(result.levels[0].position_residuals[0] < tolerance, "Posture goal damaged reach");
  check(result.levels[1].reference_residual > 0, "Unsatisfied posture preference hidden");
  const auto actual = forward_kinematics(result.pose)[3].template block<3, 1>(0, 3).eval();
  check(std::abs((*reach.position - actual).norm() - result.levels[0].position_residuals[0]) <
            S(1e-6),
        "Reported residual differs from final pose");
  // Noncommuting rotations exercise the SO(3) orientation Jacobian.
  high.targets = {first};
  high.targets[0].orientation = rotation_exp<S>(Vec3<S>(S(.7), S(-.5), S(.9)));
  desired.local[0].rotation = rotation_exp<S>(Vec3<S>(S(-.4), S(.2), S(.3)));
  result = solve_ik_prioritized(desired, std::vector<IKPriorityT<S>>{high}, options);
  check(result.levels[0].satisfied, "General orientation solve failed");
  // Hard hinge bounds remain respected when an unreachable goal asks for more.
  JointLimit limit;
  limit.joint = 0;
  limit.axis = Eigen::Vector3d::UnitZ();
  limit.max_swing = 0;
  limit.min_twist = -.1;
  limit.max_twist = .1;
  options.active_joints = {0};
  options.limits = {limit};
  high.targets = {first};
  result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, options);
  check(rotation_log(result.pose.local[0].rotation).norm() <= S(.10001), "Limit violated");
  check(result.levels[0].orientation_residuals[0] > S(.299), "Limit residual hidden");
  options.limits.clear();
  options.max_iterations = 0;
  result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, options);
  check(result.iterations == 0 && result.status == SolverStatus::IterationLimit,
        "Zero iteration budget changed pose/status");
  check(solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{})
            .pose.local[0]
            .matrix()
            .isApprox(p.local[0].matrix()),
        "Empty hierarchy changed input");
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{IKPriorityT<S>{}}); });
  auto bad = options;
  bad.active_joints = {0, 0};
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, bad); });
  bad = options;
  bad.rank_tolerance = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, bad); });
  bad = options;
  bad.active_joints = {1};
  bad.limits = {limit};
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, bad); });
  auto scaled = p;
  scaled.local[1].scale.x() = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { solve_ik_prioritized(scaled, std::vector<IKPriorityT<S>>{high}); });
  high.targets[0].orientation = Quat<S>(0, 0, 0, 0);
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}); });
  high.targets = {reach};
  high.targets[0].position = Vec3<S>::Constant(std::numeric_limits<S>::max() / S(4));
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}); });
}
int main() {
  try {
    run<double>();
    run<float>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << checks << " priority IK checks passed\n";
}
