// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "Expected rejection");
}
template <class S> void run() {
  std::vector<JointT<S>> joints(5);
  for (int j = 0; j < 5; ++j) {
    joints[j].name = "node" + std::to_string(j);
    joints[j].parent = j - 1;
    if (j)
      joints[j].rest.translation.x() = S(.5);
  }
  auto rig = std::make_shared<const SkeletonT<S>>(joints);
  auto input = rest_pose(rig);
  input.local[2].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()));
  IKOptions o;
  o.method = IKMethod::TwoBone;
  o.chain = {0, 2, 4};
  o.pole_target = Eigen::Vector3d(0, 1, 0);
  IKTargetT<S> goal;
  goal.joint = 4;
  goal.position = Vec3<S>(S(1.6), S(.1), S(.2));
  auto solved = solve_ik(input, std::vector<IKTargetT<S>>{goal}, o);
  check(solved.position_residuals[0] < S(3e-5), "Helper-bone chain reaches target");
  for (int j = 0; j < 5; ++j)
    check(solved.pose.local[j].translation.isApprox(input.local[j].translation),
          "Bone offsets remain fixed");
  check(solved.pose.local[1].rotation.angularDistance(input.local[1].rotation) < S(1e-6) &&
            solved.pose.local[3].rotation.angularDistance(input.local[3].rotation) < S(1e-6),
        "Unselected helper rotations fixed");
  auto p = joint_positions(solved.pose);
  auto direction = (*goal.position - p[0]).normalized().eval();
  auto bend = (p[2] - p[0] - direction * direction.dot(p[2] - p[0])).normalized().eval();
  o.twist_angle = .7;
  auto twisted = solve_ik(input, std::vector<IKTargetT<S>>{goal}, o);
  auto q = joint_positions(twisted.pose);
  auto next_bend = (q[2] - q[0] - direction * direction.dot(q[2] - q[0])).normalized().eval();
  check((next_bend - Quat<S>(Eigen::AngleAxis<S>(S(.7), direction)) * bend).norm() < S(2e-5),
        "Twist rotates bend plane");
  check(twisted.position_residuals[0] < S(3e-5), "Twist retains endpoint");
  o.twist_angle = 0;
  o.two_bone_weight = 0;
  auto zero = solve_ik(input, std::vector<IKTargetT<S>>{goal}, o);
  for (int j = 0; j < 5; ++j)
    check(zero.pose.local[j].matrix().isApprox(input.local[j].matrix(), S(2e-6)),
          "Zero weight retains input");
  o.two_bone_weight = .5;
  auto half = solve_ik(input, std::vector<IKTargetT<S>>{goal}, o);
  for (int j : o.chain)
    check(half.pose.local[j].rotation.angularDistance(
              slerp(input.local[j].rotation, solved.pose.local[j].rotation, S(.5))) < S(2e-5),
          "Analytic weight blends local rotations");
  o.two_bone_weight = 1;
  o.soften_ratio = .8;
  for (double d : {1.5, 1.6, 1.7, 1.9, 2., 2.1, 4.}) {
    goal.position = Vec3<S>(S(d), 0, 0);
    auto r = solve_ik(input, std::vector<IKTargetT<S>>{goal}, o);
    auto positions = joint_positions(r.pose);
    double expected = d <= 1.6 ? d : 1.6 - .4 * std::expm1(-(d - 1.6) / .4);
    check(std::abs(double((positions[4] - positions[0]).norm()) - expected) < 3e-5,
          "Soft reach follows exponential extension");
    check(std::abs(double(r.position_residuals[0]) - (d - expected)) < 3e-5,
          "Residual is against requested target");
  }
  // Even an initially reached, extended target must receive the requested softening.
  auto straight = rest_pose(rig);
  goal.position = Vec3<S>(2, 0, 0);
  auto soft = solve_ik(straight, std::vector<IKTargetT<S>>{goal}, o);
  check(soft.position_residuals[0] > S(.1), "Reached target does not bypass softening");
  o.soften_ratio = 1;
  auto hard = solve_ik(straight, std::vector<IKTargetT<S>>{goal}, o);
  check(hard.position_residuals[0] < S(1e-5), "Default hard reach preserved");
  o.soften_ratio = -.1;
  rejects([&] { solve_ik(input, std::vector<IKTargetT<S>>{goal}, o); });
  o.soften_ratio = .8;
  o.method = IKMethod::DampedLeastSquares;
  o.chain.clear();
  rejects([&] { solve_ik(input, std::vector<IKTargetT<S>>{goal}, o); });
  o = {};
  o.method = IKMethod::TwoBone;
  o.chain = {2, 0, 4};
  rejects([&] { solve_ik(input, std::vector<IKTargetT<S>>{goal}, o); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " soft/helper IK checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
