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
  std::vector<JointT<S>> joints(3);
  for (int j = 0; j < 3; ++j) {
    joints[j].name = "node" + std::to_string(j);
    joints[j].parent = j - 1;
    joints[j].rest.translation.y() = j ? S(.2) : S(1);
  }
  auto rig = std::make_shared<const SkeletonT<S>>(joints);
  auto pose = rest_pose(rig);
  AimChainOptions o;
  o.joints = {0, 1, 2};
  o.weights = {1, 2, 3};
  o.local_origin = {.03, .05, .12};
  Vec3<S> target(S(.7), S(1.6), S(2));
  auto result = aim_chain(pose, target, o);
  check(result.reached && result.angular_error < S(2e-5), "Weighted offset aim reaches target");
  for (int j = 0; j < 3; ++j) {
    check(result.pose.local[j].translation.isApprox(pose.local[j].translation),
          "Aim keeps bone offsets");
    check(result.pose.local[j].rotation.angularDistance(pose.local[j].rotation) > S(.01),
          "Positive shares rotate the full chain");
  }
  o.world_up = Eigen::Vector3d::UnitY();
  result = aim_chain(pose, target, o);
  check(result.angular_error < S(2e-5), "Roll alignment preserves offset-ray intersection");
  o.weight = 0;
  result = aim_chain(pose, target, o);
  for (int j = 0; j < 3; ++j)
    check(result.pose.local[j].matrix().isApprox(pose.local[j].matrix()),
          "Zero aim weight retains input");
  o.weight = 1;
  o.max_angles = {.02, .02, .02};
  result = aim_chain(pose, target, o);
  check(!result.reached && result.angular_error > S(.05), "Limited aiming reports remaining error");
  for (int j = 0; j < 3; ++j)
    check(result.pose.local[j].rotation.angularDistance(pose.local[j].rotation) <= S(.02001),
          "Correction caps respected");
  o.max_angles.clear();
  o.weights = {0, 0, 1};
  result = aim_chain(pose, target, o);
  check(result.reached &&
            result.pose.local[0].rotation.angularDistance(pose.local[0].rotation) < S(1e-6) &&
            result.pose.local[1].rotation.angularDistance(pose.local[1].rotation) < S(1e-6),
        "Zero-share joints stay fixed");
  o.weights = {1e300, 1e-20, 1};
  result = aim_chain(pose, target, o);
  check(result.pose.local.back().rotation.coeffs().allFinite(),
        "Extreme relative weights remain finite");
  o.joints = {2};
  o.weights.clear();
  o.world_up.reset();
  o.local_origin = {.2, 0, 0};
  auto origin = joint_positions(pose)[2];
  target = origin + Vec3<S>(S(.05), 0, 0);
  result = aim_chain(pose, target, o);
  check(result.skipped_joints == std::vector<int>{2} && !result.reached,
        "Inside offset-ray sphere is reported");
  check(result.pose.local[2].matrix().isApprox(pose.local[2].matrix()),
        "Unreachable offset leaves pose unchanged");
  target = origin + Vec3<S>(S(1), S(.3), S(2));
  result = aim_chain(pose, target, o);
  check(result.reached, "Single joint lateral eye offset solved");
  o.local_origin.setZero();
  target = origin;
  result = aim_chain(pose, target, o);
  check(result.coincident && !result.reached, "Coincident aim point is explicit");
  o.joints = {2, 0};
  rejects([&] { aim_chain(pose, target, o); });
  o.joints = {0, 1, 2};
  o.weights = {0, 0, 0};
  rejects([&] { aim_chain(pose, target, o); });
  o.weights = {1};
  rejects([&] { aim_chain(pose, target, o); });
  o.weights.clear();
  o.local_forward.setZero();
  rejects([&] { aim_chain(pose, target, o); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " aim-chain checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
