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
  bool b = false;
  try {
    f();
  } catch (const std::exception &) {
    b = true;
  }
  check(b, "Invalid limb accepted");
}
template <class S> void run() {
  using V = Vec3<S>;
  std::vector<JointT<S>> js(3);
  for (int i = 0; i < 3; ++i) {
    js[i].name = std::to_string(i);
    js[i].parent = i - 1;
  }
  js[1].rest.translation = V(1, 0, 0);
  js[2].rest.translation = V(1, 0, 0);
  auto sk = std::make_shared<const SkeletonT<S>>(js);
  auto p = rest_pose(sk);
  check(bone_axis(*sk, 0).isApprox(V::UnitX()), "Bone axis");
  auto straight = setup_limb(p, 2);
  check(!straight.pole, "Straight bend invented");
  rejects([&] { two_bone_options(straight); });
  LimbSetupHintsT<S> h;
  h.pole = V(0, 1, 0);
  auto supplied = setup_limb(p, 2, h);
  check(supplied.supplied_pole, "Manual pole lost");
  h.pole = V(3, 0, 0);
  rejects([&] { setup_limb(p, 2, h); });
  p.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), V::UnitZ()));
  auto limb = setup_limb(p, 2);
  check(limb.pole.has_value(), "Bent limb unresolved");
  check(std::abs(limb.upper_length - 1) < S(1e-5) && std::abs(limb.lower_length - 1) < S(1e-5),
        "Lengths");
  auto options = two_bone_options(limb);
  check(options.chain == std::vector<int>({0, 1, 2}), "Inferred ancestry");
  auto target = capture_target(p, 2);
  *target.position += V(S(-.1), S(.05), 0);
  auto result = solve_ik(p, std::vector<IKTargetT<S>>{target}, options);
  check(result.position_residuals[0] < S(2e-4), "Inferred pole solve failed");
  auto x = joint_positions(result.pose);
  check((x[1] - x[0]).cross(x[2] - x[1]).z() > 0, "Bend flipped");
  auto before = *limb.pole;
  p.local[0].translation = V(1, 2, 3);
  p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), V::UnitY()));
  auto moved = setup_limb(p, 2);
  check(moved.pole->isApprox(p.local[0].translation + p.local[0].rotation * before, S(1e-5)),
        "Pole frame covariance");
  auto limit = bone_joint_limit(*sk, 1, .9, -.3, .3);
  check(limit.axis.isApprox(Eigen::Vector3d::UnitX()), "Rest limit axis");
  check(limit.min_twist == -.3 && limit.max_swing == .9, "Bounds changed");
  rejects([&] { bone_axis(*sk, 2); });
  check(bone_axis<S>(*sk, 2, -1, V(0, 0, 2)).isApprox(V::UnitZ()), "Manual leaf axis");
  js.push_back(js[1]);
  js.back().name = "branch";
  sk = std::make_shared<const SkeletonT<S>>(js);
  rejects([&] { bone_axis(*sk, 0); });
  check(bone_axis(*sk, 0, 1).isApprox(V::UnitX()), "Explicit child");
  h.chain = std::array<int, 3>{0, 2, 1};
  rejects([&] { setup_limb(p, 2, h); });
  rejects([&] { bone_joint_limit(*sk, 0, .9, 1, -1, 1); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " limb setup checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
