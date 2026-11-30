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
  std::vector<JointT<S>> j(3);
  for (int k = 0; k < 3; ++k) {
    j[k].name = "joint" + std::to_string(k);
    j[k].parent = k - 1;
    if (k)
      j[k].rest.translation = {S(10), 0, 0};
  }
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(j);
  m.interval = .1;
  for (int f = 0; f <= 20; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].rotation =
        Quat<S>(Eigen::AngleAxis<S>(S(.008 * std::sin(f * std::acos(-1.) / 20)), Vec3<S>::UnitZ()));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"peak", 1, 1}};
  KeyReductionOptions local;
  local.angular_tolerance = .01;
  auto independent = reduce_keys(m, local);
  double local_tip_error =
      (joint_positions(sample(independent, 1))[2] - joint_positions(sample(m, 1))[2]).norm();
  check(local_tip_error > S(.1),
        "Small local angular error can produce large descendant position error");
  HierarchyReductionOptions o;
  o.local = local;
  o.world.position_tolerance = .005;
  o.world.radius = 0;
  auto result = reduce_keys_hierarchy(m, o);
  check(result.retained_frames.size() > 2 && result.retained_frames.size() < m.frames(),
        "Hierarchy keeps consequential keys while reducing linear regions");
  check(result.max_world_error <= .00501, "World probe error within tolerance");
  check(result.clip.events.size() == 1 && result.clip.events[0].begin == 1, "Events retained");
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto a = joint_positions(sample(m, f * .1)), b = joint_positions(sample(result.clip, f * .1));
    for (int k = 0; k < 3; ++k)
      check((a[k] - b[k]).norm() < S(.00501), "Every source frame respects descendant tolerance");
  }
  o.world.position_tolerance = 1;
  o.joints[2] = {.001, 0};
  auto important = reduce_keys_hierarchy(m, o);
  check(important.max_world_error <= .00101, "Per-joint world tolerance");
  auto stationary = m;
  for (auto &t : stationary.local)
    t.rotation = Quat<S>::Identity();
  auto reduced = reduce_keys_hierarchy(stationary);
  check(reduced.retained_frames.size() == 2, "Constant transforms retain endpoints only");
  for (std::size_t f = 0; f < m.frames(); ++f)
    stationary.frame(f)[2].rotation = m.frame(f)[0].rotation;
  o.joints.clear();
  o.world = {.001, 1};
  auto terminal = reduce_keys_hierarchy(stationary, o);
  check(terminal.retained_frames.size() > 2,
        "Radius probes protect terminal rotation even when joint position is fixed");
  auto one = reduce_keys_hierarchy(crop(m, 0, 1));
  check(one.retained_frames == std::vector<std::size_t>{0}, "Single-frame reduction");
  o.world.radius = -1;
  rejects([&] { reduce_keys_hierarchy(m, o); });
  o.world.radius = 0;
  o.joints[7] = {};
  rejects([&] { reduce_keys_hierarchy(m, o); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " hierarchy reduction checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
