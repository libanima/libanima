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
template <class F> void rejects(F fn) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Malformed foot request accepted");
}
template <class S> void run() {
  std::vector<JointT<S>> js(8);
  for (int j = 0; j < 8; ++j)
    js[j].name = "j" + std::to_string(j);
  js[0].rest.translation = Vec3<S>(0, S(.9), 0);
  js[7].parent = 0;
  js[7].rest.translation = Vec3<S>(0, S(.3), 0);
  std::vector<FootLimbT<S>> limbs;
  for (int side = 0; side < 2; ++side) {
    int h = 1 + side * 3;
    js[h].parent = 0;
    js[h].rest.translation = Vec3<S>(side ? S(.15) : S(-.15), 0, 0);
    js[h + 1].parent = h;
    js[h + 1].rest.translation = Vec3<S>(0, S(-.5), 0);
    js[h + 2].parent = h + 1;
    js[h + 2].rest.translation = Vec3<S>(0, S(-.5), 0);
    FootLimbT<S> l;
    l.chain = {h, h + 1, h + 2};
    l.heel = Vec3<S>(0, 0, S(-.08));
    l.toe = Vec3<S>(0, 0, S(.12));
    limbs.push_back(l);
  }
  std::shared_ptr<const SkeletonT<S>> sk = std::make_shared<const SkeletonT<S>>(js);
  SampledMotionT<S> m;
  m.skeleton = sk;
  m.interval = .05;
  m.start = 2;
  for (int f = 0; f < 21; ++f) {
    auto p = rest_pose(sk);
    p.local[0].translation.x() = S(.06 * std::sin(f * .25));
    for (auto l : limbs) {
      IKOptions ik;
      ik.method = IKMethod::TwoBone;
      ik.chain = {l.chain[0], l.chain[1], l.chain[2]};
      ik.pole_target = Eigen::Vector3d(0, .5, 1);
      IKTargetT<S> target;
      target.joint = l.chain[2];
      target.position =
          Vec3<S>(js[l.chain[0]].rest.translation.x() + p.local[0].translation.x(), 0, 0);
      target.orientation = Quat<S>::Identity();
      p = solve_ik(p, std::vector<IKTargetT<S>>{target}, ik).pose;
    }
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"plant", 2.25, 2.75}};
  m.morph_weights[0] = Matrix<S>::Constant(21, 1, S(.3));
  std::vector<FootPlantT<S>> plants;
  for (std::size_t l = 0; l < 2; ++l)
    plants.push_back({l, 2.25, 2.75,
                      Vec3<S>(js[limbs[l].chain[0]].rest.translation.x(), 0, S(-.08)),
                      Vec3<S>(js[limbs[l].chain[0]].rest.translation.x(), 0, S(.12))});
  FootskateOptions o;
  o.max_stretch = 1;
  o.blend_duration = .2;
  o.ground_height = 0;
  auto r = cleanup_footskate(m, limbs, plants, o);
  check(r.satisfied, "Reachable foot plants unsatisfied");
  for (std::size_t f = 0; f < m.frames(); ++f) {
    check(r.motion.frame(f)[7].matrix() == m.frame(f)[7].matrix(), "Upper body changed");
    for (std::size_t l = 0; l < 2; ++l) {
      check(std::abs(r.reports[f].stretch[l] - 1) < 1e-6, "Fixed bone length changed");
      if (f >= 5 && f <= 15)
        check(r.reports[f].heel_error[l] < 2e-5 && r.reports[f].toe_error[l] < 2e-5,
              "Sole residual too large");
    }
  }
  check(r.motion.events.size() == 1 && r.motion.morph_weights.at(0) == m.morph_weights.at(0),
        "Metadata changed");
  // A nearly straight input knee crosses the new hip-to-ankle line while
  // source motion remains smooth. A per-frame input pole flips the bent result.
  auto near_straight = m;
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto pose = rest_pose(sk);
    pose.local[0].translation = Vec3<S>(0, S(.9998), S(.003*f));
    for (const auto &limb : limbs) {
      IKOptions ik;
      ik.method = IKMethod::TwoBone;
      ik.chain.assign(limb.chain.begin(), limb.chain.end());
      ik.pole_target = Eigen::Vector3d(0, .5, 1);
      IKTargetT<S> target;
      target.joint = limb.chain[2];
      target.position = Vec3<S>(js[limb.chain[0]].rest.translation.x(), 0, S(.003*f));
      target.orientation = Quat<S>::Identity();
      pose = solve_ik(pose, std::vector<IKTargetT<S>>{target}, ik).pose;
    }
    std::copy(pose.local.begin(), pose.local.end(), near_straight.local.begin()+f*sk->size());
  }
  auto offset_plants = plants;
  for (auto &plant : offset_plants) {
    *plant.heel += Vec3<S>(0, S(.1), S(.04));
    *plant.toe += Vec3<S>(0, S(.1), S(.04));
  }
  const auto continuous = cleanup_footskate(near_straight, limbs, offset_plants, o);
  check(continuous.satisfied, "Continuity regression must retain planted anchors");
  for (std::size_t f = 6; f <= 15; ++f) {
    const auto before = joint_positions(sample(continuous.motion, m.start+(f-1)*m.interval));
    const auto after = joint_positions(sample(continuous.motion, m.start+f*m.interval));
    for (const auto &limb : limbs)
      check((after[limb.chain[1]]-before[limb.chain[1]]).norm() < S(.02),
            "A smoothly moving source must not flip its planted knee branch");
  }
  o.ground_height.reset();
  auto empty = cleanup_footskate(m, limbs, std::vector<FootPlantT<S>>{}, o);
  for (std::size_t i = 0; i < m.local.size(); ++i)
    check(empty.motion.local[i].matrix() == m.local[i].matrix(), "Empty cleanup changed motion");
  auto one = plants;
  one.resize(1);
  one[0].toe.reset();
  check(cleanup_footskate(m, limbs, one, o).satisfied, "Heel-only plant failed");
  one[0] = plants[0];
  one[0].heel.reset();
  check(cleanup_footskate(m, limbs, one, o).satisfied, "Toe-only plant failed");
  auto impossible = plants;
  *impossible[0].heel += Vec3<S>(10, 0, 0);
  *impossible[0].toe += Vec3<S>(10, 0, 0);
  auto failure = cleanup_footskate(m, limbs, impossible, o);
  check(!failure.satisfied, "Unreachable foot claimed satisfied");
  for (const auto &report : failure.reports)
    check(report.root_shift.norm() <= S(o.max_root_shift + 1e-6), "Root bound violated");
  // Stretch permits an exactly reachable target beyond the fixed chain length.
  auto high = m;
  for (std::size_t f = 0; f < high.frames(); ++f)
    high.frame(f)[0].translation.y() = S(1.015);
  o.max_root_shift = 0;
  o.max_stretch = 1.05;
  auto stretch = cleanup_footskate(high, limbs, plants, o);
  check(stretch.satisfied, "Allowed stretch did not reach anchors");
  check(stretch.reports[10].stretch[0] > S(1), "Stretch was not used");
  ContactTrackT<S> contacts;
  contacts.skeleton = sk;
  contacts.start = m.start;
  contacts.end = m.end();
  for (auto l : limbs)
    contacts.contacts.push_back({l.chain[2], 2.25, 2.75, Vec3<S>::Zero(), {}});
  auto observed = footplants(m, limbs, contacts, std::optional<double>(0));
  check(observed.size() == 2, "Plant extraction size");
  check(std::abs((*observed[0].toe - *observed[0].heel).norm() - S(.2)) < 1e-6,
        "Mean anchors changed sole length");
  auto overlap = plants;
  overlap.push_back(plants[0]);
  rejects([&] { cleanup_footskate(m, limbs, overlap, o); });
  auto bad = plants;
  bad[0].toe = Vec3<S>(1, 1, 1);
  rejects([&] { cleanup_footskate(m, limbs, bad, o); });
  bad = plants;
  bad[0].begin = 2.001;
  bad[0].end = 2.002;
  rejects([&] { cleanup_footskate(m, limbs, bad, o); });
  o.max_stretch = .9;
  rejects([&] { cleanup_footskate(m, limbs, plants, o); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " footskate checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
