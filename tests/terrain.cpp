// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *message) {
  ++checks;
  if (!b)
    throw std::runtime_error(message);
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
template <class S> CollisionSurfaceT<S> ramp(S slope, S cross = 0, S height = S(.1)) {
  Matrix<S> vertices(4, 3);
  vertices << -2, height - 2 * slope - 2 * cross, -2, 2, height - 2 * slope + 2 * cross, -2, 2,
      height + 2 * slope + 2 * cross, 2, -2, height + 2 * slope - 2 * cross, 2;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(2, 3);
  faces << 0, 2, 1, 0, 3, 2;
  return {vertices, faces};
}
template <class S> void run() {
  auto terrain = ramp<S>(S(.15), S(.2));
  Vec3<S> origin(0, 1, 0), down(0, -2, 0);
  auto hit = raycast(terrain, origin, down, 2);
  check(hit && std::abs(hit->distance - S(.9)) < S(1e-5),
        "Ray world distance uses normalized direction");
  check(hit->normal.dot(Vec3<S>(S(-.2), 1, S(-.15)).normalized()) > S(.99999), "Triangle normal");
  check(!raycast(terrain, origin, down, .5), "Distance cutoff");
  check(!raycast(terrain, origin, Vec3<S>(-down), 2), "Forward ray only");
  check(!raycast(CollisionSurfaceT<S>{}, origin, down, 2), "Empty terrain misses");
  rejects([&] { raycast(terrain, origin, Vec3<S>::Zero().eval(), 2); });
  std::vector<JointT<S>> joints(4);
  for (int j = 0; j < 4; ++j) {
    joints[j].name = "j" + std::to_string(j);
    joints[j].parent = j - 1;
  }
  joints[0].rest.translation = Vec3<S>(0, 1, 0);
  joints[1].rest.translation = Vec3<S>(0, S(-.1), 0);
  joints[2].rest.translation = Vec3<S>(0, S(-.45), S(.1));
  joints[3].rest.translation = Vec3<S>(0, S(-.45), S(-.1));
  auto rig = std::make_shared<const SkeletonT<S>>(joints);
  SampledMotionT<S> motion;
  motion.skeleton = rig;
  motion.interval = .1;
  auto pose = rest_pose(rig);
  for (int f = 0; f < 3; ++f)
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  FootLimbT<S> limb;
  limb.chain = {1, 2, 3};
  limb.heel = {0, 0, S(-.05)};
  limb.toe = {0, 0, S(.2)};
  ContactTrackT<S> contacts;
  contacts.skeleton = rig;
  contacts.start = 0;
  contacts.end = .2;
  contacts.contacts.push_back({3, 0, .2, Vec3<S>::Zero(), {}});
  auto placed = terrain_footplants(motion, {limb}, contacts, terrain);
  check(placed.complete && placed.plants.size() == 1 && placed.reports.size() == 1,
        "All contacts placed");
  auto level = ramp<S>(0, 0, 0);
  Matrix<S> raised(7, 3);
  raised.topRows(4) = level.positions();
  raised.bottomRows(3) << S(.025), S(.09), S(.01), S(.04), S(.09), S(.015), S(.025), S(.09), S(.03);
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> layered(3, 3);
  layered.topRows(2) = level.triangles();
  layered.row(2) << 4, 5, 6;
  CollisionSurfaceT<S> obstacle(raised, layered);
  TerrainFootOptions wide;
  wide.sole_half_widths = {.06};
  auto corners = terrain_footplants(motion, {limb}, contacts, obstacle);
  auto whole = terrain_footplants(motion, {limb}, contacts, obstacle, wide);
  check(whole.plants.size() == 1 && whole.reports.front().footprint_lift > S(.089) &&
            whole.plants[0].heel->y() - corners.plants[0].heel->y() > S(.089),
        "Off-center obstacle inside sole passed through plantar surface");
  auto plant = placed.plants[0];
  check(std::abs((*plant.toe - *plant.heel).norm() - (limb.toe - limb.heel).norm()) < S(1e-6),
        "Rigid foot length");
  check((plant.orientation.value() * Vec3<S>::UnitY()).dot(placed.reports[0].normal) > S(.99999),
        "Ankle aligns to cross slope as well as heading slope");
  check(std::abs(placed.reports[0].heel_gap - S(.005)) < S(1e-5) &&
            std::abs(placed.reports[0].toe_gap - S(.005)) < S(1e-5),
        "Both sole endpoints have requested clearance on plane");
  FootskateOptions options;
  options.max_stretch = 1;
  options.max_root_shift = .3;
  auto fixed = cleanup_footskate(motion, {limb}, placed.plants, options);
  check(fixed.satisfied, "Terrain anchors compose with foot cleanup");
  ReferenceFrameT<S> platform;
  platform.times = {0, .2};
  platform.transforms.resize(2);
  platform.transforms.back().translation = {S(.4), S(.12), S(.2)};
  platform.transforms.back().rotation = Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitY());
  auto travelling = motion;
  for (std::size_t f = 0; f < travelling.frames(); ++f) {
    auto t = sample(platform, f * travelling.interval);
    auto &root = travelling.frame(f)[0];
    root.translation = t.translation + t.rotation * root.translation;
    root.rotation = t.rotation * root.rotation;
  }
  const auto riding =
      plant_on_moving_terrain(travelling, {limb}, contacts, terrain, platform, {}, options);
  check(riding.placements.complete && riding.correction.satisfied, "Moving platform plants");
  for (std::size_t f = 0; f < travelling.frames(); ++f) {
    const auto target = sample(platform, f * travelling.interval);
    const auto ankle =
        forward_kinematics(sample(riding.correction.motion, f * travelling.interval))[3];
    const Vec3<S> heel =
        ankle.template block<3, 3>(0, 0) * limb.heel + ankle.template block<3, 1>(0, 3);
    check((heel - target.translation - target.rotation * (*placed.plants.front().heel)).norm() <
              S(.00015),
          "Heel follows translating and rotating support in world coordinates");
  }
  auto globals = forward_kinematics(sample(fixed.motion, 0));
  auto foot = globals[3];
  Vec3<S> heel = foot.template block<3, 1>(0, 3) + foot.template block<3, 3>(0, 0) * limb.heel;
  check((heel - *plant.heel).norm() < S(1e-4), "Final heel anchor");
  check((foot.template block<3, 3>(0, 0) * Vec3<S>::UnitY()).dot(placed.reports[0].normal) >
            S(.9999),
        "Final ankle tilt retained");
  check(fixed.reports[0].root_shift.norm() <= S(.30001), "Pelvis adjustment bounded");
  plant.orientation = Quat<S>::Identity();
  rejects([&] { cleanup_footskate(motion, {limb}, {plant}, options); });
  placed = terrain_footplants(motion, {limb}, contacts, ramp<S>(S(2)));
  check(!placed.complete && placed.plants.empty() &&
            placed.reports[0].status == TerrainPlantStatus::TooSteep,
        "Steep support is reported");
  placed = terrain_footplants(motion, {limb}, contacts, CollisionSurfaceT<S>{});
  check(!placed.complete && placed.reports[0].status == TerrainPlantStatus::NoSurface,
        "Missing terrain not replaced by floor");
  TerrainFootOptions invalid;
  invalid.local_up = {{0, 0, 1}};
  rejects([&] { terrain_footplants(motion, {limb}, contacts, terrain, invalid); });
  auto vertices = terrain.positions();
  auto faces = terrain.triangles();
  faces.col(1).swap(faces.col(2));
  placed = terrain_footplants(motion, {limb}, contacts, CollisionSurfaceT<S>(vertices, faces));
  check(placed.complete && placed.reports[0].normal.y() > 0, "Either terrain winding supported");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " terrain checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
