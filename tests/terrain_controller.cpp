// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class S> GaitRigT<S> rig() {
  std::vector<JointT<S>> joints(9);
  joints[0].name = "root";
  joints[0].rest.translation = {0, 1, 0};
  for (int side = 0; side < 2; ++side) {
    const int hip = 1 + side * 4;
    for (int k = 0; k < 4; ++k) {
      joints[hip + k].name = std::to_string(side) + std::to_string(k);
      joints[hip + k].parent = k ? hip + k - 1 : 0;
    }
    joints[hip].rest.translation = {S(side ? -.15 : .15), 0, 0};
    joints[hip + 1].rest.translation = {0, S(-.5), S(.12)};
    joints[hip + 2].rest.translation = {0, S(-.5), S(-.12)};
    joints[hip + 3].rest.translation = {0, 0, S(.16)};
    joints[hip + 3].end_site = true;
  }
  return setup_gait(rest_pose(std::make_shared<const SkeletonT<S>>(joints)), {3, 7});
}
template <class S> CollisionSurfaceT<S> ramp(double slope, double rise = 0) {
  Matrix<S> vertices(4, 3);
  vertices << -3, S(rise - 3 * slope), -3, 3, S(rise - 3 * slope), -3, 3, S(rise + 6 * slope), 6,
      -3, S(rise + 6 * slope), 6;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> triangles(2, 3);
  triangles << 0, 2, 1, 0, 3, 2;
  return {vertices, triangles};
}
template <class S> void run() {
  const auto setup = rig<S>();
  for (double slope : {0., .10, -.08}) {
    GaitTerrainT<S> terrain;
    terrain.surface = ramp<S>(slope);
    auto feet = setup_foot_landmarks(setup.calibration, std::vector<int>{3, 7}).limbs();
    ProceduralGaitControllerT<S> controller(setup, biped_gait(BipedGait::Walk), {}, terrain);
    GaitControllerFrameT<S> previous;
    for (int f = 0; f <= 240; ++f) {
      GaitControl input;
      input.speed = f < 180 ? .2 : 0;
      input.period = .9;
      input.foot_lift = .08;
      const auto checkpoint = controller;
      auto frame = controller.update(input, f ? 1. / 60 : 0);
      if (!frame.accepted) {
        std::cerr << "Rejected slope " << slope << " frame " << f << " scalar " << sizeof(S)
                  << " status ";
        for (auto s : frame.terrain_status)
          std::cerr << int(s) << ' ';
        for (auto r : frame.residuals)
          std::cerr << r << ' ';
        std::cerr << '\n';
      }
      require(frame.accepted, "Terrain gait rejected a reachable slope");
      auto replay = checkpoint;
      auto replay_frame = replay.update(input, f ? 1. / 60 : 0);
      for (std::size_t j = 0; j < frame.pose.local.size(); ++j)
        require(frame.pose.local[j].matrix().isApprox(replay_frame.pose.local[j].matrix(), S(0)),
                "Terrain controller checkpoint replay differs");
      for (std::size_t i = 0; i < feet.size(); ++i) {
        for (const auto &local : {feet[i].heel, feet[i].toe}) {
          const Vec3<S> p = skin_point(frame.pose, joint_point<S>(feet[i].chain[2], local));
          require(p.y() - S(slope) * p.z() >= S(terrain.placement.clearance - 2e-5),
                  "Terrain sole penetrated ramp");
        }
        if (f && previous.stance[i] && frame.stance[i])
          require((frame.foot_targets[i] - previous.foot_targets[i]).norm() < S(1e-6),
                  "Terrain stance anchor moved");
      }
      previous = std::move(frame);
    }
    require(previous.idle, "Terrain gait did not settle into planted idle");
    if (slope > 0)
      require(previous.pose.local[0].translation.y() > S(1.03),
              "Body did not follow uphill terrain");
    controller.reset();
    GaitControl idle;
    idle.speed = 0;
    require(controller.time() == 0 && controller.update(idle, 0).accepted, "Terrain reset failed");
  }
  for (bool steep : {false, true}) {
    GaitTerrainT<S> terrain;
    terrain.surface = steep ? ramp<S>(2.) : CollisionSurfaceT<S>{};
    ProceduralGaitControllerT<S> controller(setup, biped_gait(BipedGait::Walk), {}, terrain);
    auto result = controller.update(GaitControl{}, .1);
    require(!result.accepted && controller.time() == 0 && result.events.empty(),
            "Invalid terrain advanced controller state");
    require(result.terrain_status[0] ==
                (steep ? GaitTerrainStatus::TooSteep : GaitTerrainStatus::NoSurface),
            "Invalid terrain diagnostic lost");
  }
  // A raised terrace requires a higher landing, swing lift, and body adjustment.
  Matrix<S> vertices(8, 3);
  vertices << -2, 0, -2, 2, 0, -2, 2, 0, S(.35), -2, 0, S(.35), -2, S(.08), S(.35), 2, S(.08),
      S(.35), 2, S(.08), 3, -2, S(.08), 3;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(4, 3);
  faces << 0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6;
  GaitTerrainT<S> terrace;
  terrace.surface = CollisionSurfaceT<S>(vertices, faces);
  ProceduralGaitControllerT<S> stepper(setup, biped_gait(BipedGait::Walk), {}, terrace);
  GaitControllerFrameT<S> frame;
  for (int f = 0; f <= 240; ++f) {
    GaitControl input;
    input.speed = .2;
    input.period = .9;
    frame = stepper.update(input, f ? 1. / 60 : 0);
    if (!frame.accepted) {
      std::cerr << "Terrace frame " << f << " scalar " << sizeof(S) << " statuses ";
      for (auto s : frame.terrain_status)
        std::cerr << int(s) << ' ';
      for (auto r : frame.residuals)
        std::cerr << r << ' ';
      std::cerr << '\n';
    }
    require(frame.accepted, "Reachable terrace step rejected");
  }
  require(frame.terrain_body_shift > S(.075), "Body did not ascend the terrace");
  terrace.max_lift = .01;
  ProceduralGaitControllerT<S> bounded(setup, biped_gait(BipedGait::Walk), {}, terrace);
  bool rejected = false;
  for (int f = 0; f < 100; ++f) {
    const double time = bounded.time();
    GaitControl input;
    input.speed = .2;
    input.period = .9;
    frame = bounded.update(input, f ? 1. / 60 : 0);
    if (!frame.accepted) {
      rejected = true;
      require(bounded.time() == time && frame.events.empty(),
              "Rejected terrain swing committed state");
      break;
    }
  }
  require(rejected, "Swing lift budget was ignored");
  // A non-Y-up rig and terrain use the same controller and sole setup.
  TransformT<S> rotation;
  rotation.rotation = rotation_exp<S>({S(std::acos(-1.) / 2), 0, 0});
  const Vec3<S> up = rotation.rotation * Vec3<S>::UnitY();
  const Vec3<S> forward = rotation.rotation * Vec3<S>::UnitZ();
  auto sideways = setup_gait(place_pose(setup.calibration, rotation), {3, 7}, {}, 0, forward, up);
  auto base = ramp<S>(.08);
  Matrix<S> transformed = base.positions();
  for (Eigen::Index i = 0; i < transformed.rows(); ++i)
    transformed.row(i) = (rotation.rotation * Vec3<S>(transformed.row(i).transpose())).transpose();
  GaitTerrainT<S> zterrain;
  zterrain.surface = {transformed, base.triangles()};
  ProceduralGaitControllerT<S> rotated(sideways, biped_gait(BipedGait::Walk), {}, zterrain);
  for (int f = 0; f < 120; ++f) {
    GaitControl input;
    input.speed = -.15;
    input.turn_rate = .08;
    require(rotated.update(input, f ? 1. / 60 : 0).accepted,
            "Reverse/turning Z-up terrain gait rejected");
  }
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Terrain controller checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
