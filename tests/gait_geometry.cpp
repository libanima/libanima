// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void check(bool x, const char *s) {
  if (!x)
    throw std::runtime_error(s);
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
template <class S> CharacterT<S> box(Vec3<S> center, Vec3<S> half) {
  CharacterT<S> c;
  JointT<S> root;
  root.name = "root";
  c.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root});
  SkinnedMeshT<S> m;
  m.mesh_node = 0;
  m.name = "box";
  m.positions.resize(8, 3);
  m.positions << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1;
  m.positions = (m.positions * half.asDiagonal()).rowwise() + center.transpose();
  m.triangles.resize(12, 3);
  m.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0,
      5, 4, 3, 7, 6, 3, 6, 2;
  c.meshes = {m};
  return c;
}

template <class S> void run() {
  auto setup = rig<S>();
  ProceduralGaitControllerT<S> controller(setup, biped_gait(BipedGait::Walk), {});
  auto recording = record_gait<S>(
      controller,
      [](double t) {
        GaitControl c;
        c.speed = t < 1 ? .2 : 0;
        return c;
      },
      2., 30);
  check(controller.time() == 0, "Recording modified caller checkpoint");
  check(recording.motion.frames() == 61 && recording.contacts.attachments.size() > 2,
        "Recording lost gait phases");
  for (const auto &d : contact_diagnostics(recording.motion, recording.contacts))
    check(d.position_error < S(2e-5) && d.orientation_error < S(2e-5),
          "Recorded contact anchor drifted");
  bool budget = false;
  try {
    (void)record_gait<S>(controller, [](double) { return GaitControl{}; }, 2, 30, 61);
  } catch (const std::invalid_argument &) {
    budget = true;
  }
  check(budget, "Recorder ignored internal step budget");
  // An articulated body moves out of a prescribed obstacle while both feet stay held.
  auto actor = box<S>(Vec3<S>::Zero(), Vec3<S>::Constant(S(.08)));
  actor.skeleton = setup.calibration.skeleton;
  auto idle = record_gait<S>(
      controller,
      [](double) {
        GaitControl c;
        c.speed = 0;
        return c;
      },
      .2, 10);
  auto obstacle = box<S>(Vec3<S>::Zero(), Vec3<S>::Constant(S(.08)));
  SampledMotionT<S> other;
  other.skeleton = obstacle.skeleton;
  other.interval = .1;
  for (int f = 0; f < 3; ++f) {
    auto p = rest_pose(obstacle.skeleton);
    p.local[0].translation = {S(.14), S(1), 0};
    other.local.insert(other.local.end(), p.local.begin(), p.local.end());
  }
  GaitClearanceOptions o;
  o.geometry.temporal.pin_endpoints = false;
  o.geometry.temporal.solver.variables = PoseVariables{{1, 2, 3, 5, 6, 7}, {0}};
  o.geometry.temporal.max_iterations = 3;
  o.geometry.temporal.solver.position_tolerance = 2e-4;
  o.geometry.temporal.solver.orientation_tolerance = 2e-4;
  o.geometry.safety_margin = .01;
  auto result = refine_gait_motion<S>(actor, idle, {{obstacle, other}}, o);
  check(result.geometry.before.has_collision(), "Fixture needs a body collision");
  check(result.geometry.collision_free && result.geometry.constraints_satisfied,
        "Gait body correction failed");
  for (const auto &d : contact_diagnostics(result.motion, idle.contacts))
    check(d.position_error < S(2.1e-4), "Body correction released stance");
  for (std::size_t f = 0; f < result.geometry.motion.frames(); ++f)
    check(result.geometry.motion.frame(f)[actor.skeleton->size()].matrix().isApprox(
              other.frame(0)[0].matrix(), S(1e-6)),
          "Body correction moved obstacle");
  o.geometry.temporal.solver.variables = PoseVariables{{}, {}};
  auto locked = refine_gait_motion<S>(actor, idle, {{obstacle, other}}, o);
  check(!locked.geometry.collision_free && locked.geometry.constraints_satisfied,
        "Locked body falsely reported clearance");
  o.geometry.temporal.solver.variables = PoseVariables{{}, {int(actor.skeleton->size())}};
  bool rejected = false;
  try {
    (void)refine_gait_motion<S>(actor, idle, {{obstacle, other}}, o);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "Caller could modify prescribed obstacle");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Gait contacts and mesh correction checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
