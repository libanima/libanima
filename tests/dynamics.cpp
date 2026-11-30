// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
namespace {
void check(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
}
DynamicsModel bead() {
  DynamicsModel m;
  m.rest_positions = Matrix<double>::Zero(1, 3);
  m.rest_positions(0, 1) = 1;
  m.masses = {2};
  m.radii = {.03};
  return m;
}
void particles() {
  const auto m = bead();
  auto s = rest_dynamics(m);
  DynamicsOptions o;
  o.substeps = 8;
  auto r = step_dynamics(m, s, .1, o);
  const double discrete = 1 - .5 * 9.81 * .1 * .1 * (1. + 1. / o.substeps);
  check(std::abs(s.positions(0, 1) - discrete) < 1e-12 &&
            std::abs(s.velocities(0, 1) + .981) < 1e-12,
        "Free fall integration");
  check(std::abs(r.kinetic_energy - .981 * .981) < 1e-11, "Kinetic energy in joules");
  s = rest_dynamics(m);
  o.gravity.setZero();
  Matrix<double> f(1, 3);
  f << 6, 0, 0;
  step_dynamics(m, s, .1, o, {}, f);
  check(std::abs(s.velocities(0, 0) - .3) < 1e-12, "Applied force and particle mass");
  s = rest_dynamics(m);
  s.positions(0, 1) = .03;
  o.gravity.y() = -9.81;
  o.planes.push_back({});
  for (int k = 0; k < 20; ++k) {
    r = step_dynamics(m, s, .02, o);
    check(r.max_penetration < 1e-10, "Ground clearance");
  }
  check(std::abs(s.positions(0, 1) - .03) < 1e-10 && s.velocities.norm() < 1e-8,
        "Stable resting contact");
  o.planes[0].velocity = {.1, .15, 0};
  o.friction = 1;
  step_dynamics(m, s, .02, o);
  check(s.positions(0, 1) > .0329 && s.positions(0, 0) > 0, "Moving support transports contact");
  o.planes.clear();
  o.gravity.setZero();
  o.capsules.push_back({{0, 0, 0}, {0, 1, 0}, .2, {0, 0, 0}});
  s = rest_dynamics(m);
  s.positions.row(0) << .05, .3, 0;
  r = step_dynamics(m, s, .01, o);
  check(s.positions(0, 0) >= .23 - 1e-10 && r.max_penetration < 1e-10,
        "Capsule radius and particle clearance");
  o.substeps = 1;
  s = rest_dynamics(m);
  s.positions.row(0) << -1, .5, 0;
  s.velocities.row(0) << 200, 0, 0;
  step_dynamics(m, s, .01, o);
  check(std::abs(s.positions(0, 0) + .23) < 1e-10,
        "Swept contact catches a particle crossing an entire capsule in one substep");
  o.capsules.clear();
  o.planes.push_back({});
  r = step_dynamics(m, s, .01, o, {{0, {0, -.1, 0}}});
  check(r.max_penetration > .12 && s.positions(0, 1) == -.1, "Report pinned contact conflicts");
  const auto before = s;
  bool rejected = false;
  try {
    step_dynamics(m, s, .01, o, {{0, {0, 0, 0}}, {0, {1, 1, 1}}});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected && s.time == before.time && s.positions == before.positions &&
            s.velocities == before.velocities,
        "Failed step preserves state");
}
void cloth() {
  Matrix<double> v(4, 3);
  v << 0, 1, 0, .4, 1, 0, 0, 1, .4, .4, 1, .4;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> tri(2, 3);
  tri << 0, 1, 2, 1, 3, 2;
  auto m = make_cloth_dynamics(v, tri);
  auto s = rest_dynamics(m);
  double mass = 0;
  for (auto k : m.masses)
    mass += k;
  check(std::abs(mass - .04) < 1e-12 && m.links.size() == 6,
        "Cloth area mass, shared edge, and bending link");
  std::vector<DynamicsPin> anchors{{0, v.row(0)}, {1, v.row(1)}};
  DynamicsOptions o;
  o.iterations = 20;
  o.planes.push_back({});
  for (int k = 0; k < 20; ++k)
    step_dynamics(m, s, .01, o, anchors);
  check(s.positions.topRows(2) == v.topRows(2) && s.positions(3, 1) < .97,
        "Pinned cloth responds to gravity");
  for (const auto &e : m.links)
    if (e.compliance < 1e-6)
      check(std::abs((s.positions.row(e.first) - s.positions.row(e.second)).norm() - e.length) <
                .0005,
            "Cloth stretch under load");
}
void mesh_contacts() {
  Matrix<double> v(3, 3);
  v << -2, 0, -2, 2, 0, -2, 0, 0, 2;
  Eigen::Matrix<int, 1, 3, Eigen::RowMajor> face;
  face << 0, 1, 2;
  DynamicsOptions o;
  o.gravity.setZero();
  o.substeps = 1;
  o.meshes.push_back({CollisionSurfaceT<double>(v, face)});
  auto m = bead();
  auto state = rest_dynamics(m);
  state.velocities(0, 1) = -50;
  auto step = step_dynamics(m, state, .1, o);
  check(std::abs(state.positions(0, 1) - .03) < 1e-9 && step.max_penetration < 1e-9,
        "Fast sphere stopped on open face");
  state = rest_dynamics(m);
  state.positions.row(0) << 0, -1, 0;
  state.velocities(0, 1) = 50;
  step_dynamics(m, state, .1, o);
  check(std::abs(state.positions(0, 1) + .03) < 1e-9, "Back face supports entry");
  state = rest_dynamics(m);
  state.positions(0, 0) = 4;
  state.velocities(0, 1) = -50;
  step_dynamics(m, state, .1, o);
  check(state.positions(0, 1) < -3, "Finite triangle ends at its boundary");
  const Eigen::Vector3d from(0, 1, -2.02), down(0, -1, 0);
  auto edge = sphere_cast(o.meshes[0].surface, from, down, 2, .03);
  check(edge && edge->normal.z() < -.5 && edge->normal.y() > .5,
        "Sphere contacts the rounded triangle edge");
  state = rest_dynamics(m);
  state.positions(0, 1) = .03;
  o.meshes[0].velocity = {0, 1, 0};
  step_dynamics(m, state, .1, o);
  check(std::abs(state.positions(0, 1) - .13) < 1e-8, "Translating triangle carries its contact");
}
template <class S> void articulation() {
  std::vector<JointT<S>> joints(3);
  joints[0].name = "base";
  joints[0].rest.translation.y() = 2;
  joints[1].name = "arm";
  joints[1].parent = 0;
  joints[1].rest.translation.x() = S(.5);
  joints[2].name = "tip";
  joints[2].parent = 1;
  joints[2].rest.translation.x() = S(.35);
  joints[1].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.35), Vec3<S>::UnitY()));
  const auto pose = rest_pose(std::make_shared<const SkeletonT<S>>(std::move(joints)));
  const auto rig = make_articulated_dynamics(pose);
  auto state = rest_dynamics(rig.model);
  const auto initial = dynamics_pose(rig, state);
  for (int j = 0; j < 3; ++j)
    check(initial.local[j].matrix().isApprox(pose.local[j].matrix(), S(2e-5)),
          "Rest material frames reconstruct joint rotations");
  auto rotated = state;
  const Eigen::Quaterniond rotation(Eigen::AngleAxisd(.78, Eigen::Vector3d::UnitZ()));
  const Eigen::Vector3d translation(.2, -.1, .7);
  for (Eigen::Index p = 0; p < state.positions.rows(); ++p)
    rotated.positions.row(p) = rotation * state.positions.row(p).transpose() + translation;
  const auto points = joint_positions(dynamics_pose(rig, rotated));
  for (std::size_t j = 0; j < 3; ++j)
    check((points[j].template cast<double>() - rotation * state.positions.row(j).transpose() -
           translation)
                  .norm() < 1e-5,
          "Rigid body transform produces matching world joints");
  DynamicsOptions o;
  o.iterations = 24;
  const DynamicsPin pivot{0, state.positions.row(0)};
  DynamicsStep report;
  for (int k = 0; k < 35; ++k)
    report = step_dynamics(rig.model, state, .01, o, {pivot});
  const auto driven = dynamics_pose(rig, state);
  const auto world = joint_positions(driven);
  check(state.positions.row(0).isApprox(pivot.target.transpose()) && world[2].y() < S(1.8),
        "Pinned articulated arm swings under gravity");
  check(report.max_link_error < .025 &&
            (world[2].template cast<double>() - state.positions.row(2).transpose()).norm() < .09,
        "Projected bone frames follow simulated anchors");

  SampledMotionT<S> clip;
  clip.skeleton = pose.skeleton;
  clip.start = 1.2;
  clip.interval = .0125;
  for (int f = 0; f < 14; ++f) {
    auto animated = pose;
    animated.local[0].scale = {S(1.15), S(1.15), S(1.15)};
    animated.local[0].translation.z() += S(.01 * f);
    animated.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.035 * f), Vec3<S>::UnitZ()));
    clip.local.insert(clip.local.end(), animated.local.begin(), animated.local.end());
  }
  clip.events = {{"off-grid", 1.233, 1.242}};
  clip.morph_weights[2] = Matrix<S>::Random(14, 2);
  DynamicsBakeOptions options;
  options.driven_joints = {1};
  options.inherit_initial_velocity = false;
  auto baked = bake_dynamics(clip, options);
  check(baked.steps.size() == clip.frames() - 1 && baked.motion.interval == clip.interval &&
            baked.motion.start == clip.start &&
            baked.motion.morph_weights.at(2) == clip.morph_weights.at(2) &&
            baked.motion.events.size() == 1 && baked.motion.events[0].name == "off-grid" &&
            baked.motion.events[0].begin == 1.233 && baked.motion.events[0].end == 1.242,
        "Bake preserves the source clock, events and morph samples");
  for (std::size_t f = 0; f < clip.frames(); ++f) {
    const auto t = clip.start + f * clip.interval;
    const auto source = sample(clip, t), output = sample(baked.motion, t);
    check((joint_positions(output)[1] - joint_positions(source)[1]).norm() < S(2e-5) &&
              forward_rotations(output)[1].angularDistance(forward_rotations(source)[1]) < S(2e-5),
          "Driven child retains its world targets under a simulated parent");
  }
  check((baked.motion.frame(13)[0].translation - clip.frame(13)[0].translation).norm() > S(.01),
        "Undriven parent responds independently during bake");
}
} // namespace
int main() {
  try {
    particles();
    mesh_contacts();
    cloth();
    articulation<float>();
    articulation<double>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
