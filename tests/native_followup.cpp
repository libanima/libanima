// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/dynamics.h>
#include <anima/registration.h>
#include <anima/render.h>
#include <iostream>
using namespace anima;
using V = Eigen::Vector3d;
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
static void registration() {
  Matrix<double> a(4, 3);
  a << 0, 0, 0, 1, 0, 0, 0, 2, 0, .3, .5, 1;
  Transform t;
  t.translation = {.4, 1.2, -.9};
  t.rotation = Quat<double>(Eigen::AngleAxisd(1.1, V(1, 2, 3).normalized()));
  Matrix<double> b =
      (a * t.rotation.toRotationMatrix().transpose()).rowwise() + t.translation.transpose();
  auto fit = register_points(a, b, RegistrationSpace::Rigid3D);
  check(fit.rms < 1e-12 && fit.rotation_determined && fit.transform.matrix().isApprox(t.matrix()),
        "Rigid landmark alignment");
  check(register_planar(a, b).rms > .1, "Tilt and height distinguish default planar registration");
  auto fixture = examples::locomotion("trex", 0, .5, 30);
  auto original = crop(fixture.motion, 0, 8), placed = original;
  for (size_t f = 0; f < placed.frames(); ++f)
    for (size_t j = 0; j < placed.skeleton->size(); ++j)
      if (placed.skeleton->joints()[j].parent < 0)
        placed.frame(f)[j] = compose_rigid(t, original.frame(f)[j]);
  RegistrationOptions ro;
  ro.space = RegistrationSpace::Rigid3D;
  auto curve = register_motion(original, placed, ro);
  for (size_t f = 0; f < placed.frames(); ++f) {
    double time = f * placed.interval;
    auto x = joint_positions(sample_registered(original, curve, time)),
         y = joint_positions(sample(placed, time));
    for (size_t j = 0; j < x.size(); ++j)
      check((x[j] - y[j]).norm() < 1e-7, "Registered skeleton differs from transformed motion");
  }
  MotionGraphOptions go;
  go.space = ro.space;
  go.window = 3;
  go.max_rms = 1e-8;
  go.index_window_heights = true;
  auto graph = build_motion_graph<double>({original, placed}, go);
  bool transfer = false;
  for (const auto &edge : graph.edges)
    if (edge.transition && graph.nodes[edge.from].clip != graph.nodes[edge.to].clip) {
      check(edge.rms < 1e-8, "Unregistered graph edge");
      transfer = true;
    }
  check(transfer, "Rigid graph incorrectly pruned vertical or tilted transition");
}
static void cloth() {
  Matrix<double> v(6, 3);
  v << -1, 0, -1, 0, 0, 1, 1, 0, -1, -.2, .08, -.2, 0, .08, .2, .2, .08, -.2;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(2, 3);
  faces << 0, 1, 2, 3, 4, 5;
  ClothDynamicsOptions mat;
  mat.radius = .005;
  auto model = make_cloth_dynamics(v, faces, mat);
  auto state = rest_dynamics(model);
  std::vector<DynamicsPin> pins;
  for (int j = 0; j < 3; ++j)
    pins.push_back({size_t(j), v.row(j)});
  state.velocities.bottomRows(3).col(1).setConstant(-6);
  DynamicsOptions o;
  o.substeps = 1;
  o.iterations = 14;
  o.gravity.setZero();
  auto free = state;
  o.self_collision = false;
  step_dynamics(model, free, .04, o, pins);
  check(free.positions(4, 1) < -.1, "Control mesh must cross the other sheet");
  o.self_collision = true;
  auto report = step_dynamics(model, state, .04, o, pins);
  check(state.positions.bottomRows(3).col(1).minCoeff() >= .00999 &&
            report.self_contact_projections > 0 && report.max_self_penetration < 1e-5 &&
            state.positions.topRows(3).isApprox(v.topRows(3)),
        "Swept cloth contact or pins");
  std::cout << "cloth thickness " << state.positions.bottomRows(3).col(1).minCoeff()
            << " m, residual " << report.max_self_penetration << " m\n";
  // Long thin triangles meet along the interiors of two edges. No vertex is over
  // the other face, so vertex/face contacts alone cannot stop the crossing.
  Matrix<double> crossed(6, 3);
  crossed << -1, 0, -.02, 1, 0, -.02, 0, 0, .02, -.02, .08, -1, -.02, .08, 1, .02, .08, .5;
  auto edges = make_cloth_dynamics(crossed, faces, mat);
  auto moving = rest_dynamics(edges);
  moving.velocities.bottomRows(3).col(1).setConstant(-6.);
  for (int k = 0; k < 3; ++k)
    pins[k].target = crossed.row(k);
  auto crossing = step_dynamics(edges, moving, .04, o, pins);
  check(crossing.self_contact_projections > 0 && moving.positions.bottomRows(3).col(1).mean() > 0 &&
            crossing.max_self_penetration < .001,
        "Crossed cloth edges passed through one another");
  for (int k = 0; k < 3; ++k)
    pins[k].target = v.row(k);
  auto collision = free;
  collision.positions = v;
  collision.positions.bottomRows(3).col(1).setConstant(.002);
  auto old = collision;
  o.max_self_collision_pairs = 0;
  try {
    step_dynamics(model, collision, .01, o, pins);
    throw std::runtime_error("Missing contact budget rejection");
  } catch (const std::length_error &) {
    check(collision.positions == old.positions && collision.time == old.time,
          "Failed step changed cloth");
  }
}
static void balance() {
  BalanceOptions o;
  BalanceState body;
  body.center = {0, 1, 0};
  std::vector<BalanceSupport> feet = {{{-.15, 0, 0}, V::UnitY()}, {{.15, 0, 0}, V::UnitY()}};
  auto start = body;
  V gravity(0, -9.81, 0);
  for (int i = 0; i < 100; ++i) {
    auto r = step_balance(body, feet, start.center, V::Zero(), gravity, 10, .01, o);
    check((r.resultant + o.mass * gravity).norm() < 1e-7 && r.torque.norm() < 1e-7,
          "Static force and moment balance");
    check((body.center - start.center).norm() < 1e-8, "Standing drifts");
  }
  o.normal_force_limit = 130.;
  auto push = step_balance(body, feet, {5, 1, 0}, V::Zero(), gravity, 10, .01, o);
  for (auto f : push.forces)
    check(f.y() >= 0 && f.y() <= 130.000001 &&
              std::hypot(f.x(), f.z()) <= o.friction * f.y() + 1e-8,
          "Friction cone or force cap violated");
  check(push.force_error > 1, "Unreachable request must report force residual");
  body = start;
  auto flight = step_balance(body, {}, start.center, V::Zero(), gravity, 10, .1, o);
  check(flight.forces.empty() && (body.center - start.center - .005 * gravity).norm() < 1e-12,
        "Flight must be ballistic");
  for (bool four : {true, false}) {
    auto fixture = examples::locomotion(four ? "quadruped" : "trex", 0, 1, 30);
    auto rig = setup_gait(sample(fixture.motion, 0), fixture.feet);
    for (int type = 0; type < (four ? 3 : 2); ++type) {
      auto pattern = four ? quadruped_gait(QuadrupedGait(type)) : biped_gait(BipedGait(type));
      GaitOptions timing;
      timing.period = .85;
      timing.speed = type == 0 ? .25 : .65;
      timing.foot_lift = .1;
      BalanceOptions options;
      const auto gait = generate_balanced_gait(rig, pattern, 8., 30., timing, options);
      check(gait.motion.frames() == 241 && gait.states.size() == 241 && gait.steps.size() == 960 &&
                !gait.motion.events.empty(),
            "Gait clock or events");
      double worst_foot = 0;
      std::set<size_t> counts;
      for (size_t k = 0; k < gait.states.size(); ++k) {
        auto pose = joint_positions(sample(gait.motion, k / 30.));
        auto wanted = sample_gait(rig, pattern, k / 30., timing);
        for (size_t j = 0; j < rig.limbs.size(); ++j)
          worst_foot =
              std::max(worst_foot, (pose[rig.limbs[j].chain[2]] - wanted.foot_targets[j]).norm());
        if (k == 0)
          continue;
        // Fifty-one frames span exactly two cycles at this cadence.
        if (k >= 51) {
          const auto &a = gait.states[k - 51], &b = gait.states[k];
          check((b.center - a.center - 1.7 * timing.speed * rig.forward).norm() < 1e-9 &&
                    a.velocity.isApprox(b.velocity, 1e-8) &&
                    a.orientation.angularDistance(b.orientation) < 1e-8 &&
                    (a.angular_momentum - b.angular_momentum).norm() < 1e-7,
                "Drift across strides");
        }
        V impulse = V::Zero(), angular_impulse = V::Zero();
        for (size_t n = (k - 1) * 4; n < k * 4; ++n) {
          const auto &s = gait.steps[n];
          counts.insert(s.forces.size());
          check(s.forces.size() == s.support_indices.size() && s.force_error < 1e-7,
                "Force readback");
          for (const auto &f : s.forces)
            check(f.y() >= 0 && std::hypot(f.x(), f.z()) <= options.friction * f.y() + 1e-8,
                  "Gait friction");
          impulse += s.resultant / 120.;
          angular_impulse += s.torque / 120.;
        }
        const auto &a = gait.states[k - 1], &b = gait.states[k];
        check((options.mass * (b.velocity - a.velocity - gravity / 30.) - impulse).norm() < 1e-7 &&
                  (b.angular_momentum - a.angular_momentum - angular_impulse).norm() < 1e-7,
              "Momentum balance");
      }
      check(counts.size() > 1 && (type == 0 || counts.count(0)), "Stance and flight");
      check(worst_foot < .001 && gait.max_center_error < .001, "Articulated gait or planted feet");
      std::cout << (four ? "quadruped " : "biped ") << type << " center " << gait.max_center_error
                << " m, foot " << worst_foot << " m\n";
      if (type == 0 && four) {
        auto limited = options;
        limited.normal_force_limit = 1;
        bool rejected = false;
        try {
          generate_balanced_gait(rig, pattern, 1., 30., timing, limited);
        } catch (const std::domain_error &) {
          rejected = true;
        }
        check(rejected, "Unsupportable load accepted");
      }
    }
  }
}
int main() {
  try {
    registration();
    cloth();
    balance();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
