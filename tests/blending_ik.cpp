// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <cmath>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const char *message) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  check(caught, message);
}
template <class S> PoseT<S> chain(int n = 3, S last_length = 1) {
  std::vector<JointT<S>> joints(n);
  for (int j = 0; j < n; ++j) {
    joints[j].name = "joint" + std::to_string(j);
    joints[j].parent = j - 1;
    if (j)
      joints[j].rest.translation = Vec3<S>(j == n - 1 ? last_length : S(1), 0, 0);
  }
  return rest_pose(std::make_shared<const SkeletonT<S>>(joints));
}
template <class S> SampledMotionT<S> clip(const PoseT<S> &p) {
  SampledMotionT<S> m;
  m.skeleton = p.skeleton;
  m.start = 2;
  m.interval = .25;
  for (int f = 0; f < 5; ++f)
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  for (auto &entry : p.morph_weights) {
    m.morph_weights[entry.first].resize(5, entry.second.size());
    for (int f = 0; f < 5; ++f)
      for (size_t k = 0; k < entry.second.size(); ++k)
        m.morph_weights[entry.first](f, k) = entry.second[k];
  }
  return m;
}
template <class S> Vec3<S> tip(const PoseT<S> &p, int j = 2) {
  return forward_kinematics(p)[j].template block<3, 1>(0, 3);
}
template <class S> PoseT<S> advance(PoseT<S> p, const PoseVelocityT<S> &v, double dt) {
  for (size_t j = 0; j < p.local.size(); ++j) {
    p.local[j].translation += S(dt) * v.translation[j];
    p.local[j].scale += S(dt) * v.scale[j];
    p.local[j].rotation =
        normalized<S>(rotation_exp<S>(S(dt) * v.rotation[j]) * p.local[j].rotation);
  }
  for (auto &x : p.morph_weights)
    for (size_t k = 0; k < x.second.size(); ++k)
      x.second[k] += S(dt) * v.morph.at(x.first)[k];
  return p;
}
template <class S> void run_blending() {
  const S eps = std::is_same<S, float>::value ? S(5e-5) : S(1e-9);
  auto a = chain<S>(), b = a, c = a;
  a.morph_weights[0] = {S(.2)};
  b.morph_weights[0] = {S(.6)};
  c.morph_weights[0] = {S(1)};
  b.local[0].translation.x() = 2;
  c.local[0].translation.x() = 4;
  b.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.8)));
  auto mean = weighted_blend<S>({a, b, c}, {1, 2, 1});
  check(std::abs(mean.local[0].translation.x() - 2) < eps, "normalized three-way translation");
  check(std::abs(mean.morph_weights[0][0] - S(.6)) < eps, "normalized morph mean");
  auto neg = b;
  neg.local[1].rotation.coeffs() *= -1;
  check(angular_distance(weighted_blend<S>({b, neg}, {1, 1}).local[1].rotation,
                         b.local[1].rotation) < eps,
        "weighted rotation quaternion sign invariance");
  auto masked = weighted_blend<S>({a, b}, {1, 1}, {{0, 0, 1}, {1, 0, 0}});
  check(masked.local[0].translation.isApprox(b.local[0].translation, eps),
        "per-joint weight normalization");
  check(angular_distance(masked.local[1].rotation, a.local[1].rotation) < eps,
        "zero-mask first-pose fallback");
  rejects([&] { weighted_blend<S>({a, b}, {0, 0}); }, "zero total weight rejected");
  rejects([&] { weighted_blend<S>({a, b}, {1, -1}); }, "negative weight rejected");
  auto bad = a;
  bad.morph_weights.clear();
  rejects([&] { weighted_blend<S>({a, bad}, {1, 0}); }, "zero-weight input still validates layout");
  auto added = additive_blend(a, b, a, S(.5));
  check(std::abs(added.local[0].translation.x() - 1) < eps, "additive translation");
  check(angular_distance(added.local[1].rotation, rotation_exp<S>(Vec3<S>(0, 0, S(.4)))) < eps,
        "reference-relative additive rotation");
  check(std::abs(added.morph_weights[0][0] - S(.4)) < eps, "additive morph");
  auto undo = additive_blend(added, b, a, S(-.5));
  check(undo.local[0].translation.norm() < eps &&
            angular_distance(undo.local[1].rotation, a.local[1].rotation) < eps,
        "negative additive strength reverses delta");
  PoseLayerT<S> layer;
  layer.pose = b;
  layer.weight = S(.25);
  PoseLayerT<S> add;
  add.pose = c;
  add.mode = LayerMode::Additive;
  add.weight = S(.5);
  add.reference = a;
  auto layered = layered_blend<S>(a, {layer, add});
  check(std::abs(layered.local[0].translation.x() - S(2.5)) < eps,
        "ordered override and additive layers");
  add.reference.reset();
  rejects([&] { layered_blend<S>(a, {add}); }, "additive layer requires explicit reference");
  auto ma = clip(a), mb = clip(b);
  ma.events = {{"A", 2.25, 2.25}};
  mb.events = {{"B", 2.75, 2.75}};
  auto merged = weighted_blend<S>({ma, mb}, {1, 0}, {TrackSelection::Merge});
  check(merged.events.size() == 2, "event merge is explicit regardless of zero weight");
  check(weighted_blend<S>({ma, mb}, {1, 1}, {TrackSelection::Drop}).events.empty(), "drop events");
  check(weighted_blend<S>({ma, mb}, {1, 1}, {TrackSelection::Source, 1}).events[0].name == "B",
        "source events");
  rejects([&] { weighted_blend<S>({ma, mb}, {1, 1}, {TrackSelection::Source, 2}); },
          "event source range");
  auto fade = crossfade(ma, mb, EventPolicy::Merge, TransitionCurve::Smootherstep);
  check(fade.frame(0)[0].translation.norm() < eps &&
            std::abs(fade.frame(4)[0].translation.x() - 2) < eps,
        "crossfade exact endpoints");
  check(std::abs(fade.frame(2)[0].translation.x() - 1) < eps && fade.events.size() == 2,
        "crossfade midpoint");
  auto additive_motion = additive_blend(ma, mb, a, S(.5), EventPolicy::First);
  check(additive_motion.events.size() == 1 &&
            std::abs(additive_motion.frame(2)[0].translation.x() - 1) < eps,
        "sampled additive blend");
  ma.events = {{"phase", 2.25, 2.25}};
  mb.events = {{"phase", 2.75, 2.75}};
  auto synced = synchronize_phase<S>({ma, mb}, 0, {"phase"}, 4);
  check(synced.motions[0].frames() == 5 &&
            std::abs(synced.motions[1].events[0].begin - 2.25) < 1e-10,
        "phase event and grid synchronization");
  ConstraintSetT<S> ca;
  ca.skeleton = a.skeleton;
  ca.start = 2;
  ca.end = 3;
  IKTargetT<S> t;
  t.joint = 2;
  t.position = Vec3<S>(1, 1, 0);
  ca.targets = {{2.25, 2.75, t}};
  auto cb = ca;
  cb.targets[0].target.position = Vec3<S>(1, 0, 0);
  auto combined = combine_constraints<S>({ca, cb}, {TrackSelection::Merge});
  check(combined.constraints.targets.size() == 2 && combined.conflicts.size() == 1 &&
            std::abs(combined.conflicts[0].position_error - 1) < eps,
        "merged conflicting anchors reported");
  check(combine_constraints<S>({ca, cb}, {TrackSelection::Source, 0}).conflicts.empty(),
        "selected constraints");
  check(combine_constraints<S>({ca, cb}, {TrackSelection::Drop}).constraints.targets.empty(),
        "dropped constraints");
  JointLimit l;
  l.joint = 1;
  l.max_swing = .8;
  ca.limits = {l};
  l.max_swing = .5;
  cb.limits = {l};
  check(combine_constraints<S>({ca, cb}, {TrackSelection::Merge}).constraints.limits[0].max_swing ==
            .5,
        "joint limits intersect");
  cb.limits[0].axis = Eigen::Vector3d::UnitZ();
  rejects([&] { combine_constraints<S>({ca, cb}, {TrackSelection::Merge}); },
          "incompatible limit frames rejected");
  auto mapped = time_warp(ca, synced.mappings[1]);
  check(std::abs(mapped.targets[0].end - 2.25) < 1e-10, "phase map reusable on constraints");
  auto ra = extract_root_motion(ma, 0).root, rb = extract_root_motion(mb, 0).root;
  auto root = blend_root_motion<S>({ra, rb}, {1, 1});
  check(std::abs(root.transforms[0].translation.x() - 1) < eps, "root translation blend");
  rb.transforms[0].scale.x() = 2;
  rejects([&] { blend_root_motion<S>({ra, rb}, {1, 1}); }, "root blending rejects nonrigid track");
  rb = ra;
  ra.interval = 1e-10;
  rb.interval = -1e-10;
  rejects([&] { blend_root_motion<S>({ra, rb}, {1, 1}); },
          "root blending rejects negative interval");
  auto one = blend_space_1d<S>({a, b, c}, {-1, 0, 2}, 1);
  check(std::abs(one.local[0].translation.x() - 3) < eps, "1D blend space interpolation");
  auto two = blend_space_2d<S>({a, b, c}, {{0, 0}, {1, 0}, {0, 1}}, {{0, 1, 2}}, {.25, .25});
  check(std::abs(two.local[0].translation.x() - S(1.5)) < eps, "2D blend space interpolation");

  // Noncommuting orientations and moving destination test the SO(3) velocity correction.
  a.local[0].rotation = rotation_exp<S>(Vec3<S>(S(.4), S(-.6), S(.3)));
  b.local[0].rotation = rotation_exp<S>(Vec3<S>(S(-.3), S(.2), S(.5)));
  a.local[0].scale = Vec3<S>(S(1.2), S(.8), S(1.1));
  auto av = zero_velocity(a), bv = zero_velocity(b);
  av.translation[0] = Vec3<S>(S(.3), S(.2), S(-.1));
  bv.translation[0] = Vec3<S>(S(-.2), S(.1), S(.3));
  av.rotation[0] = Vec3<S>(S(.7), S(.2), S(-.4));
  bv.rotation[0] = Vec3<S>(S(-.2), S(.6), S(.4));
  av.scale[0] = Vec3<S>(S(.1), S(-.2), S(.05));
  bv.scale[0] = Vec3<S>(S(-.1), S(.1), S(.03));
  av.morph[0][0] = S(.2);
  bv.morph[0][0] = S(-.1);
  auto state = begin_inertialization(a, av, b, bv, .8);
  auto start = inertialize(state, b, 0);
  check(start.local[0].matrix().isApprox(a.local[0].matrix(), eps),
        "inertial start preserves source TRS");
  check(std::abs(start.morph_weights[0][0] - a.morph_weights[0][0]) < eps, "inertial start morph");
  const double h = std::is_same<S, float>::value ? 2e-4 : 1e-6;
  auto later = inertialize(state, advance(b, bv, h), h);
  auto measured = pose_velocity(start, later, h);
  const S vel_eps = std::is_same<S, float>::value ? S(.004) : S(5e-6);
  check((measured.translation[0] - av.translation[0]).norm() < vel_eps,
        "inertial initial translation velocity");
  check((measured.rotation[0] - av.rotation[0]).norm() < vel_eps,
        "inertial initial noncommuting angular velocity");
  check((measured.scale[0] - av.scale[0]).norm() < vel_eps, "inertial initial scale velocity");
  check(std::abs(measured.morph[0][0] - av.morph[0][0]) < vel_eps,
        "inertial initial morph velocity");
  auto end = inertialize(state, advance(b, bv, .8), .8);
  check(end.local[0].matrix().isApprox(advance(b, bv, .8).local[0].matrix(), eps),
        "inertial exact destination endpoint");
  auto before = inertialize(state, advance(b, bv, .8 - h), .8 - h);
  measured = pose_velocity(before, end, h);
  check((measured.rotation[0] - bv.rotation[0]).norm() < vel_eps,
        "inertial ending angular velocity");
  check((measured.translation[0] - bv.translation[0]).norm() < vel_eps,
        "inertial ending translation velocity");
  auto midpoint = inertialize(state, advance(b, bv, .3), .3);
  check(inertialize(state, advance(b, bv, .3), .3)
            .local[0]
            .matrix()
            .isApprox(midpoint.local[0].matrix(), eps),
        "inertial seeking deterministic");
  auto captured = pose_velocity(inertialize(state, advance(b, bv, .3 - h), .3 - h), midpoint, h);
  auto next = begin_inertialization(midpoint, captured, c, zero_velocity(c), .5);
  check(inertialize(next, c, 0).local[0].matrix().isApprox(midpoint.local[0].matrix(), eps),
        "inertial retrigger continuity");
  auto simple = chain<S>(1), goal = simple;
  auto sv = zero_velocity(simple), tv = sv;
  simple.local[0].translation.x() = 1;
  sv.translation[0].x() = -20;
  InertializationOptions limited;
  limited.limit_overshoot = true;
  auto bounded = begin_inertialization(simple, sv, goal, tv, .8, limited);
  check(bounded.shortened_channels == 1, "fast toward-target velocity shortens duration");
  S last = 1;
  for (int f = 0; f <= 800; ++f) {
    S value = inertialize(bounded, goal, f * .001).local[0].translation.x();
    check(value >= -eps && value <= last + eps, "limited scalar offset never crosses its target");
    last = value;
  }
  sv.translation[0].x() = 2;
  bounded = begin_inertialization(simple, sv, goal, tv, .8, limited);
  check(bounded.clamped_velocity_channels == 1 && bounded.velocity.translation[0].x() == 0,
        "incompatible outward velocity is reported and clamped");
  check(
      inertialize(bounded, goal, 0).local[0].translation.isApprox(simple.local[0].translation, eps),
      "limiting retains the source position");
  // Reanchoring the destination avoids the catch-up speed surge for a root.
  simple.local[0].translation.setZero();
  goal = simple;
  sv.translation[0].x() = S(.3);
  tv.translation[0].x() = S(.6);
  goal.local[0].translation.x() = S(-.03);
  bounded = begin_inertialization(simple, sv, goal, tv, .2, limited);
  auto previous = inertialize(bounded, goal, 0);
  for (int f = 1; f <= 240; ++f) {
    auto next = inertialize(bounded, advance(goal, tv, f / 600.), f / 600.);
    S speed = (next.local[0].translation.x() - previous.local[0].translation.x()) * S(600);
    check(speed >= S(.3) - S(.001) && speed <= S(.6) + S(.001),
          "reanchored root speed stays between endpoint speeds");
    previous = next;
  }
  rejects([&] { inertialize(state, b, -.1); }, "inertial negative elapsed rejected");
  rejects([&] { begin_inertialization(a, av, b, bv, 0); }, "inertial zero duration rejected");
  av.rotation.clear();
  rejects([&] { begin_inertialization(a, av, b, bv, 1); }, "inertial velocity layout rejected");
  a.local[0].translation.x() = std::numeric_limits<S>::max();
  b.local[0].translation.x() = -std::numeric_limits<S>::max();
  rejects([&] { begin_inertialization(a, zero_velocity(a), b, zero_velocity(b), 1); },
          "inertial offset overflow rejected at construction");
}
template <class S> void run_ik() {
  const S eps = std::is_same<S, float>::value ? S(3e-5) : S(1e-9);
  auto p = chain<S>();
  IKTargetT<S> t;
  t.joint = 2;
  t.position = Vec3<S>(1, 1, 0);
  for (auto method :
       {IKMethod::DampedLeastSquares, IKMethod::CCD, IKMethod::FABRIK, IKMethod::TwoBone}) {
    IKOptions o;
    o.method = method;
    o.max_iterations = 400;
    o.position_tolerance = 2e-4;
    if (method != IKMethod::DampedLeastSquares)
      o.chain = {0, 1, 2};
    for (Vec3<S> goal : {Vec3<S>(1, 1, 0), Vec3<S>(S(.4), S(-.7), S(.6)), Vec3<S>(S(1.2), 0, 0)}) {
      t.position = goal;
      auto r = solve_ik<S>(p, {t}, o);
      // With a perfectly straight chain, DLS has no first-order direction for
      // axial shortening and CCD has zero angular updates. Report this stall.
      if (goal.y() == 0 && goal.z() == 0 &&
          (method == IKMethod::DampedLeastSquares || method == IKMethod::CCD)) {
        check(r.status == SolverStatus::Stalled && r.position_residuals[0] > S(.7),
              "straight axial singularity reported as stalled");
        continue;
      }
      if (r.status != SolverStatus::Converged)
        std::cerr << "method=" << int(method) << " target=" << goal.transpose()
                  << " residual=" << r.position_residuals[0] << '\n';
      check(r.status == SolverStatus::Converged, "reachable target converges");
      check((tip(r.pose) - goal).norm() < S(o.position_tolerance), "target geometric residual");
      for (size_t j = 0; j < p.local.size(); ++j)
        check(r.pose.local[j].translation.isApprox(p.local[j].translation, eps),
              "IK preserves local translations");
    }
    t.position = Vec3<S>(1, 1, 0);
    t.orientation = rotation_exp<S>(Vec3<S>(S(.5), S(.3), S(-.4)));
    auto oriented = solve_ik<S>(p, {t}, o);
    check(oriented.status == SolverStatus::Converged &&
              oriented.orientation_residuals[0] < S(o.orientation_tolerance),
          "position and orientation target");
    t.orientation.reset();
    t.position = Vec3<S>(4, 0, 0);
    auto far = solve_ik<S>(p, {t}, o);
    check(far.status != SolverStatus::Converged && far.position_residuals[0] >= S(1.999),
          "unreachable target reports nonconvergence");
    o.max_iterations = 0;
    t.position = Vec3<S>(1, 1, 0);
    auto zero = solve_ik<S>(p, {t}, o);
    check(zero.iterations == 0 && (tip(zero.pose) - tip(p)).norm() < eps,
          "zero iteration leaves initial pose");
    JointLimit lock;
    lock.joint = 0;
    lock.max_swing = 0;
    lock.min_twist = lock.max_twist = 0;
    o.limits = {lock};
    lock.joint = 1;
    o.limits.push_back(lock);
    o.max_iterations = 100;
    auto limited = solve_ik<S>(p, {t}, o);
    check(limited.status != SolverStatus::Converged && limited.limit_residuals.size() == 2 &&
              limited.limit_residuals[0] < eps && limited.limit_residuals[1] < eps,
          "limits enforced with infeasible target");
  }
  IKOptions o;
  o.method = IKMethod::TwoBone;
  o.chain = {0, 1, 2};
  o.pole_target = Eigen::Vector3d(0, 0, 2);
  t.position = Vec3<S>(1, 1, 0);
  auto plus = solve_ik<S>(p, {t}, o);
  o.pole_target = Eigen::Vector3d(0, 0, -2);
  auto minus = solve_ik<S>(p, {t}, o);
  check(tip(plus.pose, 1).z() > S(.6) && tip(minus.pose, 1).z() < S(-.6),
        "analytic pole controls elbow side");
  auto moved = p;
  moved.local[0].translation = Vec3<S>(2, 3, 4);
  moved.local[0].rotation = rotation_exp<S>(Vec3<S>(S(.4), S(.6), S(-.3)));
  t.position = Vec3<S>(3, 4, 4);
  check(solve_ik<S>(moved, {t}, o).position_residuals[0] < eps * S(10),
        "analytic translated rotated root");
  auto unequal = chain<S>(3, S(.5));
  t.position = Vec3<S>(S(.1), 0, 0);
  o.pole_target.reset();
  auto inner = solve_ik<S>(unequal, {t}, o);
  check(std::abs(inner.position_residuals[0] - S(.4)) < eps * S(10),
        "analytic inner reach projection");
  t.position = Vec3<S>::Zero();
  check(solve_ik<S>(p, {t}, o).position_residuals[0] < eps * S(10), "equal bones reach root");
  for (auto method : {IKMethod::CCD, IKMethod::FABRIK}) {
    o = {};
    o.method = method;
    o.chain = {0, 1, 2, 3, 4};
    o.max_iterations = 500;
    auto longchain = chain<S>(5);
    t.joint = 4;
    t.position = Vec3<S>(S(1.7), S(.4), S(.8));
    check(solve_ik<S>(longchain, {t}, o).status == SolverStatus::Converged, "long chain target");
  }
  o = {};
  o.joint_weights = {0, 1, 1};
  t.joint = 2;
  t.position = Vec3<S>(1, 1, 0);
  auto locked = solve_ik<S>(p, {t}, o);
  check(locked.status == SolverStatus::Converged &&
            angular_distance(locked.pose.local[0].rotation, p.local[0].rotation) < eps,
        "DLS zero mobility locks joint");
  auto reference = p;
  reference.local[2].rotation = rotation_exp<S>(Vec3<S>(S(.3), S(.2), S(.1)));
  o = {};
  set_reference_pose(o, reference, .01);
  auto preferred = solve_ik<S>(p, {t}, o);
  check(angular_distance(preferred.pose.local[2].rotation, reference.local[2].rotation) < S(.001),
        "DLS preference controls unconstrained tip orientation");
  check(std::isfinite(preferred.reference_residual) && std::isfinite(preferred.objective),
        "preference diagnostics finite");
  IKStateT<S> state;
  o = {};
  o.warm_start = true;
  auto first = solve_ik<S>(p, {t}, state, o), second = solve_ik<S>(p, {t}, state, o);
  check(!first.used_warm_start && second.used_warm_start && second.iterations == 0,
        "warm-start reuses converged solution");
  auto changed = p;
  changed.local[0].translation.y() = S(.2);
  changed.morph_weights[0] = {S(.7)};
  o.max_iterations = 0;
  o.active_joints = {1, 2};
  o.joint_weights = {1, 0, 1};
  auto warm = solve_ik<S>(changed, {t}, state, o);
  check(warm.pose.local[0].translation == changed.local[0].translation &&
            warm.pose.morph_weights == changed.morph_weights,
        "warm-start retains current translations and morphs");
  check(angular_distance(warm.pose.local[0].rotation, changed.local[0].rotation) < eps &&
            angular_distance(warm.pose.local[1].rotation, changed.local[1].rotation) < eps,
        "warm-start retains excluded and zero-mobility rotations");
  state.reset();
  check(!solve_ik<S>(p, {t}, state, o).used_warm_start, "state reset clears history");
  state.previous_pose = PoseT<S>{};
  rejects([&] { solve_ik<S>(p, {t}, state, o); }, "invalid warm-start history rejected safely");
  o = {};
  o.method = IKMethod::FABRIK;
  o.chain = {0, 1, 2};
  o.pole_target = Eigen::Vector3d(0, 0, 1);
  rejects([&] { solve_ik<S>(p, {t}, o); }, "unsupported pole rejected");
  o.pole_target.reset();
  o.joint_weights = {1, 1, 1};
  rejects([&] { solve_ik<S>(p, {t}, o); }, "unsupported joint weights rejected");
  o.joint_weights.clear();
  rejects([&] { solve_ik<S>(p, {t, t}, o); }, "unsupported multiple chain targets rejected");
  o.chain = {0, 2, 1};
  rejects([&] { solve_ik<S>(p, {t}, o); }, "invalid chain ordering rejected");
}
int main() {
  try {
    check(blend_weights_1d({0, 1}, -1) == std::vector<double>({1, 0}), "1D lower clamp");
    check(blend_weights_1d({0, 1}, 2) == std::vector<double>({0, 1}), "1D upper clamp");
    check(blend_weights_1d({2}, 9) == std::vector<double>({1}), "single blend knot");
    rejects([] { blend_weights_1d({0, 0}, 0); }, "duplicate knots rejected");
    std::vector<Eigen::Vector2d> scattered{{1, 1}, {0, 0}, {1, 0}, {0, 1}, {.5, .5}, {.5, 0}};
    for (std::size_t i = 0; i < scattered.size(); ++i)
      check(blend_weights_2d(scattered, scattered[i]).weights[i] > .99999,
            "Automatic blend-space sample reproduction");
    check(blend_weights_2d({{1, 0}, {0, 0}, {2, 0}}, {.25, 1}).weights[0] == .25,
          "Collinear blend-space projection");
    auto outside = blend_weights_2d({{0, 0}, {1, 0}, {0, 1}}, {{0, 1, 2}}, {1, 1});
    check(outside.outside && outside.projected.isApprox(Eigen::Vector2d(.5, .5)),
          "2D outside projects to triangle");
    auto edge =
        blend_weights_2d({{0, 0}, {1, 0}, {0, 1}, {1, 1}}, {{0, 1, 2}, {1, 3, 2}}, {.5, .5});
    check(!edge.outside && std::abs(edge.weights[1] - .5) < 1e-12 &&
              std::abs(edge.weights[2] - .5) < 1e-12,
          "2D shared edge consistent");
    rejects([] { blend_weights_2d({{0, 0}, {1, 0}, {2, 0}}, {{0, 1, 2}}, {0, 0}); },
            "degenerate triangle rejected");
    rejects(
        [] {
          blend_weights_2d({{0, 0}, {2, 0}, {0, 2}, {1, 1}}, {{0, 1, 2}, {0, 1, 3}}, {.5, .25});
        },
        "overlapping interpolation rejected");
    check(transition_weight(-1, 1) == 0 && transition_weight(2, 1) == 1, "transition clamping");
    check(ik_capabilities(IKMethod::DampedLeastSquares).multiple_targets &&
              !ik_capabilities(IKMethod::FABRIK).multiple_targets &&
              ik_capabilities(IKMethod::TwoBone).pole,
          "solver capability declarations");
    run_blending<float>();
    run_blending<double>();
    run_ik<float>();
    run_ik<double>();
    std::cout << checks << " blending and IK checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
