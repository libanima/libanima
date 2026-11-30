// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <iostream>
using namespace anima;
void require(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  require(caught, "Invalid input was accepted");
}
template <class S> double difference(const PoseT<S> &a, const PoseT<S> &b) {
  double d = 0;
  for (std::size_t j = 0; j < a.local.size(); ++j)
    d = std::max(d, double((a.local[j].matrix() - b.local[j].matrix()).norm()));
  return d;
}
template <class S> void editing() {
  std::vector<JointT<S>> joints(3);
  joints[0].name = "Root";
  joints[1].name = "Child";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(0, 1, 0);
  joints[2].name = "OtherRoot";
  auto skeleton = std::make_shared<const SkeletonT<S>>(joints);
  SampledMotionT<S> m;
  m.skeleton = skeleton;
  m.start = 2;
  m.interval = .05;
  for (int f = 0; f <= 80; ++f) {
    auto p = rest_pose(skeleton);
    double t = f * .05;
    p.local[0].translation = Vec3<S>(0, 1, S(t));
    p.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.08 * std::sin(8 * t)), Vec3<S>::UnitX()));
    p.local[2].translation = Vec3<S>(2, 1, S(t));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.morph_weights[1] = Matrix<S>::Constant(81, 2, S(.25));
  m.events = {{"marker", 3, 3.4}};
  const double eps = std::is_same<S, float>::value ? 2e-5 : 1e-9;
  RootWarpT<S> w;
  w.begin = 3;
  w.end = 5;
  w.target = sample(m, w.end).local[0];
  w.target.translation += Vec3<S>(.4, 0, .2);
  w.target.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitY()));
  auto warped = warp_root(m, w);
  auto endpoint = sample(warped, w.end);
  require((endpoint.local[0].matrix() - w.target.matrix()).norm() < eps, "Warp misses target");
  require(difference(sample(m, 2.5), sample(warped, 2.5)) < eps, "Warp changed protected prefix");
  require(warped.events[0].begin == 3 && warped.interval == m.interval && warped.start == m.start,
          "Warp changed timeline");
  for (std::size_t f = 0; f < m.frames(); ++f) {
    require((warped.frame(f)[1].matrix() - m.frame(f)[1].matrix()).norm() < eps,
            "Warp changed child local transform");
    require(std::abs((warped.frame(f)[2].translation - warped.frame(f)[0].translation).norm() - 2) <
                eps,
            "Forest roots do not share placement");
  }
  auto after = sample(warped, 5.5);
  require(
      (after.local[0].translation - w.target.translation - w.target.rotation * Vec3<S>(0, 0, .5))
              .norm() < eps,
      "Continuation is not rigid");
  w.end = 4.973;
  w.target.translation = Vec3<S>(.2, 1, 3);
  require((sample_root_warp(m, w.end, w).local[0].translation - w.target.translation).norm() < eps,
          "Off-grid exact sample misses warp target");
  auto keyed_warp = warp_root_clip(m, w, 2);
  require((sample(keyed_warp, w.end).local[0].translation - w.target.translation).norm() < eps,
          "Keyed warp missed authored off-grid endpoint");
  w.rotation = false;
  require(angular_distance(sample_root_warp(m, 5., w).local[0].rotation, Quat<S>::Identity()) < eps,
          "Disabled rotation changed");
  w.begin = w.end;
  rejects([&] { warp_root(m, w); });
  w.begin = 3;
  w.root = 1;
  rejects([&] { warp_root(m, w); });
  w.root = 0;
  w.target.scale.x() = 2;
  rejects([&] { warp_root(m, w); });
  auto a = sample(m, 3.), b = sample(m, 4.37);
  a.local[1].rotation = normalized(
      Quat<S>(a.local[1].rotation * Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()))));
  b.local[1].rotation = normalized(
      Quat<S>(b.local[1].rotation * Quat<S>(Eigen::AngleAxis<S>(S(-.3), Vec3<S>::UnitY()))));
  a.local[0].translation.x() += S(.2);
  b.local[0].translation.x() -= S(.1);
  a.morph_weights[1][0] = S(.8);
  b.morph_weights[1][1] = S(.6);
  std::vector<MotionDeformationKeyT<S>> keys = {{3, a}, {4.37, b}};
  auto edited = deform_motion(m, keys);
  auto authored = to_clip(m);
  auto offgrid = authored.channels[3];
  offgrid.times = {2., 3.011, 3.013, 3.015, 6.};
  offgrid.values = Matrix<S>::Zero(5, 3);
  offgrid.values(2, 0) = S(.017);
  authored.channels[3] = offgrid;
  auto bent = sample(authored, 3.013);
  bent.local[0].translation.z() += S(.2);
  std::vector<MotionDeformationKeyT<S>> keyed_goals{{3.013, bent}};
  auto authored_edit = deform_motion_clip(authored, keyed_goals);
  auto preserved = std::find_if(
      authored_edit.channels.begin(), authored_edit.channels.end(),
      [&](const auto &ch) { return ch.joint == offgrid.joint && ch.property == offgrid.property; });
  require(preserved != authored_edit.channels.end() && preserved->times == offgrid.times &&
              preserved->values == offgrid.values,
          "Unaffected authored channel retains its original keys");
  require(difference(sample(authored_edit, 3.013), bent) < eps,
          "Authored deformation honors between-frame goal");
  auto keyed_edit = deform_motion_clip(m, keys);
  require(difference(sample(keyed_edit, 4.37), b) < eps, "Keyed deformation lost authored pose");
  require(difference(sample_deformed(m, keys, 3.), a) < eps &&
              difference(sample_deformed(m, keys, 4.37), b) < eps,
          "Deformation misses key");
  require(std::abs(sample_deformed(m, keys, 3.).morph_weights[1][0] - .8) < eps,
          "Morph key missed");
  require(difference(sample(edited, 2.), sample(m, 2.)) < eps &&
              difference(sample(edited, 6.), sample(m, 6.)) < eps,
          "Endpoint anchors changed");
  std::vector<S> mask = {0, 1, 0};
  auto masked = deform_motion(m, keys, mask);
  require((masked.frame(20)[0].matrix() - m.frame(20)[0].matrix()).norm() < eps,
          "Mask changed excluded root");
  require(difference(sample_deformed(m, std::vector<MotionDeformationKeyT<S>>{}, 3.),
                     sample(m, 3.)) < eps,
          "Empty deformation is not identity");
  auto bad = keys;
  bad[1].time = bad[0].time;
  rejects([&] { deform_motion(m, bad); });
  bad = keys;
  bad[1].pose.morph_weights.clear();
  rejects([&] { deform_motion(m, bad); });
  rejects([&] { sample_deformed(m, keys, 1.); });
  rejects([&] { deform_motion(m, keys, std::vector<S>{S(-1), S(1), S(1)}); });
  // Detail survives: the deformation adds a correction rather than replacing the source curve.
  auto zero = sample(m, 2.);
  auto end = sample(m, 6.);
  Quat<S> delta(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitZ()));
  zero.local[1].rotation = normalized(Quat<S>(zero.local[1].rotation * delta));
  end.local[1].rotation = normalized(Quat<S>(end.local[1].rotation * delta));
  auto constant = deform_motion(m, std::vector<MotionDeformationKeyT<S>>{{2, zero}, {6, end}});
  for (std::size_t f = 0; f < m.frames(); ++f)
    require(angular_distance(constant.frame(f)[1].rotation,
                             normalized(Quat<S>(m.frame(f)[1].rotation * delta))) < eps,
            "Source rotation detail was erased");
}
template <class S> void authored_clocks() {
  JointT<S> root;
  root.name = "Root";
  MotionClipT<S> source;
  source.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root});
  source.end = 1;
  source.events = {{"plant", .125, .75}, {"accent", .5, .5}};
  AnimationChannelT<S> position;
  position.joint = 0;
  position.property = ChannelProperty::Translation;
  position.interpolation = Interpolation::CubicSpline;
  position.times = {.1, .55, .9};
  position.values = Matrix<S>::Zero(3, 3);
  position.values(1, 1) = 1;
  position.in_tangents = Matrix<S>::Zero(3, 3);
  position.out_tangents = Matrix<S>::Zero(3, 3);
  position.in_tangents(1, 2) = S(.7);
  position.out_tangents(1, 0) = S(-.8);
  AnimationChannelT<S> rotation;
  rotation.joint = 0;
  rotation.property = ChannelProperty::Rotation;
  rotation.interpolation = Interpolation::CubicSpline;
  rotation.times = {0, 1};
  rotation.values = Matrix<S>::Zero(2, 4);
  rotation.values(0, 3) = 1;
  rotation.values.row(1) =
      Quat<S>(Eigen::AngleAxis<S>(S(1.2), Vec3<S>::UnitY())).coeffs().transpose();
  rotation.in_tangents = Matrix<S>::Zero(2, 4);
  rotation.out_tangents = Matrix<S>::Zero(2, 4);
  rotation.out_tangents(0, 0) = S(.35);
  rotation.in_tangents(1, 2) = S(-.49);
  AnimationChannelT<S> step;
  step.joint = 0;
  step.property = ChannelProperty::MorphWeights;
  step.interpolation = Interpolation::Step;
  step.times = {.11, .33, .78};
  step.values.resize(3, 1);
  step.values << 0, 1, S(.25);
  source.morph_defaults = {{0, {S(0)}}};
  source.channels = {position, rotation, step};
  const auto cut = crop(source, .063, .94), reflected = reverse(source);
  const TimeMap map{{0, .2, 1}, {.063, .438, .94}};
  const auto warped = time_warp(source, map);
  auto equal = [&](const auto &out, double t, double reference) {
    auto a = sample(out, t), b = sample(source, reference);
    require(difference(a, b) < 6e-6 &&
                std::abs(a.morph_weights.at(0)[0] - b.morph_weights.at(0)[0]) < 1e-7,
            "Authored cubic/STEP changed after a clock edit");
  };
  for (int n = 0; n <= 206; ++n) {
    const double t = n / 206.;
    equal(cut, .063 + .877 * t, .063 + .877 * t);
    equal(reflected, t, 1 - t);
    equal(warped, t, t < .2 ? .063 + (.438 - .063) * t / .2 : .438 + (.94 - .438) * (t - .2) / .8);
  }
  const double discontinuity = 1 - step.times[1];
  require(sample(reflected, discontinuity).morph_weights.at(0)[0] == 1 &&
              sample(reflected, std::nextafter(discontinuity, 1.)).morph_weights.at(0)[0] == 0,
          "Reflected STEP lost its exact boundary convention");
  require(reflected.events.size() == 2 && reflected.events.back().begin == .5 &&
              cut.events.size() == 2 && warped.events.size() == 2,
          "Clock editing lost markers");
}
int main() {
  try {
    editing<float>();
    editing<double>();
    authored_clocks<float>();
    authored_clocks<double>();
    double drift = 0, residual = 0;
    for (std::string kind : {"humanoid", "quadruped", "trex"}) {
      auto fixture = examples::locomotion(kind, 0, 1, 30);
      auto rig = setup_gait(sample(fixture.motion, 0), fixture.feet);
      auto pattern =
          kind == "quadruped" ? quadruped_gait(QuadrupedGait::Gallop) : biped_gait(BipedGait::Walk);
      ProceduralGaitController controller(rig, pattern);
      std::vector<Pose> poses;
      GaitControllerFrame previous;
      for (int f = 0; f <= 600; ++f) {
        double t = f / 60.;
        GaitControl c;
        c.speed = .25 + .1 * std::sin(t);
        c.period = .9 + .1 * std::sin(.7 * t);
        c.turn_rate = .2 * std::sin(.5 * t);
        c.foot_lift = .08;
        auto result = controller.update(c, f ? 1. / 60 : 0);
        require(result.accepted, "Feasible changing controller rejected");
        auto positions = joint_positions(result.pose);
        for (std::size_t i = 0; i < fixture.feet.size(); ++i) {
          residual = std::max(residual, result.residuals[i]);
          if (f && result.stance[i] && previous.stance[i])
            drift = std::max(drift, (result.foot_targets[i] - previous.foot_targets[i]).norm());
          const double bottom = examples::stick_foot_bottom(result.pose, fixture.feet[i]);
          require(bottom >= -1e-7, "Controlled foot surface crossed floor");
          if (result.stance[i])
            require(std::abs(bottom) < 1e-7, "Controlled planted foot surface left floor");
        }
        for (std::size_t j = 1; j < result.pose.local.size(); ++j)
          require(result.pose.local[j].translation.isApprox(rig.calibration.local[j].translation,
                                                            1e-12),
                  "Controller changed bone lengths");
        poses.push_back(result.pose);
        previous = result;
      }
      // New idle policy starts grounded, settles every airborne foot, and resumes
      // without changing planted anchors or snapping the root.
      ProceduralGaitController planted(rig, pattern, GaitControllerOptions{});
      GaitControl stop;
      stop.speed = 0;
      stop.foot_lift = .08;
      auto idle = planted.update(stop, 0);
      require(idle.accepted && idle.idle &&
                  std::all_of(idle.stance.begin(), idle.stance.end(), [](bool x) { return x; }),
              "planted controller must initialize on all feet");
      auto held = planted.update(stop, 1);
      require(difference(idle.pose, held.pose) < 1e-12, "idle must hold its pose");
      std::vector<Pose> start_stop_poses;
      planted.reset();
      auto last = planted.update(stop, 0);
      double max_step = 0;
      for (int f = 1; f <= 600; ++f) {
        double t = f / 60.;
        stop.speed = t < 2 ? .25 : t < 4 ? 0 : t < 6 ? -.15 : 0;
        auto next = planted.update(stop, 1. / 60);
        require(next.accepted, "stop/start gait target exceeds reach");
        auto world = joint_positions(next.pose), old = joint_positions(last.pose);
        for (size_t j = 0; j < world.size(); ++j)
          max_step = std::max(max_step, (world[j] - old[j]).norm());
        for (size_t i = 0; i < next.stance.size(); ++i) {
          require(examples::stick_foot_bottom(next.pose, fixture.feet[i]) >= -1e-7,
                  "stop/start foot penetrated floor");
          if (next.stance[i] && last.stance[i])
            require((next.foot_targets[i] - last.foot_targets[i]).norm() < 1e-10,
                    "stop/start moved planted anchor");
        }
        if ((t > 3 && t < 4) || t > 7)
          require(next.idle, "stop did not reach planted idle");
        if ((t > 3.1 && t < 4) || t > 7.1)
          require(difference(next.pose, last.pose) < 1e-10, "idle pose drifted");
        start_stop_poses.push_back(next.pose);
        last = next;
      }
      require(max_step < .08, "stop/start pose discontinuity");
      planted.reset();
      planted.update(GaitControl{0, 0, 1, .08}, 0);
      for (int f = 1; f <= 600; ++f) {
        double t = f / 60.;
        stop.speed = t < 2 ? .25 : t < 4 ? 0 : t < 6 ? -.15 : 0;
        require(difference(planted.update(stop, 1. / 60).pose, start_stop_poses[f - 1]) < 1e-12,
                "stop/start replay differs");
      }
      auto checkpoint = controller;
      GaitControl invalid;
      invalid.speed = 1e5;
      double oldtime = controller.time();
      auto failure = controller.update(invalid, .3);
      require(!failure.accepted && controller.time() == oldtime && failure.events.empty(),
              "Failed command changed state or dispatched events");
      GaitControl c;
      c.speed = .3;
      require(difference(controller.update(c, .01).pose, checkpoint.update(c, .01).pose) < 1e-12,
              "Failed update was not atomic");
      controller.reset();
      for (int f = 0; f <= 600; ++f) {
        double t = f / 60.;
        GaitControl c;
        c.speed = .25 + .1 * std::sin(t);
        c.period = .9 + .1 * std::sin(.7 * t);
        c.turn_rate = .2 * std::sin(.5 * t);
        c.foot_lift = .08;
        require(difference(controller.update(c, f ? 1. / 60 : 0).pose, poses[f]) < 1e-12,
                "Reset/replay differs");
      }
      controller.reset();
      auto partitioned = controller;
      c.speed = .25;
      c.turn_rate = .1;
      auto one = controller.update(c, .5);
      GaitControllerFrame many;
      std::size_t crossings = 0;
      for (int i = 0; i < 50; ++i) {
        many = partitioned.update(c, .01);
        crossings += many.events.size();
      }
      require(one.accepted && many.accepted && difference(one.pose, many.pose) < 1e-8,
              "Constant-command integration depends on frame partition");
      require(one.events.size() == crossings, "Support event count depends on frame partition");
      c.speed = -.2;
      controller.reset();
      require(controller.update(c, .5).accepted, "Backward gait rejected");
      if (kind == "humanoid") {
        controller.reset();
        c.speed = .6;
        c.period = 1.1;
        c.turn_rate = .12;
        for (int f = 0; f < 180; ++f) {
          auto fast_turn = controller.update(c, 1. / 60);
          require(fast_turn.accepted, "Fast turning gait rejected");
          for (std::size_t i = 0; i < fixture.feet.size(); ++i) {
            const double bottom = examples::stick_foot_bottom(fast_turn.pose, fixture.feet[i]);
            require(bottom >= -1e-7, "Fast turning foot surface crossed floor");
            if (fast_turn.stance[i])
              require(std::abs(bottom) < 1e-7, "Fast turning planted foot surface left floor");
          }
        }
      }
      c.period = 0;
      rejects([&] { controller.update(c, 0); });
    }
    require(drift < 1e-8 && residual < 1e-7, "Controller stance/reach checks failed");
    // Float operation and a rotated world-up convention use the same controller.
    auto fixture = examples::locomotion("quadruped", 0, 1, 30);
    auto original = sample(fixture.motion, 0);
    std::vector<JointT<float>> joints;
    for (const auto &j : original.skeleton->joints()) {
      JointT<float> next;
      next.name = j.name;
      next.parent = j.parent;
      next.end_site = j.end_site;
      next.rest.translation = j.rest.translation.cast<float>();
      next.rest.rotation = j.rest.rotation.cast<float>();
      next.rest.scale = j.rest.scale.cast<float>();
      joints.push_back(next);
    }
    auto skeleton = std::make_shared<const SkeletonT<float>>(joints);
    auto pose = rest_pose(skeleton);
    for (std::size_t j = 0; j < pose.local.size(); ++j) {
      pose.local[j].translation = original.local[j].translation.cast<float>();
      pose.local[j].rotation = original.local[j].rotation.cast<float>();
    }
    TransformT<float> placement;
    placement.rotation =
        Quat<float>(Eigen::AngleAxisf(float(std::acos(-1.) / 2), Vec3<float>::UnitX()));
    pose = place_pose(pose, placement);
    Vec3<float> forward = placement.rotation * Vec3<float>::UnitZ();
    Vec3<float> up = placement.rotation * Vec3<float>::UnitY();
    auto rig = setup_gait(pose, fixture.feet, {}, 0, forward, up);
    ProceduralGaitControllerT<float> controller(rig, quadruped_gait(QuadrupedGait::Trot));
    GaitControl control;
    control.speed = .25;
    control.turn_rate = .12;
    const auto geometry = stick_geometry(*original.skeleton);
    for (int f = 0; f < 120; ++f) {
      auto frame = controller.update(control, 1. / 60);
      require(frame.accepted, "Float controller with rotated up failed");
      const auto positions = joint_positions(frame.pose);
      for (std::size_t i = 0; i < fixture.feet.size(); ++i) {
        const int foot = fixture.feet[i];
        double bottom = positions[foot].dot(up) - geometry.joint_radii[foot];
        for (std::size_t j = 0; j < positions.size(); ++j)
          if (original.skeleton->joints()[j].parent == foot)
            bottom = std::min(bottom, positions[j].dot(up) - geometry.joint_radii[j]);
        require(bottom >= -2e-5, "Rotated foot surface crossed floor");
        if (frame.stance[i])
          require(std::abs(bottom) < 2e-5, "Rotated planted foot surface left floor");
      }
    }
    ProceduralGaitControllerT<float> planted_float(rig, quadruped_gait(QuadrupedGait::Trot),
                                                   GaitControllerOptions{});
    control.speed = control.turn_rate = 0;
    auto stopped_float = planted_float.update(control, 0);
    require(stopped_float.accepted && stopped_float.idle, "Float idle initialization failed");
    for (int f = 0; f < 360; ++f) {
      control.speed = f < 120 ? .2 : f < 240 ? 0 : -.1;
      auto next = planted_float.update(control, 1. / 60);
      require(next.accepted, "Float planted stop/start failed");
      if (f > 210 && f < 240)
        require(next.idle && difference(next.pose, stopped_float.pose) < 2e-5,
                "Float planted idle drifted");
      for (size_t i = 0; i < next.stance.size(); ++i)
        if (next.stance[i] && stopped_float.stance[i])
          require((next.foot_targets[i] - stopped_float.foot_targets[i]).norm() < 2e-5,
                  "Float stop/start moved a planted anchor");
      stopped_float = next;
    }
    std::cout << "float/double motion edits, masks, morphs, exact keys, replay, checkpoint, "
                 "failure rollback, and frame partition checked; stance drift "
              << drift << " m; IK residual " << residual << " m\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
