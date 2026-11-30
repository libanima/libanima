// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool v, const char *m) {
  ++checks;
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f, const char *m) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  check(caught, m);
}
template <class S> std::shared_ptr<const SkeletonT<S>> rig(S first = 1, S second = 1) {
  std::vector<JointT<S>> j(3);
  for (int k = 0; k < 3; ++k) {
    j[k].name = "joint" + std::to_string(k);
    j[k].parent = k - 1;
  }
  j[1].rest.translation = Vec3<S>(first, 0, 0);
  j[2].rest.translation = Vec3<S>(second, 0, 0);
  return std::make_shared<const SkeletonT<S>>(j);
}
template <class S> SampledMotionT<S> clip(const PoseT<S> &p, int frames = 9) {
  SampledMotionT<S> m;
  m.skeleton = p.skeleton;
  m.interval = .125;
  for (int f = 0; f < frames; ++f)
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  return m;
}
template <class S> Vec3<S> position(const PoseT<S> &p, int j) {
  return forward_kinematics(p)[j].template block<3, 1>(0, 3);
}
template <class S> void run() {
  const S eps = std::is_same_v<S, float> ? S(5e-5) : S(1e-9);
  auto s = rig<S>(), t = rig<S>(S(1.2), S(.7));
  auto pose = rest_pose(s);
  pose.local[0].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.2)));
  pose.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.8)));
  auto map = map_by_name(*s, *t);
  RetargetChain chain{"arm", {0, 1, 2}, {0, 1, 2}};
  auto mapped = map_chains(*s, *t, {chain});
  check(mapped.target_to_source == map.target_to_source,
        "semantic chain maps explicit correspondences");
  check(std::abs(chain_scale(*s, *t, {chain}) - .95) < double(eps), "chain-length scale");
  auto broken = chain;
  broken.source = {0, 2};
  check(!inspect_mapping(*s, *t, map, {broken}).valid(), "unsupported chain report");
  check(!inspect_mapping(*s, *t, map, {chain, chain}).valid(), "duplicate role/tip report");
  auto wrong = map;
  wrong.target_to_source[1] = 0;
  check(!inspect_mapping(*s, *t, wrong).valid(), "duplicate source mapping report");
  std::vector<JointT<S>> longer(4);
  for (int j = 0; j < 4; ++j) {
    longer[j].name = "long" + std::to_string(j);
    longer[j].parent = j - 1;
    if (j)
      longer[j].rest.translation.x() = S(.5);
  }
  auto longrig = std::make_shared<const SkeletonT<S>>(longer);
  auto split = chain;
  split.target = {0, 1, 2, 3};
  auto partial = map_chains(*s, *longrig, {split});
  check(partial.target_to_source == std::vector<int>({0, -1, -1, 2}),
        "unequal chains map endpoints only");
  auto report = inspect_mapping(*s, *longrig, partial, {split});
  check(report.valid() && report.unmapped_target_joints.size() == 2,
        "unmapped joints retained in report");
  ConstrainedRetargetOptions o;
  o.chains = {chain};
  o.transfer.source_root = o.transfer.target_root = 0;
  o.solver.max_iterations = 240;
  o.solver.damping = .01;
  auto base = retarget_pose(pose, t, map, o.transfer);
  auto result = retarget_pose_constrained(pose, t, map, o);
  Vec3<S> expected = S(.95) * position(pose, 2);
  check((position(base.pose, 2) - expected).norm() > S(.1),
        "nonuniform proportions require endpoint correction");
  check(result.status == SolverStatus::Converged &&
            (position(result.pose, 2) - expected).norm() < S(2e-4),
        "proportion-aware endpoint correction");
  for (size_t j = 0; j < t->size(); ++j)
    check(result.pose.local[j].translation.isApprox(t->joints()[j].rest.translation, eps),
          "retarget retains target bone translations");
  auto m = clip(pose);
  m.events = {{"marker", .5, .5}};
  m.morph_weights[2] = Matrix<S>::Constant(m.frames(), 1, S(.4));
  auto offline = retarget_constrained(m, t, map, o);
  check(offline.reports.size() == m.frames() && offline.motion.events.size() == 1,
        "offline retarget timeline/report/event preservation");
  for (size_t f = 0; f < m.frames(); ++f) {
    auto single = retarget_pose_constrained(sample(m, f * m.interval), t, map, o);
    check(offline.motion.frame(f)[1].matrix().isApprox(single.pose.local[1].matrix(), eps * S(10)),
          "offline and frame retarget agree");
    check(std::abs(offline.motion.morph_weights[2](f, 0) - S(.4)) < eps,
          "retarget morph preservation");
  }
  IKTargetT<S> goal;
  goal.joint = 2;
  goal.position = Vec3<S>(S(2.1), 0, 0);
  auto rest = rest_pose(s);
  ConstrainedRetargetOptions pelvis;
  pelvis.translation_joint = 0;
  pelvis.max_translation = .2;
  auto shifted = retarget_pose_constrained(rest, s, map, pelvis, std::vector<IKTargetT<S>>{goal});
  check(shifted.status == SolverStatus::Converged &&
            std::abs(shifted.translation_adjustment.x() - S(.1)) < S(2e-4),
        "explicit root translation resolves axial reach");
  pelvis.max_translation = .03;
  auto bounded = retarget_pose_constrained(rest, s, map, pelvis, std::vector<IKTargetT<S>>{goal});
  check(bounded.status != SolverStatus::Converged &&
            bounded.translation_adjustment.norm() <= S(.03001) &&
            bounded.position_residuals[0] > S(.06),
        "root translation bound and residual");
  // A motion root and a translation correction can lie below a sheared parent.
  std::vector<JointT<S>> scaled_nodes(4);
  for (int j = 0; j < 4; ++j) {
    scaled_nodes[j].name = "scaled" + std::to_string(j);
    scaled_nodes[j].parent = j - 1;
    if (j)
      scaled_nodes[j].rest.translation = Vec3<S>(S(.5), S(.2), S(.1));
  }
  scaled_nodes[0].rest.rotation = rotation_exp<S>(Vec3<S>(0, S(.4), 0));
  scaled_nodes[0].rest.scale = Vec3<S>(S(-1.7), S(.8), S(1.3));
  scaled_nodes[1].rest.rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.35)));
  scaled_nodes[1].rest.scale = Vec3<S>(S(1.2), S(.6), S(1.1));
  auto scaled_rig = std::make_shared<const SkeletonT<S>>(scaled_nodes);
  const auto scaled_rest = rest_pose(scaled_rig);
  auto scaled_pose = scaled_rest;
  scaled_pose.local[1].rotation *= rotation_exp<S>(Vec3<S>(S(.3), S(.2), 0));
  scaled_pose.local[1].scale = Vec3<S>(S(.9), S(.85), S(1.35));
  scaled_pose.local[2].rotation = rotation_exp<S>(Vec3<S>(S(.2), 0, S(.1)));
  const auto scaled_map = map_by_name(*scaled_rig, *scaled_rig);
  ConstrainedRetargetOptions scaled_options;
  scaled_options.chains = {{"scaled limb", {1, 2, 3}, {1, 2, 3}}};
  auto scaled_result =
      retarget_pose_constrained(scaled_pose, scaled_rig, scaled_map, scaled_options);
  const Quat<S> expected_orientation =
      scaled_pose.local[0].rotation * scaled_pose.local[1].rotation *
      scaled_pose.local[2].rotation * scaled_pose.local[3].rotation;
  const Quat<S> actual_orientation =
      scaled_result.pose.local[0].rotation * scaled_result.pose.local[1].rotation *
      scaled_result.pose.local[2].rotation * scaled_result.pose.local[3].rotation;
  check(scaled_result.status == SolverStatus::Converged && scaled_result.targets.size() == 1 &&
            scaled_result.targets[0].orientation &&
            scaled_result.targets[0].orientation->angularDistance(expected_orientation) < eps &&
            actual_orientation.angularDistance(expected_orientation) < eps &&
            (position(scaled_result.pose, 3) - position(scaled_pose, 3)).norm() < eps * S(5) &&
            scaled_result.position_residuals[0] < eps * S(5) &&
            scaled_result.orientation_residuals[0] < eps,
        "Scaled endpoint retarget uses affine positions and nominal orientations");
  for (int j = 0; j < 4; ++j)
    check(scaled_result.pose.local[j].scale.isApprox(scaled_pose.local[j].scale, eps),
          "Constrained retarget retains transferred signed scales");
  ConstrainedRetargetOptions child_translation;
  child_translation.translation_joint = 2;
  child_translation.max_translation = .2;
  child_translation.solver.active_joints = {2};
  const Vec3<S> world_shift(S(.08), S(-.04), S(.03));
  IKTargetT<S> child_goal;
  child_goal.joint = 2;
  child_goal.position = position(scaled_rest, 2) + world_shift;
  child_goal.orientation = scaled_rest.local[0].rotation * scaled_rest.local[1].rotation *
                           rotation_exp<S>(Vec3<S>(S(.1), S(.2), S(-.1)));
  auto child_shifted =
      retarget_pose_constrained(scaled_rest, scaled_rig, scaled_map, child_translation,
                                std::vector<IKTargetT<S>>{child_goal});
  check(child_shifted.status == SolverStatus::Converged &&
            (position(child_shifted.pose, 2) - *child_goal.position).norm() < S(2e-4) &&
            (child_shifted.translation_adjustment - world_shift).norm() < eps * S(10) &&
            child_shifted.position_residuals[0] < S(2e-4) &&
            child_shifted.orientation_residuals[0] < S(2e-4),
        "Child translation correction uses the full affine parent inverse");
  for (int j = 0; j < 4; ++j)
    check(child_shifted.pose.local[j].scale == scaled_rest.local[j].scale,
          "Translated constrained pose preserves signed scales");
  RetargetOptions child_root;
  child_root.source_root = child_root.target_root = 2;
  child_root.root_scale = .7;
  child_root.world_alignment = Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitZ());
  JointLimit parent_limit;
  parent_limit.joint = 1;
  parent_limit.axis = Eigen::Vector3d::UnitX();
  parent_limit.max_swing = 0;
  parent_limit.min_twist = parent_limit.max_twist = .05;
  child_root.limits = {parent_limit};
  scaled_pose.local[2].translation += Vec3<S>(S(.1), S(-.05), S(.02));
  const Vec3<S> expected_root =
      position(scaled_rest, 2) +
      S(child_root.root_scale) * (child_root.world_alignment.cast<S>() *
                                  (position(scaled_pose, 2) - position(scaled_rest, 2)));
  auto root_moved = retarget_pose(scaled_pose, scaled_rig, scaled_map, child_root);
  check((position(root_moved.pose, 2) - expected_root).norm() < eps * S(10),
        "Motion root placement follows parent limit projection under affine scale");
  auto singular_nodes = scaled_nodes;
  singular_nodes[0].rest.scale.x() = 0;
  auto singular_rig = std::make_shared<const SkeletonT<S>>(singular_nodes);
  child_root.scale_mode = RetargetScaleMode::TargetRest;
  rejects([&] { retarget_pose(scaled_pose, singular_rig, scaled_map, child_root); },
          "Motion root below singular parent rejected");
  o.target_policy = RetargetTargetPolicy::OverrideEndEffector;
  goal.position = position(base.pose, 2);
  auto overridden = retarget_pose_constrained(pose, t, map, o, std::vector<IKTargetT<S>>{goal});
  check(overridden.status == SolverStatus::Converged && overridden.targets.size() == 2 &&
            !overridden.targets[0].position && overridden.targets[0].orientation,
        "contact override preserves separate orientation goal");
  o.target_policy = RetargetTargetPolicy::Combine;
  auto combined = retarget_pose_constrained(pose, t, map, o, std::vector<IKTargetT<S>>{goal});
  check(combined.status != SolverStatus::Converged && combined.targets[0].position,
        "combine policy retains conflicting endpoint requests");
  o.target_policy = RetargetTargetPolicy::OverrideEndEffector;
  ContactTrackT<S> observed;
  observed.skeleton = s;
  observed.start = 0;
  observed.end = 1;
  ContactT<S> observed_contact;
  observed_contact.joint = 2;
  observed_contact.begin = 0;
  observed_contact.end = 1;
  observed_contact.position = position(pose, 2);
  observed_contact.orientation = Quat<S>::Identity();
  observed.contacts = {observed_contact};
  RetargetOptions transfer;
  transfer.source_root = transfer.target_root = 0;
  transfer.root_scale = 1.2;
  auto uniform = rig<S>(S(1.2), S(1.2));
  auto anchored = retarget_contacts(observed, uniform, map, transfer);
  check((anchored.contacts.contacts[0].position - S(1.2) * observed_contact.position).norm() <
                eps * S(10) &&
            !anchored.contacts.detection_valid,
        "anchor transfer explicit scale and classification invalidation");
  auto missing = map;
  missing.target_to_source[2] = -1;
  check(retarget_contacts(observed, uniform, missing, transfer).unmapped == std::vector<size_t>{0},
        "unmapped contact index report");
  auto schedule = contact_schedule(observed);
  auto same_options = o;
  same_options.transfer.root_scale = 1;
  same_options.chains = {chain};
  auto planted = retarget_constrained(m, s, map, same_options, &schedule);
  for (const auto &r : planted.reports)
    check(r.status == SolverStatus::Converged, "specified contacts retained in retarget");
  for (const auto &d : planted.contact_diagnostics)
    check(d.position_error < S(2e-4) && d.orientation_error < S(2e-4),
          "retarget contact diagnostics");

  auto moving = contact_schedule(observed);
  auto &a = moving.attachments[0];
  a.fade_in = .25;
  a.fade_out = .25;
  a.reference.times = {0, 1};
  a.reference.transforms.resize(2);
  a.reference.transforms[1].translation = Vec3<S>(S(-.1), S(.05), 0);
  auto mid = sample(a.reference, .5);
  check((mid.translation - Vec3<S>(S(-.05), S(.025), 0)).norm() < eps,
        "moving reference interpolation");
  check(contact_targets(pose, moving, 0).effective.empty() &&
            contact_targets(pose, moving, 1).effective.empty(),
        "smooth contact boundaries omit zero strength");
  auto half = contact_targets(pose, moving, .125);
  check(std::abs(half.strengths[0] - .5) < 1e-10, "smooth activation midpoint");
  check((*half.effective[0].position - (position(pose, 2) + S(.5) * mid.translation * S(.25)))
                .norm() < eps * S(10),
        "fade blends positional target toward attachment");
  auto corrected = correct_contacts(m, moving, o.solver);
  check(corrected.reports.size() == m.frames(), "scheduled reports include inactive frames");
  for (const auto &r : corrected.reports)
    check(r.status == SolverStatus::Converged, "moving frame contact correction");
  for (size_t j = 0; j < pose.local.size(); ++j)
    check(corrected.motion.frame(0)[j].matrix().isApprox(pose.local[j].matrix(), eps),
          "activation begins at original pose");
  auto conflict = moving;
  conflict.attachments.push_back(a);
  conflict.attachments[1].local_target.position = Vec3<S>(0, 0, 0);
  check(contact_targets(pose, conflict, .5).conflicts.size() == 1,
        "overlapping requests report conflict");
  auto bad = moving;
  bad.attachments[0].fade_in = 2;
  rejects([&] { validate(bad); }, "invalid fade interval rejected");
  bad = moving;
  bad.attachments[0].reference.transforms[1].scale.x() = 2;
  rejects([&] { validate(bad); }, "nonrigid attachment frame rejected");
  auto preserved = moving;
  auto &plant = preserved.attachments[0];
  plant.begin = .25;
  plant.end = .75;
  plant.fade_in = plant.fade_out = .15;
  plant.transition = ContactTransition::PreserveContact;
  check(contact_targets(pose, preserved, .1).effective.empty(), "approach begins unchanged");
  check(contact_targets(pose, preserved, .9).effective.empty(), "release ends unchanged");
  for (double t : {std::nextafter(.25, 0.), .25, .3, .5, .7, .75, std::nextafter(.75, 1.)}) {
    auto targets = contact_targets(pose, preserved, t);
    check(targets.strengths.at(0) == 1 &&
              (*targets.requested[0].position - *targets.effective[0].position).norm() < eps,
          "contact interval never blends away from its anchor");
  }
  auto adjacent = preserved;
  auto approach = plant;
  approach.begin = .8;
  approach.end = .9;
  approach.fade_in = .2;
  approach.local_target.position = Vec3<S>(S(.1), S(.2), S(.3));
  adjacent.attachments.push_back(approach);
  auto priority = contact_targets(pose, adjacent, .7);
  check(priority.indices == std::vector<size_t>{0} && priority.strengths[0] == 1,
        "approach must yield to an existing held attachment");
  adjacent.attachments[1].begin = .6;
  check(contact_targets(pose, adjacent, .7).conflicts.size() == 1,
        "conflicting held attachments remain visible");
  auto held = correct_contacts(m, preserved, o.solver);
  for (const auto &d : held.diagnostics)
    if (d.in_contact)
      check(d.position_error < S(2e-4), "moving attachment remains held during declared contact");
  auto faster = retime(preserved, 2);
  for (double t : {.13, .25, .5, .75, .83})
    check(std::abs(contact_strength(plant, t) - contact_strength(faster.attachments[0], t / 2)) <
              1e-10,
          "retiming preserves external contact transition phase");
  // The effective target velocity reaches the moving anchor velocity continuously.
  const double delta = 1e-3;
  for (double t : {.25, .75}) {
    auto l = contact_targets(pose, preserved, t - delta);
    auto c = contact_targets(pose, preserved, t);
    auto r = contact_targets(pose, preserved, t + delta);
    Vec3<S> jump =
        (*r.effective[0].position - S(2) * *c.effective[0].position + *l.effective[0].position) /
        S(delta);
    check(jump.norm() < S(.003), "contact boundary target velocity is continuous");
  }
  // A translated and rotating frame carries its attached point exactly: world
  // motion is nonzero, but reference-relative sliding and angular speed vanish.
  auto carrier = clip(rest);
  ContactScheduleT<S> carrying;
  carrying.skeleton = s;
  carrying.start = 0;
  carrying.end = 1;
  AttachmentT<S> carry;
  carry.begin = 0;
  carry.end = 1;
  carry.local_target.joint = 0;
  carry.local_target.position = Vec3<S>(S(.3), 0, 0);
  carry.local_target.orientation = Quat<S>::Identity();
  carry.reference.times = {0, 1};
  carry.reference.transforms.resize(2);
  carry.reference.transforms[1].translation = Vec3<S>(S(.4), S(.2), 0);
  carry.reference.transforms[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.8)));
  carrying.attachments = {carry};
  for (size_t f = 0; f < carrier.frames(); ++f) {
    auto frame = sample(carry.reference, f * carrier.interval);
    carrier.frame(f)[0].translation =
        frame.translation + frame.rotation * *carry.local_target.position;
    carrier.frame(f)[0].rotation = frame.rotation;
  }
  for (const auto &d : contact_diagnostics(carrier, carrying)) {
    check(d.position_error < eps * S(5) && d.orientation_error < eps * S(5),
          "moving-frame attachment error");
    if (d.velocity_valid)
      check(d.sliding_speed < eps * S(20) && d.angular_speed < eps * S(20),
            "relative sliding ignores reference motion");
  }
  auto detect = clip(rest, 7);
  double heights[] = {0, .015, .025, .045, .025, .015, 0};
  for (size_t f = 0; f < 7; ++f)
    detect.frame(f)[0].translation.y() = S(heights[f]);
  ContactDetectionOptions detection;
  detection.max_height = .02;
  detection.max_speed = 100;
  detection.min_duration = 0;
  auto plain = detect_contacts(detect, {0}, detection);
  check(plain.contacts.size() == 2, "baseline contact intervals");
  detection.height_hysteresis = .02;
  auto hysteretic = detect_contacts(detect, {0}, detection);
  check(hysteretic.contacts[0].end > plain.contacts[0].end, "contact hysteresis delays release");
  detection.max_gap = .25;
  auto filled = detect_contacts(detect, {0}, detection);
  check(filled.contacts.size() == 1 && filled.contacts[0].end == detect.end(),
        "bounded interior gap filling");
  for (size_t f = 0; f < 7; ++f)
    detect.frame(f)[0].translation.y() = f == 3 ? S(.09) : S(0);
  detection.max_height = .04;
  detection.height_hysteresis = 0;
  detection.max_gap = 0;
  detection.filter_radius = 1;
  check(detect_contacts(detect, {0}, detection).contacts.size() == 1,
        "centered contact signal filtering");
  detection.filter_radius = -1;
  rejects([&] { detect_contacts(detect, {0}, detection); }, "invalid filter radius rejected");

  GeometryT<S> plane = PlaneT<S>{Vec3<S>::UnitY(), S(.5)};
  auto query = surface_query<S>(plane, Vec3<S>(1, S(.2), 3));
  check(std::abs(query.distance + S(.3)) < eps && std::abs(query.point.y() - S(.5)) < eps,
        "plane signed distance and projection");
  GeometryT<S> sphere = SphereT<S>{Vec3<S>(1, 0, 0), S(.5)};
  query = surface_query<S>(sphere, Vec3<S>(2, 0, 0));
  check(std::abs(query.distance - S(.5)) < eps &&
            (query.point - Vec3<S>(S(1.5), 0, 0)).norm() < eps,
        "sphere distance and surface point");
  query = surface_query<S>(sphere, Vec3<S>(1, 0, 0));
  check(std::abs(query.distance + S(.5)) < eps && std::abs(query.normal.norm() - 1) < eps,
        "sphere center deterministic normal");
  GeometryT<S> capsule = CapsuleT<S>{Vec3<S>(0, 0, 0), Vec3<S>(0, 2, 0), S(.25)};
  query = surface_query<S>(capsule, Vec3<S>(1, 1, 0));
  check(std::abs(query.distance - S(.75)) < eps, "capsule side distance");
  query = surface_query<S>(capsule, Vec3<S>(0, 3, 0));
  check(std::abs(query.distance - S(.75)) < eps, "capsule cap distance");
  GeometryT<S> degenerate = CapsuleT<S>{Vec3<S>::Zero(), Vec3<S>::Zero(), S(.25)};
  check(std::abs(surface_query<S>(degenerate, Vec3<S>::Zero()).distance + S(.25)) < eps,
        "zero-length capsule is sphere");
  rejects([&] { surface_query<S>(GeometryT<S>(PlaneT<S>{Vec3<S>(0, 2, 0), 0}), Vec3<S>::Zero()); },
          "nonunit plane rejected");
  auto penetrating = rest;
  penetrating.local[0].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(-.5)));
  penetrating.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.8)));
  PenetrationOptions po;
  po.solver.max_iterations = 200;
  po.solver.damping = .01;
  auto separated = correct_penetrations<S>(penetrating, {{2, .05}}, {plane}, {}, po);
  check(separated.status == SolverStatus::Converged && position(separated.pose, 2).y() >= S(.5498),
        "kinematic joint-sphere separation");
  for (size_t j = 0; j < s->size(); ++j)
    check(separated.pose.local[j].translation.isApprox(penetrating.local[j].translation, eps),
          "separation preserves bone translations");
  auto impossible = correct_penetrations<S>(rest, {{0, .05}}, {plane}, {}, po);
  check(impossible.status != SolverStatus::Converged && !impossible.remaining.empty() &&
            impossible.remaining[0].depth > S(.54),
        "unresolved collision reported");
  goal.position = position(penetrating, 2);
  auto constrained = correct_penetrations<S>(penetrating, {{2, .05}}, {plane}, {goal}, po);
  check(constrained.status != SolverStatus::Converged && constrained.position_residuals.size() == 1,
        "contact/collision conflict retains residual");
  po.max_iterations = 0;
  check(correct_penetrations<S>(penetrating, {{2, .05}}, {plane}, {}, po).iterations == 0,
        "zero correction budget");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " retarget/contact checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
