// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <cmath>
#include <functional>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F fn, const char *msg) {
  bool failed = false;
  try {
    fn();
  } catch (const std::exception &) {
    failed = true;
  }
  check(failed, msg);
}
template <class S> void run() {
  const S tol = std::is_same<S, float>::value ? S(3e-4) : S(1e-7), pi = S(std::acos(-1.));
  std::vector<JointT<S>> j(3);
  j[0].name = "root";
  j[1].name = "knee";
  j[1].parent = 0;
  j[1].rest.translation = Vec3<S>(1, 0, 0);
  j[2].name = "foot";
  j[2].parent = 1;
  j[2].rest.translation = Vec3<S>(1, 0, 0);
  std::shared_ptr<const SkeletonT<S>> s = std::make_shared<const SkeletonT<S>>(j);
  auto p = rest_pose(s);
  MotionClipT<S> clip;
  clip.skeleton = s;
  clip.end = 1;
  clip.morph_defaults[0] = {S(.1)};
  AnimationChannelT<S> c;
  c.joint = 0;
  c.times = {.25, 1};
  c.values.resize(2, 3);
  c.values << 0, 0, 0, 2, 0, 0;
  clip.channels.push_back(c);
  c.property = ChannelProperty::MorphWeights;
  c.times = {0, .5, 1};
  c.values.resize(3, 1);
  c.values << 0, .5, 1;
  c.interpolation = Interpolation::Step;
  clip.channels.push_back(c);
  check(sample(clip, 0).local[0].translation.norm() < tol, "channel clamps before first key");
  check(std::abs(sample(clip, .625).local[0].translation.x() - 1) < tol,
        "independent channel interpolation");
  check(std::abs(sample(clip, .5).morph_weights[0][0] - .5) < tol, "step key boundary");
  auto cubic = clip;
  cubic.channels.resize(1);
  cubic.end = 2;
  cubic.channels[0].times = {0, 2};
  cubic.channels[0].values << 0, 0, 0, 1, 0, 0;
  cubic.channels[0].interpolation = Interpolation::CubicSpline;
  cubic.channels[0].in_tangents = Matrix<S>::Zero(2, 3);
  cubic.channels[0].out_tangents = Matrix<S>::Zero(2, 3);
  cubic.channels[0].out_tangents(0, 0) = 1;
  check(std::abs(sample(cubic, 1).local[0].translation.x() - S(.75)) < tol,
        "cubic derivatives scale by segment duration");
  auto m = resample(clip, 4);
  check(m.frames() == 5 && m.morph_weights[0].rows() == 5, "clip sampling preserves morphs");
  check(std::abs(sample(m, .625).morph_weights[0][0] - .5) < tol, "sampled morph interpolation");
  check(std::abs(crop(m, 2, 5).morph_weights[0](0, 0) - .5) < tol, "crop morphs");
  check(std::abs(reverse(m).morph_weights[0](0, 0) - 1) < tol, "reverse morphs");
  auto sm = smooth(m, 1);
  check(sm.morph_weights[0](1, 0) > 0, "smooth morphs");
  check(blend(m, m, S(.4), EventPolicy::First).morph_weights[0].isApprox(m.morph_weights[0], tol),
        "blend morphs");
  check(retime(m, 2).interval == m.interval / 2, "retime preserves samples");
  for (size_t f = 0; f < m.frames(); ++f)
    m.frame(f)[0].rotation =
        normalized<S>(Quat<S>(Eigen::AngleAxis<S>(S(.3) * S(f), Vec3<S>::UnitY())) *
                      Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitX())));
  auto split = extract_root_motion(m, 0);
  auto round = apply_root_motion(split.in_place, split.root);
  for (size_t f = 0; f < m.frames(); ++f)
    check(round.frame(f)[0].matrix().isApprox(m.frame(f)[0].matrix(), tol),
          "root motion round trip");
  auto map = map_by_name(*s, *s);
  RetargetOptions ro;
  ro.source_root = ro.target_root = 0;
  auto same = retarget(m, s, map, ro);
  for (size_t f = 0; f < m.frames(); ++f)
    for (size_t k = 0; k < s->size(); ++k)
      check(same.motion.frame(f)[k].matrix().isApprox(m.frame(f)[k].matrix(), tol),
            "identity retarget");
  auto moving_parent = m;
  for (size_t f = 0; f < m.frames(); ++f)
    moving_parent.frame(f)[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()));
  auto child_root = ro;
  child_root.source_root = child_root.target_root = 1;
  auto child_transfer = retarget(moving_parent, s, map, child_root);
  for (size_t f = 0; f < m.frames(); ++f) {
    auto expected =
        joint_positions(sample(moving_parent, moving_parent.start + f * moving_parent.interval));
    auto actual = joint_positions(sample(
        child_transfer.motion, child_transfer.motion.start + f * child_transfer.motion.interval));
    check((expected[1] - actual[1]).norm() < tol,
          "child motion root avoids double-counting parent movement");
  }
  auto jt = j;
  jt[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()));
  jt[1].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(-.7), Vec3<S>::UnitZ()));
  jt[1].rest.translation *= S(1.4);
  std::shared_ptr<const SkeletonT<S>> target = std::make_shared<const SkeletonT<S>>(jt);
  SampledMotionT<S> rest;
  rest.skeleton = s;
  rest.local = p.local;
  auto changed = retarget(rest, target, map);
  auto target_rest = rest_pose(target);
  for (size_t k = 0; k < j.size(); ++k)
    check(changed.motion.frame(0)[k].matrix().isApprox(target_rest.local[k].matrix(), tol),
          "rest-aware retargeting");
  JointLimit l;
  l.joint = 0;
  l.axis = Eigen::Vector3d::UnitZ();
  l.max_swing = 0;
  l.min_twist = -.3;
  l.max_twist = .3;
  p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.8), Vec3<S>::UnitZ()));
  auto limited = enforce_joint_limits(p, {l});
  check(std::abs(rotation_log(limited.local[0].rotation).z() - S(.3)) < tol, "twist clamp");
  check(
      enforce_joint_limits(limited, {l}).local[0].matrix().isApprox(limited.local[0].matrix(), tol),
      "limit projection idempotence");
  p = rest_pose(s);
  IKTargetT<S> ik;
  ik.joint = 2;
  ik.position = Vec3<S>(0, 2, 0);
  IKOptions io;
  io.limits = {l};
  io.active_joints = {0};
  auto constrained = solve_ik(p, std::vector<IKTargetT<S>>{ik}, io);
  check(std::abs(rotation_log(constrained.pose.local[0].rotation).z()) <= S(.3001),
        "IK honors limit");
  check(constrained.status != SolverStatus::Converged, "blocked constraint reports failure");
  SampledMotionT<S> motion;
  motion.skeleton = s;
  motion.interval = .1;
  for (int f = 0; f < 11; ++f) {
    auto pose = p;
    pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.1), Vec3<S>::UnitY()));
    pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.5), Vec3<S>::UnitZ()));
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  }
  auto reference = sample(motion, 0);
  auto anchor = joint_positions(reference)[2];
  ContactTrackT<S> track;
  track.skeleton = s;
  track.start = motion.start;
  track.end = motion.end();
  ContactT<S> contact;
  contact.joint = 2;
  contact.begin = 0;
  contact.end = 1;
  contact.position = anchor;
  track.contacts.push_back(contact);
  auto edited = offset_joint(motion, 0, Vec3<S>::Zero().eval(),
                             Quat<S>(Eigen::AngleAxis<S>(S(.08), Vec3<S>::UnitY())));
  auto fixed = correct_contacts(edited, track);
  check(fixed.reports.size() == 11, "contact reports cover every active frame");
  for (const auto &r : fixed.reports)
    check(r.position_residuals[0] < S(2e-4), "foot anchor correction");
  auto planting = contact_constraints(track);
  check(planting.targets.size() == 1 && planting.targets[0].target.position.has_value(),
        "contact observation converts explicitly to a target");
  auto timed = retime(planting, 2);
  check(std::abs(timed.targets[0].end - .5) < 1e-9, "constraint intervals retime");
  auto fixed_explicit = correct_contacts(edited, planting);
  check(std::abs(fixed_explicit.reports[0].position_residuals[0] -
                 fixed.reports[0].position_residuals[0]) < tol,
        "convenience and explicit constraint paths agree");
  auto fast = retime(track, 2);
  check(fast.detection_valid, "retiming an authored interval preserves its validity");
  auto measured = track;
  measured.detection.emplace();
  check(!retime(measured, 2).detection_valid, "retiming invalidates speed-based detection");
  check(std::abs(fast.contacts[0].end - .5) < 1e-9, "contact retiming");
  ContactDetectionOptions detection;
  detection.ground_height = double(anchor.y());
  detection.max_height = .01;
  detection.max_speed = .01;
  auto detected = detect_contacts(motion, {2}, detection);
  check(detected.contacts.size() == 1, "stationary contact detection");
  check((detected.contacts[0].position - anchor).norm() < tol, "detected mean anchor");
  auto bad = track;
  bad.contacts.push_back(contact);
  rejects([&] { validate(bad); }, "overlapping contacts rejected");
  SkinnedMeshT<S> mesh;
  mesh.mesh_node = 0;
  mesh.positions.resize(3, 3);
  mesh.positions << 0, 0, 0, 1, 0, 0, 0, 1, 0;
  mesh.triangles.resize(1, 3);
  mesh.triangles << 0, 1, 2;
  auto geom = deform_mesh(mesh, p);
  check((geom.normals.row(0).transpose() - Vec3<S>::UnitZ()).norm() < tol,
        "generated triangle normals");
  mesh.joint_nodes = {0};
  mesh.inverse_bind = {Mat4<S>::Identity()};
  mesh.weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(3, 1);
  p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(pi / S(2), Vec3<S>::UnitX()));
  auto lbs = deform_mesh(mesh, p), dq = deform_mesh(mesh, p, SkinningMethod::DualQuaternion);
  check(lbs.positions.isApprox(dq.positions, tol) && lbs.normals.isApprox(dq.normals, tol),
        "rigid LBS/DQ positions and normals agree");
  check((lbs.normals.row(0).transpose() - Vec3<S>(0, -1, 0)).norm() < tol,
        "rotated normal analytic result");
  p.local[0].scale = Vec3<S>(2, 1, 1);
  p.local[0].rotation = Quat<S>::Identity();
  mesh.normals.resize(3, 3);
  for (int i = 0; i < 3; ++i)
    mesh.normals.row(i) = Vec3<S>(1, 1, 0).normalized().transpose();
  auto stretched = deform_mesh(mesh, p);
  check((stretched.normals.row(0).transpose() - Vec3<S>(S(.5), 1, 0).normalized()).norm() < tol,
        "nonuniform skinning uses inverse transpose normals");
  rejects([&] { deform_mesh(mesh, p, SkinningMethod::DualQuaternion); },
          "DQ rejects nonrigid skin matrix");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " workflow checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
