// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/anima.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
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
template <class S> void check_frame_rate_boundaries() {
  JointT<S> joint;
  joint.name = "root";
  const auto skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{joint});
  for (int rate : {24, 30}) {
    const int other = rate == 24 ? 30 : 24;
    SampledMotionT<S> m;
    m.skeleton = skeleton;
    m.interval = 1. / rate;
    m.local.resize(1 + rate * 5 / 6);
    m.local.back().translation.x() = S(1);
    m.events = {{"land", m.end(), m.end()}};
    const double equivalent = (other * 5 / 6) * (1. / other);
    TimeMap map{{0., 1.}, {0., equivalent}};
    const auto warped = time_warp(m, map, 24.);
    check(warped.events.size() == 1 && warped.events[0].begin == 1. &&
              warped.events[0].end == 1. && warped.frame(24)[0].translation.x() == S(1),
          "Time maps authored on equivalent source grids must retain the landing");
    map.source_times.front() = .8;
    const auto excerpt = time_warp(m, map, 24.);
    check(excerpt.events.size() == 1 && excerpt.events[0].begin == 1. &&
              excerpt.frame(24)[0].translation.x() == S(1),
          "The same landing must survive a map covering only the last part of the clip");
    map.source_times.back() = m.end() - 1e-10;
    check(time_warp(m, map, 24.).events.empty(), "Respect an intentional source range cut");
    map.source_times.back() = m.end() + 1e-10;
    rejects([&] { time_warp(m, map, 24.); }, "Reject a genuinely out-of-range source map");
    const double previous = std::nextafter(m.end(), 0.);
    const TimeMap close_knots{{0., .5, 1.}, {0., previous, m.end()}};
    const auto marked = remap_events({{"before", previous, previous}}, close_knots);
    check(marked.size() == 1 && marked.front().begin == .5,
          "An authored knot adjacent to the endpoint must retain its own event time");
  }
  for (double start : {0., -25. / 30., 100000.}) {
    for (int n : {26, 27, 31}) {
      SampledMotionT<S> m;
      m.skeleton = skeleton;
      m.start = start;
      m.interval = 1. / 30.;
      m.local.resize(n);
      m.morph_weights[0] = Matrix<S>::Zero(n, 1);
      for (int i = 25; i < n; ++i) {
        m.local[i].translation.x() = 1;
        m.morph_weights[0](i, 0) = S(.75);
      }
      m.events = {
          {"inside", start + .5, start + .5}, {"hold", start, m.end()}, {"land", m.end(), m.end()}};
      auto clip = to_clip(m);
      for (auto &channel : clip.channels)
        channel.interpolation = Interpolation::Step;
      const TimeMap identity{{start, m.end()}, {start, m.end()}};
      const auto keyed = resample(clip, 24.);
      check(keyed.frame(20)[0].translation.x() == S(1) &&
                keyed.morph_weights.at(0)(20, 0) == S(.75),
            "A coincident output frame must take the new translation and morph keys");
      for (const auto &out : {keyed, resample(m, 24.), time_warp(m, identity, 24.)}) {
        check(out.frames() == (n == 31 ? 25u : 21u), "Unexpected resampled frame count");
        check(out.events.size() == (n == 27 ? 2u : 3u) && out.events[0].name == "inside" &&
                  std::abs(out.events[0].begin - (start + .5)) < 1e-12 &&
                  out.events[1].end == out.end(),
              "Retain interior events and crop intervals to the represented timeline");
        if (n != 27)
          check(out.events.back().name == "land" && out.events.back().begin == out.end() &&
                    out.events.back().end == out.end() &&
                    out.frame(out.frames() - 1)[0].translation.x() == S(1),
                "A grid-aligned landing must keep its pose and point event at the output end");
      }
      if (n == 27 && start == 0.) {
        auto &translation = clip.channels.front();
        const double key = translation.times[25];
        check(sample(clip, std::nextafter(key, 0.)).local[0].translation.x() == S(0),
              "An explicit sample immediately before a step must use its left-hand value");
        translation.times[25] += 1e-10;
        clip.events.push_back({"after", translation.times[25], translation.times[25]});
        const auto off_grid = resample(clip, 24.);
        check(off_grid.frame(20)[0].translation.x() == S(0) && off_grid.events.size() == 2,
              "A genuinely later key or event must not advance onto the output grid");
        // End just short of a whole number of output frames.
        const TimeMap shorter{{0., 1. - 1e-11}, {0., m.end()}};
        const auto short_warp = time_warp(m, shorter, 24.);
        check(short_warp.frames() == 24 && short_warp.events.size() == 2,
              "Do not extend a warp past its requested end to add a landing");
      }
    }
  }
}
template <class S> SampledMotionT<S> fixture() {
  std::vector<JointT<S>> j(5);
  j[0].name = "left_tip";
  j[0].parent = 3;
  j[0].rest.translation = Vec3<S>(0, -1, 0);
  j[0].end_site = true;
  j[0].labels = {"left", "end_effector"};
  j[1].name = "right";
  j[1].parent = 2;
  j[1].rest.translation = Vec3<S>(1, 1, 0);
  j[2].name = "root";
  j[2].rest.translation = Vec3<S>(0, 1, 0);
  j[3].name = "left";
  j[3].parent = 2;
  j[3].rest.translation = Vec3<S>(-1, 1, 0);
  j[4].name = "right_tip";
  j[4].parent = 1;
  j[4].rest.translation = Vec3<S>(0, -1, 0);
  j[4].end_site = true;
  j[4].labels = {"right", "end_effector"};
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(j);
  m.start = 2;
  m.interval = .25;
  m.events = {{"left_land", 2.5, 3}, {"end", 4, 4}};
  m.morph_weights[3].resize(9, 2);
  for (size_t f = 0; f < 9; ++f) {
    auto p = rest_pose(m.skeleton);
    S t = S(f) * S(.25);
    p.local[2].translation.x() = t * t * t;
    p.local[2].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2) * t, Vec3<S>::UnitY()));
    p.local[3].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3) * std::sin(t), Vec3<S>::UnitZ()));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
    m.morph_weights[3](f, 0) = t / S(4);
    m.morph_weights[3](f, 1) = S(.3);
  }
  validate(m);
  return m;
}
template <class S> void run() {
  const bool single = std::is_same<S, float>::value;
  const S tol = single ? S(6e-4) : S(1e-8);
  auto m = fixture<S>();
  TransformT<S> t;
  t.translation = Vec3<S>(1, 2, 3);
  t.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), Vec3<S>(1, 2, 3).normalized()));
  auto inv = inverse_rigid(t);
  check(compose_rigid(t, inv).matrix().isIdentity(tol), "rigid inverse");
  check(compose_rigid(t, t).matrix().isApprox(t.matrix() * t.matrix(), tol),
        "rigid composition order");
  auto dq = to_dual_quaternion(t);
  dq.real.coeffs() *= 3;
  dq.dual.coeffs() *= 3;
  dq.dual.coeffs() += S(.2) * dq.real.coeffs();
  check(from_dual_quaternion(dq).matrix().isApprox(t.matrix(), tol),
        "dual quaternion normalization");
  auto scaled = t;
  scaled.scale = Vec3<S>(-2, 3, 4);
  check(decompose_trs(scaled.matrix()).matrix().isApprox(scaled.matrix(), tol),
        "signed TRS decomposition");
  rejects([&] { inverse_rigid(scaled); }, "reject nonrigid composition");
  Mat4<S> shear = Mat4<S>::Identity();
  shear(0, 1) = S(.3);
  rejects([&] { decompose_trs(shear); }, "reject shear");
  Mat3<S> reflection = Mat3<S>::Identity();
  reflection(0, 0) = -1;
  rejects([&] { from_rotation_matrix(reflection); }, "reject improper rotation");
  auto q = [](S angle) { return Quat<S>(Eigen::AngleAxis<S>(angle, Vec3<S>::UnitY())); };
  auto ca = squad_control(q(S(-.2)), q(0), q(S(.2))), cb = squad_control(q(0), q(S(.2)), q(S(.4)));
  check(angular_distance(squad(q(0), q(S(.2)), ca, cb, S(.3)), q(S(.06))) < tol,
        "SQUAD constant angular motion");
  auto neg = q(S(.2));
  neg.coeffs() *= -1;
  check(angular_distance(squad_control(q(0), neg, q(S(.4))), cb) < tol,
        "SQUAD antipodal invariance");
  check(joints_with_label(*m.skeleton, "end_effector").size() == 2, "semantic label lookup");
  auto duplicate_labels = m.skeleton->joints();
  duplicate_labels[0].labels = {"left", "left"};
  rejects([&] { SkeletonT<S> invalid(duplicate_labels); }, "duplicate joint label rejected");
  auto pose = sample(m, 2.75);
  auto effectors = end_effectors(*m.skeleton);
  check(effectors.size() == 2 &&
            std::find(effectors.begin(), effectors.end(), 0) != effectors.end(),
        "arbitrary-order leaf extraction");
  auto mask = subtree_mask(*m.skeleton, 3, S(.4));
  check(mask[0] == S(.4) && mask[3] == S(.4) && mask[2] == 0, "subtree mask");
  rejects([&] { joint_mask(*m.skeleton, std::vector<int>{2, 2}); }, "duplicate mask joints");
  auto batch = forward_kinematics(m);
  check(batch.size() == m.local.size(), "batch FK size");
  check(batch[3 * 5].isApprox(forward_kinematics(pose)[0], tol), "batch FK arbitrary storage");
  Vec3<S> offset(S(.2), S(.1), S(.15));
  std::vector<int> active{2, 3, 1};
  auto jac = pose_jacobian(pose, 0, active, offset);
  auto g = forward_kinematics(pose);
  Vec3<S> base = g[0].template block<3, 3>(0, 0) * offset + g[0].template block<3, 1>(0, 3);
  S h = single ? S(1e-3) : S(1e-6);
  for (size_t k = 0; k < active.size(); ++k)
    for (int a = 0; a < 3; ++a) {
      auto p = pose;
      Vec3<S> axis = Vec3<S>::Zero();
      axis[a] = h;
      p.local[active[k]].rotation = normalized<S>(p.local[active[k]].rotation * rotation_exp(axis));
      auto gg = forward_kinematics(p);
      Vec3<S> point = gg[0].template block<3, 3>(0, 0) * offset + gg[0].template block<3, 1>(0, 3);
      check(((point - base) / h - jac.template block<3, 1>(0, 3 * k + a)).norm() <
                (single ? S(.004) : S(4e-6)),
            "Jacobian position finite difference");
      Quat<S> before = from_rotation_matrix<S>(g[0].template block<3, 3>(0, 0)),
              after = from_rotation_matrix<S>(gg[0].template block<3, 3>(0, 0));
      check(
          (rotation_log<S>(after * before.conjugate()) / h - jac.template block<3, 1>(3, 3 * k + a))
                  .norm() < (single ? S(.004) : S(4e-6)),
          "Jacobian rotation finite difference");
    }
  Mat4<S> local = Mat4<S>::Identity();
  local.template block<3, 1>(0, 3) = offset;
  check(attachment_transform(pose, 0, local).template block<3, 1>(0, 3).isApprox(base, tol),
        "attachment position");
  Matrix<S> v(2, 1), d(2, 1);
  v << 0, 8;
  d << 0, 12;
  auto curve = hermite_curve(std::vector<double>{0, 2}, v, d);
  for (double x : {0., .3, 1., 1.7, 2.}) {
    check(std::abs(evaluate(curve, x)[0] - S(x * x * x)) < tol * S(10), "Hermite cubic values");
    check(std::abs(evaluate(curve, x, 1)[0] - S(3 * x * x)) < tol * S(10),
          "Hermite first derivative");
    check(std::abs(evaluate(curve, x, 2)[0] - S(6 * x)) < tol * S(10), "Hermite second derivative");
    check(std::abs(evaluate(curve, x, 3)[0] - S(6)) < tol * S(10), "Hermite third derivative");
  }
  check(evaluate(curve, -1)[0] == 0 && evaluate(curve, 3, 1)[0] == 0, "curve clamped boundaries");
  Matrix<S> controls(4, 1);
  controls << 0, 0, 0, 8;
  auto bezier = bezier_curve(controls, 0, 2);
  check(std::abs(evaluate(bezier, 1.2)[0] - S(1.728)) < tol, "Bezier known polynomial");
  Matrix<S> points(3, 1);
  points << 0, 1, 9;
  auto cat = catmull_rom(std::vector<double>{0, 1, 3}, points);
  check(std::abs(evaluate(cat, 1, 1)[0] - S(2)) < tol, "nonuniform Catmull-Rom derivative");
  auto inserted = insert_key(curve, 1., std::vector<S>{1}, std::vector<S>{3}, std::vector<S>{3});
  check(std::abs(evaluate(inserted, 1.5)[0] - S(3.375)) < tol, "cubic insertion");
  check(erase_key(inserted, 1).values.isApprox(curve.values, tol), "key deletion");
  auto edited = set_tangents(inserted, 1, std::vector<S>{0}, std::vector<S>{2});
  check(std::abs(evaluate(edited, 1, 1)[0] - 2) < tol, "outgoing tangent edit");
  rejects([&] { insert_key(curve, 1., std::vector<S>{1}); }, "cubic insertion requires tangents");
  auto step = curve;
  step.interpolation = Interpolation::Step;
  check(evaluate(step, 1)[0] == 0 && evaluate(step, 2)[0] == 8, "step endpoint value");
  rejects([&] { evaluate(step, 2, 1); }, "step jump derivative undefined");
  CurveT<S> line;
  line.times = {0, 2};
  line.values.resize(2, 3);
  line.values << 0, 0, 0, 3, 4, 0;
  Matrix<S> bez = Matrix<S>::Zero(4, 3);
  bez(3, 0) = 1;
  auto adaptive = arc_length_table(bezier_curve(bez), ArcLengthOptions{1e-5, 10000});
  auto mid = sample_by_distance(adaptive, S(.125));
  check(std::abs(mid.time - .5) < 2e-4 && std::abs(mid.position.x() - .125) < 2e-5,
        "Nonuniform speed on a straight cubic needs adaptive timing");
  auto lengths = arc_length_table(line, 10);
  auto along = sample_by_distance(lengths, S(2.5));
  check((along.position - Vec3<S>(S(1.5), 2, 0)).norm() < tol &&
            std::abs(along.speed - S(2.5)) < tol,
        "arc length line sampling");
  check((along.tangent - Vec3<S>(S(.6), S(.8), 0)).norm() < tol, "trajectory unit tangent");
  auto keyed = to_clip(m);
  auto dense = resample(keyed, 4);
  for (size_t f = 0; f < m.frames(); ++f)
    for (size_t j = 0; j < 5; ++j)
      check(dense.frame(f)[j].matrix().isApprox(m.frame(f)[j].matrix(), tol), "keyed round trip");
  check(dense.morph_weights[3].isApprox(m.morph_weights[3], tol), "keyed morph round trip");
  SampledMotionT<S> endpoint;
  endpoint.skeleton = m.skeleton;
  endpoint.start = endpoint.interval = 1. / 24.;
  for (std::size_t f = 0; f < 24; ++f) {
    const auto local = m.frame(0);
    endpoint.local.insert(endpoint.local.end(), local.begin(), local.end());
    endpoint.frame(f)[0].translation.x() = S(f);
  }
  endpoint.morph_weights[3] = Matrix<S>::Zero(24, 1);
  endpoint.morph_weights[3](23, 0) = S(.75);
  const auto exact_endpoint = to_clip(endpoint);
  for (const auto &channel : exact_endpoint.channels)
    check(channel.times.front() == exact_endpoint.start &&
              channel.times.back() == exact_endpoint.end,
          "keyed endpoints match declared timeline despite fused arithmetic rounding");
  const auto final_pose = sample(exact_endpoint, exact_endpoint.end);
  check(final_pose.local[0].translation.x() == S(23) && final_pose.morph_weights.at(3)[0] == S(.75),
        "keyed endpoint preserves final TRS and morph values");
  KeyReductionOptions kr;
  kr.position_tolerance = .03;
  kr.angular_tolerance = .01;
  auto reduced = reduce_keys(m, kr);
  size_t keys_before = 0, keys_after = 0;
  for (auto &c : keyed.channels)
    keys_before += c.times.size();
  for (auto &c : reduced.channels)
    keys_after += c.times.size();
  check(keys_after < keys_before, "key reduction removes redundant keys");
  for (size_t f = 0; f < m.frames(); ++f) {
    auto p = sample(reduced, m.start + f * m.interval);
    for (size_t j = 0; j < 5; ++j) {
      check((p.local[j].translation - m.frame(f)[j].translation).norm() <= S(.03) + tol,
            "reduced positional error bound");
      check(angular_distance(p.local[j].rotation, m.frame(f)[j].rotation) <= S(.01) + tol,
            "reduced angular error bound");
    }
    check(std::abs(p.morph_weights[3][0] - m.morph_weights[3](f, 0)) <= S(kr.morph_tolerance) + tol,
          "reduced morph bound");
  }
  auto clip_edit = insert_key(keyed, 0, 2.125, std::vector<S>{0, -2, 0});
  check(std::abs(sample(clip_edit, 2.125).local[0].translation.y() + 2) < tol, "clip key edit");
  rejects([&] { insert_key(keyed, 0, 5., std::vector<S>{0, 0, 0}); }, "clip key outside timeline");
  auto halves = split(m, 4);
  auto joined = concatenate(std::vector<SampledMotionT<S>>{halves.first, halves.second});
  check(joined.frames() == m.frames() && joined.morph_weights[3].isApprox(m.morph_weights[3], tol),
        "split concatenate layout");
  for (size_t k = 0; k < m.local.size(); ++k)
    check(joined.local[k].matrix().isApprox(m.local[k].matrix(), tol), "split concatenate motion");
  check(halves.first.events.front().end == 2.75 && halves.second.events.front().begin == 3,
        "split clips crossing event intervals");
  auto periodic = m;
  for (std::size_t j = 0; j < m.skeleton->size(); ++j)
    periodic.frame(m.frames() - 1)[j] = m.frame(0)[j];
  for (auto &track : periodic.morph_weights)
    track.second.bottomRows(1) = track.second.topRows(1);
  periodic.events = {{"boundary", m.start, m.start},
                     {"inside", m.start + .031, m.start + .031},
                     {"boundary", m.end(), m.end()}};
  auto cycles = repeat_cycle(periodic, 3);
  check(cycles.frames() == 3 * (m.frames() - 1) + 1 && cycles.events.size() == 7 &&
            std::abs(cycles.events[3].begin - (m.end() + .031)) < 1e-9,
        "Shared cycle seam lost an event or added a frame");
  auto repetition = repeat(m, 2);
  check(repetition.frames() == 18 && repetition.events.size() == 4 &&
            repetition.events[2].begin == 4.75,
        "repeat rebases events");
  auto accumulated = repeat(m, 2, RepeatRoot::Accumulate, 2);
  check(accumulated.frame(9)[2].matrix().isApprox(m.frame(8)[2].matrix(), tol),
        "repeat accumulates root displacement");
  MirrorMap mm;
  mm = suggest_mirror_map(m.skeleton);
  check(mm.target_to_source == std::vector<int>({4, 3, 2, 1, 0}),
        "Mirror setup missed unordered bilateral joints");
  mm.event_names = {{"left_land", "right_land"}, {"right_land", "left_land"}};
  mm.morph_target_to_source[1] = {1, 0};
  auto mirrored = mirror(m, mm);
  check(mirrored.events[0].name == "right_land" &&
            std::abs(mirrored.morph_weights[1](3, 1) - m.morph_weights[3](3, 0)) < tol,
        "mirror annotation and morph remapping");
  auto backmap = mm;
  backmap.morph_target_to_source.clear();
  backmap.morph_target_to_source[3] = {1, 0};
  auto restored = mirror(mirrored, backmap);
  for (size_t k = 0; k < m.local.size(); ++k)
    check(restored.local[k].matrix().isApprox(m.local[k].matrix(), tol), "mirror involution");
  auto mg = forward_kinematics(sample(mirrored, 2.75));
  for (size_t j = 0; j < 5; ++j)
    check((mg[j].template block<3, 1>(0, 3) -
           reflection * g[mm.target_to_source[j]].template block<3, 1>(0, 3))
                  .norm() < tol,
          "mirror world positions");
  auto badmap = mm;
  badmap.target_to_source[0] = 0;
  rejects([&] { mirror(m, badmap); }, "reject inconsistent mirror map");
  Mat3<S> basis = Quat<S>(Eigen::AngleAxis<S>(S(.5), Vec3<S>::UnitX())).toRotationMatrix();
  auto converted = convert_coordinates(m, basis, S(.01));
  auto restored_units = convert_coordinates<S>(converted, basis.transpose(), S(100));
  for (size_t k = 0; k < m.local.size(); ++k)
    check(restored_units.local[k].matrix().isApprox(m.local[k].matrix(), tol),
          "coordinate conversion round trip");
  auto placed = transform_motion(m, t);
  auto pg = forward_kinematics(sample(placed, 2.75));
  for (size_t j = 0; j < 5; ++j)
    check(pg[j].isApprox(t.matrix() * g[j], tol), "global placement");
  Matrix<S> polynomial(9, 2);
  for (int f = 0; f < 9; ++f) {
    S x = S(f) * S(.25);
    polynomial(f, 0) = x * x * x;
    polynomial(f, 1) = x * x;
  }
  for (int order = 1; order <= 3; ++order) {
    auto result = differentiate(polynomial, .25, order);
    for (int f = 0; f < 9; ++f) {
      S x = S(f) * S(.25), expected = order == 1 ? 3 * x * x : order == 2 ? 6 * x : S(6);
      check(std::abs(result(f, 0) - expected) < (single ? S(.004) : S(1e-8)),
            "polynomial differences including boundaries");
    }
  }
  auto acceleration = joint_accelerations(m, 2), jerk = joint_jerks(m, 2),
       omega = angular_velocities(m, 2);
  for (size_t f = 0; f < 9; ++f) {
    check(std::abs(acceleration[f].x() - S(6 * .25 * f)) < (single ? S(.004) : S(1e-8)),
          "world joint acceleration");
    check(std::abs(jerk[f].x() - 6) < (single ? S(.004) : S(1e-8)), "world joint jerk");
    check((omega[f] - Vec3<S>(0, S(.2), 0)).norm() < tol, "constant world angular velocity");
  }
  AugmentationOptions ao;
  ao.seed = 123;
  ao.translation_radius = .2;
  ao.min_speed = .8;
  ao.max_speed = 1.2;
  ao.min_yaw = -.5;
  ao.max_yaw = .5;
  ao.mirror_probability = 1;
  ao.mirror_map = mm;
  auto aug = augment(m, ao), again = augment(m, ao);
  check(aug.mirrored &&
            aug.motion.local[0].matrix().isApprox(again.motion.local[0].matrix(), tol) &&
            aug.speed == again.speed,
        "seeded augmentation replay");
  check(std::abs(source_time(aug.timing, aug.motion.end()) - m.end()) < 1e-10,
        "augmentation timing map");
  TimeMap map{{10, 11, 14}, {2, 3.5, 4}};
  auto warped = time_warp(m, map, 4);
  check(warped.frames() == 17 && warped.start == 10, "nonuniform warp grid");
  check(std::abs(warped.frame(4)[2].translation.x() - S(3.375)) < tol,
        "warp samples source timeline");
  check(std::abs(output_time(map, 3.5) - 11) < 1e-12 && source_time(map, 14) == 4,
        "inverse time mapping");
  check(std::abs(warped.events[0].begin - (10 + 1. / 3)) < 1e-12, "warped event timing");
  rejects([&] { source_time(map, 15); }, "reject time outside map");
  rejects([&] { validate(TimeMap{{0, 1, 2}, {0, 1, 1}}); }, "reject time-map holds");
  auto eventmap = align_events(m.events, 2, 4, std::vector<Event>{{"left_land", 11, 12}}, 10, 14,
                               {"left_land"});
  check(source_time(eventmap, 11) == 2.5, "event alignment");
  rejects(
      [&] {
        align_events(std::vector<Event>{{"x", 2.5, 2.5}, {"x", 3, 3}}, 2, 4,
                     std::vector<Event>{{"x", 11, 11}}, 10, 14, {"x"});
      },
      "ambiguous marker rejection");
  ContactTrackT<S> contacts;
  contacts.skeleton = m.skeleton;
  contacts.start = 2;
  contacts.end = 4;
  contacts.contacts.push_back({0, 2.5, 3, Vec3<S>(1, 2, 3), q(S(.2))});
  auto wc = time_warp(contacts, map);
  check(wc.detection_valid && std::abs(wc.contacts[0].begin - (10 + 1. / 3)) < 1e-12,
        "authored contact survives time mapping");
  auto constraints = contact_constraints(contacts);
  auto mc = mirror(constraints, mm);
  check(mc.targets[0].target.joint == 4 &&
            (*mc.targets[0].target.position - Vec3<S>(-1, 2, 3)).norm() < tol,
        "mirror constraint frame");
  auto wt = time_warp(constraints, map);
  check(std::abs(wt.targets[0].end - (10 + 2. / 3)) < 1e-12, "constraint time mapping");
  auto cropped = time_warp(contacts, TimeMap{{0, 1}, {2.75, 3.25}});
  check(cropped.contacts[0].begin == 0 && cropped.contacts[0].end == .5,
        "interval clipping through map");
  Matrix<S> a(3, 1), b(4, 1);
  a << 0, 1, 2;
  b << 0, 1, 1, 2;
  auto dtw = dynamic_time_warp(a, b);
  check(dtw.reachable && dtw.cost == 0 && dtw.path.size() == 4, "known DTW path");
  DTWOptions narrow;
  narrow.band = 0;
  auto unreachable = dynamic_time_warp(a, b, {}, narrow);
  check(!unreachable.reachable && unreachable.path.empty() && std::isinf(unreachable.cost),
        "unreachable DTW band");
  FeatureDistance<S> metric = [](Span<const S> x, Span<const S> y) {
    return std::abs(double(x[0]) - double(y[0]));
  };
  check(dynamic_time_warp(a, b, {}, DTWOptions{}, metric).cost == 0, "custom DTW metric");
  auto strict = time_map(dtw, 2, .25, 3, 10, .5, 4);
  check(source_time(strict, 10) == 2 && source_time(strict, 11.5) == 2.5,
        "DTW strict map endpoints");
  rejects(
      [&] {
        DTWOptions cap;
        cap.max_cells = 5;
        dynamic_time_warp(a, b, {}, cap);
      },
      "DTW memory budget");
  Matrix<S> points3(4, 3);
  points3 << 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3;
  Matrix<S> target(4, 3);
  for (int i = 0; i < 4; ++i)
    target.row(i) = (t.rotation * Vec3<S>(points3.row(i).transpose()) + t.translation).transpose();
  auto fit = fit_rigid(points3, target, std::vector<S>{1, 2, 3, 4});
  check(fit.transform.matrix().isApprox(t.matrix(), tol) && fit.rmse < tol,
        "weighted rigid fit recovers transform");
  Matrix<S> weighted_source(5, 3), weighted_target(5, 3);
  weighted_source.topRows(4) = points3;
  weighted_target.topRows(4) = target;
  weighted_source.row(4).setConstant(single ? S(1e20) : S(1e200));
  weighted_target.row(4).setZero();
  auto ignored = fit_rigid(weighted_source, weighted_target, std::vector<S>{1, 2, 3, 4, 0});
  check(ignored.rmse < tol && ignored.transform.matrix().isApprox(t.matrix(), tol),
        "zero-weight outlier has no residual contribution");
  Matrix<S> flat = Matrix<S>::Zero(3, 3);
  flat.col(0) << 0, 1, 2;
  rejects([&] { fit_rigid(flat, flat); }, "underdetermined rigid fit rejected");
  auto aligned = align_joints(m, 2.75, sample(placed, 2.75), {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4});
  check(aligned.placement.matrix().isApprox(t.matrix(), tol), "joint alignment exposes transform");
  auto root_aligned = align_root(m, 2.75, 2, sample(placed, 2.75), 2);
  auto rg = forward_kinematics(sample(root_aligned.motion, 2.75));
  check((rg[2].template block<3, 1>(0, 3) - pg[2].template block<3, 1>(0, 3)).norm() < tol,
        "root position alignment");
  check(std::abs(std::atan2(rg[2](0, 2), rg[2](2, 2)) - std::atan2(pg[2](0, 2), pg[2](2, 2))) < tol,
        "root heading alignment");
  auto influence = temporal_influence(2, .25, 9, 3, .5);
  check(influence[4] == 1 && influence[2] == 0 && influence[6] == 0, "temporal correction support");
  auto ref = sample(m, 3), edit = ref;
  edit.local[3].translation.y() += S(.2);
  auto corrected = correct_pose(m, ref, edit, influence);
  check(std::abs(corrected.frame(4)[3].translation.y() - S(1.2)) < tol &&
            corrected.frame(0)[3].matrix().isApprox(m.frame(0)[3].matrix(), tol),
        "local temporal pose correction");
  TransformT<S> shift;
  shift.translation = Vec3<S>(S(.2), 0, 0);
  auto sub = offset_subtree(m, 3, shift, std::vector<double>(9, 1));
  auto sg = forward_kinematics(sample(sub, 2.75));
  check((sg[0].template block<3, 1>(0, 3) - g[0].template block<3, 1>(0, 3) - shift.translation)
                    .norm() < tol &&
            sg[1].isApprox(g[1], tol),
        "world subtree translation leaves other branch");
  CurveT<S> path;
  path.times = {2, 4};
  path.values = Matrix<S>::Zero(2, 3);
  path.values(1, 2) = 1;
  auto trajectory = offset_root_trajectory(m, 2, path);
  check(std::abs(trajectory.frame(4)[2].translation.z() - S(.5)) < tol, "root trajectory offset");
  auto window = transition_window(m, m, 3);
  check(window.first.start == window.second.start && window.second_output_start == 3.5,
        "aligned transition windows");
  auto sewn = stitch(m, m, 3, EventPolicy::Merge);
  check(sewn.frames() == 15 && sewn.events.size() == 4 && sewn.events[2].begin == 4,
        "stitch counts and event timeline");
  check(sewn.frame(6)[2].matrix().isApprox(m.frame(6)[2].matrix(), tol) &&
            sewn.frame(8)[2].matrix().isApprox(m.frame(2)[2].matrix(), tol),
        "stitch endpoints");
  auto closed = make_loop(m, LoopSeamOptions{5, {}});
  const auto count = closed.frames();
  for (std::size_t j = 0; j < closed.skeleton->size(); ++j) {
    const auto &a = closed.frame(0)[j], &b = closed.frame(1)[j];
    const auto &c = closed.frame(count - 2)[j], &d = closed.frame(count - 1)[j];
    check((b.translation - a.translation - d.translation + c.translation).norm() < 1e-5 &&
              (b.scale - a.scale - d.scale + c.scale).norm() < 1e-5 &&
              (a.rotation.conjugate() * b.rotation)
                      .angularDistance(c.rotation.conjugate() * d.rotation) < 1e-5,
          "Loop seam velocities differ");
  }
  auto loop = make_loop(m, 5);
  for (size_t j = 0; j < 5; ++j)
    check(loop.frame(0)[j].matrix().isApprox(loop.frame(8)[j].matrix(), tol), "loop pose closure");
  check(loop.morph_weights[3].row(0).isApprox(loop.morph_weights[3].row(8), tol),
        "loop morph closure");
  auto labeled_bvh = m;
  labeled_bvh.start = 0;
  labeled_bvh.events.clear();
  labeled_bvh.morph_weights.clear();
  std::ostringstream discarded;
  rejects([&] { write_bvh(discarded, labeled_bvh); },
          "BVH does not silently discard semantic labels");
  auto huge_time = m;
  huge_time.start = 1e20;
  huge_time.events.clear();
  rejects([&] { validate(huge_time); }, "unrepresentable sample timestamps");
  Matrix<S> constant = Matrix<S>::Constant(9, 2, S(1e6));
  check(differentiate(constant, .01, 3).norm() == 0, "constant derivative independent of offset");
  auto wrong_rate = m;
  wrong_rate.interval *= 2;
  rejects([&] { concatenate(std::vector<SampledMotionT<S>>{m, wrong_rate}); },
          "assembly rate mismatch");
  auto one = crop(m, 0, 1);
  check(to_clip(one).channels[0].times.size() == 1, "one-frame keyed conversion");
  rejects([&] { erase_key(to_clip(one), 0, 0); }, "retain last channel key");
  rejects([&] { angular_velocities(one, 2); }, "one-frame angular derivative rejected");
  auto nonrigid = m;
  nonrigid.frame(1)[2].scale.x() = S(2);
  const auto scaled_velocity = angular_velocities(nonrigid, 2);
  const auto channel_velocity = angular_velocities(m, 2);
  for (std::size_t f = 0; f < scaled_velocity.size(); ++f)
    check(scaled_velocity[f].isApprox(channel_velocity[f], tol),
          "Scale changed rotation-channel angular velocity");
  auto hinge_pose = rest_pose(m.skeleton);
  hinge_pose.local[3].rotation =
      normalized<S>(Quat<S>(Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitY())) * q(S(.4)));
  JointLimit hinge;
  hinge.joint = 3;
  hinge.max_swing = 0;
  hinge.min_twist = -.2;
  hinge.max_twist = .2;
  auto limited = enforce_joint_limits(hinge_pose, {hinge});
  check(angular_distance(limited.local[3].rotation, q(S(.2))) < tol, "hinge angular restriction");
  constraints.limits = {hinge};
  auto mirror_limited = mirror(constraints, mm);
  check(mirror_limited.limits[0].joint == 1 && mirror_limited.limits[0].axis.y() == -1,
        "mirrored limits use axial-vector convention");
  auto pathbase = std::filesystem::temp_directory_path() /
                  ("anima-editing-" +
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  auto timepath = pathbase;
  timepath += "-time.csv";
  auto spatialpath = pathbase;
  spatialpath += "-spatial.csv";
  save_time_map(timepath, map);
  auto savedmap = load_time_map(timepath);
  check(savedmap.output_times == map.output_times && savedmap.source_times == map.source_times,
        "time-map export round trip");
  {
    std::ofstream windows_map(timepath, std::ios::binary);
    windows_map << "libanima_time_map_v1,output_seconds,source_seconds\r\n0,0\r\n1,2\r\n";
  }
  check(load_time_map(timepath).source_times.back() == 2, "CSV accepts Windows line endings");
  save_rigid_transform(spatialpath, t);
  check(load_rigid_transform<S>(spatialpath).matrix().isApprox(t.matrix(), tol),
        "spatial-map export round trip");
  {
    std::ofstream bad(timepath);
    bad << "libanima_time_map_v1,output_seconds,source_seconds\n0,0\n1,1,unexpected\n";
  }
  rejects([&] { load_time_map(timepath); }, "malformed map input rejected");
  std::filesystem::remove(timepath);
  std::filesystem::remove(spatialpath);
  check(m.frame(8)[2].translation.x() == 8, "original input retained");
}
int main() {
  try {
    check_frame_rate_boundaries<float>();
    check_frame_rate_boundaries<double>();
    run<double>();
    run<float>();
    std::cout << checks << " editing checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
