// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool v, const char *m) {
  ++checks;
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f, const char *m) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, m);
}
const MetricSeries &metric(const EvaluationResult &r, const std::string &name) {
  for (const auto &m : r.metrics)
    if (m.name == name)
      return m;
  throw std::runtime_error("Missing metric: " + name);
}
template <class S> void run() {
  const double eps = std::is_same<S, float>::value ? 2e-3 : 1e-9;
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "tip";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(1, 0, 0);
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  m.interval = .25;
  m.start = 1;
  for (int f = 0; f < 5; ++f) {
    auto pose = rest_pose(m.skeleton);
    const S t = S(f) * S(.25);
    pose.local[0].translation = Vec3<S>(t * t * t, 0, 0);
    m.local.insert(m.local.end(), pose.local.begin(), pose.local.end());
  }
  auto shifted = m;
  for (std::size_t f = 0; f < m.frames(); ++f)
    shifted.frame(f)[0].translation.x() += 2;
  EvaluationContextT<S> c;
  c.motion = &shifted;
  c.reference = &m;
  c.input_id = "shifted";
  c.reference_id = "reference";
  c.options.transition_frames = {2};
  auto raw = evaluate_motion(c);
  check(std::abs(*summarize(metric(raw, "joint_position_error")).mean - 2) < eps,
        "known global position error");
  check(*summarize(metric(raw, "joint_rotation_error")).maximum < eps, "unchanged rotation error");
  check(std::abs(metric(raw, "joint_speed").samples.back().value - 3) < eps,
        "cubic speed endpoint");
  check(std::abs(metric(raw, "joint_acceleration").samples.back().value - 6) < eps,
        "cubic acceleration endpoint");
  check(std::abs(*summarize(metric(raw, "joint_jerk")).mean - 6) < eps,
        "cubic jerk including boundaries");
  check(std::abs(*summarize(metric(raw, "transition_position_jump")).mean - (.125 - .015625)) < eps,
        "transition displacement");
  c.options.alignment = EvaluationAlignment::FirstRootPlanar;
  auto aligned = evaluate_motion(c);
  check(*summarize(metric(aligned, "joint_position_error")).maximum < eps,
        "explicit first-root alignment");
  c.options.alignment = EvaluationAlignment::None;
  c.options.length_scale = 2;
  c.options.length_unit = "body lengths";
  auto scaled = evaluate_motion(c);
  check(std::abs(*summarize(metric(scaled, "root_position_error")).mean - 1) < eps,
        "explicit length normalization");
  c.options.length_scale = 1e-8;
  auto tiny_scale = evaluate_motion(c);
  c.options.length_scale = 2e-8;
  auto other_scale = evaluate_motion(c);
  check(std::stod(metric(tiny_scale, "root_position_error").settings.at("length_scale")) == 1e-8,
        "metric metadata retains small normalization scale");
  rejects(
      [&] {
        summarize_dataset(
            {metric(tiny_scale, "root_position_error"), metric(other_scale, "root_position_error")},
            AggregationWeight::Samples);
      },
      "distinct normalization scales cannot be pooled");
  c.options.length_scale = 2;
  auto misgrid = m;
  misgrid.interval = .2;
  c.reference = &misgrid;
  rejects([&] { evaluate_motion(c); }, "reference grid mismatch rejected");
  c.reference = &m;
  auto two = crop(m, 0, 2);
  c.motion = &two;
  c.reference = nullptr;
  c.options = {};
  auto short_result = evaluate_motion(c);
  check(metric(short_result, "joint_speed").samples.size() == 4 &&
            short_result.warnings.size() == 2,
        "short clips compute only defined derivatives");
  c.motion = &m;
  c.options.derivatives = false;
  JointLimit limit;
  limit.joint = 1;
  limit.max_swing = .1;
  c.options.limits = {limit};
  auto rotated = m;
  for (std::size_t f = 0; f < rotated.frames(); ++f)
    rotated.frame(f)[1].rotation = rotation_exp<S>(Vec3<S>(S(.5), 0, 0));
  c.motion = &rotated;
  auto limited = evaluate_motion(c);
  check(std::abs(*summarize(metric(limited, "joint_limit_violation")).mean - .4) < eps,
        "joint angular limit residual");
  c.options.limits.clear();
  c.colliders = {{0, .2}};
  PlaneT<S> plane;
  c.obstacles = {plane};
  auto collisions = evaluate_motion(c);
  check(std::abs(*summarize(metric(collisions, "penetration_depth")).mean - .2) < eps,
        "joint sphere plane penetration");
  ContactTrackT<S> contacts;
  contacts.skeleton = m.skeleton;
  contacts.start = 1;
  contacts.end = 2;
  contacts.contacts = {{0, 1, 2, Vec3<S>::Zero(), {}}};
  auto schedule = contact_schedule(contacts);
  c.motion = &m;
  c.contacts = &schedule;
  c.colliders.clear();
  auto contact = evaluate_motion(c);
  check(std::abs(metric(contact, "contact_position_error").samples.back().value - 1) < eps,
        "requested contact anchor residual");
  check(metric(contact, "contact_sliding_speed").samples.size() == 4,
        "no undefined first contact speed");
  auto ref = contacts;
  ref.contacts[0].end = 1.5;
  auto predicted = contacts;
  predicted.contacts[0].begin = 1.25;
  predicted.contacts[0].end = 1.75;
  auto detection = evaluate_contacts(predicted, ref, {1, 1.25, 1.5, 1.75, 2}, {0});
  check(detection.true_positive == 2 && detection.false_positive == 1 &&
            detection.false_negative == 1 && detection.true_negative == 1,
        "sampled contact confusion counts");
  check(std::abs(*detection.precision - 2. / 3) < eps && std::abs(*detection.recall - 2. / 3) < eps,
        "contact precision recall");
  predicted.contacts.clear();
  ref.contacts.clear();
  detection = evaluate_contacts(predicted, ref, {1, 2}, {0});
  check(!detection.precision && !detection.recall, "undefined precision recall absent");
  check(!contact_joint_observed(ref, -1) && !contact_joint_observed(ref, int(ref.skeleton->size())),
        "A whole-rig observation covers only joints on the rig");
  auto sparse = ref;
  sparse.observation_windows = std::vector<ContactWindow>{{1, 1.25}, {1.75, 2}};
  sparse.observed_joints = std::set<int>{0};
  rejects([&] { evaluate_contacts(sparse, sparse, {1.5}, {0}); },
          "Unobserved time cannot count as a negative");
  rejects([&] { evaluate_contacts(sparse, sparse, {1.}, {1}); },
          "Unobserved joint cannot count as a negative");
  rejects([&] { contact_boundary_errors(sparse, ref, .1); },
          "Different observation domains have incomparable boundaries");
  check(evaluate_contacts(sparse, sparse, {1., 2.}, {0}).true_negative == 2,
        "Observed noncontacts still count");
  IKTargetT<S> target;
  target.joint = 1;
  target.position = Vec3<S>(1, 1, 0);
  target.orientation = rotation_exp<S>(Vec3<S>(0, S(.3), 0));
  auto residual = target_residuals<S>(rest_pose(m.skeleton), {target});
  check(std::abs(residual[0].samples[0].value - 1) < eps &&
            std::abs(residual[1].samples[0].value - .3) < eps,
        "explicit target residuals");
  Matrix<S> a(2, 3), b(2, 3);
  a << 0, 0, 0, 0, 0, 0;
  b << 1, 0, 0, 0, 2, 0;
  auto skin = skinning_displacement(a, b);
  check(std::abs(*summarize(skin).rms - std::sqrt(2.5)) < eps, "skin displacement RMS");
  auto trajectory = trajectory_error(a, b, {0, 1});
  check(trajectory.samples[1].time == 1 && trajectory.samples[1].frame == 1,
        "trajectory sample correspondence");
  MetricRegistryT<S> registry;
  registry.add("root_x", [](const EvaluationContextT<S> &context) {
    MetricSeries s;
    s.name = "root_x";
    s.unit = "m";
    s.samples = {
        {0, context.motion->start, 0, double(context.motion->frame(0)[0].translation.x())}};
    return std::vector<MetricSeries>{s};
  });
  check(registry.evaluate(c, {"root_x"}).metrics.size() == 1, "custom metric registry");
  rejects([&] { registry.evaluate(c, {"missing"}); }, "unknown metric rejected");
  SearchResultT<S> results;
  results.neighbors = {{3, {}, 0}, {1, {}, 1}, {2, {}, 2}};
  auto retrieval = evaluate_retrieval(results, {1, 5});
  check(std::abs(*retrieval.precision - 1. / 3) < eps && *retrieval.recall == .5 &&
            *retrieval.reciprocal_rank == .5,
        "retrieval precision recall rank");
}
int main() {
  try {
    run<float>();
    run<double>();
    MetricSeries a;
    a.name = "error";
    a.unit = "m";
    a.samples = {{0, 0, 0, 1}};
    auto b = a;
    b.samples = {{0, 0, 0, 3}, {1, 1, 0, 3}, {2, 2, 0, 3}};
    check(*summarize_dataset({a, b}, AggregationWeight::Samples).mean == 2.5,
          "sample-weighted dataset aggregation");
    check(*summarize_dataset({a, b}, AggregationWeight::Clips).mean == 2,
          "clip-weighted dataset aggregation");
    check(summarize_frames(b).size() == 3, "per-frame aggregation");
    b.unit = "cm";
    rejects([&] { summarize_dataset({a, b}, AggregationWeight::Samples); },
            "unit mismatch rejected");
    int calls = 0;
    auto profile = profile_stage("counter", [&] { ++calls; }, 3, 2, 256);
    check(calls == 5 && profile.seconds.size() == 3 && profile.numeric_payload_bytes == 256,
          "timing excludes warmups and declares payload");
    std::cout << checks << " evaluation checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
