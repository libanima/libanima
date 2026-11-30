// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool v, const char *w) {
  ++checks;
  if (!v)
    throw std::runtime_error(w);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  check(caught, "Expected rejection");
}
double brute(const Eigen::MatrixXd &c, int limit, int i = 0, int j = 0, int direction = 0,
             int run = 0) {
  if (i == c.rows() - 1 && j == c.cols() - 1)
    return c(i, j);
  double best = std::numeric_limits<double>::infinity();
  if (i + 1 < c.rows() && j + 1 < c.cols())
    best = std::min(best, brute(c, limit, i + 1, j + 1));
  if (i + 1 < c.rows() && (direction != 1 || run < limit))
    best = std::min(best, brute(c, limit, i + 1, j, 1, direction == 1 ? run + 1 : 1));
  if (j + 1 < c.cols() && (direction != 2 || run < limit))
    best = std::min(best, brute(c, limit, i, j + 1, 2, direction == 2 ? run + 1 : 1));
  return c(i, j) + best;
}
void path_tests() {
  for (int n = 1; n <= 4; ++n)
    for (int m = 1; m <= 4; ++m)
      for (int limit : {1, 2}) {
        Eigen::MatrixXd c(n, m);
        for (int i = 0; i < n; ++i)
          for (int j = 0; j < m; ++j)
            c(i, j) = double((i * 13 + j * 7) % 11) / 7;
        auto r = bounded_time_warp(c, limit);
        double expected = brute(c, limit);
        check(r.reachable == std::isfinite(expected), "DTW reachability");
        if (r.reachable) {
          check(std::abs(r.cost - expected) < 1e-10, "DTW versus exhaustive search");
          check(r.path.front() == std::make_pair(size_t(0), size_t(0)) &&
                    r.path.back() == std::make_pair(size_t(n - 1), size_t(m - 1)),
                "DTW endpoints");
        }
      }
  rejects([] { bounded_time_warp(Eigen::MatrixXd::Ones(4, 4), 2, 10); });
  rejects([] { bounded_time_warp(-Eigen::MatrixXd::Ones(2, 2)); });
  TimeMap map{{0, .2, .6, 1}, {0, .02, .9, 2}};
  double before = -1;
  for (int k = 0; k <= 1000; ++k) {
    double t = k / 1000.;
    double s = smooth_source_time(map, t);
    check(s > before, "Strict monotonicity");
    before = s;
    check(std::abs(smooth_output_time(map, s) - t) < 1e-10, "Smooth time inverse");
  }
}
template <class S> void run() {
  using V = Vec3<S>;
  const S eps = std::is_same_v<S, float> ? S(4e-5) : S(2e-9);
  std::vector<JointT<S>> js(3);
  for (int j = 0; j < 3; ++j) {
    js[j].name = std::to_string(j);
    js[j].parent = j - 1;
  }
  js[1].rest.translation = V(0, 1, 0);
  js[2].rest.translation = V(0, 1, 0);
  auto sk = std::make_shared<const SkeletonT<S>>(js);
  SampledMotionT<S> a, b;
  a.skeleton = b.skeleton = sk;
  a.start = 2;
  b.start = 4;
  a.interval = .1;
  b.interval = .15;
  for (int f = 0; f < 21; ++f) {
    auto p = rest_pose(sk);
    p.local[1].rotation = rotation_exp<S>(V(S(.2 + .03 * f), S(.1), 0));
    a.local.insert(a.local.end(), p.local.begin(), p.local.end());
    p.local[0].translation = V(S(.3 + .01 * f), 0, S(.2));
    p.local[0].rotation = rotation_exp<S>(V(0, S(.3 + .01 * f), 0));
    b.local.insert(b.local.end(), p.local.begin(), p.local.end());
  }
  a.events = {{"event", 2.7, 2.9}};
  RegistrationOptions o;
  o.window_radius = 0;
  auto c = register_motion(a, b, o);
  const auto group = register_motions<S>({a, b, a}, {S(.25), S(.5), S(.25)}, 1, 2, o);
  check(group.reference.frames() == b.frames() && group.curves.size() == 3 &&
            group.aligned.size() == 3 && group.aligned[0].events.size() == a.events.size() &&
            group.aligned[1].start == b.start,
        "Joint registration on chosen clock");
  for (const auto &curve : group.curves)
    check(curve.correspondence.reachable, "Group registration correspondence");
  auto spline_options = o;
  spline_options.group_spline_controls = 5;
  const auto joint_fit =
      register_motions<S>({a, b, a}, {S(.25), S(.5), S(.25)}, 1, 1, spline_options);
  for (const auto &fitted : joint_fit.curves) {
    check(fitted.spline_controls.size() == 5, "Joint clock has five quadratic spline controls");
    double before = -1e100;
    for (int j = 0; j <= 75; ++j) {
      const double t = b.start + b.duration() * j / 75.;
      const double mapped = registration_source_time(fitted, t);
      check(mapped > before && std::abs(registration_output_time(fitted, mapped) - t) < 1e-9,
            "Coupled spline clock is increasing and invertible");
      before = mapped;
    }
  }
  check(std::abs(joint_fit.aligned[0].events[0].begin -
                 registration_output_time(joint_fit.curves[0], a.events[0].begin)) < 1e-9,
        "Group spline event follows the fitted timeline");
  check(c.correspondence.reachable, "Registration reachable");
  for (int f : {0, 5, 10, 20}) {
    auto result = sample_registered(a, c, b.start + f * b.interval);
    auto expected = sample(b, b.start + f * b.interval);
    auto x = joint_positions(result), y = joint_positions(expected);
    S e = 0;
    for (size_t j = 0; j < x.size(); ++j)
      e = std::max(e, (x[j] - y[j]).norm());
    check(e < eps, "Known varying alignment");
  }
  auto output = apply_registration(a, c, 20);
  check(output.frames() == 61, "Registered sample count");
  check(std::abs(output.events[0].begin - 5.05) < 1e-8, "Registered event time");
  auto invalid = c;
  invalid.alignment.resize(1, 3);
  rejects([&] { registration_transform(invalid, 4.); });
  ContactTrackT<S> ca, cb;
  ca.skeleton = cb.skeleton = sk;
  ca.start = a.start;
  ca.end = a.end();
  cb.start = b.start;
  cb.end = b.end();
  ca.contacts.push_back({2, 2.5, 3, V(0, 2, 0), {}});
  cb.contacts.push_back({2, 4.75, 5.5, V(1, 2, 0), {}});
  const auto planted = blend_registered_contacts(a, ca, b, cb, S(.5), o);
  check(planted.constraints.targets.size() == 1 &&
            planted.corrected.motion.frames() == b.frames() && !planted.corrected.reports.empty() &&
            !planted.corrected.motion.events.empty(),
        "Registered blend did not preserve the shared contact and source event");
  auto contacts = registration_contacts(ca, cb, c, S(.5));
  check(contacts.targets.size() == 1 && std::abs(contacts.targets[0].begin - 4.75) < 1e-9,
        "Matched contact interval");
  std::vector<SurfaceDescriptorT<S>> old(2);
  old[0].position = V(0, 0, 0);
  old[1].position = V(0, 0, 1);
  // Normal +X, tangent +Y, binormal +Z, already identity.
  Matrix<S> points(3, 3);
  points << 1, .3, .4, 0, 0, 0, -1, .3, .4;
  auto encoding = encode_relationships(points, old, S(2));
  auto same = decode_relationships(encoding, old);
  check(same[0] && (*same[0] - V(points.row(0))).norm() < eps, "Descriptor reconstruction");
  check(same[1] && same[1]->norm() < eps, "Coincident descriptor");
  check(!same[2], "Uncovered back-facing point");
  const Quat<S> rotation = rotation_exp<S>(V(S(.3), S(-.2), S(.1)));
  V shift(1, 2, 3);
  auto moved = old;
  for (auto &d : moved) {
    d.position = rotation * d.position + shift;
    d.axes = rotation.toRotationMatrix() * d.axes;
  }
  auto changed = decode_relationships(encoding, moved);
  check((*changed[0] - (rotation * V(points.row(0)) + shift)).norm() < eps,
        "Descriptor rigid covariance");
  auto broken = old;
  broken[0].axes *= 2;
  rejects([&] { encode_relationships(points, broken, S(1)); });
  auto bad = encoding;
  bad.points[0].weights[0] = -1;
  rejects([&] { decode_relationships(bad, old); });
  auto p = sample(a, a.start);
  auto desired = p;
  desired.local[1].rotation = rotation_exp<S>(V(S(.35), S(.1), 0));
  V endpoint = joint_positions(p)[2], goal = joint_positions(desired)[2];
  SurfaceDescriptorT<S> d;
  d.position = endpoint - V(1, 0, 0);
  auto d2 = d;
  d2.position += goal - endpoint;
  auto adapted =
      adapt_relationships(p, p, std::vector<SurfaceDescriptorT<S>>{d},
                          std::vector<SurfaceDescriptorT<S>>{d2}, std::vector<int>{2}, S(1));
  check(adapted.uncovered_joints.empty() && adapted.targets.size() == 1, "Adaptation coverage");
  check((joint_positions(adapted.result.pose)[2] - goal).norm() < S(2e-4), "Adaptation IK target");
  for (int j = 1; j < 3; ++j)
    check(adapted.result.pose.local[j].translation == p.local[j].translation,
          "Bone lengths preserved");
}
int main() {
  try {
    path_tests();
    run<float>();
    run<double>();
    std::cout << checks << " registration and relationship checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
