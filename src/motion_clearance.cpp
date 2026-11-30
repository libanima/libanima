// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/motion_clearance.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>

namespace anima {
namespace {
using V = Eigen::Vector3d;
double point_segment(const V &p, const V &a, const V &b) {
  const V d = b - a;
  const double t = d.squaredNorm() > 0 ? std::clamp((p - a).dot(d) / d.squaredNorm(), 0., 1.) : 0;
  return (p - a - t * d).norm();
}
template <class S> double chord_distance(const GeometryT<S> &geometry, const V &a, const V &b) {
  return std::visit(
      [&](const auto &g) -> double {
        using G = std::decay_t<decltype(g)>;
        if constexpr (std::is_same_v<G, PlaneT<S>>) {
          return std::min(g.normal.template cast<double>().dot(a),
                          g.normal.template cast<double>().dot(b)) -
                 double(g.offset);
        } else if constexpr (std::is_same_v<G, SphereT<S>>) {
          return point_segment(g.center.template cast<double>(), a, b) - double(g.radius);
        } else {
          const V c = g.first.template cast<double>(), d = g.second.template cast<double>();
          const V u = b - a, v = d - c, w = a - c;
          const double uu = u.squaredNorm(), vv = v.squaredNorm(), uv = u.dot(v);
          const double determinant = uu * vv - uv * uv;
          // Nearly parallel lines have an ill-conditioned unconstrained minimum.
          // The midpoint Lipschitz bound remains conservative in that case.
          if (determinant <= 1e-12 * uu * vv)
            return point_segment((a + b) * .5, c, d) - .5 * u.norm() - double(g.radius);
          double distance = std::min({point_segment(a, c, d), point_segment(b, c, d),
                                      point_segment(c, a, b), point_segment(d, a, b)});
          const double uw = u.dot(w), vw = v.dot(w);
          const double s = (uv * vw - vv * uw) / determinant, t = (uu * vw - uv * uw) / determinant;
          if (s >= 0 && s <= 1 && t >= 0 && t <= 1)
            distance = std::min(distance, (w + s * u - t * v).norm());
          return distance - double(g.radius);
        }
      },
      geometry);
}
// Bound the point's second derivative with respect to interval fraction.
// For a rotation of angle theta, w=4*tan(theta/4) bounds both slerp angular
// speed and normalized-lerp speed. The latter is Eigen's small-angle fallback;
// ||R''|| <= 2*w*w also covers its angular acceleration. Affine product rules
// below include signed, anisotropic, and changing local scale channels.
template <class S>
double chord_error(const PoseT<S> &a, const PoseT<S> &b, const SkinPointT<S> &point) {
  double acceleration = 0, magnitude = 0;
  for (const auto &influence : point.influences) {
    double r = influence.local.template cast<double>().norm(), v = 0, acc = 0;
    for (int j = influence.joint; j >= 0; j = a.skeleton->joints()[j].parent) {
      const auto &x = a.local[j], &y = b.local[j];
      const double scale = std::max(x.scale.cwiseAbs().maxCoeff(), y.scale.cwiseAbs().maxCoeff());
      const double rate = (x.scale - y.scale).cwiseAbs().maxCoeff();
      const double angle = angular_distance(x.rotation, y.rotation);
      const double w = 4 * std::tan(angle * .25) * (1 + 16 * std::numeric_limits<S>::epsilon());
      const double sv = scale * v + rate * r;
      acc = scale * acc + 2 * rate * v + 2 * w * sv + 2 * w * w * scale * r;
      v = sv + w * scale * r + (x.translation - y.translation).norm();
      r = scale * r + std::max(x.translation.norm(), y.translation.norm());
    }
    acceleration += double(influence.weight) * acc;
    magnitude += double(influence.weight) * r;
  }
  // A twice differentiable path lies within max||p''||/8 of its chord.
  return acceleration * .125 + 32 * std::numeric_limits<S>::epsilon() * (1 + magnitude);
}
template <class S> struct Checker {
  const SampledMotionT<S> &motion;
  const MotionClearanceOptions &options;
  std::size_t queries = 0;
  struct Value {
    PoseT<S> pose;
    V point;
    double gap = 0;
  };
  std::optional<Value> evaluate(double time, const PointSeparationT<S> &c) {
    if (queries >= options.max_queries)
      return std::nullopt;
    ++queries;
    auto pose = sample(motion, time);
    const auto p = skin_point(pose, c.point);
    const double gap = surface_query(c.obstacle, p).distance - c.clearance;
    return Value{std::move(pose), p.template cast<double>(), gap};
  }
  ClearanceState interval(double begin, double end, const Value &a, const Value &b,
                          const PointSeparationT<S> &c, int depth,
                          MotionClearanceIntervalT<S> &report) {
    for (const auto &entry : {std::pair<double, const Value *>{begin, &a}, {end, &b}})
      if (entry.second->gap < -options.tolerance) {
        report.witness_time = entry.first;
        report.witness_gap = S(entry.second->gap);
        return ClearanceState::Violation;
      }
    const auto *plane = std::get_if<PlaneT<S>>(&c.obstacle);
    const double lipschitz = plane ? plane->normal.template cast<double>().norm() : 1.;
    const double lower = chord_distance(c.obstacle, a.point, b.point) - double(c.clearance) -
                         lipschitz * chord_error(a.pose, b.pose, c.point);
    if (std::isfinite(lower) && lower >= -options.tolerance)
      return ClearanceState::Clear;
    const double middle = (begin + end) * .5;
    auto m = evaluate(middle, c);
    if (!m)
      return ClearanceState::Unresolved;
    if (m->gap < -options.tolerance) {
      report.witness_time = middle;
      report.witness_gap = S(m->gap);
      return ClearanceState::Violation;
    }
    if (depth >= options.max_depth || end - begin <= options.minimum_interval || middle <= begin ||
        middle >= end)
      return ClearanceState::Unresolved;
    const auto left = interval(begin, middle, a, *m, c, depth + 1, report);
    if (left == ClearanceState::Violation)
      return left;
    const auto right = interval(middle, end, *m, b, c, depth + 1, report);
    if (right == ClearanceState::Violation)
      return right;
    return left == ClearanceState::Clear && right == ClearanceState::Clear
               ? ClearanceState::Clear
               : ClearanceState::Unresolved;
  }
};
} // namespace
template <class S> bool MotionClearanceReportT<S>::clear() const {
  return std::all_of(intervals.begin(), intervals.end(),
                     [](const auto &i) { return i.state == ClearanceState::Clear; });
}
template <class S> bool MotionClearanceReportT<S>::has_violation() const {
  return std::any_of(intervals.begin(), intervals.end(),
                     [](const auto &i) { return i.state == ClearanceState::Violation; });
}
template <class S>
MotionClearanceReportT<S> motion_clearance(const SampledMotionT<S> &motion,
                                           const std::vector<PointSeparationT<S>> &constraints,
                                           const MotionClearanceOptions &options) {
  validate(motion);
  if (motion.frames() < 2 || options.max_depth < 0 || options.max_queries < 1 ||
      !std::isfinite(options.tolerance) || options.tolerance < 0 ||
      !std::isfinite(options.minimum_interval) || options.minimum_interval <= 0)
    throw std::invalid_argument("Invalid motion clearance request");
  for (const auto &c : constraints) {
    validate(c.point, *motion.skeleton);
    (void)surface_query(c.obstacle, Vec3<S>(Vec3<S>::Zero()));
    if (!std::isfinite(c.clearance) || c.clearance < 0 || !std::isfinite(c.weight) || c.weight < 0)
      throw std::invalid_argument("Invalid motion clearance constraint");
  }
  MotionClearanceReportT<S> report;
  Checker<S> checker{motion, options};
  for (std::size_t k = 0; k < constraints.size(); ++k) {
    if (constraints[k].weight == 0)
      continue;
    auto a = checker.evaluate(motion.start, constraints[k]);
    for (std::size_t f = 0; f + 1 < motion.frames(); ++f) {
      MotionClearanceIntervalT<S> interval;
      interval.constraint = k;
      interval.begin = motion.start + f * motion.interval;
      interval.end = motion.start + (f + 1) * motion.interval;
      auto b = checker.evaluate(interval.end, constraints[k]);
      if (a && b)
        interval.state =
            checker.interval(interval.begin, interval.end, *a, *b, constraints[k], 0, interval);
      report.intervals.push_back(std::move(interval));
      a = std::move(b);
    }
  }
  report.queries = checker.queries;
  return report;
}
#define I(S)                                                                                       \
  template struct MotionClearanceReportT<S>;                                                       \
  template MotionClearanceReportT<S> motion_clearance(const SampledMotionT<S> &,                   \
                                                      const std::vector<PointSeparationT<S>> &,    \
                                                      const MotionClearanceOptions &);
I(float) I(double)
#undef I
} // namespace anima
