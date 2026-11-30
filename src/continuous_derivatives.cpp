// SPDX-License-Identifier: MPL-2.0
#include <anima/rotations.h>
#include <anima/whole_body.h>
namespace anima {
namespace {
using V = Eigen::Vector3d;
struct AngularRate {
  V endpoint = V::Zero();
  double speed = 0, acceleration = 0;
};
template <class S> AngularRate angular(const Quat<S> &first, const Quat<S> &second) {
  const auto a = normalized(first), b = normalized(second);
  const V log =
      rotation_log<double>(a.template cast<double>().conjugate() * b.template cast<double>());
  const double theta = log.norm();
  AngularRate out{log, theta, 0};
  // Eigen normalizes a linear blend for near-identical rotations. Its angular
  // rate follows the argument of (1-u)+u*exp(i*theta/2).
  if (theta > 0 && std::abs(a.dot(b)) >= S(1) - std::numeric_limits<S>::epsilon()) {
    const double half = .5 * theta, c = std::cos(half), si = std::sin(half), minimum = .5 * (1 + c);
    out.endpoint = log * (2 * si / theta);
    out.speed = 2 * si / minimum;
    out.acceleration = 4 * si * (1 - c) / (minimum * minimum);
  }
  return out;
}
struct Segment {
  double speed = 0, acceleration = 0;
  V begin = V::Zero(), end = V::Zero();
};
template <class S>
Segment rates(const SampledMotionT<S> &m, std::size_t frame, const TemporalDerivativeLimit &limit) {
  Segment out;
  const auto a = m.frame(frame), b = m.frame(frame + 1);
  if (limit.space == TemporalDerivativeSpace::LocalRotation) {
    const auto rate = angular(a[limit.joint].rotation, b[limit.joint].rotation);
    out.begin = out.end = rate.endpoint;
    out.speed = rate.speed;
    out.acceleration = rate.acceleration;
  } else {
    double radius = 0;
    V x0 = V::Zero(), x1 = V::Zero();
    for (int j = limit.joint; j >= 0; j = m.skeleton->joints()[j].parent) {
      const auto &p = a[j], &q = b[j];
      const V t0 = p.translation.template cast<double>(),
              t1 = q.translation.template cast<double>();
      const V s0 = p.scale.template cast<double>(), s1 = q.scale.template cast<double>(),
              ds = s1 - s0;
      const auto omega = angular(p.rotation, q.rotation);
      const double s = std::max(s0.cwiseAbs().maxCoeff(), s1.cwiseAbs().maxCoeff()),
                   d = ds.cwiseAbs().maxCoeff();
      const double linear = omega.speed * s + d;
      out.acceleration =
          s * out.acceleration + 2 * linear * out.speed +
          ((omega.speed * omega.speed + omega.acceleration) * s + 2 * omega.speed * d) * radius;
      out.speed = s * out.speed + linear * radius + (t1 - t0).norm();
      radius = s * radius + std::max(t0.norm(), t1.norm());
      auto propagate = [&](const Quat<S> &rotation, const V &scale, const V &translation, V &x,
                           V &velocity) {
        const V scaled = scale.cwiseProduct(x);
        const auto r = rotation.template cast<double>().normalized();
        velocity =
            t1 - t0 +
            r * (omega.endpoint.cross(scaled) + ds.cwiseProduct(x) + scale.cwiseProduct(velocity));
        x = translation + r * scaled;
      };
      propagate(p.rotation, s0, t0, x0, out.begin);
      propagate(q.rotation, s1, t1, x1, out.end);
    }
  }
  out.speed /= m.interval;
  out.acceleration /= m.interval * m.interval;
  out.begin /= m.interval;
  out.end /= m.interval;
  if (!std::isfinite(out.speed) || !std::isfinite(out.acceleration) || !out.begin.allFinite() ||
      !out.end.allFinite())
    throw std::overflow_error("Nonfinite continuous derivative");
  return out;
}
} // namespace
template <class S>
std::vector<TemporalIntervalReport>
continuous_temporal_limits(const SampledMotionT<S> &m,
                           const std::vector<TemporalDerivativeLimit> &limits) {
  validate(m);
  std::vector<TemporalIntervalReport> reports;
  for (const auto &l : limits) {
    if (l.joint < 0 || std::size_t(l.joint) >= m.skeleton->size() ||
        (l.order != 1 && l.order != 2) ||
        (l.space != TemporalDerivativeSpace::WorldPosition &&
         l.space != TemporalDerivativeSpace::LocalRotation) ||
        !std::isfinite(l.maximum) || l.maximum < 0 || !std::isfinite(l.tolerance) ||
        l.tolerance < 0)
      throw std::invalid_argument("Invalid continuous temporal limit");
    TemporalIntervalReport report;
    report.limit = l;
    V previous = V::Zero();
    double lower = 0;
    for (std::size_t f = 0; f + 1 < m.frames(); ++f) {
      const auto v = rates(m, f, l);
      report.upper = std::max(report.upper, l.order == 1 ? v.speed : v.acceleration);
      if (l.order == 1) {
        const double attained = std::max(v.begin.norm(), v.end.norm());
        if (attained > lower) {
          lower = attained;
          report.witness_frame = f;
        }
      } else if (f) {
        const double jump = (v.begin - previous).norm();
        report.largest_velocity_jump = std::max(report.largest_velocity_jump, jump);
        const double numerical =
            64 * std::numeric_limits<double>::epsilon() * (1 + v.begin.norm() + previous.norm());
        if (jump > numerical) {
          lower = report.upper = std::numeric_limits<double>::infinity();
          report.witness_frame = f;
        } else if (jump > 0 && report.status != TemporalBoundStatus::ExceedsLimit)
          report.status = TemporalBoundStatus::Unresolved;
      }
      previous = v.end;
    }
    if (lower > l.maximum + l.tolerance)
      report.status = TemporalBoundStatus::ExceedsLimit;
    else if (report.upper > l.maximum + l.tolerance)
      report.status = TemporalBoundStatus::Unresolved;
    reports.push_back(report);
  }
  return reports;
}
template std::vector<TemporalIntervalReport>
continuous_temporal_limits(const SampledMotionT<float> &,
                           const std::vector<TemporalDerivativeLimit> &);
template std::vector<TemporalIntervalReport>
continuous_temporal_limits(const SampledMotionT<double> &,
                           const std::vector<TemporalDerivativeLimit> &);
} // namespace anima
