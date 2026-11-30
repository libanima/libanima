// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/geometry.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>
namespace anima {
template <class S> SurfaceQueryT<S> surface_query(const GeometryT<S> &shape, const Vec3<S> &p) {
  if (!p.allFinite())
    throw std::invalid_argument("Nonfinite query point");
  auto out = std::visit(
      [&](const auto &g) -> SurfaceQueryT<S> {
        using G = std::decay_t<decltype(g)>;
        SurfaceQueryT<S> r;
        if constexpr (std::is_same_v<G, PlaneT<S>>) {
          if (!g.normal.allFinite() || std::abs(g.normal.squaredNorm() - 1) > S(1e-5) ||
              !std::isfinite(g.offset))
            throw std::invalid_argument("Plane requires unit normal and finite offset");
          r.normal = g.normal;
          r.distance = g.normal.dot(p) - g.offset;
          r.point = p - r.distance * r.normal;
        } else {
          Vec3<S> center, fallback = Vec3<S>::UnitX();
          if (!std::isfinite(g.radius) || g.radius < 0)
            throw std::invalid_argument("Invalid obstacle radius");
          if constexpr (std::is_same_v<G, SphereT<S>>) {
            center = g.center;
          } else {
            if (!g.first.allFinite() || !g.second.allFinite())
              throw std::invalid_argument("Invalid capsule endpoints");
            Vec3<S> axis = g.second - g.first;
            S length = axis.stableNorm();
            if (!std::isfinite(length))
              throw std::overflow_error("Capsule length overflow");
            if (length > 0) {
              axis /= length;
              S along = std::clamp<S>((p - g.first).dot(axis), 0, length);
              center = g.first + along * axis;
              fallback = axis.unitOrthogonal();
            } else
              center = g.first;
          }
          if (!center.allFinite())
            throw std::invalid_argument("Invalid obstacle center");
          Vec3<S> delta = p - center;
          S distance = delta.stableNorm();
          r.normal = distance > S(0) ? Vec3<S>(delta / distance) : fallback;
          r.distance = distance - g.radius;
          r.point = center + g.radius * r.normal;
        }
        if (!std::isfinite(r.distance) || !r.normal.allFinite() || !r.point.allFinite())
          throw std::overflow_error("Surface query overflow");
        return r;
      },
      shape);
  return out;
}
template <class S>
std::vector<PenetrationT<S>> penetrations(const PoseT<S> &p,
                                          const std::vector<JointCollider> &colliders,
                                          const std::vector<GeometryT<S>> &obstacles) {
  validate(p);
  auto g = forward_kinematics(p);
  std::vector<PenetrationT<S>> out;
  for (const auto &o : obstacles)
    (void)surface_query<S>(o, Vec3<S>::Zero());
  for (size_t k = 0; k < colliders.size(); ++k) {
    const auto &c = colliders[k];
    if (c.joint < 0 || c.joint >= int(p.local.size()) || !std::isfinite(c.radius) || c.radius < 0 ||
        !std::isfinite(S(c.radius)))
      throw std::invalid_argument("Invalid joint collider");
    for (size_t b = 0; b < obstacles.size(); ++b) {
      auto q = surface_query<S>(obstacles[b], Vec3<S>(g[c.joint].template block<3, 1>(0, 3)));
      S depth = S(c.radius) - q.distance;
      if (!std::isfinite(depth))
        throw std::overflow_error("Penetration overflow");
      if (depth > 0)
        out.push_back({k, b, c.joint, depth, q.normal});
    }
  }
  return out;
}
template <class S>
PenetrationCorrectionT<S>
correct_penetrations(const PoseT<S> &initial, const std::vector<JointCollider> &colliders,
                     const std::vector<GeometryT<S>> &obstacles,
                     const std::vector<IKTargetT<S>> &preserve, const PenetrationOptions &o) {
  validate(initial);
  if (o.max_iterations < 0 || !std::isfinite(o.tolerance) || o.tolerance <= 0)
    throw std::invalid_argument("Invalid penetration options");
  PenetrationCorrectionT<S> out;
  out.pose = enforce_joint_limits(initial, o.solver.limits);
  if (!preserve.empty()) {
    auto validate_options = o.solver;
    validate_options.max_iterations = 0;
    (void)solve_ik(out.pose, preserve, validate_options);
  }
  auto measure = [&](PenetrationCorrectionT<S> &r) {
    r.remaining = penetrations(r.pose, colliders, obstacles);
    double cost = 0;
    bool reached = true;
    for (const auto &p : r.remaining) {
      cost += double(p.depth) * double(p.depth);
      reached = reached && p.depth <= o.tolerance;
    }
    auto g = forward_kinematics(r.pose);
    r.position_residuals.clear();
    r.orientation_residuals.clear();
    for (const auto &t : preserve) {
      S a = t.position ? (*t.position - g[t.joint].template block<3, 1>(0, 3)).stableNorm() : S(0);
      S b = t.orientation ? angular_distance(
                                *t.orientation,
                                normalized(Quat<S>(Mat3<S>(g[t.joint].template block<3, 3>(0, 0)))))
                          : S(0);
      r.position_residuals.push_back(a);
      r.orientation_residuals.push_back(b);
      cost += double(t.position_weight) * a * a + double(t.orientation_weight) * b * b;
      reached = reached && a <= o.solver.position_tolerance && b <= o.solver.orientation_tolerance;
    }
    return std::make_pair(cost, reached);
  };
  double best_cost = std::numeric_limits<double>::infinity();
  auto best = out;
  IKStateT<S> state;
  for (int it = 0; it <= o.max_iterations; ++it) {
    out.iterations = it;
    auto measured = measure(out);
    if (measured.first < best_cost) {
      best_cost = measured.first;
      best = out;
    }
    if (measured.second) {
      out.status = SolverStatus::Converged;
      return out;
    }
    if (it == o.max_iterations)
      break;
    auto targets = preserve;
    auto g = forward_kinematics(out.pose);
    for (const auto &p : out.remaining)
      if (p.depth > o.tolerance) {
        IKTargetT<S> t;
        t.joint = p.joint;
        t.position = g[p.joint].template block<3, 1>(0, 3) + p.depth * p.normal;
        targets.push_back(t);
      }
    if (targets.empty())
      break;
    auto result = solve_ik(out.pose, targets, state, o.solver);
    bool unchanged = true;
    for (size_t j = 0; j < out.pose.local.size(); ++j)
      if (angular_distance(out.pose.local[j].rotation, result.pose.local[j].rotation) > S(1e-7))
        unchanged = false;
    out.pose = result.pose;
    if (unchanged) {
      out.iterations = it + 1;
      auto v = measure(out);
      if (v.second) {
        out.status = SolverStatus::Converged;
        return out;
      }
      if (v.first < best_cost) {
        best = out;
        best_cost = v.first;
      }
      best.status = SolverStatus::Stalled;
      best.iterations = it + 1;
      return best;
    }
  }
  best.iterations = o.max_iterations;
  best.status = SolverStatus::IterationLimit;
  return best;
}
#define I(S)                                                                                       \
  template SurfaceQueryT<S> surface_query(const GeometryT<S> &, const Vec3<S> &);                  \
  template std::vector<PenetrationT<S>> penetrations(                                              \
      const PoseT<S> &, const std::vector<JointCollider> &, const std::vector<GeometryT<S>> &);    \
  template PenetrationCorrectionT<S> correct_penetrations(                                         \
      const PoseT<S> &, const std::vector<JointCollider> &, const std::vector<GeometryT<S>> &,     \
      const std::vector<IKTargetT<S>> &, const PenetrationOptions &);
I(float) I(double)
#undef I
} // namespace anima
