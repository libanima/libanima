// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <Eigen/LU>
#include <algorithm>
#include <anima/gait.h>
#include <cmath>

namespace anima::balance_detail {
using V = Eigen::Vector3d;
using Q = Eigen::Quaterniond;
inline Q rotate(const V &v) {
  const double angle = v.norm();
  return angle > 1e-15 ? Q(Eigen::AngleAxisd(angle, v / angle)) : Q::Identity();
}
inline V log_rotation(Q q) {
  if (q.w() < 0)
    q.coeffs() *= -1;
  Eigen::AngleAxisd rotation(q.normalized());
  return rotation.angle() * rotation.axis();
}
struct FootForce {
  size_t id;
  V anchor;
  double weight;
  V slope;
  V force = V::Zero();
};
// Feet and forces are constant within a cell. Gravity and their resultant
// produce a parabolic center path, so the moment about the center is quadratic.
struct ForceCell {
  double begin = 0, end = 0;
  std::vector<FootForce> feet;
  V resultant = V::Zero(), acceleration = V::Zero(), external_moment = V::Zero();
  BalanceState initial;
  double length() const { return end - begin; }
  BalanceState advance(double t, double inertia) const {
    auto state = initial;
    const V m0 = external_moment - initial.center.cross(resultant);
    const V m1 = -initial.velocity.cross(resultant);
    const V m2 = -.5 * acceleration.cross(resultant);
    state.center += t * (state.velocity + .5 * t * acceleration);
    state.velocity += t * acceleration;
    state.angular_momentum += t * (m0 + t * (.5 * m1 + t * m2 / 3.));
    const V rotation =
        (t / inertia) * (initial.angular_momentum + t * (.5 * m0 + t * (m1 / 6. + t * m2 / 12.)));
    state.orientation = (rotate(rotation) * initial.orientation).normalized();
    return state;
  }
};
struct ForceCycle {
  double period, mass, gravity, inertia;
  V travel, up;
  std::vector<ForceCell> cells;
  ForceCycle(double p, V speed, V vertical, double m, double g, double i)
      : period(p), mass(m), gravity(g), inertia(i), travel(speed), up(vertical) {}
  void solve(const V &start, double friction, double cap) {
    const double weight = mass * gravity * period;
    auto impulse = [&](double factor) {
      double sum = 0;
      for (const auto &cell : cells)
        for (const auto &f : cell.feet)
          sum += cell.length() * std::min(cap, factor * f.weight);
      return sum;
    };
    double capacity = 0;
    for (const auto &cell : cells)
      if (!cell.feet.empty())
        capacity += cell.length() * cell.feet.size() * cap;
    if (capacity < weight)
      throw std::domain_error("Stance force limit cannot support the requested mass and gait");
    double scale = weight / impulse(1.);
    if (!std::isfinite(scale))
      throw std::domain_error("Gait cycle has no support impulse");
    if (std::isfinite(cap)) {
      double lo = 0, hi = scale;
      while (impulse(hi) < weight * (1 - 1e-14)) {
        hi *= 2;
        if (!std::isfinite(hi))
          throw std::domain_error("Unrepresentable stance force");
      }
      for (int i = 0; i < 60; ++i) {
        double mid = .5 * (lo + hi);
        if (impulse(mid) < weight)
          lo = mid;
        else
          hi = mid;
      }
      scale = hi;
    }
    // A travelling periodic orbit has zero net horizontal impulse and zero
    // net yaw impulse about its moving origin. Project both out before scaling
    // tangential reactions to the Coulomb limit.
    V average_slope = V::Zero(), pressure = V::Zero();
    for (auto &cell : cells)
      for (auto &f : cell.feet) {
        f.weight = std::min(cap, scale * f.weight);
        const double fraction = f.weight * cell.length() / weight;
        average_slope += fraction * f.slope;
        pressure += fraction * (f.anchor - .5 * (cell.begin + cell.end) * travel);
      }
    double yaw = 0, spread = 0;
    auto lever = [&](const ForceCell &cell, const FootForce &f) -> V {
      const V p = f.anchor - .5 * (cell.begin + cell.end) * travel - pressure;
      return p - up * up.dot(p);
    };
    for (auto &cell : cells)
      for (auto &f : cell.feet) {
        const V r = lever(cell, f);
        f.slope -= average_slope;
        yaw += f.weight * cell.length() * r.cross(f.slope).dot(up);
        spread += f.weight * cell.length() * r.squaredNorm();
      }
    double steepest = 0;
    for (auto &cell : cells)
      for (auto &f : cell.feet) {
        if (spread > 0)
          f.slope -= (yaw / spread) * up.cross(lever(cell, f));
        steepest = std::max(steepest, f.slope.norm());
      }
    const double fraction = steepest > friction ? friction / steepest : 1.;
    BalanceState start_state;
    start_state.center = start;
    start_state.velocity = travel;
    for (auto &cell : cells) {
      for (auto &f : cell.feet) {
        f.force = f.weight * (up + fraction * f.slope);
        cell.resultant += f.force;
        cell.external_moment += f.anchor.cross(f.force);
      }
      cell.acceleration = cell.resultant / mass - gravity * up;
      start_state.velocity -=
          cell.acceleration * cell.length() * (1. - .5 * (cell.begin + cell.end) / period);
    }
    auto integrate = [&](BalanceState state) {
      for (auto &cell : cells) {
        cell.initial = state;
        state = cell.advance(cell.length(), inertia);
      }
      return state;
    };
    auto end = integrate(start_state);
    start_state.center += up.cross(end.angular_momentum) / weight;
    // Shoot for periodic attitude. Initial momentum is free and the torque is
    // determined exclusively by the stance forces and the center trajectory.
    for (int i = 0; i < 12; ++i) {
      const V drift = log_rotation(integrate(start_state).orientation);
      if (drift.norm() < 1e-11)
        break;
      const double delta = 1e-6 * inertia / period;
      Eigen::Matrix3d j;
      for (int k = 0; k < 3; ++k) {
        auto probe = start_state;
        probe.angular_momentum[k] += delta;
        j.col(k) = (log_rotation(integrate(probe).orientation) - drift) / delta;
      }
      start_state.angular_momentum -= j.fullPivLu().solve(drift);
    }
    end = integrate(start_state);
    if (!end.center.allFinite() || log_rotation(end.orientation).norm() > 1e-6 ||
        (end.angular_momentum - start_state.angular_momentum).norm() > 1e-7 * (1. + weight))
      throw std::domain_error("No periodic centroidal orientation for the given supports");
    V mean_angle = V::Zero();
    for (const auto &cell : cells)
      mean_angle += cell.length() / period *
                    log_rotation(cell.advance(.5 * cell.length(), inertia).orientation);
    start_state.orientation = rotate(-mean_angle);
    integrate(start_state);
  }
  // Select cells by their actual touchdown and release times, including the return to phase zero.
  size_t locate(double &t, double &cycles) const {
    cycles = std::floor(t / period);
    t -= cycles * period;
    if (t < 0)
      t = 0;
    if (t >= period) {
      ++cycles;
      t = 0;
    }
    auto it = std::upper_bound(cells.begin(), cells.end(), t,
                               [](double time, const ForceCell &c) { return time < c.end; });
    return std::min(size_t(it - cells.begin()), cells.size() - 1);
  }
  BalanceState at(double time) const {
    double phase = time, cycles = 0;
    const auto &c = cells[locate(phase, cycles)];
    auto state = c.advance(std::clamp(phase - c.begin, 0., c.length()), inertia);
    state.center += cycles * period * travel;
    return state;
  }
  BalanceStep forces(double a, double b, size_t limbs) const {
    std::vector<V> impulses(limbs, V::Zero());
    double phase = a, cycles = 0;
    size_t i = locate(phase, cycles);
    long double left = b - a;
    while (left > 0) {
      const auto &cell = cells[i];
      const double dt = std::min(double(left), std::max(0., cell.end - phase));
      for (const auto &f : cell.feet)
        impulses[f.id] += dt * f.force;
      left -= dt;
      if (left <= 1e-14 * (b - a))
        break;
      i = (i + 1) % cells.size();
      phase = cells[i].begin;
    }
    BalanceStep report;
    for (size_t j = 0; j < limbs; ++j)
      if (impulses[j].squaredNorm() > 0) {
        const V f = impulses[j] / (b - a);
        report.support_indices.push_back(j);
        report.forces.push_back(f);
        report.resultant += f;
      }
    const auto first = at(a), last = at(b);
    report.torque = (last.angular_momentum - first.angular_momentum) / (b - a);
    report.force_error =
        (mass * ((last.velocity - first.velocity) / (b - a) + gravity * up) - report.resultant)
            .norm();
    return report;
  }
};
} // namespace anima::balance_detail
