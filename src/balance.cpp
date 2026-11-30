// SPDX-License-Identifier: MPL-2.0
#include "balance_cycle.h"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <anima/gait.h>
#include <anima/kinematics.h>
#include <cmath>

namespace anima {
namespace {
using V = Eigen::Vector3d;
void check_balance(const BalanceOptions &o) {
  if (!(o.mass > 0) || !std::isfinite(o.mass) || !(o.normal_force_limit >= 0) ||
      !std::isfinite(o.friction) || o.friction < 0 || o.substeps < 1 || o.substeps > 1024 ||
      o.force_iterations < 1 || o.force_iterations > 100000 || !(o.gravity > 0) ||
      !std::isfinite(o.gravity))
    throw std::invalid_argument("Invalid balance mass, contact model, or integration settings");
  for (double k : {o.position_gain, o.velocity_gain, o.rotation_gain, o.angular_gain})
    if (!std::isfinite(k) || k < 0)
      throw std::invalid_argument("Invalid balance gain");
}
V project_force(const V &f, const V &n, double mu, double cap) {
  const double z = f.dot(n);
  const V tangent = f - z * n;
  const double r = tangent.norm();
  // Euclidean projection onto a capped, circular Coulomb cone.
  const double normal = std::clamp(r <= mu * z ? z : (z + mu * r) / (1 + mu * mu), 0., cap);
  return normal * n + (r > 0 ? std::min(1., mu * normal / r) : 0.) * tangent;
}
} // namespace
BalanceStep step_balance(BalanceState &state, const std::vector<BalanceSupport> &supports,
                         const V &center, const V &velocity, const V &gravity, double inertia,
                         double dt, const BalanceOptions &o) {
  check_balance(o);
  if (!state.center.allFinite() || !state.velocity.allFinite() ||
      !state.angular_momentum.allFinite() || !state.orientation.coeffs().allFinite() ||
      std::abs(state.orientation.norm() - 1) > 1e-8 || !center.allFinite() ||
      !velocity.allFinite() || !gravity.allFinite() || !(dt > 0) || !std::isfinite(dt) ||
      !(inertia > 0) || !std::isfinite(inertia))
    throw std::invalid_argument("Invalid centroidal state or command");
  const V wanted = o.mass * (o.position_gain * (center - state.center) +
                             o.velocity_gain * (velocity - state.velocity) - gravity);
  auto q = state.orientation.normalized();
  if (q.w() < 0)
    q.coeffs() *= -1;
  const Eigen::AngleAxisd angle(q);
  const V moment = -o.rotation_gain * inertia * angle.angle() * angle.axis() -
                   o.angular_gain * state.angular_momentum;
  const double length = std::sqrt(inertia / o.mass);
  BalanceStep out;
  std::vector<V> arms;
  double lipschitz = 0;
  for (const auto &s : supports) {
    if (!s.position.allFinite() || !s.normal.allFinite() || std::abs(s.normal.norm() - 1) > 1e-8)
      throw std::invalid_argument("Invalid support point or normal");
    arms.push_back(s.position - state.center);
    lipschitz += 1 + arms.back().squaredNorm() / (length * length);
  }
  const size_t count = arms.size();
  out.forces.assign(count, V::Zero());
  for (size_t i = 0; i < count; ++i)
    out.support_indices.push_back(i);
  if (count) {
    // Minimize squared force and length-normalized moment residuals subject to each foot's cone.
    std::vector<V> search(count), previous(count);
    for (size_t i = 0; i < count; ++i)
      out.forces[i] = project_force(wanted / double(count), supports[i].normal, o.friction,
                                    o.normal_force_limit);
    search = out.forces;
    double acceleration = 1;
    for (int iter = 0; iter < o.force_iterations; ++iter) {
      V f = -wanted, t = -moment;
      for (size_t i = 0; i < count; ++i) {
        f += search[i];
        t += arms[i].cross(search[i]);
      }
      previous = out.forces;
      const double next = (1 + std::sqrt(1 + 4 * acceleration * acceleration)) * .5;
      double change = 0;
      for (size_t i = 0; i < count; ++i) {
        const V gradient = f + t.cross(arms[i]) / (length * length);
        out.forces[i] = project_force(search[i] - gradient / lipschitz, supports[i].normal,
                                      o.friction, o.normal_force_limit);
        change = std::max(change, (out.forces[i] - previous[i]).norm());
        search[i] = out.forces[i] + ((acceleration - 1) / next) * (out.forces[i] - previous[i]);
      }
      if (change < 1e-10 * (1 + wanted.norm()))
        break;
      acceleration = next;
    }
  }
  for (size_t i = 0; i < count; ++i) {
    out.resultant += out.forces[i];
    out.torque += arms[i].cross(out.forces[i]);
  }
  out.force_error = (wanted - out.resultant).norm();
  out.torque_error = (moment - out.torque).norm();
  BalanceState next = state;
  const V acceleration = gravity + out.resultant / o.mass;
  next.center += dt * state.velocity + .5 * dt * dt * acceleration;
  next.velocity += dt * acceleration;
  const V rotation = dt * (state.angular_momentum + .5 * dt * out.torque) / inertia;
  if (rotation.norm() > 0)
    next.orientation =
        (Eigen::Quaterniond(Eigen::AngleAxisd(rotation.norm(), rotation.normalized())) *
         state.orientation)
            .normalized();
  next.angular_momentum += dt * out.torque;
  if (!next.center.allFinite() || !next.velocity.allFinite() ||
      !next.angular_momentum.allFinite() || !next.orientation.coeffs().allFinite() ||
      !std::isfinite(out.force_error) || !std::isfinite(out.torque_error))
    throw std::overflow_error("Unrepresentable balance integration");
  state = next;
  return out;
}
namespace {
using namespace balance_detail;
struct SupportLoad {
  std::vector<double> weights;
  double strength = 0;
  V point = V::Zero();
};
template <class S>
SupportLoad support_load(const GaitSampleT<S> &sample, const GaitPattern &pattern) {
  SupportLoad load;
  load.weights.resize(sample.stance.size());
  for (size_t i = 0; i < sample.stance.size(); ++i)
    if (sample.stance[i]) {
      const double u = sample.phases[i] / pattern.duty_factor[i];
      // Smooth loading through the first and last fifth of stance.
      const double v = std::clamp(5. * std::min(u, 1. - u), 0., 1.);
      const double w = v * v * (3. - 2. * v);
      load.weights[i] = w;
      load.point += w * sample.foot_targets[i].template cast<double>();
      load.strength += w;
    }
  if (load.strength > 0) {
    load.point /= load.strength;
    for (auto &w : load.weights)
      w /= load.strength;
  }
  load.strength = std::min(1., load.strength);
  return load;
}
double vertical_envelope(double t, const SupportLoad &contact, const GaitOptions &gait,
                         double gravity) {
  const double omega = 2 * std::acos(-1.) / gait.period;
  return contact.strength *
         std::max(0., 1. + 2 * omega * omega * gait.body_bounce / gravity *
                               std::cos(2 * (omega * t + 2 * std::acos(-1.) * gait.phase)));
}
template <class S, class Centroid>
ForceCycle plan_balance(const GaitRigT<S> &rig, const GaitPattern &pattern, const GaitOptions &gait,
                        const BalanceOptions &o, double fps, double inertia, Centroid centroid) {
  const V up = rig.up.template cast<double>();
  const V travel = gait.speed * rig.forward.template cast<double>();
  const double resolution = std::ceil(
      std::max({96., gait.period * fps * o.substeps,
                8. / *std::min_element(pattern.duty_factor.begin(), pattern.duty_factor.end())}));
  if (!(resolution <= 8192))
    throw std::length_error("Gait support sampling exceeds cycle budget");
  const int n = int(resolution);
  const double h = gait.period / n;
  std::vector<V> centers(n);
  std::vector<double> load(n), height(n);
  std::vector<V> cop(n);
  struct Reach {
    V hip, foot;
    double length;
  };
  std::vector<std::vector<Reach>> reach(n);
  double rest_height = 0, mean = 0;
  for (int i = 0; i < n; ++i) {
    const double t = i * h;
    const auto sample = sample_gait(rig, pattern, t, gait);
    const auto support = support_load(sample, pattern);
    cop[i] = support.point - t * travel;
    mean += load[i] = vertical_envelope(t, support, gait, o.gravity);
    const auto positions = joint_positions(sample.pose);
    const V center = centroid(sample.pose);
    rest_height += center.dot(up) / n;
    for (size_t j = 0; j < rig.limbs.size(); ++j) {
      auto chain = rig.limbs[j].chain;
      reach[i].push_back({positions[chain[0]].template cast<double>() - center,
                          sample.foot_targets[j].template cast<double>() - t * travel,
                          double((positions[chain[0]] - positions[chain[1]]).norm() +
                                 (positions[chain[1]] - positions[chain[2]]).norm())});
    }
  }
  if (!(mean > 0))
    throw std::domain_error("Gait cycle has no support impulse");
  const double vertical_scale = o.gravity * n / mean;
  // Periodic vertical impulses carry one cycle of weight. During flight acceleration equals
  // gravity.
  double slope = 0;
  for (int i = 0; i < n; ++i) {
    load[i] *= vertical_scale;
    slope -= h * (n - i) * (load[i] - o.gravity) / n;
  }
  double y = 0;
  for (int i = 0; i < n; ++i) {
    height[i] = y;
    slope += h * (load[i] - o.gravity);
    y += h * slope;
  }
  double elevation = rest_height - *std::max_element(height.begin(), height.end());
  for (int pass = 0; pass < 4; ++pass) {
    // Centroidal balance with zero net moment gives x'' = load * (x - p) / h_com.
    // A periodic boundary in the travelling frame eliminates inverted-pendulum drift.
    Eigen::SparseMatrix<double> system(n, n);
    std::vector<Eigen::Triplet<double>> entries;
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, 3);
    for (int i = 0; i < n; ++i) {
      double k = 0;
      if (load[i] > 0) {
        const double lever = elevation + height[i] - cop[i].dot(up);
        if (!(lever > 0))
          throw std::domain_error("No reachable center of mass above the gait supports");
        k = h * h * load[i] / lever;
      }
      entries.emplace_back(i, i, 2 + k);
      entries.emplace_back(i, (i + 1) % n, -1);
      entries.emplace_back(i, (i + n - 1) % n, -1);
      rhs.row(i) = k * (cop[i] - up * up.dot(cop[i])).transpose();
    }
    system.setFromTriplets(entries.begin(), entries.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(system);
    if (solver.info() != Eigen::Success)
      throw std::domain_error("Gait balance system has no periodic solution");
    const Eigen::MatrixXd horizontal = solver.solve(rhs);
    double ceiling = elevation;
    for (int i = 0; i < n; ++i) {
      const V x = horizontal.row(i);
      centers[i] = x + (elevation + height[i]) * up;
      for (const auto &leg : reach[i]) {
        V arm = x + leg.hip - leg.foot;
        arm -= up * up.dot(arm);
        const double radius = .99 * leg.length, horizontal2 = arm.squaredNorm();
        if (horizontal2 >= radius * radius)
          continue;
        ceiling = std::min(ceiling, (leg.foot - leg.hip).dot(up) +
                                        std::sqrt(radius * radius - horizontal2) - height[i]);
      }
    }
    if (ceiling >= elevation - 1e-6)
      break;
    elevation = ceiling;
  }
  // Each integration cell lies within a single contact configuration.
  std::vector<double> times;
  for (int i = 0; i <= n; ++i)
    times.push_back(i == n ? gait.period : i * h);
  for (size_t j = 0; j < pattern.touchdown.size(); ++j)
    for (double phase : {pattern.touchdown[j], pattern.touchdown[j] + pattern.duty_factor[j]}) {
      double v = phase - gait.phase;
      times.push_back((v - std::floor(v)) * gait.period);
    }
  std::sort(times.begin(), times.end());
  ForceCycle cycle(gait.period, travel, up, o.mass, o.gravity, inertia);
  double last = 0;
  for (double end : times) {
    if (end - last <= 1e-13 * gait.period)
      continue;
    const double t = .5 * (last + end);
    auto sample = sample_gait(rig, pattern, t, gait);
    auto support = support_load(sample, pattern);
    const double normal = vertical_envelope(t, support, gait, o.gravity);
    size_t i = std::min(size_t(t / h), size_t(n - 1)), j = (i + 1) % n;
    const double u = t / h - i;
    const V arm = (1 - u) * centers[i] + u * centers[j] + t * travel - support.point;
    ForceCell cell;
    cell.begin = last;
    cell.end = end;
    for (size_t leg = 0; leg < support.weights.size(); ++leg)
      if (support.weights[leg] > 0 && normal > 0) {
        if (!(arm.dot(up) > 0))
          throw std::domain_error("Center of mass must be above the supports");
        cell.feet.push_back({leg, sample.foot_targets[leg].template cast<double>(),
                             normal * support.weights[leg], arm / arm.dot(up) - up});
      }
    cycle.cells.push_back(std::move(cell));
    last = end;
  }
  cycle.solve(centers.front(), o.friction, o.normal_force_limit);
  return cycle;
}
} // namespace
template <class S>
BalancedGaitT<S> generate_balanced_gait(const GaitRigT<S> &rig, const GaitPattern &pattern,
                                        double duration, double fps, const GaitOptions &gait,
                                        const BalanceOptions &o) {
  check_balance(o);
  BalancedGaitT<S> out;
  out.motion = generate_gait(rig, pattern, duration, fps, gait);
  if (out.motion.frames() > 10000000u / size_t(o.substeps))
    throw std::length_error("Gait integration budget exceeded");
  out.motion.name = "Force-balanced gait";
  const auto initial = joint_positions(rig.calibration);
  // A uniform linear mass density along the calibrated links defines the body centroid.
  std::vector<double> fractions(initial.size(), 0.);
  double total = 0;
  for (size_t j = 0; j < initial.size(); ++j) {
    const int parent = rig.calibration.skeleton->joints()[j].parent;
    if (parent >= 0) {
      double l = (initial[j] - initial[parent]).norm();
      fractions[j] += .5 * l;
      fractions[parent] += .5 * l;
      total += l;
    }
  }
  if (!(total > 0))
    throw std::invalid_argument("Gait needs limbs of positive length");
  for (auto &w : fractions)
    w /= total;
  auto centroid = [&](const auto &pose) {
    V c = V::Zero();
    auto x = joint_positions(pose);
    for (size_t j = 0; j < x.size(); ++j)
      c += fractions[j] * x[j].template cast<double>();
    return c;
  };
  const V rest = centroid(rig.calibration);
  double inertia = 0;
  for (size_t j = 0; j < initial.size(); ++j)
    inertia += o.mass * fractions[j] * (initial[j].template cast<double>() - rest).squaredNorm();
  const auto cycle = plan_balance(rig, pattern, gait, o, fps, inertia, centroid);
  const double dt = 1 / (fps * o.substeps);
  for (size_t f = 0; f < out.motion.frames(); ++f) {
    const double time = f / fps;
    const auto state = cycle.at(time);
    if (f)
      for (int sub = 0; sub < o.substeps; ++sub) {
        const size_t index = (f - 1) * size_t(o.substeps) + sub;
        out.steps.push_back(cycle.forces(index * dt, (index + 1) * dt, rig.limbs.size()));
      }
    auto sample = sample_gait(rig, pattern, time, gait);
    auto pose = sample.pose;
    const V original = centroid(pose);
    const auto orientation = forward_rotations(pose);
    auto &root = pose.local.at(rig.root);
    root.translation =
        (state.center + state.orientation * (root.translation.template cast<double>() - original))
            .template cast<S>();
    root.rotation = (state.orientation.template cast<S>() * root.rotation).normalized();
    double foot_error = 0;
    for (int iter = 0; iter < 16; ++iter) {
      const V placed_root = pose.local[rig.root].translation.template cast<double>();
      const V rest_root = rig.calibration.local[rig.root].translation.template cast<double>();
      foot_error = 0;
      for (size_t j = 0; j < rig.limbs.size(); ++j) {
        const auto &leg = rig.limbs[j];
        IKTargetT<S> target;
        target.joint = leg.chain[2];
        target.position = sample.foot_targets[j];
        target.orientation = orientation.at(target.joint);
        auto opt = two_bone_options(leg);
        opt.pole_target =
            placed_root + state.orientation * (leg.pole->template cast<double>() - rest_root);
        auto ik = solve_ik(pose, {target}, opt);
        pose = std::move(ik.pose);
        foot_error = std::max(foot_error, double(ik.position_residuals.front()));
      }
      const V error = state.center - centroid(pose);
      if (error.norm() < 1e-6 || iter == 15)
        break;
      pose.local[rig.root].translation += error.template cast<S>();
    }
    out.max_center_error = std::max(out.max_center_error, (state.center - centroid(pose)).norm());
    out.max_foot_error = std::max(out.max_foot_error, foot_error);
    std::copy(pose.local.begin(), pose.local.end(), out.motion.frame(f).begin());
    out.states.push_back(state);
  }
  validate(out.motion);
  return out;
}
template BalancedGaitT<float> generate_balanced_gait(const GaitRigT<float> &, const GaitPattern &,
                                                     double, double, const GaitOptions &,
                                                     const BalanceOptions &);
template BalancedGaitT<double> generate_balanced_gait(const GaitRigT<double> &, const GaitPattern &,
                                                      double, double, const GaitOptions &,
                                                      const BalanceOptions &);
} // namespace anima
