// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "whole_body_detail.h"
#include <Eigen/SVD>
#include <Eigen/SparseCholesky>
#include <anima/whole_body.h>
#include <limits>

namespace anima {
namespace {
using Sparse = Eigen::SparseMatrix<double>;
using MatrixD = Eigen::MatrixXd;
using VectorD = Eigen::VectorXd;
template <class S> PoseT<S> frame_pose(const SampledMotionT<S> &m, std::size_t f) {
  auto p = sample(m, m.start + f * m.interval);
  std::copy(m.frame(f).begin(), m.frame(f).end(), p.local.begin());
  // Exact stored morph samples, including floating-point time-grid endpoints.
  for (const auto &entry : m.morph_weights)
    p.morph_weights[entry.first] = std::vector<S>(entry.second.row(f).data(),
                                                  entry.second.row(f).data() + entry.second.cols());
  return p;
}
struct Objective {
  Sparse jacobian;
  VectorD residual;
  WholeBodyTemporalMeasures measures;
};
template <class S>
Objective objective(const SampledMotionT<S> &m, const SampledMotionT<S> &reference,
                    const PoseVariables &variables, const WholeBodyTemporalOptions &o,
                    const std::vector<MatrixD> &basis, const std::vector<int> &offset) {
  const auto &active = variables.rotations;
  const int frames = int(m.frames()), joints = int(active.size()),
            translations = int(variables.translations.size());
  const double dt = m.interval;
  const double wp = std::sqrt(o.pose_weight * dt), wv = std::sqrt(o.velocity_weight * dt),
               wa = std::sqrt(o.acceleration_weight * dt);
  std::vector<int> world_joints = o.world_joints;
  if (o.world_acceleration_weight > 0 && world_joints.empty())
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      world_joints.push_back(int(j));
  if (o.world_acceleration_weight == 0)
    world_joints.clear();
  Objective out;
  out.residual =
      VectorD::Zero(3 * (joints + translations) * (frames + (frames - 1) + (frames - 2)) +
                    3 * int(world_joints.size()) * (frames - 2));
  std::vector<Eigen::Triplet<double>> triplets;
  int row = 0;
  auto add_block = [&](int f, int j, const Eigen::Matrix3d &derivative, double weight) {
    if (basis.empty() || basis[f].cols() == 0 || weight == 0)
      return;
    const MatrixD block = weight * derivative * basis[f].middleRows(3 * j, 3);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < block.cols(); ++c)
        if (block(r, c) != 0)
          triplets.emplace_back(row + r, offset[f] + c, block(r, c));
  };
  for (int j = 0; j < joints; ++j) {
    std::vector<Eigen::Vector3d> velocity;
    std::vector<Eigen::Matrix3d> dv;
    for (int f = 0; f < frames; ++f) {
      const Eigen::Quaterniond q = m.frame(f)[active[j]].rotation.template cast<double>(),
                               original =
                                   reference.frame(f)[active[j]].rotation.template cast<double>();
      const Eigen::Vector3d r = rotation_log<double>(normalized<double>(original.conjugate() * q));
      out.measures.angular.pose_rms += r.squaredNorm();
      out.residual.segment<3>(row) = wp * r;
      add_block(f, j, detail::left_jacobian_inverse<double>(Eigen::Vector3d(-r)), wp);
      row += 3;
      if (f) {
        const Eigen::Quaterniond previous =
            m.frame(f - 1)[active[j]].rotation.template cast<double>();
        const Eigen::Vector3d angle =
            rotation_log<double>(normalized<double>(q * previous.conjugate()));
        velocity.push_back(angle / dt);
        dv.push_back(detail::left_jacobian_inverse(angle) * q.toRotationMatrix() / dt);
      }
    }
    for (int f = 1; f < frames; ++f) {
      out.measures.angular.angular_speed_rms += velocity[f - 1].squaredNorm();
      out.residual.segment<3>(row) = wv * velocity[f - 1];
      add_block(f, j, dv[f - 1], wv);
      add_block(f - 1, j, -dv[f - 1], wv);
      row += 3;
    }
    for (int f = 1; f + 1 < frames; ++f) {
      const Eigen::Vector3d acceleration = (velocity[f] - velocity[f - 1]) / dt;
      out.measures.angular.angular_acceleration_rms += acceleration.squaredNorm();
      out.residual.segment<3>(row) = wa * acceleration;
      add_block(f + 1, j, dv[f] / dt, wa);
      add_block(f, j, -(dv[f] + dv[f - 1]) / dt, wa);
      add_block(f - 1, j, dv[f - 1] / dt, wa);
      row += 3;
    }
  }
  if (joints) {
    out.measures.angular.pose_rms = std::sqrt(out.measures.angular.pose_rms / (frames * joints));
    out.measures.angular.angular_speed_rms =
        std::sqrt(out.measures.angular.angular_speed_rms / ((frames - 1) * joints));
    out.measures.angular.angular_acceleration_rms =
        std::sqrt(out.measures.angular.angular_acceleration_rms / ((frames - 2) * joints));
  }
  out.measures.angular.objective = out.residual.head(row).squaredNorm();
  const double wt = std::sqrt(o.translation_weight * dt),
               wlv = std::sqrt(o.linear_velocity_weight * dt),
               wla = std::sqrt(o.linear_acceleration_weight * dt);
  for (int c = 0; c < translations; ++c) {
    int joint = variables.translations[c];
    for (int f = 0; f < frames; ++f) {
      Eigen::Vector3d r = (m.frame(f)[joint].translation - reference.frame(f)[joint].translation)
                              .template cast<double>();
      out.measures.translation_rms += r.squaredNorm();
      out.residual.segment<3>(row) = wt * r;
      add_block(f, joints + c, Eigen::Matrix3d::Identity(), wt);
      row += 3;
    }
    for (int f = 1; f < frames; ++f) {
      Eigen::Vector3d r = (m.frame(f)[joint].translation - m.frame(f - 1)[joint].translation)
                              .template cast<double>() /
                          dt;
      out.measures.linear_speed_rms += r.squaredNorm();
      out.residual.segment<3>(row) = wlv * r;
      add_block(f, joints + c, Eigen::Matrix3d::Identity() / dt, wlv);
      add_block(f - 1, joints + c, -Eigen::Matrix3d::Identity() / dt, wlv);
      row += 3;
    }
    for (int f = 1; f + 1 < frames; ++f) {
      Eigen::Vector3d r = (m.frame(f + 1)[joint].translation -
                           S(2) * m.frame(f)[joint].translation + m.frame(f - 1)[joint].translation)
                              .template cast<double>() /
                          (dt * dt);
      out.measures.linear_acceleration_rms += r.squaredNorm();
      out.residual.segment<3>(row) = wla * r;
      add_block(f + 1, joints + c, Eigen::Matrix3d::Identity() / (dt * dt), wla);
      add_block(f, joints + c, -2 * Eigen::Matrix3d::Identity() / (dt * dt), wla);
      add_block(f - 1, joints + c, Eigen::Matrix3d::Identity() / (dt * dt), wla);
      row += 3;
    }
  }
  if (translations) {
    out.measures.translation_rms =
        std::sqrt(out.measures.translation_rms / (frames * translations));
    out.measures.linear_speed_rms =
        std::sqrt(out.measures.linear_speed_rms / ((frames - 1) * translations));
    out.measures.linear_acceleration_rms =
        std::sqrt(out.measures.linear_acceleration_rms / ((frames - 2) * translations));
  }
  if (!world_joints.empty()) {
    const double weight = std::sqrt(o.world_acceleration_weight * dt);
    std::vector<PoseT<S>> poses;
    std::vector<std::vector<Vec3<S>>> positions;
    for (int f = 0; f < frames; ++f) {
      poses.push_back(frame_pose(m, std::size_t(f)));
      positions.push_back(joint_positions(poses.back()));
    }
    for (int joint : world_joints) {
      std::vector<MatrixD> projected;
      if (!basis.empty())
        for (int f = 0; f < frames; ++f)
          projected.push_back(
              whole_body_jacobian(poses[f], joint, variables).topRows(3).template cast<double>() *
              basis[f]);
      for (int f = 1; f + 1 < frames; ++f) {
        const Eigen::Vector3d acceleration =
            (positions[f + 1][joint].template cast<double>() -
             2 * positions[f][joint].template cast<double>() +
             positions[f - 1][joint].template cast<double>()) / (dt * dt);
        out.measures.world_acceleration_rms += acceleration.squaredNorm();
        out.measures.world_acceleration_max =
            std::max(out.measures.world_acceleration_max, acceleration.norm());
        out.residual.segment<3>(row) = weight * acceleration;
        if (!basis.empty())
          for (int k = -1; k <= 1; ++k) {
            const MatrixD block = (weight * (k == 0 ? -2 : 1) / (dt * dt)) * projected[f + k];
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < block.cols(); ++c)
                if (block(r, c) != 0)
                  triplets.emplace_back(row + r, offset[f + k] + c, block(r, c));
          }
        row += 3;
      }
    }
    out.measures.world_acceleration_rms =
        std::sqrt(out.measures.world_acceleration_rms / ((frames - 2) * world_joints.size()));
  }
  out.measures.objective = out.residual.squaredNorm();
  if (!out.residual.allFinite() || !std::isfinite(out.measures.objective))
    throw std::invalid_argument("Temporal objective overflow");
  if (!basis.empty()) {
    out.jacobian.resize(row, offset.back());
    out.jacobian.setFromTriplets(triplets.begin(), triplets.end());
  }
  return out;
}
struct DerivativeBounds {
  Sparse jacobian;
  VectorD residual;
  std::vector<TemporalDerivativeReport> reports;
  double violation = 0;
  bool satisfied = true;
};
template <class S>
DerivativeBounds derivative_bounds(const SampledMotionT<S> &m, const PoseVariables &variables,
                                   const std::vector<TemporalDerivativeLimit> &limits,
                                   const std::vector<MatrixD> &basis = {},
                                   const std::vector<int> &offsets = {}) {
  DerivativeBounds out;
  if (limits.empty())
    return out;
  const int n = int(m.frames()),
            dofs = int(3 * (variables.rotations.size() + variables.translations.size()));
  std::vector<PoseT<S>> poses;
  std::vector<std::vector<Vec3<S>>> positions;
  for (int f = 0; f < n; ++f) {
    poses.push_back(frame_pose(m, f));
    positions.push_back(joint_positions(poses.back()));
  }
  std::vector<double> residuals;
  std::vector<Eigen::Triplet<double>> triplets;
  for (const auto &limit : limits) {
    if (limit.joint < 0 || limit.joint >= int(m.skeleton->size()) ||
        (limit.space != TemporalDerivativeSpace::WorldPosition &&
         limit.space != TemporalDerivativeSpace::LocalRotation) ||
        (limit.order != 1 && limit.order != 2) || !std::isfinite(limit.maximum) ||
        limit.maximum < 0 || !std::isfinite(limit.tolerance) || limit.tolerance < 0)
      throw std::invalid_argument("Invalid temporal derivative limit");
    TemporalDerivativeReport report;
    report.limit = limit;
    std::vector<Eigen::Vector3d> velocity(n - 1);
    std::vector<MatrixD> derivatives(n);
    if (limit.space == TemporalDerivativeSpace::WorldPosition) {
      for (int f = 0; f < n; ++f) {
        if (!basis.empty())
          derivatives[f] = whole_body_jacobian(poses[f], limit.joint, variables)
                               .topRows(3)
                               .template cast<double>();
        if (f)
          velocity[f - 1] =
              (positions[f][limit.joint] - positions[f - 1][limit.joint]).template cast<double>() /
              m.interval;
      }
    } else {
      auto it = std::find(variables.rotations.begin(), variables.rotations.end(), limit.joint);
      for (int f = 1; f < n; ++f) {
        const Eigen::Quaterniond
            q = poses[f].local[limit.joint].rotation.template cast<double>(),
            previous = poses[f - 1].local[limit.joint].rotation.template cast<double>();
        const Eigen::Vector3d angle =
            rotation_log<double>(normalized<double>(q * previous.conjugate()));
        velocity[f - 1] = angle / m.interval;
        if (!basis.empty()) {
          derivatives[f] = MatrixD::Zero(3, dofs);
          if (it != variables.rotations.end())
            derivatives[f].block<3, 3>(0, 3 * (it - variables.rotations.begin())) =
                detail::left_jacobian_inverse(angle) * q.toRotationMatrix() / m.interval;
        }
      }
    }
    for (int f = limit.order; f < n; ++f) {
      Eigen::Vector3d value = velocity[f - 1];
      if (limit.order == 2)
        value = (value - velocity[f - 2]) / m.interval;
      const double magnitude = value.norm();
      if (magnitude >= report.peak) {
        report.peak = magnitude;
        report.frame = limit.order == 1 ? f : f - 1;
      }
      const double excess = std::max(0., magnitude - limit.maximum);
      report.excess = std::max(report.excess, excess);
      report.satisfied &= excess <= limit.tolerance;
      if (excess == 0)
        continue;
      const int row = int(residuals.size());
      const double normalization = 1 / std::max(1., limit.maximum);
      residuals.push_back(excess * normalization);
      if (basis.empty())
        continue;
      const Eigen::RowVector3d normal = value.transpose() * (normalization / magnitude);
      auto add = [&](int frame, const MatrixD &d) {
        Eigen::RowVectorXd gradient = normal * d * basis[frame];
        for (int k = 0; k < gradient.size(); ++k)
          if (gradient[k] != 0)
            triplets.emplace_back(row, offsets[frame] + k, gradient[k]);
      };
      if (limit.space == TemporalDerivativeSpace::WorldPosition) {
        const double scale = 1 / (limit.order == 1 ? m.interval : m.interval * m.interval);
        add(f, scale * derivatives[f]);
        add(f - 1, -(limit.order == 1 ? 1. : 2.) * scale * derivatives[f - 1]);
        if (limit.order == 2)
          add(f - 2, scale * derivatives[f - 2]);
      } else if (limit.order == 1) {
        add(f, derivatives[f]);
        add(f - 1, -derivatives[f]);
      } else {
        add(f, derivatives[f] / m.interval);
        add(f - 1, -(derivatives[f] + derivatives[f - 1]) / m.interval);
        add(f - 2, derivatives[f - 1] / m.interval);
      }
    }
    out.satisfied &= report.satisfied;
    out.reports.push_back(report);
  }
  out.residual = Eigen::Map<VectorD>(residuals.data(), residuals.size());
  out.violation = out.residual.squaredNorm();
  if (!std::isfinite(out.violation))
    throw std::overflow_error("Temporal derivative overflow");
  if (!basis.empty()) {
    out.jacobian.resize(residuals.size(), offsets.back());
    out.jacobian.setFromTriplets(triplets.begin(), triplets.end());
  }
  return out;
}
template <class S>
std::vector<detail::LinearTask<S>>
evaluate(const PoseT<S> &pose, const std::vector<IKPriorityT<S>> &levels,
         const PoseVariables &variables, const WholeBodyOptions &o) {
  std::vector<detail::LinearTask<S>> tasks;
  for (const auto &level : levels)
    tasks.push_back(detail::linearize_whole_body(pose, level, variables, o));
  return tasks;
}
} // namespace

template <class S>
std::vector<TemporalDerivativeReport>
measure_temporal_limits(const SampledMotionT<S> &motion,
                        const std::vector<TemporalDerivativeLimit> &limits) {
  validate(motion);
  if (motion.frames() < 3)
    throw std::invalid_argument("Temporal limits require at least three samples");
  return derivative_bounds(motion, PoseVariables{}, limits).reports;
}
template std::vector<TemporalDerivativeReport>
measure_temporal_limits(const SampledMotionT<float> &, const std::vector<TemporalDerivativeLimit> &);
template std::vector<TemporalDerivativeReport>
measure_temporal_limits(const SampledMotionT<double> &, const std::vector<TemporalDerivativeLimit> &);

template <class S>
WholeBodyTemporalResultT<S> refine_whole_body(const SampledMotionT<S> &input,
                                              const FrameConstraintsT<S> &requests,
                                              const WholeBodyTemporalOptions &o) {
  validate(input);
  const std::size_t count = input.frames();
  if (count < 3 || (!requests.empty() && requests.size() != count) || o.max_iterations < 0 ||
      !std::isfinite(o.pose_weight) || o.pose_weight <= 0 || !std::isfinite(o.velocity_weight) ||
      o.velocity_weight < 0 || !std::isfinite(o.acceleration_weight) || o.acceleration_weight < 0 ||
      !std::isfinite(o.damping) || o.damping <= 0 || !std::isfinite(o.relative_tolerance) ||
      o.relative_tolerance <= 0)
    throw std::invalid_argument("Invalid temporal refinement request");
  for (double w : {o.translation_weight, o.linear_velocity_weight, o.linear_acceleration_weight,
                   o.world_acceleration_weight})
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("Invalid translation trajectory weight");
  std::set<int> measured;
  for (int joint : o.world_joints)
    if (joint < 0 || joint >= int(input.skeleton->size()) || !measured.insert(joint).second)
      throw std::invalid_argument("Invalid/duplicate world acceleration joint");
  auto solver = o.solver;
  const auto variables = solver.variables.value_or(whole_body_variables(*input.skeleton));
  solver.variables = variables;
  const auto &active = variables.rotations;
  const int dofs = int(3 * (active.size() + variables.translations.size()));
  const auto allowed = detail::whole_body_basis(variables, solver);
  FrameConstraintsT<S> levels = requests.empty() ? FrameConstraintsT<S>(count) : requests;
  std::vector<bool> pinned(count, false);
  if (o.pin_endpoints)
    pinned.front() = pinned.back() = true;
  std::set<std::size_t> fixed;
  for (auto f : o.fixed_frames) {
    if (f >= count || !fixed.insert(f).second)
      throw std::invalid_argument("Invalid/duplicate fixed frame");
    pinned[f] = true;
  }
  WholeBodyTemporalResultT<S> out;
  out.motion = input;
  using Tasks = std::vector<detail::LinearTask<S>>;
  std::vector<Tasks> tasks(count);
  std::vector<std::vector<std::vector<double>>> bounds(count);
  for (std::size_t f = 0; f < count; ++f) {
    auto pose = frame_pose(input, f);
    (void)detail::check_whole_body(pose, levels[f], solver);
    if (pinned[f]) {
      const auto projected = detail::project_whole_body(pose, solver);
      for (int j : active)
        if (angular_distance(pose.local[j].rotation, projected.local[j].rotation) > S(1e-5))
          throw std::invalid_argument("Pinned frame violates a joint limit");
      for (int j : variables.translations)
        if ((pose.local[j].translation - projected.local[j].translation).norm() > S(1e-6))
          throw std::invalid_argument("Pinned frame violates a translation bound");
    } else {
      pose = solve_whole_body(pose, levels[f], solver).pose;
      std::copy(pose.local.begin(), pose.local.end(), out.motion.frame(f).begin());
    }
    tasks[f] = evaluate(pose, levels[f], variables, solver);
    for (const auto &task : tasks[f]) {
      auto b = task.residuals;
      for (std::size_t k = 0; k < b.size(); ++k)
        b[k] = std::max(b[k], task.tolerances[k]);
      bounds[f].push_back(std::move(b));
    }
  }
  out.initialized = out.motion;
  auto limits = derivative_bounds(out.motion, variables, o.derivative_limits);
  auto cost = objective(out.motion, input, variables, o, {}, {});
  out.before = cost.measures;
  out.objective_history.push_back(cost.measures.objective);
  out.status = SolverStatus::IterationLimit;
  const double roundoff = 32. * std::numeric_limits<S>::epsilon();
  for (int iteration = 0; iteration < o.max_iterations; ++iteration) {
    std::vector<MatrixD> basis(count);
    std::vector<int> offsets(count + 1, 0);
    for (std::size_t f = 0; f < count; ++f) {
      int rows = 0;
      for (const auto &task : tasks[f])
        rows += int(task.jacobian.rows());
      if (pinned[f] || allowed.cols() == 0)
        basis[f] = MatrixD(dofs, 0);
      else if (rows == 0)
        basis[f] = allowed;
      else {
        MatrixD j(rows, dofs);
        int row = 0;
        for (const auto &task : tasks[f]) {
          j.middleRows(row, task.jacobian.rows()) = task.jacobian;
          row += int(task.jacobian.rows());
        }
        MatrixD restricted = j * allowed;
        Eigen::JacobiSVD<MatrixD> svd(restricted, Eigen::ComputeFullV);
        const double cutoff =
            std::max(solver.rank_tolerance, 8. * std::numeric_limits<S>::epsilon()) *
            std::max(1., j.norm());
        int rank = 0;
        while (rank < svd.singularValues().size() && svd.singularValues()[rank] > cutoff)
          ++rank;
        basis[f] = allowed * svd.matrixV().rightCols(allowed.cols() - rank);
      }
      offsets[f + 1] = offsets[f] + int(basis[f].cols());
    }
    if (offsets.back() == 0) {
      out.status = SolverStatus::Converged;
      break;
    }
    auto linear = objective(out.motion, input, variables, o, basis, offsets);
    const bool restoring = !limits.satisfied;
    if (restoring) {
      auto bound_linear =
          derivative_bounds(out.motion, variables, o.derivative_limits, basis, offsets);
      linear.jacobian = std::move(bound_linear.jacobian);
      linear.residual = std::move(bound_linear.residual);
    }
    const VectorD gradient = linear.jacobian.transpose() * linear.residual;
    if (!restoring && gradient.norm() <= o.relative_tolerance * (1 + cost.measures.objective)) {
      out.status = SolverStatus::Converged;
      break;
    }
    Sparse h = linear.jacobian.transpose() * linear.jacobian;
    for (int j = 0; j < h.rows(); ++j)
      h.coeffRef(j, j) += o.damping;
    Eigen::SimplicialLDLT<Sparse> ldlt(h);
    if (ldlt.info() != Eigen::Success)
      throw std::runtime_error("Temporal normal system factorization failed");
    const VectorD delta = ldlt.solve(-gradient);
    if (ldlt.info() != Eigen::Success || !delta.allFinite())
      throw std::runtime_error("Temporal normal system solve failed");
    std::vector<VectorD> full(count);
    double scale = 1;
    for (std::size_t f = 0; f < count; ++f) {
      full[f] = basis[f] * delta.segment(offsets[f], basis[f].cols());
      scale = std::min(scale, detail::whole_body_step_scale(full[f], variables, solver));
    }
    bool accepted = false;
    for (int trial = 0; trial < 16; ++trial) {
      auto candidate = out.motion;
      std::vector<Tasks> next_tasks(count);
      bool guarded = true;
      const S fraction = S(std::ldexp(scale, -trial));
      for (std::size_t f = 0; f < count && guarded; ++f) {
        if (pinned[f]) {
          next_tasks[f] = tasks[f];
          continue;
        }
        auto pose = frame_pose(candidate, f);
        Eigen::Matrix<S, Eigen::Dynamic, 1> increment = (fraction * full[f]).template cast<S>();
        pose = apply_pose_increment(pose, variables, increment);
        pose = solve_whole_body(pose, levels[f], solver).pose;
        next_tasks[f] = evaluate(pose, levels[f], variables, solver);
        for (std::size_t k = 0; k < next_tasks[f].size(); ++k)
          for (std::size_t r = 0; r < bounds[f][k].size(); ++r)
            guarded &= next_tasks[f][k].residuals[r] <=
                       bounds[f][k][r] + roundoff * std::max(1., bounds[f][k][r]);
        std::copy(pose.local.begin(), pose.local.end(), candidate.frame(f).begin());
      }
      if (!guarded)
        continue;
      auto next = objective(candidate, input, variables, o, {}, {});
      auto next_limits = derivative_bounds(candidate, variables, o.derivative_limits);
      if (!restoring && !next_limits.satisfied)
        continue;
      const double previous_value = restoring ? limits.violation : cost.measures.objective;
      const double improvement =
          previous_value - (restoring ? next_limits.violation : next.measures.objective);
      if (improvement <= std::numeric_limits<double>::epsilon() * std::max(1., previous_value) &&
          !(restoring && next_limits.satisfied))
        continue;
      limits = std::move(next_limits);
      out.motion = std::move(candidate);
      tasks = std::move(next_tasks);
      cost = std::move(next);
      out.objective_history.push_back(cost.measures.objective);
      ++out.iterations;
      accepted = true;
      if (!restoring &&
          improvement <=
              o.relative_tolerance * (1 + out.objective_history[out.objective_history.size() - 2]))
        out.status = SolverStatus::Converged;
      break;
    }
    if (!accepted) {
      out.status = SolverStatus::Stalled;
      break;
    }
    if (out.status == SolverStatus::Converged)
      break;
  }
  out.after = cost.measures;
  out.derivative_limits_satisfied = limits.satisfied;
  out.derivative_reports = std::move(limits.reports);
  out.constraints_satisfied = limits.satisfied;
  if (!limits.satisfied && out.status == SolverStatus::Converged)
    out.status = SolverStatus::Stalled;
  for (const auto &frame : tasks) {
    std::vector<IKPriorityReportT<S>> reports;
    for (const auto &task : frame) {
      reports.push_back(task.report);
      out.constraints_satisfied &= task.report.satisfied;
    }
    out.constraints.push_back(std::move(reports));
  }
  validate(out.motion);
  return out;
}
template WholeBodyTemporalResultT<float> refine_whole_body(const SampledMotionT<float> &,
                                                           const FrameConstraintsT<float> &,
                                                           const WholeBodyTemporalOptions &);
template WholeBodyTemporalResultT<double> refine_whole_body(const SampledMotionT<double> &,
                                                            const FrameConstraintsT<double> &,
                                                            const WholeBodyTemporalOptions &);
} // namespace anima
