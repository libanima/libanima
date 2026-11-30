// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "priority_ik_detail.h"
#include <Eigen/SVD>
#include <Eigen/SparseCholesky>
#include <anima/temporal.h>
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
  TemporalMeasures measures;
};
template <class S>
Objective objective(const SampledMotionT<S> &m, const SampledMotionT<S> &reference,
                    const std::vector<int> &active, const TemporalOptions &o,
                    const std::vector<MatrixD> &basis, const std::vector<int> &offset) {
  const int frames = int(m.frames()), joints = int(active.size());
  const double dt = m.interval;
  const double wp = std::sqrt(o.pose_weight * dt), wv = std::sqrt(o.velocity_weight * dt),
               wa = std::sqrt(o.acceleration_weight * dt);
  Objective out;
  out.residual = VectorD::Zero(3 * joints * (frames + (frames - 1) + (frames - 2)));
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
      out.measures.pose_rms += r.squaredNorm();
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
      out.measures.angular_speed_rms += velocity[f - 1].squaredNorm();
      out.residual.segment<3>(row) = wv * velocity[f - 1];
      add_block(f, j, dv[f - 1], wv);
      add_block(f - 1, j, -dv[f - 1], wv);
      row += 3;
    }
    for (int f = 1; f + 1 < frames; ++f) {
      const Eigen::Vector3d acceleration = (velocity[f] - velocity[f - 1]) / dt;
      out.measures.angular_acceleration_rms += acceleration.squaredNorm();
      out.residual.segment<3>(row) = wa * acceleration;
      add_block(f + 1, j, dv[f] / dt, wa);
      add_block(f, j, -(dv[f] + dv[f - 1]) / dt, wa);
      add_block(f - 1, j, dv[f - 1] / dt, wa);
      row += 3;
    }
  }
  out.measures.pose_rms = std::sqrt(out.measures.pose_rms / (frames * joints));
  out.measures.angular_speed_rms =
      std::sqrt(out.measures.angular_speed_rms / ((frames - 1) * joints));
  out.measures.angular_acceleration_rms =
      std::sqrt(out.measures.angular_acceleration_rms / ((frames - 2) * joints));
  out.measures.objective = out.residual.squaredNorm();
  if (!out.residual.allFinite() || !std::isfinite(out.measures.objective))
    throw std::invalid_argument("Temporal objective overflow");
  if (!basis.empty()) {
    out.jacobian.resize(row, offset.back());
    out.jacobian.setFromTriplets(triplets.begin(), triplets.end());
  }
  return out;
}
template <class S>
std::vector<detail::LinearTask<S>>
evaluate(const PoseT<S> &pose, const std::vector<IKPriorityT<S>> &levels,
         const std::vector<int> &active, const PriorityIKOptions &o) {
  std::vector<detail::LinearTask<S>> tasks;
  for (const auto &level : levels)
    tasks.push_back(detail::linearize(pose, level, active, o));
  return tasks;
}
} // namespace

template <class S>
TemporalResultT<S> refine_temporal(const SampledMotionT<S> &input,
                                   const FrameConstraintsT<S> &requests, const TemporalOptions &o) {
  validate(input);
  const std::size_t count = input.frames();
  if (count < 3 || (!requests.empty() && requests.size() != count) || o.max_iterations < 0 ||
      !std::isfinite(o.pose_weight) || o.pose_weight <= 0 || !std::isfinite(o.velocity_weight) ||
      o.velocity_weight < 0 || !std::isfinite(o.acceleration_weight) || o.acceleration_weight < 0 ||
      !std::isfinite(o.damping) || o.damping <= 0 || !std::isfinite(o.max_step_radians) ||
      o.max_step_radians <= 0 || !std::isfinite(o.relative_tolerance) || o.relative_tolerance <= 0)
    throw std::invalid_argument("Invalid temporal refinement request");
  auto solver = o.solver;
  if (solver.active_joints.empty())
    for (int j : input.skeleton->traversal())
      if (input.skeleton->joints()[j].parent >= 0 && !input.skeleton->joints()[j].end_site)
        solver.active_joints.push_back(j);
  if (solver.active_joints.empty())
    throw std::invalid_argument("Temporal refinement requires active joints");
  const auto active = solver.active_joints;
  const int dofs = int(3 * active.size());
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
  TemporalResultT<S> out;
  out.motion = input;
  using Tasks = std::vector<detail::LinearTask<S>>;
  std::vector<Tasks> tasks(count);
  std::vector<std::vector<std::vector<double>>> bounds(count);
  for (std::size_t f = 0; f < count; ++f) {
    auto pose = frame_pose(input, f);
    (void)detail::check_request(pose, levels[f], solver);
    if (pinned[f]) {
      const auto projected = enforce_joint_limits(pose, solver.limits);
      for (int j : active)
        if (angular_distance(pose.local[j].rotation, projected.local[j].rotation) > S(1e-5))
          throw std::invalid_argument("Pinned frame violates a joint limit");
    } else {
      pose = solve_ik_prioritized(pose, levels[f], solver).pose;
      std::copy(pose.local.begin(), pose.local.end(), out.motion.frame(f).begin());
    }
    tasks[f] = evaluate(pose, levels[f], active, solver);
    for (const auto &task : tasks[f]) {
      auto b = task.residuals;
      for (std::size_t k = 0; k < b.size(); ++k)
        b[k] = std::max(b[k], task.tolerances[k]);
      bounds[f].push_back(std::move(b));
    }
  }
  out.initialized = out.motion;
  auto cost = objective(out.motion, input, active, o, {}, {});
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
      if (pinned[f])
        basis[f] = MatrixD(dofs, 0);
      else if (rows == 0)
        basis[f] = MatrixD::Identity(dofs, dofs);
      else {
        MatrixD j(rows, dofs);
        int row = 0;
        for (const auto &task : tasks[f]) {
          j.middleRows(row, task.jacobian.rows()) = task.jacobian;
          row += int(task.jacobian.rows());
        }
        Eigen::JacobiSVD<MatrixD> svd(j, Eigen::ComputeFullV);
        const double cutoff =
            std::max(solver.rank_tolerance, 8. * std::numeric_limits<S>::epsilon()) *
            std::max(1., j.norm());
        int rank = 0;
        while (rank < svd.singularValues().size() && svd.singularValues()[rank] > cutoff)
          ++rank;
        basis[f] = svd.matrixV().rightCols(dofs - rank);
      }
      offsets[f + 1] = offsets[f] + int(basis[f].cols());
    }
    if (offsets.back() == 0) {
      out.status = SolverStatus::Converged;
      break;
    }
    auto linear = objective(out.motion, input, active, o, basis, offsets);
    const VectorD gradient = linear.jacobian.transpose() * linear.residual;
    if (gradient.norm() <= o.relative_tolerance * (1 + cost.measures.objective)) {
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
    double largest = 0;
    for (std::size_t f = 0; f < count; ++f) {
      full[f] = basis[f] * delta.segment(offsets[f], basis[f].cols());
      for (std::size_t j = 0; j < active.size(); ++j)
        largest = std::max(largest, full[f].template segment<3>(3 * j).norm());
    }
    const double scale = largest > o.max_step_radians ? o.max_step_radians / largest : 1;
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
        for (std::size_t j = 0; j < active.size(); ++j)
          pose.local[active[j]].rotation =
              normalized<S>(pose.local[active[j]].rotation *
                            rotation_exp<S>(Vec3<S>(
                                fraction * full[f].template segment<3>(3 * j).template cast<S>())));
        pose = solve_ik_prioritized(pose, levels[f], solver).pose;
        next_tasks[f] = evaluate(pose, levels[f], active, solver);
        for (std::size_t k = 0; k < next_tasks[f].size(); ++k)
          for (std::size_t r = 0; r < bounds[f][k].size(); ++r)
            guarded &= next_tasks[f][k].residuals[r] <=
                       bounds[f][k][r] + roundoff * std::max(1., bounds[f][k][r]);
        std::copy(pose.local.begin(), pose.local.end(), candidate.frame(f).begin());
      }
      if (!guarded)
        continue;
      auto next = objective(candidate, input, active, o, {}, {});
      const double improvement = cost.measures.objective - next.measures.objective;
      if (improvement <=
          std::numeric_limits<double>::epsilon() * std::max(1., cost.measures.objective))
        continue;
      out.motion = std::move(candidate);
      tasks = std::move(next_tasks);
      cost = std::move(next);
      out.objective_history.push_back(cost.measures.objective);
      ++out.iterations;
      accepted = true;
      if (improvement <=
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
template TemporalResultT<float> refine_temporal(const SampledMotionT<float> &,
                                                const FrameConstraintsT<float> &,
                                                const TemporalOptions &);
template TemporalResultT<double> refine_temporal(const SampledMotionT<double> &,
                                                 const FrameConstraintsT<double> &,
                                                 const TemporalOptions &);
} // namespace anima
