// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "rotation_derivatives.h"
#include <algorithm>
#include <anima/priority_ik.h>
#include <anima/skeleton_tools.h>
#include <cmath>
#include <set>
namespace anima::detail {
using DMatrix = Eigen::MatrixXd;
using DVector = Eigen::VectorXd;
template <class S> struct LinearTask {
  DMatrix jacobian;
  DVector error;
  IKPriorityReportT<S> report;
  std::vector<double> residuals, tolerances;
};
template <class S>
LinearTask<S> linearize(const PoseT<S> &p, const IKPriorityT<S> &task,
                        const std::vector<int> &active, const PriorityIKOptions &o) {
  const auto globals = forward_kinematics(p);
  const auto rotations = forward_rotations(p);
  int rows = task.reference_rotations.empty() ? 0 : int(3 * active.size());
  for (const auto &t : task.targets)
    rows += (t.position ? 3 : 0) + (t.orientation ? 3 : 0);
  rows +=
      int(3 * task.point_targets.size() + 3 * task.relationships.size() + task.separations.size());
  for (const auto &term : task.custom_terms) rows += term.rows;
  LinearTask<S> out;
  out.jacobian = DMatrix::Zero(rows, 3 * active.size());
  out.error = DVector::Zero(rows);
  int row = 0;
  auto add_residual = [&](S e, double tolerance) {
    out.residuals.push_back(double(e));
    out.tolerances.push_back(tolerance);
  };
  for (const auto &t : task.targets) {
    const auto jac = pose_jacobian(p, t.joint, active);
    S pe = 0, oe = 0;
    if (t.position) {
      Vec3<S> e = *t.position - globals[t.joint].template block<3, 1>(0, 3);
      const double w = std::sqrt(double(t.position_weight));
      out.error.template segment<3>(row) = w * e.template cast<double>();
      out.jacobian.middleRows(row, 3) = w * jac.topRows(3).template cast<double>();
      pe = e.norm();
      add_residual(pe, o.position_tolerance);
      row += 3;
    }
    if (t.orientation) {
      const auto &q = rotations[t.joint];
      Vec3<S> e = rotation_log(normalized<S>(*t.orientation * q.conjugate()));
      const double w = std::sqrt(double(t.orientation_weight));
      out.error.template segment<3>(row) = w * e.template cast<double>();
      out.jacobian.middleRows(row, 3) =
          w * (detail::left_jacobian_inverse<S>(Vec3<S>(-e)) * jac.bottomRows(3))
                  .template cast<double>();
      oe = e.norm();
      add_residual(oe, o.orientation_tolerance);
      row += 3;
    }
    out.report.position_residuals.push_back(pe);
    out.report.orientation_residuals.push_back(oe);
  }
  auto add_point_error = [&](const Vec3<S> &error, const Matrix<S> &jacobian, S weight,
                             std::vector<S> &residuals) {
    const double w = std::sqrt(double(weight));
    out.error.template segment<3>(row) = w * error.template cast<double>();
    out.jacobian.middleRows(row, 3) = w * jacobian.template cast<double>();
    residuals.push_back(error.norm());
    add_residual(error.norm(), o.position_tolerance);
    row += 3;
  };
  for (const auto &t : task.point_targets)
    add_point_error(Vec3<S>(t.position - skin_point(p, t.point)),
                    skin_point_jacobian(p, t.point, active), t.weight, out.report.point_residuals);
  for (const auto &t : task.relationships)
    add_point_error(Vec3<S>(t.displacement - (skin_point(p, t.second) - skin_point(p, t.first))),
                    Matrix<S>(skin_point_jacobian(p, t.second, active) -
                              skin_point_jacobian(p, t.first, active)),
                    t.weight, out.report.relationship_residuals);
  for (const auto &t : task.separations) {
    const auto q = surface_query(t.obstacle, skin_point(p, t.point));
    const S violation = std::max(S(0), t.clearance - q.distance);
    if (violation > 0) {
      const double w = std::sqrt(double(t.weight));
      out.error[row] = w * double(violation);
      out.jacobian.row(row) =
          w *
          (q.normal.transpose() * skin_point_jacobian(p, t.point, active)).template cast<double>();
    }
    out.report.separation_residuals.push_back(violation);
    add_residual(violation, o.position_tolerance);
    ++row;
  }
  if (!task.reference_rotations.empty()) {
    const double w = std::sqrt(double(task.reference_weight));
    for (std::size_t c = 0; c < active.size(); ++c) {
      const int j = active[c];
      Vec3<S> e = rotation_log(
          normalized<S>(p.local[j].rotation.conjugate() * task.reference_rotations[j]));
      out.error.template segment<3>(row) = w * e.template cast<double>();
      out.jacobian.template block<3, 3>(row, 3 * c) =
          w * detail::left_jacobian_inverse(e).template cast<double>();
      out.report.reference_residual = std::max(out.report.reference_residual, e.norm());
      add_residual(e.norm(), o.orientation_tolerance);
      row += 3;
    }
  }
  for (const auto &term : task.custom_terms) {
    const auto evaluation = evaluate_ik_term(term,p,active);
    const auto report = ik_term_report(term,evaluation);
    const double w = std::sqrt(term.weight);
    out.error.segment(row,term.rows) = -w * evaluation.residual.template cast<double>();
    out.jacobian.middleRows(row,term.rows) = w * evaluation.jacobian.template cast<double>();
    out.report.custom_terms.push_back(report);
    add_residual(S(report.residual),term.tolerance); row += term.rows;
  }
  if (!out.error.allFinite() || !out.jacobian.allFinite())
    throw std::invalid_argument("Nonfinite priority IK linearization");
  out.report.objective = out.error.squaredNorm();
  if (!std::isfinite(out.report.objective) ||
      std::any_of(out.residuals.begin(), out.residuals.end(),
                  [](double r) { return !std::isfinite(r); }))
    throw std::invalid_argument("Priority IK residual overflow");
  out.report.satisfied = true;
  for (std::size_t i = 0; i < out.residuals.size(); ++i)
    out.report.satisfied &= out.residuals[i] <= out.tolerances[i];
  return out;
}

template <class S>
std::vector<int> check_request(const PoseT<S> &p, const std::vector<IKPriorityT<S>> &tasks,
                               const PriorityIKOptions &o) {
  validate(p);
  if (o.max_iterations < 0 || !std::isfinite(o.damping) || o.damping <= 0 ||
      !std::isfinite(o.position_tolerance) || o.position_tolerance <= 0 ||
      !std::isfinite(o.orientation_tolerance) || o.orientation_tolerance <= 0 ||
      !std::isfinite(o.max_step_radians) || o.max_step_radians <= 0 ||
      !std::isfinite(o.rank_tolerance) || o.rank_tolerance <= 0 || o.rank_tolerance >= 1)
    throw std::invalid_argument("Invalid priority IK options");
  auto active = o.active_joints;
  if (active.empty())
    for (int j : p.skeleton->traversal())
      if (!p.skeleton->joints()[j].end_site)
        active.push_back(j);
  std::set<int> seen;
  for (int j : active)
    if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid/duplicate priority IK active joint");
  for (const auto &limit : o.limits)
    if (!seen.count(limit.joint))
      throw std::invalid_argument("Priority IK limits require active joints");
  if (!o.limits.empty())
    (void)enforce_joint_limits(p, o.limits);
  auto valid_q = [](const Quat<S> &q) {
    return q.coeffs().allFinite() && std::abs(q.norm() - S(1)) <= S(1e-5);
  };
  for (const auto &task : tasks) {
    for(const auto &term : task.custom_terms) validate(term);
    if (task.targets.empty() && task.reference_rotations.empty() && task.point_targets.empty() &&
        task.relationships.empty() && task.separations.empty() && task.custom_terms.empty())
      throw std::invalid_argument("Empty priority IK level");
    if (!std::isfinite(task.reference_weight) || task.reference_weight <= 0)
      throw std::invalid_argument("Invalid priority IK reference weight");
    if (!task.reference_rotations.empty() && task.reference_rotations.size() != p.local.size())
      throw std::invalid_argument("Priority IK reference size mismatch");
    for (const auto &q : task.reference_rotations)
      if (!valid_q(q))
        throw std::invalid_argument("Invalid priority IK reference rotation");
    for (const auto &t : task.targets) {
      if (t.joint < 0 || t.joint >= int(p.local.size()) || (!t.position && !t.orientation) ||
          !std::isfinite(t.position_weight) || t.position_weight <= 0 ||
          !std::isfinite(t.orientation_weight) || t.orientation_weight <= 0 ||
          (t.position && !t.position->allFinite()) || (t.orientation && !valid_q(*t.orientation)))
        throw std::invalid_argument("Invalid priority IK target");
    }
    auto check_weight = [](S w) {
      if (!std::isfinite(w) || w <= 0)
        throw std::invalid_argument("Invalid surface task weight");
    };
    for (const auto &t : task.point_targets) {
      validate(t.point, *p.skeleton);
      check_weight(t.weight);
      if (!t.position.allFinite())
        throw std::invalid_argument("Nonfinite surface target");
    }
    for (const auto &t : task.relationships) {
      validate(t.first, *p.skeleton);
      validate(t.second, *p.skeleton);
      check_weight(t.weight);
      if (!t.displacement.allFinite())
        throw std::invalid_argument("Nonfinite surface displacement");
    }
    for (const auto &t : task.separations) {
      validate(t.point, *p.skeleton);
      check_weight(t.weight);
      if (!std::isfinite(t.clearance) || t.clearance < 0)
        throw std::invalid_argument("Invalid surface clearance");
      (void)surface_query(t.obstacle, Vec3<S>(Vec3<S>::Zero()));
    }
  }
  return active;
}

} // namespace anima::detail
