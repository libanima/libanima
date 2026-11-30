// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "priority_ik_detail.h"
#include <Eigen/SVD>
#include <anima/whole_body.h>
namespace anima::detail {
inline DMatrix whole_body_basis(const PoseVariables &v, const WholeBodyOptions &o) {
  const int dofs = 3 * (v.rotations.size() + v.translations.size());
  DMatrix b = DMatrix::Zero(dofs, dofs);
  int row = 0, col = 0;
  for (int j : v.rotations) {
    auto limit =
        std::find_if(o.limits.begin(), o.limits.end(), [&](const auto &l) { return l.joint == j; });
    if (limit != o.limits.end() && limit->max_swing == 0) {
      if (limit->min_twist != limit->max_twist)
        b.block<3, 1>(row, col++) = limit->axis;
    } else {
      b.block<3, 3>(row, col).setIdentity();
      col += 3;
    }
    row += 3;
  }
  for (int j : v.translations) {
    auto bound = std::find_if(o.translation_bounds.begin(), o.translation_bounds.end(),
                              [&](const auto &l) { return l.joint == j; });
    for (int axis = 0; axis < 3; ++axis)
      if (bound == o.translation_bounds.end() || bound->minimum[axis] != bound->maximum[axis])
        b(row + axis, col++) = 1;
    row += 3;
  }
  return b.leftCols(col);
}
template <class S>
DMatrix active_whole_body_basis(const PoseT<S> &p, const PoseVariables &v,
                                const WholeBodyOptions &o, DMatrix basis, const DVector &delta) {
  const double epsilon = std::max(1e-7, 16. * std::numeric_limits<S>::epsilon());
  auto restrict = [&](int column, const Eigen::Vector3d &normal) {
    if (!basis.cols() || normal.dot(delta.segment<3>(column)) <= 1e-12)
      return;
    Eigen::RowVectorXd row = normal.transpose() * basis.middleRows(column, 3);
    if (row.norm() <= 1e-10)
      return;
    Eigen::JacobiSVD<DMatrix> svd(row, Eigen::ComputeFullV);
    basis = (basis * svd.matrixV().rightCols(basis.cols() - 1)).eval();
  };
  for (const auto &l : o.limits) {
    auto at = std::find(v.rotations.begin(), v.rotations.end(), l.joint);
    if (at == v.rotations.end())
      continue;
    int column = 3 * int(at - v.rotations.begin());
    Eigen::Quaterniond q =
        p.skeleton->joints()[l.joint].rest.rotation.template cast<double>().conjugate() *
        p.local[l.joint].rotation.template cast<double>();
    q.normalize();
    if (q.w() < 0)
      q.coeffs() *= -1;
    const double w = q.w(), s = l.axis.dot(q.vec()), r2 = w * w + s * s;
    if (r2 < 1e-12)
      continue; // Swing/twist singularity remains handled by projection.
    const double angle = 2 * std::atan2(s, w);
    const Eigen::Vector3d dt = (w * w * l.axis + w * l.axis.cross(q.vec()) + s * q.vec()) / r2;
    if (angle <= l.min_twist + epsilon)
      restrict(column, -dt);
    if (angle >= l.max_twist - epsilon)
      restrict(column, dt);
    const double r = std::sqrt(std::min(1., r2)), swing = 2 * std::acos(r);
    if (l.max_swing > 0 && swing >= l.max_swing - epsilon && r2 < 1 - 1e-12) {
      Eigen::Vector3d ds =
          (w * q.vec() - s * (w * l.axis + l.axis.cross(q.vec()))) / (r * std::sqrt(1 - r2));
      restrict(column, ds);
    }
  }
  for (const auto &b : o.translation_bounds) {
    auto at = std::find(v.translations.begin(), v.translations.end(), b.joint);
    if (at == v.translations.end())
      continue;
    int column = 3 * int(v.rotations.size() + std::size_t(at - v.translations.begin()));
    for (int axis = 0; axis < 3; ++axis) {
      if (double(p.local[b.joint].translation[axis]) <= b.minimum[axis] + epsilon)
        restrict(column, -Eigen::Vector3d::Unit(axis));
      if (double(p.local[b.joint].translation[axis]) >= b.maximum[axis] - epsilon)
        restrict(column, Eigen::Vector3d::Unit(axis));
    }
  }
  return basis;
}
inline PriorityIKOptions rotation_options(const WholeBodyOptions &o) {
  PriorityIKOptions r;
  r.max_iterations = o.max_iterations;
  r.damping = o.damping;
  r.position_tolerance = o.position_tolerance;
  r.orientation_tolerance = o.orientation_tolerance;
  r.max_step_radians = o.max_rotation_step;
  r.rank_tolerance = o.rank_tolerance;
  r.limits = o.limits;
  return r;
}
template <class S> PoseT<S> project_whole_body(const PoseT<S> &p, const WholeBodyOptions &o) {
  auto q = enforce_joint_limits(p, o.limits);
  for (const auto &b : o.translation_bounds)
    q.local[b.joint].translation = q.local[b.joint]
                                       .translation.cwiseMax(b.minimum.template cast<S>())
                                       .cwiseMin(b.maximum.template cast<S>());
  return q;
}
template <class S>
PoseVariables check_whole_body(const PoseT<S> &p, const std::vector<IKPriorityT<S>> &levels,
                               const WholeBodyOptions &o) {
  validate(p);
  auto v = o.variables.value_or(whole_body_variables(*p.skeleton));
  validate(v, p);
  auto r = rotation_options(o);
  r.active_joints = v.rotations;
  (void)check_request(p, levels, r);
  if (!std::isfinite(o.max_translation_step) || o.max_translation_step <= 0)
    throw std::invalid_argument("Invalid whole-body translation step");
  for (const auto &l : o.limits)
    if (std::find(v.rotations.begin(), v.rotations.end(), l.joint) == v.rotations.end())
      throw std::invalid_argument("Whole-body limits require selected rotations");
  std::set<int> seen;
  for (const auto &b : o.translation_bounds)
    if (!b.minimum.allFinite() || !b.maximum.allFinite() ||
        (b.minimum.array() > b.maximum.array()).any() ||
        std::find(v.translations.begin(), v.translations.end(), b.joint) == v.translations.end() ||
        !seen.insert(b.joint).second)
      throw std::invalid_argument("Invalid whole-body translation bound");
  for (const auto &level : levels)
    for (const auto &term : level.custom_terms)
      if (!v.translations.empty() && !term.translation_jacobian)
        throw std::invalid_argument("Whole-body term needs translation derivative: " + term.name);
  return v;
}
template <class S>
LinearTask<S> linearize_whole_body(const PoseT<S> &p, const IKPriorityT<S> &task,
                                   const PoseVariables &v, const WholeBodyOptions &o) {
  auto r = rotation_options(o);
  auto result = linearize(p, task, v.rotations, r);
  const int nr = int(3 * v.rotations.size()), nt = int(3 * v.translations.size());
  result.jacobian.conservativeResize(Eigen::NoChange, nr + nt);
  if (!nt)
    return result;
  result.jacobian.rightCols(nt).setZero();
  PoseVariables translation;
  translation.translations = v.translations;
  auto point = [&](const SkinPointT<S> &x) {
    return whole_body_point_jacobian(p, x, translation).template cast<double>().eval();
  };
  int row = 0;
  for (const auto &t : task.targets) {
    if (t.position) {
      result.jacobian.block(row, nr, 3, nt) =
          std::sqrt(double(t.position_weight)) * point(joint_point<S>(t.joint));
      row += 3;
    }
    if (t.orientation)
      row += 3;
  }
  for (const auto &t : task.point_targets) {
    result.jacobian.block(row, nr, 3, nt) = std::sqrt(double(t.weight)) * point(t.point);
    row += 3;
  }
  for (const auto &t : task.relationships) {
    result.jacobian.block(row, nr, 3, nt) =
        std::sqrt(double(t.weight)) * (point(t.second) - point(t.first));
    row += 3;
  }
  for (const auto &t : task.separations) {
    auto q = surface_query(t.obstacle, skin_point(p, t.point));
    if (t.clearance > q.distance)
      result.jacobian.block(row, nr, 1, nt) = std::sqrt(double(t.weight)) *
                                              q.normal.template cast<double>().transpose() *
                                              point(t.point);
    ++row;
  }
  if (!task.reference_rotations.empty())
    row += nr;
  for (const auto &term : task.custom_terms) {
    auto j = term.translation_jacobian(p, v.translations);
    if (j.rows() != term.rows || j.cols() != nt || !j.allFinite())
      throw std::invalid_argument("Invalid translation Jacobian: " + term.name);
    result.jacobian.block(row, nr, term.rows, nt) =
        std::sqrt(term.weight) * j.template cast<double>();
    row += term.rows;
  }
  if (!result.jacobian.allFinite())
    throw std::overflow_error("Whole-body Jacobian overflow");
  return result;
}
inline double whole_body_step_scale(const DVector &delta, const PoseVariables &v,
                                    const WholeBodyOptions &o) {
  double scale = 1;
  int col = 0;
  for (std::size_t i = 0; i < v.rotations.size(); ++i, col += 3) {
    double n = delta.segment<3>(col).norm();
    if (n > o.max_rotation_step)
      scale = std::min(scale, o.max_rotation_step / n);
  }
  for (std::size_t i = 0; i < v.translations.size(); ++i, col += 3) {
    double n = delta.segment<3>(col).norm();
    if (n > o.max_translation_step)
      scale = std::min(scale, o.max_translation_step / n);
  }
  return scale;
}
} // namespace anima::detail
