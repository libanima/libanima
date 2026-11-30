// SPDX-License-Identifier: MPL-2.0
#include "whole_body_detail.h"
#include <Eigen/SVD>
namespace anima {
template <class S> PoseVariables whole_body_variables(const SkeletonT<S> &s) {
  PoseVariables v;
  for (int j : s.traversal()) {
    if (!s.joints()[j].end_site)
      v.rotations.push_back(j);
    if (s.joints()[j].parent < 0)
      v.translations.push_back(j);
  }
  return v;
}
template <class S> void validate(const PoseVariables &v, const PoseT<S> &p) {
  validate(p);
  for (const auto *a : {&v.rotations, &v.translations}) {
    std::set<int> seen;
    for (int j : *a)
      if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
        throw std::invalid_argument("Invalid/duplicate pose variable");
  }
}
template <class S>
Matrix<S> whole_body_jacobian(const PoseT<S> &p, int joint, const PoseVariables &v,
                              const Vec3<S> &local) {
  validate(v, p);
  auto r = pose_jacobian(p, joint, v.rotations, local);
  const int nr = r.cols();
  r.conservativeResize(6, nr + 3 * v.translations.size());
  r.rightCols(3 * v.translations.size()).setZero();
  const auto g = forward_kinematics(p);
  const auto &js = p.skeleton->joints();
  for (std::size_t c = 0; c < v.translations.size(); ++c) {
    int j = joint;
    while (j >= 0 && j != v.translations[c])
      j = js[j].parent;
    if (j >= 0) {
      int parent = js[j].parent;
      if (parent < 0)
        r.template block<3, 3>(0, nr + 3 * c).setIdentity();
      else
        r.template block<3, 3>(0, nr + 3 * c) = g[parent].template block<3, 3>(0, 0);
    }
  }
  return r;
}
template <class S>
Matrix<S> whole_body_point_jacobian(const PoseT<S> &p, const SkinPointT<S> &x,
                                    const PoseVariables &v) {
  validate(v, p);
  validate(x, *p.skeleton);
  Matrix<S> j = Matrix<S>::Zero(3, 3 * (v.rotations.size() + v.translations.size()));
  for (const auto &i : x.influences)
    j += i.weight * whole_body_jacobian(p, i.joint, v, i.local).topRows(3);
  return j;
}
template <class S>
PoseT<S> apply_pose_increment(const PoseT<S> &p, const PoseVariables &v,
                              const Eigen::Matrix<S, Eigen::Dynamic, 1> &delta) {
  validate(v, p);
  if (delta.size() != int(3 * (v.rotations.size() + v.translations.size())) || !delta.allFinite())
    throw std::invalid_argument("Invalid pose increment");
  auto q = p;
  int col = 0;
  for (int j : v.rotations) {
    q.local[j].rotation = normalized<S>(q.local[j].rotation *
                                        rotation_exp<S>(Vec3<S>(delta.template segment<3>(col))));
    col += 3;
  }
  for (int j : v.translations) {
    q.local[j].translation += delta.template segment<3>(col);
    col += 3;
  }
  validate(q);
  return q;
}
namespace {
using detail::DMatrix;
using detail::DVector;
using detail::LinearTask;
template <class S>
DVector step(const std::vector<LinearTask<S>> &tasks, std::size_t stage, const DMatrix &allowed,
             const WholeBodyOptions &o) {
  DVector delta = DVector::Zero(allowed.rows());
  DMatrix basis = allowed;
  for (std::size_t k = 0; k <= stage && basis.cols(); ++k) {
    if (!tasks[k].jacobian.rows())
      continue;
    DMatrix projected = tasks[k].jacobian * basis;
    Eigen::JacobiSVD<DMatrix> svd(projected, Eigen::ComputeThinU | Eigen::ComputeFullV);
    const auto &s = svd.singularValues();
    double cutoff = std::max(o.rank_tolerance, 8. * std::numeric_limits<S>::epsilon()) *
                    std::max(1., tasks[k].jacobian.norm());
    int rank = 0;
    while (rank < s.size() && s[rank] > cutoff)
      ++rank;
    if (rank) {
      DVector c =
          svd.matrixU().leftCols(rank).transpose() * (tasks[k].error - tasks[k].jacobian * delta);
      for (int i = 0; i < rank; ++i)
        c[i] *= s[i] / (s[i] * s[i] + o.damping * o.damping);
      delta += basis * svd.matrixV().leftCols(rank) * c;
    }
    basis = (basis * svd.matrixV().rightCols(basis.cols() - rank)).eval();
  }
  return delta;
}
} // namespace
template <class S>
PriorityIKResultT<S> solve_whole_body(const PoseT<S> &input,
                                      const std::vector<IKPriorityT<S>> &levels,
                                      const WholeBodyOptions &o) {
  validate(input);
  const auto vars = detail::check_whole_body(input, levels, o);
  int dofs = 3 * (vars.rotations.size() + vars.translations.size());
  const auto allowed = detail::whole_body_basis(vars, o);
  PriorityIKResultT<S> out;
  out.pose = detail::project_whole_body(input, o);
  auto evaluate = [&](const PoseT<S> &p) {
    std::vector<LinearTask<S>> ts;
    for (const auto &l : levels)
      ts.push_back(detail::linearize_whole_body(p, l, vars, o));
    return ts;
  };
  auto current = evaluate(out.pose);
  std::vector<std::vector<double>> bounds;
  std::vector<int> iterations(levels.size(), 0);
  bool exhausted = false;
  const double roundoff = 32. * std::numeric_limits<S>::epsilon();
  for (std::size_t stage = 0; stage < levels.size(); ++stage) {
    for (int it = 0; it < o.max_iterations && !current[stage].report.satisfied && dofs; ++it) {
      auto working = allowed;
      auto delta = step(current, stage, working, o);
      while (working.cols()) {
        auto restricted = detail::active_whole_body_basis(out.pose, vars, o, working, delta);
        if (restricted.cols() == working.cols())
          break;
        working = std::move(restricted);
        delta = step(current, stage, working, o);
      }
      if (!delta.allFinite() || delta.norm() < 1e-14)
        break;
      double scale = detail::whole_body_step_scale(delta, vars, o);
      bool accepted = false;
      for (int trial = 0; trial < 18; ++trial) {
        Eigen::Matrix<S, Eigen::Dynamic, 1> d =
            (std::ldexp(scale, -trial) * delta).template cast<S>();
        auto candidate = detail::project_whole_body(apply_pose_increment(out.pose, vars, d), o);
        // Retract onto earlier nonlinear tasks. A Jacobian null-space step alone
        // can drift off planted contacts and force vanishing line-search steps.
        // The recursive solve has strictly fewer priorities; its base has one.
        if (stage) {
          std::vector<IKPriorityT<S>> prefix(levels.begin(), levels.begin() + stage);
          candidate = solve_whole_body(candidate, prefix, o).pose;
        }
        auto next = evaluate(candidate);
        bool protected_levels = true;
        for (std::size_t k = 0; k < stage; ++k)
          for (std::size_t j = 0; j < bounds[k].size(); ++j)
            protected_levels &=
                next[k].residuals[j] <= bounds[k][j] + roundoff * std::max(1., bounds[k][j]);
        if (protected_levels &&
            next[stage].report.objective < current[stage].report.objective * (1. - 1e-12)) {
          out.pose = std::move(candidate);
          current = std::move(next);
          ++iterations[stage];
          ++out.iterations;
          accepted = true;
          for (std::size_t k = 0; k < stage; ++k)
            for (std::size_t j = 0; j < bounds[k].size(); ++j)
              bounds[k][j] = std::min(bounds[k][j],
                                      std::max(current[k].residuals[j], current[k].tolerances[j]));
          break;
        }
      }
      if (!accepted)
        break;
    }
    exhausted |= iterations[stage] == o.max_iterations && !current[stage].report.satisfied;
    bounds.push_back(current[stage].residuals);
    for (std::size_t j = 0; j < bounds.back().size(); ++j)
      bounds.back()[j] = std::max(bounds.back()[j], current[stage].tolerances[j]);
  }
  bool satisfied = true;
  for (std::size_t k = 0; k < current.size(); ++k) {
    auto r = current[k].report;
    r.iterations = iterations[k];
    satisfied &= r.satisfied;
    out.levels.push_back(std::move(r));
  }
  out.status = satisfied   ? SolverStatus::Converged
               : exhausted ? SolverStatus::IterationLimit
                           : SolverStatus::Stalled;
  return out;
}
#define I(S)                                                                                       \
  template PoseVariables whole_body_variables(const SkeletonT<S> &);                               \
  template void validate(const PoseVariables &, const PoseT<S> &);                                 \
  template Matrix<S> whole_body_jacobian(const PoseT<S> &, int, const PoseVariables &,             \
                                         const Vec3<S> &);                                         \
  template Matrix<S> whole_body_point_jacobian(const PoseT<S> &, const SkinPointT<S> &,            \
                                               const PoseVariables &);                             \
  template PoseT<S> apply_pose_increment(const PoseT<S> &, const PoseVariables &,                  \
                                         const Eigen::Matrix<S, Eigen::Dynamic, 1> &);             \
  template PriorityIKResultT<S> solve_whole_body(                                                  \
      const PoseT<S> &, const std::vector<IKPriorityT<S>> &, const WholeBodyOptions &);
I(float) I(double)
#undef I
} // namespace anima
