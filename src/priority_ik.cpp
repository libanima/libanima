// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "priority_ik_detail.h"
#include <Eigen/SVD>
#include <algorithm>
#include <anima/priority_ik.h>
#include <anima/skeleton_tools.h>
#include <cmath>
#include <limits>
#include <set>

namespace anima {
namespace {
using detail::check_request;
using detail::DMatrix;
using detail::DVector;
using detail::linearize;
using detail::LinearTask;
template <class S>
DVector hierarchy_step(const std::vector<LinearTask<S>> &tasks, std::size_t stage, int dofs,
                       const PriorityIKOptions &o) {
  DVector delta = DVector::Zero(dofs);
  DMatrix basis = DMatrix::Identity(dofs, dofs);
  for (std::size_t k = 0; k <= stage && basis.cols(); ++k) {
    if (!tasks[k].jacobian.rows())
      continue;
    DMatrix projected = tasks[k].jacobian * basis;
    Eigen::JacobiSVD<DMatrix> svd(projected, Eigen::ComputeThinU | Eigen::ComputeFullV);
    const auto &singular = svd.singularValues();
    // Use the original task scale: a near-zero projected matrix must not be
    // mistaken for an independent task because all its singular values are tiny.
    const double cutoff = std::max(o.rank_tolerance, 8. * std::numeric_limits<S>::epsilon()) *
                          std::max(1., tasks[k].jacobian.norm());
    int rank = 0;
    while (rank < singular.size() && singular[rank] > cutoff)
      ++rank;
    if (rank) {
      DVector coefficients =
          svd.matrixU().leftCols(rank).transpose() * (tasks[k].error - tasks[k].jacobian * delta);
      for (int i = 0; i < rank; ++i)
        coefficients[i] *= singular[i] / (singular[i] * singular[i] + o.damping * o.damping);
      delta += basis * svd.matrixV().leftCols(rank) * coefficients;
    }
    basis = (basis * svd.matrixV().rightCols(basis.cols() - rank)).eval();
  }
  return delta;
}
} // namespace

template <class S>
PriorityIKResultT<S> solve_ik_prioritized(const PoseT<S> &input,
                                          const std::vector<IKPriorityT<S>> &levels,
                                          const PriorityIKOptions &o) {
  const auto active = check_request(input, levels, o);
  PriorityIKResultT<S> out;
  out.pose = o.limits.empty() ? input : enforce_joint_limits(input, o.limits);
  std::vector<int> iterations(levels.size(), 0);
  auto evaluate = [&](const PoseT<S> &pose) {
    std::vector<LinearTask<S>> tasks;
    for (const auto &level : levels)
      tasks.push_back(linearize(pose, level, active, o));
    return tasks;
  };
  auto current = evaluate(out.pose);
  std::vector<std::vector<double>> bounds;
  bool exhausted = false;
  // Bounds are anchored at each completed stage and can only tighten. They do
  // not accumulate a new tolerance on every nonlinear step.
  const double roundoff = 32. * std::numeric_limits<S>::epsilon();
  for (std::size_t stage = 0; stage < levels.size(); ++stage) {
    for (int iteration = 0; iteration < o.max_iterations && !current[stage].report.satisfied;
         ++iteration) {
      if (active.empty())
        break;
      DVector delta = hierarchy_step(current, stage, int(3 * active.size()), o);
      if (!delta.allFinite())
        break;
      double largest = 0;
      for (std::size_t c = 0; c < active.size(); ++c)
        largest = std::max(largest, delta.segment<3>(3 * c).norm());
      if (largest < 1e-14)
        break;
      if (largest > o.max_step_radians)
        delta *= o.max_step_radians / largest;
      bool accepted = false;
      for (int trial = 0; trial < 18; ++trial) {
        const S fraction = std::ldexp(S(1), -trial);
        auto candidate = out.pose;
        for (std::size_t c = 0; c < active.size(); ++c) {
          const int j = active[c];
          candidate.local[j].rotation = normalized<S>(
              candidate.local[j].rotation *
              rotation_exp<S>(Vec3<S>(fraction * delta.segment<3>(3 * c).template cast<S>())));
        }
        if (!o.limits.empty())
          candidate = enforce_joint_limits(candidate, o.limits);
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
          accepted = true;
          ++iterations[stage];
          ++out.iterations;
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
    auto report = current[k].report;
    report.iterations = iterations[k];
    satisfied &= report.satisfied;
    out.levels.push_back(std::move(report));
  }
  out.status = satisfied   ? SolverStatus::Converged
               : exhausted ? SolverStatus::IterationLimit
                           : SolverStatus::Stalled;
  return out;
}
template PriorityIKResultT<float> solve_ik_prioritized(const PoseT<float> &,
                                                       const std::vector<IKPriorityT<float>> &,
                                                       const PriorityIKOptions &);
template PriorityIKResultT<double> solve_ik_prioritized(const PoseT<double> &,
                                                        const std::vector<IKPriorityT<double>> &,
                                                        const PriorityIKOptions &);
} // namespace anima
