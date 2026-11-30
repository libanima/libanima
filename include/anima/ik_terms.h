// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "types.h"
#include <functional>
namespace anima {
template <class S> struct IKTermEvaluationT {
  Eigen::Matrix<S, Eigen::Dynamic, 1> residual;
  Matrix<S> jacobian;
};
/// Unweighted residual r and its derivative dr/d(delta), with local right
/// increments q_j <- q_j * Exp(delta_j). Columns are XYZ for each active joint
/// in the supplied order. Rows must remain fixed. This callback differentiates
/// rotations with translations/scales held fixed; whole-body solvers also use
/// the separate translation callback below. Scales remain fixed in both solvers.
/// The solver minimizes weight * ||r||^2; tolerance applies to the unweighted
/// Euclidean norm. Units and any normalization belong to the caller.
/// Callbacks must be deterministic and valid at trial poses. They may capture
/// owned data, but must not mutate solver inputs or depend on invocation count.
template <class S> struct IKTermT {
  std::string name, unit;
  int rows = 0;
  double weight = 1, tolerance = 1e-4;
  std::function<IKTermEvaluationT<S>(const PoseT<S> &, const std::vector<int> &)> evaluate;
  /// Optional dr/d(parent-frame translation), XYZ per supplied joint. Required
  /// by whole-body solvers when translations are active; return explicit zeros
  /// for a translation-independent term. Rotation-only solvers do not call it.
  std::function<Matrix<S>(const PoseT<S> &, const std::vector<int> &)> translation_jacobian;
};
struct IKTermReport {
  std::string name, unit;
  double residual = 0, objective = 0;
  bool satisfied = false;
};
template <class S> void validate(const IKTermT<S> &);
template <class S>
IKTermEvaluationT<S> evaluate_ik_term(const IKTermT<S> &, const PoseT<S> &,
                                      const std::vector<int> &active_joints);
template <class S> IKTermReport ik_term_report(const IKTermT<S> &, const IKTermEvaluationT<S> &);
struct IKTermDerivativeCheck {
  double max_absolute_error = 0, relative_error = 0;
};
/// Central differences with the same local rotation convention. Positive step
/// in radians; zero selects 1e-3 (float) or 1e-6 (double). Checks this pose only,
/// not global differentiability or the meaning of the supplied objective.
template <class S>
IKTermDerivativeCheck check_ik_term_derivative(const IKTermT<S> &, const PoseT<S> &,
                                               const std::vector<int> &active_joints,
                                               double step = 0);
using IKTerm = IKTermT<double>;
using IKTermf = IKTermT<float>;
using IKTermEvaluation = IKTermEvaluationT<double>;
} // namespace anima
