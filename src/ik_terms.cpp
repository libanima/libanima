// SPDX-License-Identifier: MPL-2.0
#include <anima/ik_terms.h>
#include <anima/rotations.h>
#include <set>
namespace anima {
template <class S> void validate(const IKTermT<S> &t) {
  if (t.name.empty() || t.unit.empty() || t.rows <= 0 || !t.evaluate || !std::isfinite(t.weight) ||
      t.weight <= 0 || !std::isfinite(t.tolerance) || t.tolerance <= 0)
    throw std::invalid_argument("Invalid custom IK term");
}
template <class S>
IKTermEvaluationT<S> evaluate_ik_term(const IKTermT<S> &t, const PoseT<S> &p,
                                      const std::vector<int> &active) {
  validate(t);
  validate(p);
  std::set<int> seen;
  for (int j : active)
    if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid custom IK active joint");
  auto e = t.evaluate(p, active);
  if (e.residual.size() != t.rows || e.jacobian.rows() != t.rows ||
      e.jacobian.cols() != Eigen::Index(3 * active.size()) || !e.residual.allFinite() ||
      !e.jacobian.allFinite())
    throw std::invalid_argument("Invalid residual/Jacobian in custom IK term: " + t.name);
  return e;
}
template <class S> IKTermReport ik_term_report(const IKTermT<S> &t, const IKTermEvaluationT<S> &e) {
  validate(t);
  if (e.residual.size() != t.rows || !e.residual.allFinite())
    throw std::invalid_argument("Invalid custom IK residual");
  double norm = e.residual.template cast<double>().stableNorm();
  double cost = t.weight * norm * norm;
  if (!std::isfinite(cost))
    throw std::overflow_error("Custom IK objective overflow");
  return {t.name, t.unit, norm, cost, norm <= t.tolerance};
}
template <class S>
IKTermDerivativeCheck check_ik_term_derivative(const IKTermT<S> &t, const PoseT<S> &p,
                                               const std::vector<int> &active, double step) {
  if (!std::isfinite(step) || step < 0)
    throw std::invalid_argument("Invalid derivative-check step");
  if (step == 0)
    step = std::is_same_v<S, float> ? 1e-3 : 1e-6;
  S h = S(step);
  if (!std::isfinite(h) || h <= 0)
    throw std::invalid_argument("Unrepresentable derivative-check step");
  auto base = evaluate_ik_term(t, p, active);
  Matrix<S> numerical(t.rows, 3 * active.size());
  for (std::size_t c = 0; c < active.size(); ++c)
    for (int axis = 0; axis < 3; ++axis) {
      auto plus = p, minus = p;
      Vec3<S> d = Vec3<S>::Zero();
      d[axis] = h;
      int j = active[c];
      plus.local[j].rotation = normalized<S>(p.local[j].rotation * rotation_exp(d));
      minus.local[j].rotation = normalized<S>(p.local[j].rotation * rotation_exp<S>(Vec3<S>(-d)));
      numerical.col(3 * c + axis) = (evaluate_ik_term(t, plus, active).residual -
                                     evaluate_ik_term(t, minus, active).residual) /
                                    (S(2) * h);
    }
  if (!numerical.allFinite())
    throw std::overflow_error("Nonfinite numerical derivative");
  auto error = (base.jacobian - numerical).template cast<double>().eval();
  return {error.size() ? error.cwiseAbs().maxCoeff() : 0,
          error.norm() / std::max(1., numerical.template cast<double>().norm())};
}
#define I(S)                                                                                       \
  template void validate(const IKTermT<S> &);                                                      \
  template IKTermEvaluationT<S> evaluate_ik_term(const IKTermT<S> &, const PoseT<S> &,             \
                                                 const std::vector<int> &);                        \
  template IKTermReport ik_term_report(const IKTermT<S> &, const IKTermEvaluationT<S> &);          \
  template IKTermDerivativeCheck check_ik_term_derivative(const IKTermT<S> &, const PoseT<S> &,    \
                                                          const std::vector<int> &, double);
I(float) I(double)
#undef I
} // namespace anima
