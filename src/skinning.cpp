// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/skinning.h>
#include <cmath>
#include <numeric>
namespace anima {
namespace {
template <class S>
void check_skinning(const Eigen::Matrix<S, Eigen::Dynamic, 3> &p,
                    const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &w,
                    const std::vector<Mat4<S>> &matrices) {
  if (p.rows() != w.rows() || w.cols() != static_cast<Eigen::Index>(matrices.size()) ||
      matrices.empty() || !p.allFinite() || !w.allFinite() || (w.array() < 0).any())
    throw std::invalid_argument("Invalid skinning arrays");
  for (Eigen::Index i = 0; i < w.rows(); ++i)
    if (std::abs(w.row(i).sum() - S(1)) > S(1e-5))
      throw std::invalid_argument("Skin weights must sum to one");
  for (const auto &m : matrices)
    if (!m.allFinite() || !m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6)))
      throw std::invalid_argument("Invalid skin matrix");
}
} // namespace
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>
normalize_weights(const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &w) {
  if (w.cols() == 0 || !w.allFinite() || (w.array() < 0).any())
    throw std::invalid_argument("Invalid skin weights");
  auto result = w;
  for (Eigen::Index i = 0; i < w.rows(); ++i) {
    const S sum = w.row(i).sum();
    if (!std::isfinite(sum) || sum <= 0)
      throw std::invalid_argument("Vertex has invalid total influence");
    result.row(i) /= sum;
  }
  return result;
}
template <class S>
PrunedWeightsT<S> prune_weights(const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &w,
                                std::size_t count, S minimum) {
  if (!count || !std::isfinite(minimum) || minimum < S(0) || minimum > S(1))
    throw std::invalid_argument("Invalid influence pruning options");
  const auto normalized = normalize_weights(w);
  PrunedWeightsT<S> out;
  out.weights = decltype(out.weights)::Zero(w.rows(), w.cols());
  out.removed_mass.resize(w.rows());
  std::vector<Eigen::Index> order(static_cast<std::size_t>(w.cols()));
  for (Eigen::Index i = 0; i < w.rows(); ++i) {
    std::iota(order.begin(), order.end(), Eigen::Index(0));
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return normalized(i, a) > normalized(i, b); });
    S retained = 0;
    for (std::size_t k = 0; k < std::min(count, order.size()); ++k) {
      const auto j = order[k];
      if (k && normalized(i, j) < minimum)
        break;
      out.weights(i, j) = normalized(i, j);
      retained += normalized(i, j);
    }
    out.removed_mass[i] = std::clamp(S(1) - retained, S(0), S(1));
    out.weights.row(i) /= retained;
  }
  return out;
}
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, 3>
linear_blend_skinning(const Eigen::Matrix<S, Eigen::Dynamic, 3> &p,
                      const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &w,
                      const std::vector<Mat4<S>> &matrices) {
  check_skinning(p, w, matrices);
  Eigen::Matrix<S, Eigen::Dynamic, 3> result(p.rows(), 3);
  result.setZero();
  for (Eigen::Index i = 0; i < p.rows(); ++i)
    for (Eigen::Index j = 0; j < w.cols(); ++j)
      if (w(i, j) > 0)
        result.row(i) += w(i, j) * (matrices[j].template block<3, 3>(0, 0) * p.row(i).transpose() +
                                    matrices[j].template block<3, 1>(0, 3))
                                       .transpose();
  return result;
}
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, 3>
dual_quaternion_skinning(const Eigen::Matrix<S, Eigen::Dynamic, 3> &p,
                         const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &w,
                         const std::vector<Mat4<S>> &matrices) {
  check_skinning(p, w, matrices);
  std::vector<Quat<S>> real, dual;
  for (const auto &m : matrices) {
    const Mat3<S> r = m.template block<3, 3>(0, 0);
    if (!(r.transpose() * r).isApprox(Mat3<S>::Identity(), S(1e-5)) ||
        std::abs(r.determinant() - S(1)) > S(1e-5))
      throw std::invalid_argument("Dual-quaternion skinning requires rigid proper transforms");
    const Quat<S> q(r);
    Quat<S> d = Quat<S>(0, m(0, 3), m(1, 3), m(2, 3)) * q;
    d.coeffs() *= S(.5);
    real.push_back(q);
    dual.push_back(d);
  }
  Eigen::Matrix<S, Eigen::Dynamic, 3> result(p.rows(), 3);
  for (Eigen::Index i = 0; i < p.rows(); ++i) {
    Eigen::Index reference;
    w.row(i).maxCoeff(&reference);
    Quat<S> r(0, 0, 0, 0), d(0, 0, 0, 0);
    for (Eigen::Index j = 0; j < w.cols(); ++j) {
      const S weight = w(i, j) * (real[reference].dot(real[j]) < 0 ? S(-1) : S(1));
      r.coeffs() += weight * real[j].coeffs();
      d.coeffs() += weight * dual[j].coeffs();
    }
    const S norm = r.norm();
    if (norm < S(1e-8))
      throw std::runtime_error("Degenerate dual-quaternion blend");
    r.coeffs() /= norm;
    d.coeffs() /= norm;
    d.coeffs() -= r.coeffs() * r.dot(d);
    const Vec3<S> translation = S(2) * (d * r.conjugate()).vec();
    result.row(i) = (r * Vec3<S>(p.row(i).transpose()) + translation).transpose();
  }
  return result;
}
#define INSTANTIATE(S)                                                                             \
  template Eigen::Matrix<S, Eigen::Dynamic, 3> linear_blend_skinning(                              \
      const Eigen::Matrix<S, Eigen::Dynamic, 3> &,                                                 \
      const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &, const std::vector<Mat4<S>> &);     \
  template Eigen::Matrix<S, Eigen::Dynamic, 3> dual_quaternion_skinning(                           \
      const Eigen::Matrix<S, Eigen::Dynamic, 3> &,                                                 \
      const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &, const std::vector<Mat4<S>> &);     \
  template Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> normalize_weights(                     \
      const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &);
template PrunedWeightsT<float> prune_weights(const Eigen::MatrixXf &, std::size_t, float);
template PrunedWeightsT<double> prune_weights(const Eigen::MatrixXd &, std::size_t, double);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
