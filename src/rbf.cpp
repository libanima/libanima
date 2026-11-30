// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <anima/rbf.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>

namespace anima {
namespace {
int polynomial_size(RBFPolynomial p, int d) {
  if (p == RBFPolynomial::None)
    return 0;
  if (p == RBFPolynomial::Constant)
    return 1;
  if (p == RBFPolynomial::Affine)
    return d + 1;
  throw std::invalid_argument("Unknown RBF polynomial");
}
double kernel(double r, const RBFOptions &o) {
  r /= o.width;
  if (o.kernel == RBFKernel::Gaussian)
    return std::exp(-.5 * r * r);
  if (o.kernel == RBFKernel::Cubic)
    return r * r * r;
  throw std::invalid_argument("Unknown RBF kernel");
}
void valid_options(const RBFOptions &o) {
  if (!std::isfinite(o.width) || o.width <= 0 || !std::isfinite(o.regularization) ||
      o.regularization < 0 || !std::isfinite(o.rank_tolerance) || o.rank_tolerance <= 0 ||
      o.rank_tolerance >= 1)
    throw std::invalid_argument("Invalid RBF options");
  (void)kernel(0, o);
  if (o.kernel == RBFKernel::Cubic && o.polynomial != RBFPolynomial::Affine)
    throw std::invalid_argument("Cubic RBF requires an affine polynomial");
}
Eigen::VectorXd basis(const RBFModel &m, const Eigen::VectorXd &x) {
  const int n = int(m.centers.rows()), d = int(m.centers.cols());
  valid_options(m.options);
  const int p = polynomial_size(m.options.polynomial, d);
  if (!n || !d || m.origin.size() != d || m.scales.size() != d || x.size() != d || !x.allFinite() ||
      !m.origin.allFinite() || !m.scales.allFinite() || (m.scales.array() <= 0).any() ||
      !m.centers.allFinite() || m.cardinal.rows() != n + p || m.cardinal.cols() != n ||
      !m.cardinal.allFinite())
    throw std::invalid_argument("Invalid RBF model or query");
  Eigen::VectorXd q = (x - m.origin).cwiseQuotient(m.scales);
  if (!q.allFinite())
    throw std::invalid_argument("RBF query overflow");
  Eigen::VectorXd b(n + p);
  for (int i = 0; i < n; ++i)
    b[i] = kernel((q - m.centers.row(i).transpose()).stableNorm(), m.options);
  if (p)
    b[n] = 1;
  if (p > 1)
    b.tail(d) = q;
  if (!b.allFinite())
    throw std::invalid_argument("RBF basis overflow");
  return b;
}
} // namespace
RBFModel fit_rbf(const Eigen::MatrixXd &x, const RBFOptions &o) {
  valid_options(o);
  const int n = int(x.rows()), d = int(x.cols()), p = polynomial_size(o.polynomial, d);
  if (!n || !d || !x.allFinite() || n < p)
    throw std::invalid_argument("RBF samples cannot span the requested polynomial");
  RBFModel m;
  m.options = o;
  m.origin = x.colwise().mean();
  m.scales = o.scales;
  if (!m.scales.size()) {
    m.scales = x.colwise().maxCoeff() - x.colwise().minCoeff();
    for (int k = 0; k < d; ++k)
      if (m.scales[k] == 0)
        m.scales[k] = 1;
  }
  if (m.scales.size() != d || !m.scales.allFinite() || (m.scales.array() <= 0).any())
    throw std::invalid_argument("Invalid RBF parameter scales");
  m.centers = (x.rowwise() - m.origin.transpose()).array().rowwise() / m.scales.transpose().array();
  if (!m.centers.allFinite())
    throw std::invalid_argument("RBF sample overflow");
  Eigen::MatrixXd system = Eigen::MatrixXd::Zero(n + p, n + p);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      double distance = (m.centers.row(i) - m.centers.row(j)).stableNorm();
      if (i != j && distance <= o.rank_tolerance)
        throw std::invalid_argument("Duplicate RBF samples");
      system(i, j) = kernel(distance, o);
    }
    system(i, i) += o.regularization;
    if (p)
      system(i, n) = system(n, i) = 1;
    if (p > 1) {
      system.block(i, n + 1, 1, d) = m.centers.row(i);
      system.block(n + 1, i, d, 1) = m.centers.row(i).transpose();
    }
  }
  if (!system.allFinite())
    throw std::invalid_argument("RBF system overflow");
  Eigen::FullPivLU<Eigen::MatrixXd> lu(system);
  lu.setThreshold(o.rank_tolerance);
  if (lu.rank() != n + p)
    throw std::invalid_argument("Rank-deficient RBF fit");
  Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n + p, n);
  rhs.topRows(n).setIdentity();
  m.cardinal = lu.solve(rhs);
  m.reciprocal_condition = lu.rcond();
  m.sample_residual = 0;
  for (int i = 0; i < n; ++i) {
    Eigen::VectorXd w = rbf_weights(m, x.row(i));
    w[i] -= 1;
    m.sample_residual = std::max(m.sample_residual, w.cwiseAbs().maxCoeff());
  }
  return m;
}
Eigen::VectorXd rbf_weights(const RBFModel &m, const Eigen::VectorXd &x) {
  Eigen::VectorXd result = m.cardinal.transpose() * basis(m, x);
  if (!result.allFinite())
    throw std::invalid_argument("RBF result overflow");
  return result;
}
Eigen::VectorXd interpolate_rbf(const RBFModel &m, const Eigen::MatrixXd &v,
                                const Eigen::VectorXd &x) {
  auto w = rbf_weights(m, x);
  if (v.rows() != w.size() || v.cols() == 0 || !v.allFinite())
    throw std::invalid_argument("Invalid RBF sample values");
  Eigen::VectorXd result = v.transpose() * w;
  if (!result.allFinite())
    throw std::invalid_argument("RBF interpolation overflow");
  return result;
}
template <class S>
PoseT<S> interpolate_pose(const RBFModel &m, const std::vector<PoseT<S>> &poses,
                          const Eigen::VectorXd &x, std::size_t reference) {
  const auto weights = rbf_weights(m, x);
  if (poses.size() != size_t(weights.size()) || reference >= poses.size() ||
      m.options.polynomial == RBFPolynomial::None)
    throw std::invalid_argument("Pose interpolation requires affine weights and a reference");
  const auto &ref = poses[reference];
  validate(ref);
  auto out = ref;
  for (auto &[key, value] : out.morph_weights)
    std::fill(value.begin(), value.end(), S(0));
  for (const auto &pose : poses) {
    validate(pose);
    if (!compatible(*ref.skeleton, *pose.skeleton) ||
        pose.morph_weights.size() != ref.morph_weights.size())
      throw std::invalid_argument("Incompatible interpolation poses");
    for (const auto &[key, value] : ref.morph_weights) {
      auto it = pose.morph_weights.find(key);
      if (it == pose.morph_weights.end() || it->second.size() != value.size())
        throw std::invalid_argument("Different morph channels");
    }
  }
  for (size_t j = 0; j < out.local.size(); ++j) {
    auto &t = out.local[j];
    t.translation.setZero();
    t.scale.setZero();
    Vec3<S> r = Vec3<S>::Zero();
    for (size_t i = 0; i < poses.size(); ++i) {
      const auto &v = poses[i].local[j];
      const auto delta = rotation_log<S>(ref.local[j].rotation.conjugate() * v.rotation);
      if (delta.norm() >= S(3.14159265358979323846) - S(1e-5))
        throw std::invalid_argument("Rotation chart reaches pi; choose a closer reference");
      t.translation += S(weights[i]) * v.translation;
      t.scale += S(weights[i]) * v.scale;
      r += S(weights[i]) * delta;
    }
    if ((t.scale.array() <= 0).any())
      throw std::invalid_argument("Nonpositive extrapolated scale");
    t.rotation = normalized<S>(ref.local[j].rotation * rotation_exp<S>(r));
  }
  for (auto &[key, value] : out.morph_weights)
    for (size_t i = 0; i < poses.size(); ++i)
      for (size_t c = 0; c < value.size(); ++c)
        value[c] += S(weights[i]) * poses[i].morph_weights.at(key)[c];
  validate(out);
  return out;
}
template <class S>
PoseT<S> interpolate_motion(const RBFModel &model, const std::vector<SampledMotionT<S>> &motions,
                            const Eigen::VectorXd &x, double time, std::size_t reference) {
  if (motions.empty() || !std::isfinite(time))
    throw std::invalid_argument("Invalid motion interpolation");
  std::vector<PoseT<S>> poses;
  for (const auto &m : motions) {
    validate(m);
    if (m.start != motions.front().start || std::abs(m.end() - motions.front().end()) > 1e-9 ||
        time < m.start || time > m.end())
      throw std::invalid_argument("Align clip ranges before motion interpolation");
    poses.push_back(sample(m, time));
  }
  return interpolate_pose(model, poses, x, reference);
}
#define INSTANTIATE(S)                                                                             \
  template PoseT<S> interpolate_pose(const RBFModel &, const std::vector<PoseT<S>> &,              \
                                     const Eigen::VectorXd &, std::size_t);                        \
  template PoseT<S> interpolate_motion(const RBFModel &, const std::vector<SampledMotionT<S>> &,   \
                                       const Eigen::VectorXd &, double, std::size_t);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
