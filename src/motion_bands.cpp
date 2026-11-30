// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/motion_bands.h>
#include <anima/rotations.h>
#include <cmath>
namespace anima {
namespace {
constexpr int taps[] = {1, 4, 6, 4, 1};
void levels_ok(int l) {
  if (l < 0 || l > 30)
    throw std::invalid_argument("Band levels must be in [0,30]");
}
Eigen::Index neighbor(Eigen::Index f, int k, int level, Eigen::Index n) {
  const auto v = std::int64_t(f) + std::int64_t(k - 2) * (std::int64_t(1) << level);
  return Eigen::Index(std::max<std::int64_t>(0, std::min<std::int64_t>(n - 1, v)));
}
template <class S> Matrix<S> lowpass(const Matrix<S> &v, int level) {
  Matrix<S> out = Matrix<S>::Zero(v.rows(), v.cols());
  for (Eigen::Index f = 0; f < v.rows(); ++f)
    for (int k = 0; k < 5; ++k)
      out.row(f) += S(taps[k]) / S(16) * v.row(neighbor(f, k, level, v.rows()));
  return out;
}
template <class S> void gains_ok(const std::vector<S> &g, size_t n) {
  if (!g.empty() && g.size() != n)
    throw std::invalid_argument("Band gain count");
  for (S x : g)
    if (!std::isfinite(x))
      throw std::invalid_argument("Nonfinite band gain");
}
template <class S> void matrix_ok(const Matrix<S> &m, Eigen::Index rows, Eigen::Index cols) {
  if (m.rows() != rows || m.cols() != cols || !m.allFinite())
    throw std::invalid_argument("Invalid motion band dimensions or values");
}
} // namespace
template <class S> SignalBandsT<S> decompose_signal(const Matrix<S> &v, int levels) {
  levels_ok(levels);
  if (!v.rows() || !v.cols() || !v.allFinite())
    throw std::invalid_argument("Invalid signal");
  SignalBandsT<S> out;
  out.coarse = v;
  for (int l = 0; l < levels; ++l) {
    auto next = lowpass(out.coarse, l);
    out.details.push_back(out.coarse - next);
    out.coarse = std::move(next);
  }
  return out;
}
template <class S> Matrix<S> reconstruct_signal(const SignalBandsT<S> &b, const std::vector<S> &g) {
  gains_ok(g, b.details.size());
  if (!b.coarse.rows() || !b.coarse.cols() || !b.coarse.allFinite())
    throw std::invalid_argument("Invalid coarse signal");
  auto out = b.coarse;
  for (size_t i = b.details.size(); i-- > 0;) {
    matrix_ok(b.details[i], out.rows(), out.cols());
    out += (g.empty() ? S(1) : g[i]) * b.details[i];
  }
  if (!out.allFinite())
    throw std::invalid_argument("Band reconstruction overflow");
  return out;
}
template <class S> MotionBandsT<S> decompose_motion(const SampledMotionT<S> &m, int levels) {
  validate(m);
  levels_ok(levels);
  if (!m.frames())
    throw std::invalid_argument("Empty band motion");
  MotionBandsT<S> out;
  out.coarse = m;
  const auto n = Eigen::Index(m.frames()), jn = Eigen::Index(m.skeleton->size());
  for (int l = 0; l < levels; ++l) {
    auto next = out.coarse;
    MotionDetailT<S> detail;
    detail.translation.resize(n, 3 * jn);
    detail.rotation.resize(n, 3 * jn);
    detail.scale.resize(n, 3 * jn);
    for (Eigen::Index f = 0; f < n; ++f)
      for (Eigen::Index j = 0; j < jn; ++j) {
        auto &t = next.frame(size_t(f))[size_t(j)];
        const auto &ref = out.coarse.frame(size_t(f))[size_t(j)];
        Vec3<S> r = Vec3<S>::Zero();
        t.translation.setZero();
        t.scale.setZero();
        for (int k = 0; k < 5; ++k) {
          const auto &v = out.coarse.frame(size_t(neighbor(f, k, l, n)))[size_t(j)];
          const auto delta = rotation_log<S>(ref.rotation.conjugate() * v.rotation);
          if (delta.norm() >= S(3.141592653589793) - S(1e-5))
            throw std::invalid_argument("Ambiguous band rotation at pi");
          const S w = S(taps[k]) / S(16);
          r += w * delta;
          t.translation += w * v.translation;
          t.scale += w * v.scale;
        }
        t.rotation = normalized<S>(ref.rotation * rotation_exp<S>(r));
        detail.translation.block(f, 3 * j, 1, 3) = (ref.translation - t.translation).transpose();
        detail.scale.block(f, 3 * j, 1, 3) = (ref.scale - t.scale).transpose();
        detail.rotation.block(f, 3 * j, 1, 3) =
            rotation_log<S>(t.rotation.conjugate() * ref.rotation).transpose();
      }
    for (const auto &[key, v] : out.coarse.morph_weights) {
      next.morph_weights[key] = lowpass(v, l);
      detail.morph_weights[key] = v - next.morph_weights[key];
    }
    validate(next);
    out.details.push_back(std::move(detail));
    out.coarse = std::move(next);
  }
  return out;
}
template <class S>
SampledMotionT<S> reconstruct_motion(const MotionBandsT<S> &b, const std::vector<S> &g) {
  validate(b.coarse);
  gains_ok(g, b.details.size());
  auto out = b.coarse;
  const auto n = Eigen::Index(out.frames()), jn = Eigen::Index(out.skeleton->size());
  for (size_t i = b.details.size(); i-- > 0;) {
    const auto &d = b.details[i];
    const S gain = g.empty() ? S(1) : g[i];
    matrix_ok(d.translation, n, 3 * jn);
    matrix_ok(d.rotation, n, 3 * jn);
    matrix_ok(d.scale, n, 3 * jn);
    if (d.morph_weights.size() != out.morph_weights.size())
      throw std::invalid_argument("Band morph channels differ");
    for (auto &[key, v] : out.morph_weights) {
      auto it = d.morph_weights.find(key);
      if (it == d.morph_weights.end())
        throw std::invalid_argument("Missing band morph channel");
      matrix_ok(it->second, n, v.cols());
      v += gain * it->second;
    }
    for (Eigen::Index f = 0; f < n; ++f)
      for (Eigen::Index j = 0; j < jn; ++j) {
        auto &t = out.frame(size_t(f))[size_t(j)];
        t.translation += gain * d.translation.block(f, 3 * j, 1, 3).transpose();
        t.scale += gain * d.scale.block(f, 3 * j, 1, 3).transpose();
        t.rotation = normalized<S>(
            t.rotation *
            rotation_exp<S>(Vec3<S>(gain * d.rotation.block(f, 3 * j, 1, 3).transpose())));
      }
  }
  for (const auto &t : out.local)
    if ((t.scale.array() <= 0).any())
      throw std::invalid_argument("Nonpositive reconstructed scale");
  validate(out);
  quaternion_continuity(out);
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template SignalBandsT<S> decompose_signal(const Matrix<S> &, int);                               \
  template Matrix<S> reconstruct_signal(const SignalBandsT<S> &, const std::vector<S> &);          \
  template MotionBandsT<S> decompose_motion(const SampledMotionT<S> &, int);                       \
  template SampledMotionT<S> reconstruct_motion(const MotionBandsT<S> &, const std::vector<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
