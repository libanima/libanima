// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <anima/rotations.h>
#include <cmath>
#include <limits>

namespace anima {
template <class S> Quat<S> normalized(const Quat<S> &q) {
  if (!q.coeffs().allFinite())
    throw std::invalid_argument("Cannot normalize an invalid quaternion");
  // Unit and ordinary nonunit quaternions need no scaled norm reduction. Test
  // component magnitudes before squaring: this branch bounds the squared sum
  // between 1/16 and 16, while extreme finite inputs retain the robust path.
  const S largest = q.coeffs().cwiseAbs().maxCoeff();
  const S norm = largest >= S(.25) && largest <= S(2)
                     ? q.coeffs().norm()
                     : q.coeffs().stableNorm();
  if (!std::isfinite(norm) || norm <= std::numeric_limits<S>::min())
    throw std::invalid_argument("Cannot normalize an invalid quaternion");
  Quat<S> out = q;
  out.coeffs() /= norm;
  return out;
}
template <class S> Quat<S> slerp(const Quat<S> &a, const Quat<S> &b, S t) {
  if (!std::isfinite(t))
    throw std::invalid_argument("Nonfinite interpolation parameter");
  return normalized(normalized(a).slerp(t, normalized(b)));
}
template <class S> Quat<S> nlerp(const Quat<S> &a, const Quat<S> &b, S t) {
  if (!std::isfinite(t) || t < 0 || t > 1)
    throw std::invalid_argument("nlerp requires t in [0,1]");
  auto x = normalized(a), y = normalized(b);
  if (x.dot(y) < 0)
    y.coeffs() *= -1;
  Quat<S> q;
  q.coeffs() = (S(1) - t) * x.coeffs() + t * y.coeffs();
  return normalized(q);
}
template <class S> Vec3<S> rotation_log(const Quat<S> &q) {
  auto n = normalized(q);
  if (n.w() < 0)
    n.coeffs() *= -1;
  const S v = n.vec().norm();
  if (v < S(1e-7))
    return S(2) * n.vec();
  return (S(2) * std::atan2(v, n.w()) / v) * n.vec();
}
template <class S> Quat<S> rotation_exp(const Vec3<S> &v) {
  if (!v.allFinite())
    throw std::invalid_argument("Nonfinite rotation vector");
  const S angle = v.stableNorm();
  if (!std::isfinite(angle))
    throw std::invalid_argument("Rotation vector overflow");
  if (angle < S(1e-7))
    return normalized(Quat<S>(S(1), v.x() / 2, v.y() / 2, v.z() / 2));
  return Quat<S>(Eigen::AngleAxis<S>(angle, v / angle));
}
template <class S> S angular_distance(const Quat<S> &a, const Quat<S> &b) {
  return rotation_log<S>(normalized(a).conjugate() * normalized(b)).norm();
}
void check_order(const std::array<int, 3> &o) {
  if (o[0] < 0 || o[0] > 2 || o[1] < 0 || o[1] > 2 || o[2] < 0 || o[2] > 2 || o[0] == o[1] ||
      o[1] == o[2])
    throw std::invalid_argument("Invalid Euler axis order");
}
template <class S> Quat<S> from_euler(const Vec3<S> &a, std::array<int, 3> o) {
  check_order(o);
  if (!a.allFinite())
    throw std::invalid_argument("Nonfinite Euler angles");
  Quat<S> q = Quat<S>::Identity();
  for (int i = 0; i < 3; ++i)
    q = q * Quat<S>(Eigen::AngleAxis<S>(a[i], Vec3<S>::Unit(o[i])));
  return normalized(q);
}
template <class S> Vec3<S> to_euler(const Quat<S> &q, std::array<int, 3> o) {
  check_order(o);
  return normalized(q).toRotationMatrix().eulerAngles(o[0], o[1], o[2]);
}
template <class S> Eigen::Matrix<S, 6, 1> rotation_6d(const Quat<S> &q) {
  const Mat3<S> m = normalized(q).toRotationMatrix();
  Eigen::Matrix<S, 6, 1> v;
  v.template head<3>() = m.col(0);
  v.template tail<3>() = m.col(1);
  return v;
}
template <class S> Quat<S> from_rotation_6d(const Eigen::Matrix<S, 6, 1> &v) {
  if (!v.allFinite())
    throw std::invalid_argument("Nonfinite 6D rotation");
  Vec3<S> x = v.template head<3>(), y = v.template tail<3>();
  if (x.norm() < S(1e-8))
    throw std::invalid_argument("Degenerate 6D rotation");
  x.normalize();
  y -= x * x.dot(y);
  if (y.norm() < S(1e-8))
    throw std::invalid_argument("Parallel 6D rotation columns");
  y.normalize();
  Mat3<S> m;
  m.col(0) = x;
  m.col(1) = y;
  m.col(2) = x.cross(y);
  return normalized(Quat<S>(m));
}
template <class S>
Quat<S> average_rotations(const std::vector<Quat<S>> &qs, const std::vector<S> &ws) {
  if (qs.empty() || qs.size() != ws.size())
    throw std::invalid_argument("Rotation/weight size mismatch");
  Eigen::Matrix<S, 4, 4> a = Eigen::Matrix<S, 4, 4>::Zero();
  S total = 0;
  for (std::size_t i = 0; i < qs.size(); ++i) {
    if (!std::isfinite(ws[i]) || ws[i] < 0)
      throw std::invalid_argument("Invalid rotation weight");
    const auto q = normalized(qs[i]);
    a += ws[i] * (q.coeffs() * q.coeffs().transpose());
    total += ws[i];
  }
  if (!(total > 0) || !a.allFinite())
    throw std::invalid_argument("Invalid total rotation weight");
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<S, 4, 4>> solver(a / total);
  if (solver.info() != Eigen::Success)
    throw std::runtime_error("Rotation average eigensolve failed");
  Quat<S> q;
  q.coeffs() = solver.eigenvectors().col(3);
  return normalized(q);
}
#define INSTANTIATE(S)                                                                             \
  template Quat<S> normalized(const Quat<S> &);                                                    \
  template Quat<S> slerp(const Quat<S> &, const Quat<S> &, S);                                     \
  template Quat<S> nlerp(const Quat<S> &, const Quat<S> &, S);                                     \
  template Vec3<S> rotation_log(const Quat<S> &);                                                  \
  template Quat<S> rotation_exp(const Vec3<S> &);                                                  \
  template S angular_distance(const Quat<S> &, const Quat<S> &);                                   \
  template Quat<S> from_euler(const Vec3<S> &, std::array<int, 3>);                                \
  template Vec3<S> to_euler(const Quat<S> &, std::array<int, 3>);                                  \
  template Eigen::Matrix<S, 6, 1> rotation_6d(const Quat<S> &);                                    \
  template Quat<S> from_rotation_6d(const Eigen::Matrix<S, 6, 1> &);                               \
  template Quat<S> average_rotations(const std::vector<Quat<S>> &, const std::vector<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
