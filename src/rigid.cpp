// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <Eigen/LU>
#include <anima/rigid.h>
#include <cmath>
#include <limits>
namespace anima {
namespace {
template <class S> void rigid_check(const TransformT<S> &t) {
  if (!t.translation.allFinite() || !t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)) ||
      !t.rotation.coeffs().allFinite() || std::abs(t.rotation.squaredNorm() - 1) > S(1e-5))
    throw std::invalid_argument("Expected a finite rigid transform with unit quaternion");
}
} // namespace
template <class S> Quat<S> from_rotation_matrix(const Mat3<S> &m) {
  if (!m.allFinite() || !(m.transpose() * m).isApprox(Mat3<S>::Identity(), S(1e-5)) ||
      std::abs(m.determinant() - 1) > S(1e-5))
    throw std::invalid_argument("Expected a proper rotation matrix");
  return normalized(Quat<S>(m));
}
template <class S> TransformT<S> decompose_trs(const Mat4<S> &m) {
  if (!m.allFinite() || !m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6)))
    throw std::invalid_argument("Invalid affine transform");
  TransformT<S> t;
  t.translation = m.template block<3, 1>(0, 3);
  Mat3<S> r = m.template block<3, 3>(0, 0);
  for (int k = 0; k < 3; ++k) {
    t.scale[k] = r.col(k).stableNorm();
    if (t.scale[k] < std::numeric_limits<S>::epsilon())
      throw std::invalid_argument("Singular TRS transform");
    r.col(k) /= t.scale[k];
  }
  if (r.determinant() < 0) {
    r.col(0) *= -1;
    t.scale[0] *= -1;
  }
  t.rotation = from_rotation_matrix(r);
  return t;
}
template <class S> TransformT<S> compose_rigid(const TransformT<S> &a, const TransformT<S> &b) {
  rigid_check(a);
  rigid_check(b);
  TransformT<S> out;
  out.rotation = normalized<S>(a.rotation * b.rotation);
  out.translation = a.translation + a.rotation * b.translation;
  rigid_check(out);
  return out;
}
template <class S> TransformT<S> inverse_rigid(const TransformT<S> &a) {
  rigid_check(a);
  TransformT<S> out;
  out.rotation = a.rotation.conjugate();
  out.translation = out.rotation * (-a.translation);
  return out;
}
template <class S> DualQuaternionT<S> to_dual_quaternion(const TransformT<S> &t) {
  rigid_check(t);
  DualQuaternionT<S> d;
  d.real = t.rotation;
  d.dual = Quat<S>(0, t.translation.x(), t.translation.y(), t.translation.z()) * d.real;
  d.dual.coeffs() *= S(.5);
  return d;
}
template <class S> DualQuaternionT<S> normalized(const DualQuaternionT<S> &x) {
  const S n = x.real.coeffs().stableNorm();
  if (!x.real.coeffs().allFinite() || !x.dual.coeffs().allFinite() || !std::isfinite(n) ||
      n <= std::numeric_limits<S>::min())
    throw std::invalid_argument("Invalid dual quaternion");
  auto out = x;
  out.real.coeffs() /= n;
  out.dual.coeffs() /= n;
  out.dual.coeffs() -= out.real.coeffs() * out.real.dot(out.dual);
  if (!out.dual.coeffs().allFinite())
    throw std::invalid_argument("Dual quaternion overflow");
  return out;
}
template <class S> TransformT<S> from_dual_quaternion(const DualQuaternionT<S> &x) {
  const auto d = normalized(x);
  TransformT<S> out;
  out.rotation = d.real;
  out.translation = S(2) * (d.dual * d.real.conjugate()).vec();
  rigid_check(out);
  return out;
}
// SQUAD control equation: Eberly, Quaternion Algebra and Calculus, section 6.
// Our log/exp use full rotation vectors; the common factor of two cancels.
template <class S> Quat<S> squad_control(const Quat<S> &p, const Quat<S> &q, const Quat<S> &n) {
  const auto c = normalized(q);
  Vec3<S> tangent = -S(.25) * (rotation_log<S>(c.conjugate() * normalized(p)) +
                               rotation_log<S>(c.conjugate() * normalized(n)));
  return normalized<S>(c * rotation_exp(tangent));
}
template <class S>
Quat<S> squad(const Quat<S> &a, const Quat<S> &b, const Quat<S> &ca, const Quat<S> &cb, S t) {
  if (!std::isfinite(t) || t < 0 || t > 1)
    throw std::invalid_argument("SQUAD requires t in [0,1]");
  return slerp(slerp(a, b, t), slerp(ca, cb, t), S(2) * t * (1 - t));
}
#define I(S)                                                                                       \
  template Quat<S> from_rotation_matrix(const Mat3<S> &);                                          \
  template TransformT<S> decompose_trs(const Mat4<S> &);                                           \
  template TransformT<S> compose_rigid(const TransformT<S> &, const TransformT<S> &);              \
  template TransformT<S> inverse_rigid(const TransformT<S> &);                                     \
  template DualQuaternionT<S> to_dual_quaternion(const TransformT<S> &);                           \
  template DualQuaternionT<S> normalized(const DualQuaternionT<S> &);                              \
  template TransformT<S> from_dual_quaternion(const DualQuaternionT<S> &);                         \
  template Quat<S> squad_control(const Quat<S> &, const Quat<S> &, const Quat<S> &);               \
  template Quat<S> squad(const Quat<S> &, const Quat<S> &, const Quat<S> &, const Quat<S> &, S);
I(float) I(double)
#undef I
} // namespace anima
