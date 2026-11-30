// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/constraints.h>
#include <anima/rotations.h>
#include <cmath>
#include <set>
namespace anima {
template <class S>
PoseT<S> enforce_joint_limits(const PoseT<S> &p, const std::vector<JointLimit> &limits) {
  validate(p);
  auto out = p;
  std::set<int> seen;
  const double pi = std::acos(-1.);
  for (const auto &l : limits) {
    if (l.joint < 0 || l.joint >= int(p.local.size()) || !seen.insert(l.joint).second ||
        !l.axis.allFinite() || std::abs(l.axis.norm() - 1) > 1e-6 || !std::isfinite(l.max_swing) ||
        l.max_swing < 0 || l.max_swing > pi || !std::isfinite(l.min_twist) ||
        !std::isfinite(l.max_twist) || l.min_twist < -pi || l.max_twist > pi ||
        l.min_twist > l.max_twist)
      throw std::invalid_argument("Invalid swing/twist joint limit");
    const auto &rest = p.skeleton->joints()[l.joint].rest.rotation;
    Quat<S> q = normalized<S>(rest.conjugate() * p.local[l.joint].rotation);
    if (q.w() < 0)
      q.coeffs() *= -1;
    const Vec3<S> axis = l.axis.cast<S>(), projection = axis * q.vec().dot(axis);
    Quat<S> twist(q.w(), projection.x(), projection.y(), projection.z());
    if (twist.norm() < S(1e-7))
      twist = Quat<S>::Identity();
    else
      twist.normalize();
    S angle = S(2) * std::atan2(twist.vec().dot(axis), twist.w());
    const S bounded = std::clamp(angle, S(l.min_twist), S(l.max_twist));
    Vec3<S> swing = rotation_log<S>(q * twist.conjugate());
    const S length = swing.norm();
    if (length > S(l.max_swing) && length > S(0))
      swing *= S(l.max_swing) / length;
    out.local[l.joint].rotation =
        normalized<S>(rest * rotation_exp(swing) * rotation_exp<S>(Vec3<S>(axis * bounded)));
  }
  return out;
}
template PoseT<float> enforce_joint_limits(const PoseT<float> &, const std::vector<JointLimit> &);
template PoseT<double> enforce_joint_limits(const PoseT<double> &, const std::vector<JointLimit> &);
} // namespace anima
