// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <anima/rotations.h>
#include <cmath>
namespace anima::detail {
// SO(3) left Jacobian inverse: Sola et al., arXiv:1812.01537, Eq. 146.
// Half-angle form avoids the removable singularity at pi.
template <class S> Mat3<S> left_jacobian_inverse(const Vec3<S> &v) {
  S theta = v.norm();
  Mat3<S> k;
  k << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  S c = theta < S(1e-3) ? S(1) / 12 + theta * theta / S(720)
                        : (1 - theta / S(2) / std::tan(theta / S(2))) / (theta * theta);
  return Mat3<S>::Identity() - S(.5) * k + c * k * k;
}
} // namespace anima::detail
