// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
#include <array>
namespace anima {
/// Normalize or throw for a nonfinite/zero quaternion.
template <class S> Quat<S> normalized(const Quat<S> &q);
/// Shortest-path interpolation, including antipodal representations.
template <class S> Quat<S> slerp(const Quat<S> &a, const Quat<S> &b, S t);
template <class S> Quat<S> nlerp(const Quat<S> &a, const Quat<S> &b, S t);
/// Rotation vector (axis * angle), using the principal angle in [0,pi].
template <class S> Vec3<S> rotation_log(const Quat<S> &q);
template <class S> Quat<S> rotation_exp(const Vec3<S> &v);
template <class S> S angular_distance(const Quat<S> &a, const Quat<S> &b);
/// Intrinsic rotations in the listed order, e.g. {2,0,1} for ZXY.
template <class S> Quat<S> from_euler(const Vec3<S> &angles, std::array<int, 3> order);
template <class S> Vec3<S> to_euler(const Quat<S> &q, std::array<int, 3> order);
/// First two rotation-matrix columns; rejects degenerate input on reconstruction.
template <class S> Eigen::Matrix<S, 6, 1> rotation_6d(const Quat<S> &q);
template <class S> Quat<S> from_rotation_6d(const Eigen::Matrix<S, 6, 1> &v);
template <class S>
Quat<S> average_rotations(const std::vector<Quat<S>> &q, const std::vector<S> &weights);
} // namespace anima
