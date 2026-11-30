// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "rotations.h"
namespace anima {
/// Checked proper rotation matrix conversion; scale/reflection/shear are rejected.
template <class S> Quat<S> from_rotation_matrix(const Mat3<S> &matrix);
template <class S> TransformT<S> decompose_trs(const Mat4<S> &matrix);
/// Rigid transforms require unit scale. Composition applies b, then a.
template <class S> TransformT<S> compose_rigid(const TransformT<S> &a, const TransformT<S> &b);
template <class S> TransformT<S> inverse_rigid(const TransformT<S> &transform);
template <class S> struct DualQuaternionT {
  Quat<S> real = Quat<S>::Identity(), dual = Quat<S>(0, 0, 0, 0);
};
template <class S> DualQuaternionT<S> to_dual_quaternion(const TransformT<S> &transform);
/// Normalizes the real part and projects dual onto its orthogonal complement.
template <class S> DualQuaternionT<S> normalized(const DualQuaternionT<S> &value);
template <class S> TransformT<S> from_dual_quaternion(const DualQuaternionT<S> &value);
/// Uniform-time SQUAD control point and spherical cubic segment. Arguments are
/// endpoint rotations and their control rotations. Shortest-hemisphere branches.
template <class S>
Quat<S> squad_control(const Quat<S> &previous, const Quat<S> &current, const Quat<S> &next);
template <class S>
Quat<S> squad(const Quat<S> &start, const Quat<S> &end, const Quat<S> &start_control,
              const Quat<S> &end_control, S t);
using DualQuaternion = DualQuaternionT<double>;
using DualQuaternionf = DualQuaternionT<float>;
} // namespace anima
