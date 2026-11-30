// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
namespace anima {
/// Explicit array-level implementation. Output is resized and can be reused.
/// The skeleton owns the validated hierarchy, not the pose data.
template <class S>
void forward_kinematics(const SkeletonT<S> &skeleton, Span<const TransformT<S>> local,
                        std::vector<Mat4<S>> &global);
template <class S>
void forward_kinematics(const SkeletonT<S> &skeleton, Span<TransformT<S>> local,
                        std::vector<Mat4<S>> &global) {
  forward_kinematics(skeleton, Span<const TransformT<S>>(local), global);
}
template <class S> std::vector<Mat4<S>> forward_kinematics(const PoseT<S> &pose);
/// World orientation of the rotation channels: Q[j] = Q[parent] * local[j].rotation.
/// Scale and reflection remain in the affine FK matrices used for positions and
/// deformation. This is not the polar rotation of a scaled/sheared world matrix.
template <class S>
void forward_rotations(const SkeletonT<S> &skeleton, Span<const TransformT<S>> local,
                       std::vector<Quat<S>> &global);
template <class S>
void forward_rotations(const SkeletonT<S> &skeleton, Span<TransformT<S>> local,
                       std::vector<Quat<S>> &global) {
  forward_rotations(skeleton, Span<const TransformT<S>>(local), global);
}
template <class S> std::vector<Quat<S>> forward_rotations(const PoseT<S> &pose);
template <class S> std::vector<Vec3<S>> joint_positions(const PoseT<S> &pose);
/// Matrix-valued poses retain arbitrary affine shear. Forward composition also accepts
/// singular locals. Recovering locals from world matrices requires invertible parents.
template <class S>
std::vector<Mat4<S>> affine_globals(const SkeletonT<S> &, const std::vector<Mat4<S>> &local);
template <class S>
std::vector<Mat4<S>> affine_locals(const SkeletonT<S> &, const std::vector<Mat4<S>> &global);
/// Global matrices to local TRS; rejects singular transforms and shear.
template <class S>
PoseT<S> local_pose(std::shared_ptr<const SkeletonT<S>> skeleton,
                    const std::vector<Mat4<S>> &global);
template <class S> std::vector<int> joint_chain(const SkeletonT<S> &skeleton, int tip, int root);
template <class S> std::vector<int> subtree(const SkeletonT<S> &skeleton, int root);
} // namespace anima
