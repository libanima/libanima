// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "kinematics.h"
namespace anima {
/// Returns every joint carrying the exact semantic label, in traversal order.
template <class S>
std::vector<int> joints_with_label(const SkeletonT<S> &skeleton, const std::string &label);
template <class S> std::vector<int> end_effectors(const SkeletonT<S> &skeleton);
template <class S>
std::vector<S> joint_mask(const SkeletonT<S> &skeleton, const std::vector<int> &joints,
                          S weight = S(1));
template <class S>
std::vector<S> subtree_mask(const SkeletonT<S> &skeleton, int root, S weight = S(1));
/// Rows: world position xyz, world angular xyz. Three columns per active joint,
/// for postmultiplied joint-local rotation increments. Positions use full affine
/// FK; angular rows differentiate forward_rotations(). Scales are held fixed,
/// including negative/zero scales; no affine matrix inverse is required.
template <class S>
Matrix<S> pose_jacobian(const PoseT<S> &pose, int target, const std::vector<int> &active,
                        const Vec3<S> &target_local_offset = Vec3<S>::Zero());
/// Batch globals are frame-major, each with skeleton.size() matrices.
template <class S> std::vector<Mat4<S>> forward_kinematics(const SampledMotionT<S> &motion);
/// An attached object's local-to-joint matrix, expressed in the same units.
template <class S>
Mat4<S> attachment_transform(const PoseT<S> &pose, int joint,
                             const Mat4<S> &local = Mat4<S>::Identity());
} // namespace anima
