// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "character.h"

namespace anima {
template <class S> struct PointInfluenceT {
  int joint = -1;
  Vec3<S> local = Vec3<S>::Zero();
  S weight = 1;
};
/// A linear blend of joint-local points. Weights must be nonnegative and sum to
/// one. Different offsets on the same joint are allowed, as in a triangle with
/// nonuniform vertex skin weights. This represents positions, not a rigid frame.
template <class S> struct SkinPointT {
  std::vector<PointInfluenceT<S>> influences;
};
template <class S> SkinPointT<S> joint_point(int joint, const Vec3<S> &local = Vec3<S>::Zero());
template <class S> void validate(const SkinPointT<S> &point, const SkeletonT<S> &skeleton);
/// Compile a barycentric point of an LBS mesh. Morphs are evaluated from pose
/// (or mesh defaults) before inverse binds. Recompile when morph weights change.
/// Pose rotations do not enter this binding. Rigid, unskinned meshes are supported.
/// The resulting point follows the barycentric interpolation of deformed vertices,
/// not skinning of a position with independently interpolated skin weights.
template <class S>
SkinPointT<S> bind_surface_point(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose, int triangle,
                                 const Vec3<S> &barycentric);
template <class S> Vec3<S> skin_point(const PoseT<S> &pose, const SkinPointT<S> &point);
/// 3 x (3 * active_joints.size()), for postmultiplied local rotation increments.
/// Uses the full affine hierarchy, including finite signed and zero scales.
/// Morph weights, local translations, and scale channels remain fixed.
template <class S>
Matrix<S> skin_point_jacobian(const PoseT<S> &pose, const SkinPointT<S> &point,
                              const std::vector<int> &active_joints);
using SkinPoint = SkinPointT<double>;
using SkinPointf = SkinPointT<float>;
} // namespace anima
