// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "surface_retarget.h"

namespace anima {
/// Affine point/vector conversion. Vectors omit translation and retain scale;
/// these are not normal transformations. Only inverse conversion needs an invertible frame.
template <class S> Vec3<S> point_to_world(const Mat4<S> &frame, const Vec3<S> &local);
template <class S> Vec3<S> point_to_local(const Mat4<S> &frame, const Vec3<S> &world);
template <class S> Vec3<S> direction_to_world(const Mat4<S> &frame, const Vec3<S> &local);
template <class S> Vec3<S> direction_to_local(const Mat4<S> &frame, const Vec3<S> &world);
/// Rigid attachment frame: affine world joint position and forward_rotations()
/// orientation, with unit output scale. Accepts finite signed/singular pose scales.
/// This frame does not inherit shear/stretch; use forward_kinematics() for the
/// full affine joint matrix. The orientation matches numerical IK targets.
template <class S> TransformT<S> joint_frame(const PoseT<S> &pose, int joint);
template <class S> struct PropAttachmentT {
  int joint = -1;
  TransformT<S> local; // Joint-relative placement; object scale is preserved.
};
/// Capture a prop's current world placement without entering an offset vector.
/// Uses joint_frame(), so character scale affects the joint origin without
/// stretching the prop offset. Prop scale may be any finite positive scale.
template <class S>
PropAttachmentT<S> capture_prop_attachment(const PoseT<S> &pose, int joint,
                                           const TransformT<S> &world_placement);
template <class S>
TransformT<S> prop_placement(const PoseT<S> &pose, const PropAttachmentT<S> &attachment);
/// Change the driving joint while retaining the prop's current world placement.
template <class S>
PropAttachmentT<S> rebind_prop_attachment(const PoseT<S> &pose,
                                          const PropAttachmentT<S> &attachment, int new_joint);
template <class S> struct AffinePropAttachmentT {
  int joint = -1;
  Mat4<S> local = Mat4<S>::Identity();
};
/// Capture and evaluate a prop which inherits joint stretch, reflection, and shear.
template <class S>
AffinePropAttachmentT<S> capture_affine_attachment(const PoseT<S> &pose, int joint,
                                                   const Mat4<S> &world);
template <class S>
Mat4<S> prop_placement(const PoseT<S> &pose, const AffinePropAttachmentT<S> &attachment);
using PropAttachment = PropAttachmentT<double>;
/// Capture current world position, optionally including current world orientation.
template <class S>
IKTargetT<S> capture_target(const PoseT<S> &pose, int joint, bool orientation = false);
/// Convert a target between a rigid reference and world coordinates. Absent
/// components and weights remain unchanged. Default-constructed references are identity.
template <class S>
IKTargetT<S> target_to_world(const IKTargetT<S> &local, const ReferenceFrameT<S> &reference,
                             double time);
template <class S>
IKTargetT<S> target_to_local(const IKTargetT<S> &world, const ReferenceFrameT<S> &reference,
                             double time);
template <class S>
IKTargetT<S> reframe_target(const IKTargetT<S> &local, const ReferenceFrameT<S> &from,
                            const ReferenceFrameT<S> &to, double time);
/// Capture a joint's offset in the sampled reference. Capture time need not be
/// inside the active interval. The returned target, fades, and reference are editable.
template <class S>
AttachmentT<S> capture_attachment(const PoseT<S> &pose, int joint, double time, double begin,
                                  double end, const ReferenceFrameT<S> &reference = {},
                                  bool orientation = false);
/// Preserve the requested world pose at time. For moving frames, changing the
/// reference generally changes the requested trajectory at other times.
template <class S>
AttachmentT<S> reframe_attachment(const AttachmentT<S> &attachment,
                                  const ReferenceFrameT<S> &reference, double time);
/// Capture a bound surface point, including the pose's morph weights. correspondence
/// is its index in the caller's correspondence or surface-landmark array.
template <class S>
SurfaceContactT<S> capture_surface_contact(const CharacterT<S> &character, const PoseT<S> &pose,
                                           const SurfaceLandmarkT<S> &landmark,
                                           std::size_t correspondence, double time, double begin,
                                           double end, const ReferenceFrameT<S> &reference = {});
} // namespace anima
