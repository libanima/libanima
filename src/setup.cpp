// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <Eigen/LU>
#include <anima/kinematics.h>
#include <anima/setup.h>
#include <cmath>
namespace anima {
namespace {
template <class S> void affine(const Mat4<S> &m, const Vec3<S> &v, bool inverse = false) {
  if (!m.allFinite() || !v.allFinite() ||
      !m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6)) ||
      (inverse && !m.template block<3, 3>(0, 0).fullPivLu().isInvertible()))
    throw std::invalid_argument(
        "Coordinate conversion needs a valid affine frame, invertible for inverse conversion");
}
void interval(double time, double begin, double end) {
  if (!std::isfinite(time) || !std::isfinite(begin) || !std::isfinite(end) || end < begin)
    throw std::invalid_argument("Invalid capture time or interval");
}
template <class S> void target_valid(const IKTargetT<S> &t) {
  if (t.joint < 0 || (!t.position && !t.orientation) ||
      (t.position &&
       (!t.position->allFinite() || !std::isfinite(t.position_weight) || t.position_weight <= 0)) ||
      (t.orientation &&
       (!t.orientation->coeffs().allFinite() || std::abs(t.orientation->norm() - S(1)) > S(1e-4) ||
        !std::isfinite(t.orientation_weight) || t.orientation_weight <= 0)))
    throw std::invalid_argument("Invalid target for reference conversion");
}
} // namespace
template <class S> Vec3<S> point_to_world(const Mat4<S> &m, const Vec3<S> &v) {
  affine(m, v);
  return m.template block<3, 3>(0, 0) * v + m.template block<3, 1>(0, 3);
}
template <class S> Vec3<S> point_to_local(const Mat4<S> &m, const Vec3<S> &v) {
  affine(m, v, true);
  return m.template block<3, 3>(0, 0).fullPivLu().solve(v - m.template block<3, 1>(0, 3));
}
template <class S> Vec3<S> direction_to_world(const Mat4<S> &m, const Vec3<S> &v) {
  affine(m, v);
  return m.template block<3, 3>(0, 0) * v;
}
template <class S> Vec3<S> direction_to_local(const Mat4<S> &m, const Vec3<S> &v) {
  affine(m, v, true);
  return m.template block<3, 3>(0, 0).fullPivLu().solve(v);
}
template <class S> TransformT<S> joint_frame(const PoseT<S> &p, int j) {
  validate(p);
  if (j < 0 || j >= int(p.local.size()))
    throw std::out_of_range("Joint frame index");
  const auto g = forward_kinematics(p);
  TransformT<S> t;
  t.translation = g[j].template block<3, 1>(0, 3);
  t.rotation = forward_rotations(p)[j];
  return t;
}
template <class S> IKTargetT<S> capture_target(const PoseT<S> &p, int j, bool orientation) {
  const auto frame = joint_frame(p, j);
  IKTargetT<S> t;
  t.joint = j;
  t.position = frame.translation;
  if (orientation)
    t.orientation = frame.rotation;
  return t;
}
template <class S>
IKTargetT<S> target_to_world(const IKTargetT<S> &t, const ReferenceFrameT<S> &r, double time) {
  target_valid(t);
  const auto f = sample(r, time);
  auto out = t;
  if (t.position)
    out.position = f.translation + f.rotation * (*t.position);
  if (t.orientation)
    out.orientation = (f.rotation * (*t.orientation)).normalized();
  return out;
}
template <class S>
IKTargetT<S> target_to_local(const IKTargetT<S> &t, const ReferenceFrameT<S> &r, double time) {
  target_valid(t);
  const auto f = sample(r, time);
  auto out = t;
  if (t.position)
    out.position = f.rotation.conjugate() * (*t.position - f.translation);
  if (t.orientation)
    out.orientation = (f.rotation.conjugate() * (*t.orientation)).normalized();
  return out;
}
template <class S>
IKTargetT<S> reframe_target(const IKTargetT<S> &t, const ReferenceFrameT<S> &a,
                            const ReferenceFrameT<S> &b, double time) {
  return target_to_local(target_to_world(t, a, time), b, time);
}
template <class S>
AttachmentT<S> capture_attachment(const PoseT<S> &p, int j, double time, double begin, double end,
                                  const ReferenceFrameT<S> &r, bool orientation) {
  interval(time, begin, end);
  AttachmentT<S> a;
  a.begin = begin;
  a.end = end;
  a.reference = r;
  a.local_target = target_to_local(capture_target(p, j, orientation), r, time);
  return a;
}
template <class S>
AttachmentT<S> reframe_attachment(const AttachmentT<S> &a, const ReferenceFrameT<S> &r,
                                  double time) {
  interval(time, a.begin, a.end);
  auto out = a;
  out.local_target = reframe_target(a.local_target, a.reference, r, time);
  out.reference = r;
  return out;
}
template <class S>
SurfaceContactT<S> capture_surface_contact(const CharacterT<S> &c, const PoseT<S> &p,
                                           const SurfaceLandmarkT<S> &landmark, std::size_t index,
                                           double time, double begin, double end,
                                           const ReferenceFrameT<S> &r) {
  interval(time, begin, end);
  auto f = sample(r, time);
  SurfaceContactT<S> a;
  a.correspondence = index;
  a.begin = begin;
  a.end = end;
  a.reference = r;
  a.local_point =
      f.rotation.conjugate() * (skin_point(p, bind_landmark(c, p, landmark)) - f.translation);
  return a;
}
template <class S>
PropAttachmentT<S> capture_prop_attachment(const PoseT<S> &pose, int joint,
                                           const TransformT<S> &world) {
  if (!world.translation.allFinite() || !world.rotation.coeffs().allFinite() ||
      std::abs(world.rotation.norm() - S(1)) > S(1e-5) || !world.scale.allFinite() ||
      (world.scale.array() <= 0).any())
    throw std::invalid_argument("Invalid prop placement");
  auto frame = joint_frame(pose, joint);
  PropAttachmentT<S> out;
  out.joint = joint;
  out.local.scale = world.scale;
  out.local.translation = frame.rotation.conjugate() * (world.translation - frame.translation);
  out.local.rotation = normalized<S>(frame.rotation.conjugate() * world.rotation);
  return out;
}
template <class S>
TransformT<S> prop_placement(const PoseT<S> &pose, const PropAttachmentT<S> &attachment) {
  // Validate the local placement with the same transform contract as capture.
  (void)capture_prop_attachment(pose, attachment.joint, attachment.local);
  auto frame = joint_frame(pose, attachment.joint);
  auto out = attachment.local;
  out.translation = frame.translation + frame.rotation * out.translation;
  out.rotation = normalized<S>(frame.rotation * out.rotation);
  return out;
}
template <class S>
PropAttachmentT<S> rebind_prop_attachment(const PoseT<S> &pose,
                                          const PropAttachmentT<S> &attachment, int joint) {
  return capture_prop_attachment(pose, joint, prop_placement(pose, attachment));
}
#define PROP(S)                                                                                    \
  template PropAttachmentT<S> capture_prop_attachment(const PoseT<S> &, int,                       \
                                                      const TransformT<S> &);                      \
  template TransformT<S> prop_placement(const PoseT<S> &, const PropAttachmentT<S> &);             \
  template PropAttachmentT<S> rebind_prop_attachment(const PoseT<S> &, const PropAttachmentT<S> &, \
                                                     int);
PROP(float)
PROP(double)
#undef PROP
#define INSTANTIATE(S)                                                                             \
  template Vec3<S> point_to_world(const Mat4<S> &, const Vec3<S> &);                               \
  template Vec3<S> point_to_local(const Mat4<S> &, const Vec3<S> &);                               \
  template Vec3<S> direction_to_world(const Mat4<S> &, const Vec3<S> &);                           \
  template Vec3<S> direction_to_local(const Mat4<S> &, const Vec3<S> &);                           \
  template TransformT<S> joint_frame(const PoseT<S> &, int);                                       \
  template IKTargetT<S> capture_target(const PoseT<S> &, int, bool);                               \
  template IKTargetT<S> target_to_world(const IKTargetT<S> &, const ReferenceFrameT<S> &, double); \
  template IKTargetT<S> target_to_local(const IKTargetT<S> &, const ReferenceFrameT<S> &, double); \
  template IKTargetT<S> reframe_target(const IKTargetT<S> &, const ReferenceFrameT<S> &,           \
                                       const ReferenceFrameT<S> &, double);                        \
  template AttachmentT<S> capture_attachment(const PoseT<S> &, int, double, double, double,        \
                                             const ReferenceFrameT<S> &, bool);                    \
  template AttachmentT<S> reframe_attachment(const AttachmentT<S> &, const ReferenceFrameT<S> &,   \
                                             double);                                              \
  template SurfaceContactT<S> capture_surface_contact(                                             \
      const CharacterT<S> &, const PoseT<S> &, const SurfaceLandmarkT<S> &, std::size_t, double,   \
      double, double, const ReferenceFrameT<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
template <class S>
AffinePropAttachmentT<S> capture_affine_attachment(const PoseT<S> &pose, int joint,
                                                   const Mat4<S> &world) {
  if (!world.allFinite() || !world.row(3).isApprox(Mat4<S>::Identity().row(3)))
    throw std::invalid_argument("Expected finite affine prop placement");
  const auto frame = forward_kinematics(pose).at(joint);
  Eigen::FullPivLU<Mat3<S>> linear(frame.template topLeftCorner<3, 3>());
  if (!linear.isInvertible())
    throw std::invalid_argument("Cannot capture against a singular reference frame");
  AffinePropAttachmentT<S> out;
  out.joint = joint;
  out.local.template topLeftCorner<3, 3>() = linear.solve(world.template topLeftCorner<3, 3>());
  out.local.template block<3, 1>(0, 3) =
      linear.solve(world.template block<3, 1>(0, 3) - frame.template block<3, 1>(0, 3));
  return out;
}
template <class S> Mat4<S> prop_placement(const PoseT<S> &pose, const AffinePropAttachmentT<S> &a) {
  if (!a.local.allFinite() || !a.local.row(3).isApprox(Mat4<S>::Identity().row(3)))
    throw std::invalid_argument("Invalid affine prop attachment");
  return forward_kinematics(pose).at(a.joint) * a.local;
}
template AffinePropAttachmentT<float> capture_affine_attachment(const PoseT<float> &, int,
                                                                const Mat4<float> &);
template AffinePropAttachmentT<double> capture_affine_attachment(const PoseT<double> &, int,
                                                                 const Mat4<double> &);
template Mat4<float> prop_placement(const PoseT<float> &, const AffinePropAttachmentT<float> &);
template Mat4<double> prop_placement(const PoseT<double> &, const AffinePropAttachmentT<double> &);
} // namespace anima
