// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/rigid.h>
#include <anima/root_motion.h>
namespace anima::detail {
inline void check_root_options(const RootExtractionOptions &o) {
  if ((o.rotation != RootRotation::None && o.rotation != RootRotation::Heading &&
       o.rotation != RootRotation::Full) ||
      (o.reference != RootReference::Absolute && o.reference != RootReference::Initial &&
       o.reference != RootReference::Rest) ||
      !o.up.allFinite() || !o.forward.allFinite() || std::abs(o.up.norm() - 1) > 1e-6 ||
      std::abs(o.forward.norm() - 1) > 1e-6 || std::abs(o.up.dot(o.forward)) > 1e-6)
    throw std::invalid_argument("Invalid root extraction frame/options");
}
inline bool same_root_options(const RootExtractionOptions &a, const RootExtractionOptions &b) {
  return a.translation_axes == b.translation_axes && a.rotation == b.rotation &&
         a.reference == b.reference && a.up == b.up && a.forward == b.forward;
}
template <class S>
TransformT<S> root_component(const PoseT<S> &p, int root, const RootExtractionOptions &o) {
  check_root_options(o);
  if (root < 0 || root >= int(p.local.size()) || p.skeleton->joints()[root].parent >= 0)
    throw std::invalid_argument("Root extraction requires a top-level joint");
  const auto &t = p.local[root];
  TransformT<S> x;
  for (int k = 0; k < 3; ++k)
    if (o.translation_axes[k])
      x.translation[k] = t.translation[k];
  if (o.rotation == RootRotation::Full)
    x.rotation = normalized(t.rotation);
  else if (o.rotation == RootRotation::Heading) {
    const Vec3<S> up = o.up.cast<S>(), forward = o.forward.cast<S>();
    Vec3<S> direction = t.rotation * forward;
    direction -= up * up.dot(direction);
    if (direction.norm() < S(1e-6))
      throw std::domain_error("Root heading undefined for vertical forward axis");
    direction.normalize();
    S angle = std::atan2(up.dot(forward.cross(direction)), forward.dot(direction));
    x.rotation = Quat<S>(Eigen::AngleAxis<S>(angle, up));
  }
  return x;
}
} // namespace anima::detail
