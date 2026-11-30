// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "root_motion_detail.h"
#include <anima/root_motion.h>
#include <anima/rotations.h>
#include <cmath>
namespace anima {
template <class S> RootMotionSplitT<S> extract_root_motion(const SampledMotionT<S> &m, int root) {
  return extract_root_motion(m, root, RootExtractionOptions{}, false);
}
template <class S>
RootMotionSplitT<S> extract_root_motion(const SampledMotionT<S> &m, int root,
                                        const RootExtractionOptions &o, bool all_roots) {
  validate(m);
  detail::check_root_options(o);
  auto initial = sample(m, m.start);
  auto reference =
      o.reference == RootReference::Absolute
          ? TransformT<S>{}
          : detail::root_component(
                o.reference == RootReference::Initial ? initial : rest_pose(m.skeleton), root, o);
  RootMotionSplitT<S> out;
  out.in_place = m;
  out.root.joint = root;
  out.root.start = m.start;
  out.root.interval = m.interval;
  out.root.all_roots = all_roots;
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto pose = initial;
    pose.local.assign(m.frame(f).begin(), m.frame(f).end());
    const auto x = compose_rigid(detail::root_component(pose, root, o), inverse_rigid(reference));
    out.root.transforms.push_back(x);
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      if (j == std::size_t(root) || (all_roots && m.skeleton->joints()[j].parent < 0)) {
        auto &t = out.in_place.frame(f)[j];
        t.translation = x.rotation.conjugate() * (t.translation - x.translation);
        t.rotation = normalized<S>(x.rotation.conjugate() * t.rotation);
      }
  }
  return out;
}
template <class S>
SampledMotionT<S> apply_root_motion(const SampledMotionT<S> &m, const RootMotionT<S> &r) {
  validate(m);
  if (r.joint < 0 || r.joint >= int(m.skeleton->size()) ||
      m.skeleton->joints()[r.joint].parent >= 0 || r.transforms.size() != m.frames() ||
      !std::isfinite(r.start) || !std::isfinite(r.interval) || std::abs(r.start - m.start) > 1e-9 ||
      std::abs(r.interval - m.interval) > 1e-9)
    throw std::invalid_argument("Root track/motion mismatch");
  auto out = m;
  for (size_t f = 0; f < m.frames(); ++f) {
    const auto &x = r.transforms[f];
    if (!x.translation.allFinite() || !x.rotation.coeffs().allFinite() ||
        std::abs(x.rotation.squaredNorm() - 1) > S(1e-5) ||
        !x.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
      throw std::invalid_argument("Invalid rigid root transform");
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      if (j == std::size_t(r.joint) || (r.all_roots && m.skeleton->joints()[j].parent < 0)) {
        auto &t = out.frame(f)[j];
        t.translation = x.rotation * t.translation + x.translation;
        t.rotation = normalized<S>(x.rotation * t.rotation);
      }
  }
  validate(out);
  return out;
}
template RootMotionSplitT<float> extract_root_motion(const SampledMotionT<float> &, int,
                                                     const RootExtractionOptions &, bool);
template RootMotionSplitT<double> extract_root_motion(const SampledMotionT<double> &, int,
                                                      const RootExtractionOptions &, bool);
#define I(S)                                                                                       \
  template RootMotionSplitT<S> extract_root_motion(const SampledMotionT<S> &, int);                \
  template SampledMotionT<S> apply_root_motion(const SampledMotionT<S> &, const RootMotionT<S> &);
I(float) I(double)
#undef I
} // namespace anima
