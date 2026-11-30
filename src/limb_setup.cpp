// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/kinematics.h>
#include <anima/limb_setup.h>
#include <cmath>
namespace anima {
template <class S>
Vec3<S> bone_axis(const SkeletonT<S> &s, int j, int child, const std::optional<Vec3<S>> &axis) {
  if (j < 0 || j >= int(s.size()))
    throw std::out_of_range("Bone axis joint");
  Vec3<S> v;
  if (axis)
    v = *axis;
  else {
    if (child == -1) {
      for (int k : s.traversal())
        if (s.joints()[k].parent == j) {
          if (child != -1)
            throw std::invalid_argument("Multiple children: specify bone child or axis");
          child = k;
        }
    }
    if (child < 0 || child >= int(s.size()) || s.joints()[child].parent != j)
      throw std::invalid_argument("Bone axis needs a direct child or supplied axis");
    v = s.joints()[child].rest.translation;
  }
  if (!v.allFinite() || v.norm() <= S(1e-8))
    throw std::invalid_argument("Zero or invalid bone axis");
  return v.normalized();
}
template <class S>
JointLimit bone_joint_limit(const SkeletonT<S> &s, int j, double swing, double lo, double hi,
                            int child, const std::optional<Vec3<S>> &axis) {
  const double pi = std::acos(-1.);
  if (!std::isfinite(swing) || !std::isfinite(lo) || !std::isfinite(hi) || swing < 0 ||
      swing > pi || lo < -pi || hi > pi || lo > hi)
    throw std::invalid_argument("Invalid swing/twist interval");
  JointLimit l;
  l.joint = j;
  l.axis = bone_axis(s, j, child, axis).template cast<double>();
  l.max_swing = swing;
  l.min_twist = lo;
  l.max_twist = hi;
  return l;
}
template <class S>
LimbSetupT<S> setup_limb(const PoseT<S> &p, int tip, const LimbSetupHintsT<S> &h) {
  validate(p);
  if (tip < 0 || tip >= int(p.local.size()))
    throw std::out_of_range("Limb tip");
  if (!std::isfinite(h.bend_tolerance) || h.bend_tolerance <= 0 || h.bend_tolerance >= 1)
    throw std::invalid_argument("Invalid bend tolerance");
  for (const auto &t : p.local)
    if (!t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
      throw std::invalid_argument("Limb setup needs unit scales");
  LimbSetupT<S> out;
  if (h.chain)
    out.chain = *h.chain;
  else {
    int mid = p.skeleton->joints()[tip].parent;
    out.chain = {mid < 0 ? -1 : p.skeleton->joints()[mid].parent, mid, tip};
  }
  const auto &c = out.chain;
  for (int j : c)
    if (j < 0 || j >= int(p.local.size()))
      throw std::invalid_argument("Limb needs three joints");
  if (c[2] != tip || p.skeleton->joints()[c[1]].parent != c[0] ||
      p.skeleton->joints()[c[2]].parent != c[1])
    throw std::invalid_argument("Limb chain must be consecutive and end at tip");
  auto x = joint_positions(p);
  const Vec3<S> a = x[c[0]], b = x[c[1]], d = x[c[2]];
  out.upper_length = (b - a).norm();
  out.lower_length = (d - b).norm();
  if (out.upper_length <= S(1e-8) || out.lower_length <= S(1e-8))
    throw std::invalid_argument("Zero limb segment");
  const S length = out.upper_length + out.lower_length;
  const Vec3<S> line = d - a;
  if (h.pole && !h.pole->allFinite())
    throw std::invalid_argument("Invalid supplied pole");
  if (line.norm() > h.bend_tolerance * length) {
    const Vec3<S> dir = line.normalized(), candidate = h.pole ? *h.pole : b, offset = candidate - a;
    if ((offset - dir * offset.dot(dir)).norm() > h.bend_tolerance * length) {
      out.pole = candidate;
      out.supplied_pole = h.pole.has_value();
    }
  }
  if (!out.pole) {
    if (h.pole)
      throw std::invalid_argument("Supplied pole does not define a bend plane");
    out.messages.push_back("Bend plane unresolved: use a bent calibration pose or supply a pole");
  }
  return out;
}
template <class S> IKOptions two_bone_options(const LimbSetupT<S> &s, IKOptions o) {
  if (!s.pole || !s.pole->allFinite())
    throw std::invalid_argument("Limb bend plane unresolved");
  o.method = IKMethod::TwoBone;
  o.chain.assign(s.chain.begin(), s.chain.end());
  o.pole_target = s.pole->template cast<double>();
  return o;
}
#define INST(S)                                                                                    \
  template Vec3<S> bone_axis(const SkeletonT<S> &, int, int, const std::optional<Vec3<S>> &);      \
  template JointLimit bone_joint_limit(const SkeletonT<S> &, int, double, double, double, int,     \
                                       const std::optional<Vec3<S>> &);                            \
  template LimbSetupT<S> setup_limb(const PoseT<S> &, int, const LimbSetupHintsT<S> &);            \
  template IKOptions two_bone_options(const LimbSetupT<S> &, IKOptions);
INST(float)
INST(double)
#undef INST
} // namespace anima
