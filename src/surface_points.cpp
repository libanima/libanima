// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/skeleton_tools.h>
#include <anima/surface_points.h>
#include <cmath>

namespace anima {
template <class S> SkinPointT<S> joint_point(int joint, const Vec3<S> &local) {
  if (joint < 0 || !local.allFinite())
    throw std::invalid_argument("Invalid joint point");
  return {{{joint, local, S(1)}}};
}
template <class S> void validate(const SkinPointT<S> &point, const SkeletonT<S> &skeleton) {
  S mass = 0;
  for (const auto &i : point.influences) {
    if (i.joint < 0 || i.joint >= int(skeleton.size()) || !i.local.allFinite() ||
        !std::isfinite(i.weight) || i.weight < 0)
      throw std::invalid_argument("Invalid skin point influence");
    mass += i.weight;
  }
  if (!std::isfinite(mass) || std::abs(mass - S(1)) > S(1e-4))
    throw std::invalid_argument("Skin point weights must sum to one");
}
template <class S>
SkinPointT<S> bind_surface_point(const SkinnedMeshT<S> &m, const PoseT<S> &p, int triangle,
                                 const Vec3<S> &bary) {
  validate(p);
  validate(m, *p.skeleton);
  if (triangle < 0 || triangle >= m.triangles.rows() || !bary.allFinite() ||
      (bary.array() < 0).any() || std::abs(bary.sum() - S(1)) > S(1e-6))
    throw std::invalid_argument("Invalid surface triangle/barycentric coordinates");
  const auto it = p.morph_weights.find(m.mesh_node);
  const auto &morph = it == p.morph_weights.end() ? m.morph_defaults : it->second;
  if (morph.size() != m.morph_targets.size())
    throw std::invalid_argument("Surface point morph count mismatch");
  SkinPointT<S> out;
  for (int c = 0; c < 3; ++c) {
    if (bary[c] == 0)
      continue;
    const int vertex = m.triangles(triangle, c);
    Vec3<S> v = m.positions.row(vertex).transpose();
    for (std::size_t k = 0; k < morph.size(); ++k)
      if (m.morph_targets[k].positions.size())
        v += morph[k] * m.morph_targets[k].positions.row(vertex).transpose();
    if (m.joint_nodes.empty())
      out.influences.push_back({m.mesh_node, v, bary[c]});
    else
      for (std::size_t j = 0; j < m.joint_nodes.size(); ++j) {
        const S w = bary[c] * m.weights(vertex, j);
        if (w > 0) {
          Vec3<S> local = m.inverse_bind[j].template block<3, 3>(0, 0) * v +
                          m.inverse_bind[j].template block<3, 1>(0, 3);
          out.influences.push_back({m.joint_nodes[j], local, w});
        }
      }
  }
  validate(out, *p.skeleton);
  return out;
}
template <class S> Vec3<S> skin_point(const PoseT<S> &p, const SkinPointT<S> &point) {
  validate(p);
  validate(point, *p.skeleton);
  const auto g = forward_kinematics(p);
  Vec3<S> out = Vec3<S>::Zero();
  for (const auto &i : point.influences)
    out += i.weight * (g[i.joint].template block<3, 3>(0, 0) * i.local +
                       g[i.joint].template block<3, 1>(0, 3));
  if (!out.allFinite())
    throw std::invalid_argument("Nonfinite skin point position");
  return out;
}
template <class S>
Matrix<S> skin_point_jacobian(const PoseT<S> &p, const SkinPointT<S> &point,
                              const std::vector<int> &active) {
  validate(p);
  validate(point, *p.skeleton);
  Matrix<S> out = Matrix<S>::Zero(3, 3 * active.size());
  for (const auto &i : point.influences)
    out += i.weight * pose_jacobian(p, i.joint, active, i.local).topRows(3);
  if (!out.allFinite())
    throw std::invalid_argument("Nonfinite skin point Jacobian");
  return out;
}
#define I(S)                                                                                       \
  template SkinPointT<S> joint_point(int, const Vec3<S> &);                                        \
  template void validate(const SkinPointT<S> &, const SkeletonT<S> &);                             \
  template SkinPointT<S> bind_surface_point(const SkinnedMeshT<S> &, const PoseT<S> &, int,        \
                                            const Vec3<S> &);                                      \
  template Vec3<S> skin_point(const PoseT<S> &, const SkinPointT<S> &);                            \
  template Matrix<S> skin_point_jacobian(const PoseT<S> &, const SkinPointT<S> &,                  \
                                         const std::vector<int> &);
I(float) I(double)
#undef I
} // namespace anima
