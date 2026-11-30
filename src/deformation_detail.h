// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <Eigen/LU>
#include <anima/character.h>
#include <anima/kinematics.h>
#include <cmath>

namespace anima::detail {
template <class S> struct DeformationInput {
  DeformedMeshT<S> source;
  std::vector<Mat4<S>> palette;
};
template <class S>
DeformationInput<S> prepare_deformation(const SkinnedMeshT<S> &m, const PoseT<S> &p,
                                        SkinningMethod method) {
  if (method != SkinningMethod::LinearBlend && method != SkinningMethod::DualQuaternion)
    throw std::invalid_argument("Unknown skinning method");
  validate(p);
  validate(m, *p.skeleton);
  DeformationInput<S> out;
  auto &s = out.source;
  s.positions = m.positions;
  s.normals = m.normals;
  s.tangents = m.tangents;
  auto it = p.morph_weights.find(m.mesh_node);
  const auto &weights = it == p.morph_weights.end() ? m.morph_defaults : it->second;
  if (weights.size() != m.morph_targets.size())
    throw std::invalid_argument("Pose morph weight count mismatch");
  for (size_t k = 0; k < weights.size(); ++k) {
    const auto &target = m.morph_targets[k];
    if (target.positions.size())
      s.positions += weights[k] * target.positions;
    if (target.normals.size() && s.normals.size())
      s.normals += weights[k] * target.normals;
    if (target.tangents.size()) {
      if (!s.tangents.size())
        throw std::invalid_argument("Tangent morph requires base tangents");
      s.tangents.leftCols(3) += weights[k] * target.tangents;
    }
  }
  if (!s.normals.size())
    s.normals = vertex_normals(s.positions, m.triangles);
  if (!s.positions.allFinite() || !s.normals.allFinite() || !s.tangents.allFinite())
    throw std::domain_error("Nonfinite morphed geometry");
  for (Eigen::Index i = 0; i < s.tangents.rows(); ++i) {
    const Vec3<S> n = s.normals.row(i).transpose(), t = s.tangents.row(i).head(3).transpose();
    if (std::abs(std::abs(s.tangents(i, 3)) - S(1)) > S(1e-5) || n.norm() <= S(1e-12) ||
        t.cross(n).norm() <= S(1e-12))
      throw std::domain_error("Degenerate tangent frame or invalid handedness");
  }
  const auto global = forward_kinematics(p);
  if (m.joint_nodes.empty())
    out.palette.push_back(global[m.mesh_node]);
  else
    for (size_t j = 0; j < m.joint_nodes.size(); ++j)
      out.palette.push_back(global[m.joint_nodes[j]] * m.inverse_bind[j]);
  for (const auto &g : out.palette) {
    if (!g.allFinite())
      throw std::domain_error("Nonfinite skin matrix");
    if (!m.joint_nodes.empty() && method == SkinningMethod::DualQuaternion) {
      const Mat3<S> r = g.template block<3, 3>(0, 0);
      if (!(r.transpose() * r).isApprox(Mat3<S>::Identity(), S(1e-5)) ||
          std::abs(r.determinant() - S(1)) > S(1e-5))
        throw std::invalid_argument("Dual-quaternion skinning requires rigid proper transforms");
    }
  }
  return out;
}
template <class S>
Mat3<S> blended_linear(const SkinnedMeshT<S> &m, const std::vector<Mat4<S>> &palette,
                       Eigen::Index i) {
  Mat3<S> r = Mat3<S>::Zero();
  if (m.joint_nodes.empty())
    r = palette[0].template block<3, 3>(0, 0);
  else
    for (size_t j = 0; j < palette.size(); ++j)
      r += m.weights(i, j) * palette[j].template block<3, 3>(0, 0);
  if (std::abs(r.determinant()) < S(1e-12))
    throw std::domain_error("Singular blended normal transform");
  return r;
}
} // namespace anima::detail
