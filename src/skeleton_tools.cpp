// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/skeleton_tools.h>
#include <cmath>
#include <set>
namespace anima {
template <class S>
std::vector<int> joints_with_label(const SkeletonT<S> &s, const std::string &label) {
  if (label.empty())
    throw std::invalid_argument("Empty semantic label");
  std::vector<int> out;
  for (int j : s.traversal())
    if (std::find(s.joints()[j].labels.begin(), s.joints()[j].labels.end(), label) !=
        s.joints()[j].labels.end())
      out.push_back(j);
  return out;
}
template std::vector<int> joints_with_label(const SkeletonT<float> &, const std::string &);
template std::vector<int> joints_with_label(const SkeletonT<double> &, const std::string &);
template <class S> std::vector<int> end_effectors(const SkeletonT<S> &s) {
  std::vector<bool> parent(s.size(), false);
  for (const auto &j : s.joints())
    if (j.parent >= 0)
      parent[j.parent] = true;
  std::vector<int> out;
  for (int j : s.traversal())
    if (!parent[j])
      out.push_back(j);
  return out;
}
template <class S>
std::vector<S> joint_mask(const SkeletonT<S> &s, const std::vector<int> &js, S w) {
  if (!std::isfinite(w) || w < 0 || w > 1)
    throw std::invalid_argument("Mask weight must be in [0,1]");
  std::vector<S> out(s.size(), 0);
  std::set<int> seen;
  for (int j : js) {
    if (j < 0 || j >= int(s.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid/duplicate mask joint");
    out[j] = w;
  }
  return out;
}
template <class S> std::vector<S> subtree_mask(const SkeletonT<S> &s, int root, S w) {
  return joint_mask(s, subtree(s, root), w);
}
template <class S>
Matrix<S> pose_jacobian(const PoseT<S> &p, int target, const std::vector<int> &active,
                        const Vec3<S> &offset) {
  validate(p);
  if (target < 0 || target >= int(p.local.size()) || !offset.allFinite())
    throw std::invalid_argument("Invalid Jacobian target");
  std::set<int> seen;
  for (int j : active)
    if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid active joint list");
  const auto g = forward_kinematics(p);
  const auto rotations = forward_rotations(p);
  std::vector<bool> ancestor(p.local.size(), false);
  std::vector<Vec3<S>> local_point(p.local.size());
  Vec3<S> point = offset;
  for (int j = target; j >= 0; j = p.skeleton->joints()[j].parent) {
    ancestor[j] = true;
    local_point[j] = p.local[j].scale.cwiseProduct(point);
    point = p.local[j].translation + p.local[j].rotation * local_point[j];
  }
  Matrix<S> out = Matrix<S>::Zero(6, 3 * active.size());
  for (size_t k = 0; k < active.size(); ++k) {
    int j = active[k];
    if (!ancestor[j])
      continue;
    const int parent = p.skeleton->joints()[j].parent;
    Mat3<S> prefix = p.local[j].rotation.toRotationMatrix();
    if (parent >= 0)
      prefix = (g[parent].template block<3, 3>(0, 0) * prefix).eval();
    for (int a = 0; a < 3; ++a) {
      const Vec3<S> axis = Vec3<S>::Unit(a);
      out.template block<3, 1>(0, 3 * k + a) = prefix * axis.cross(local_point[j]);
      out.template block<3, 1>(3, 3 * k + a) = rotations[j] * axis;
    }
  }
  if (!out.allFinite())
    throw std::overflow_error("Pose Jacobian overflow");
  return out;
}
template <class S> std::vector<Mat4<S>> forward_kinematics(const SampledMotionT<S> &m) {
  validate(m);
  std::vector<Mat4<S>> out, frame;
  out.reserve(m.local.size());
  for (size_t f = 0; f < m.frames(); ++f) {
    forward_kinematics(*m.skeleton, m.frame(f), frame);
    out.insert(out.end(), frame.begin(), frame.end());
  }
  return out;
}
template <class S> Mat4<S> attachment_transform(const PoseT<S> &p, int j, const Mat4<S> &local) {
  validate(p);
  if (j < 0 || j >= int(p.local.size()) || !local.allFinite() ||
      !local.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6)))
    throw std::invalid_argument("Invalid attachment transform");
  return forward_kinematics(p)[j] * local;
}
#define I(S)                                                                                       \
  template std::vector<int> end_effectors(const SkeletonT<S> &);                                   \
  template std::vector<S> joint_mask(const SkeletonT<S> &, const std::vector<int> &, S);           \
  template std::vector<S> subtree_mask(const SkeletonT<S> &, int, S);                              \
  template Matrix<S> pose_jacobian(const PoseT<S> &, int, const std::vector<int> &,                \
                                   const Vec3<S> &);                                               \
  template std::vector<Mat4<S>> forward_kinematics(const SampledMotionT<S> &);                     \
  template Mat4<S> attachment_transform(const PoseT<S> &, int, const Mat4<S> &);
I(float) I(double)
#undef I
} // namespace anima
