// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <Eigen/LU>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <cmath>
namespace anima {
template <class S>
void forward_kinematics(const SkeletonT<S> &skeleton, Span<const TransformT<S>> local,
                        std::vector<Mat4<S>> &global) {
  if (local.size() != skeleton.size())
    throw std::invalid_argument("FK pose/skeleton size mismatch");
  global.resize(skeleton.size());
  for (int i : skeleton.traversal()) {
    const auto &t = local[i];
    if (!t.translation.allFinite() || !t.scale.allFinite() || !t.rotation.coeffs().allFinite() ||
        std::abs(t.rotation.squaredNorm() - S(1)) > S(1e-4))
      throw std::invalid_argument("FK requires finite transforms with unit rotations");
    const int parent = skeleton.joints()[i].parent;
    if (parent < 0)
      global[i] = t.matrix();
    else
      global[i] = global[parent] * t.matrix();
  }
}
template <class S> std::vector<Mat4<S>> forward_kinematics(const PoseT<S> &pose) {
  validate(pose);
  std::vector<Mat4<S>> out;
  forward_kinematics(*pose.skeleton,
                     Span<const TransformT<S>>(pose.local.data(), pose.local.size()), out);
  return out;
}
template <class S> std::vector<Vec3<S>> joint_positions(const PoseT<S> &pose) {
  const auto g = forward_kinematics(pose);
  std::vector<Vec3<S>> p;
  p.reserve(g.size());
  for (const auto &m : g)
    p.push_back(m.template block<3, 1>(0, 3));
  return p;
}
template <class S>
void forward_rotations(const SkeletonT<S> &skeleton, Span<const TransformT<S>> local,
                       std::vector<Quat<S>> &global) {
  if (local.size() != skeleton.size())
    throw std::invalid_argument("Rotation pose/skeleton size mismatch");
  global.resize(skeleton.size());
  for (int j : skeleton.traversal()) {
    const auto &t = local[j];
    if (!t.translation.allFinite() || !t.scale.allFinite() || !t.rotation.coeffs().allFinite() ||
        std::abs(t.rotation.squaredNorm() - S(1)) > S(1e-4))
      throw std::invalid_argument("Forward rotations require finite transforms with unit rotations");
    const int parent = skeleton.joints()[j].parent;
    global[j] = parent < 0 ? normalized(t.rotation)
                          : normalized<S>(global[parent] * t.rotation);
  }
}
template <class S> std::vector<Quat<S>> forward_rotations(const PoseT<S> &pose) {
  validate(pose);
  std::vector<Quat<S>> out;
  forward_rotations(*pose.skeleton,
                    Span<const TransformT<S>>(pose.local.data(), pose.local.size()), out);
  return out;
}
namespace {
template <class S> void affine_inputs(const SkeletonT<S> &sk, const std::vector<Mat4<S>> &v) {
  if (v.size() != sk.size())
    throw std::invalid_argument("Affine pose/skeleton size mismatch");
  for (const auto &m : v)
    if (!m.allFinite() || !m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1)))
      throw std::invalid_argument("Invalid affine matrix");
}
} // namespace
template <class S>
std::vector<Mat4<S>> affine_globals(const SkeletonT<S> &sk, const std::vector<Mat4<S>> &local) {
  affine_inputs(sk, local);
  auto out = local;
  for (auto j : sk.traversal()) {
    auto parent = sk.joints()[j].parent;
    if (parent >= 0)
      out[j] = out[parent] * local[j];
    if (!out[j].allFinite())
      throw std::overflow_error("Affine global overflow");
  }
  return out;
}
template <class S>
std::vector<Mat4<S>> affine_locals(const SkeletonT<S> &sk, const std::vector<Mat4<S>> &world) {
  affine_inputs(sk, world);
  auto out = world;
  for (auto j : sk.traversal()) {
    const auto p = sk.joints()[j].parent;
    if (p < 0)
      continue;
    const Eigen::FullPivLU<Mat3<S>> parent(world[p].template topLeftCorner<3, 3>());
    if (!parent.isInvertible())
      throw std::domain_error("Singular parent in affine pose");
    out[j].template topLeftCorner<3, 3>() = parent.solve(world[j].template topLeftCorner<3, 3>());
    out[j].template topRightCorner<3, 1>() = parent.solve(world[j].template topRightCorner<3, 1>() -
                                                          world[p].template topRightCorner<3, 1>());
    if (!out[j].allFinite())
      throw std::overflow_error("Affine local overflow");
  }
  return out;
}
template std::vector<Mat4<float>> affine_globals(const SkeletonT<float> &,
                                                 const std::vector<Mat4<float>> &);
template std::vector<Mat4<double>> affine_globals(const SkeletonT<double> &,
                                                  const std::vector<Mat4<double>> &);
template std::vector<Mat4<float>> affine_locals(const SkeletonT<float> &,
                                                const std::vector<Mat4<float>> &);
template std::vector<Mat4<double>> affine_locals(const SkeletonT<double> &,
                                                 const std::vector<Mat4<double>> &);
template <class S>
PoseT<S> local_pose(std::shared_ptr<const SkeletonT<S>> skeleton,
                    const std::vector<Mat4<S>> &global) {
  if (!skeleton || skeleton->size() != global.size())
    throw std::invalid_argument("Global pose/skeleton mismatch");
  PoseT<S> out = rest_pose(skeleton);
  for (int i : skeleton->traversal()) {
    if (!global[i].allFinite() ||
        !global[i].row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-5)))
      throw std::invalid_argument("Invalid affine matrix");
    const int parent = skeleton->joints()[i].parent;
    Mat4<S> m = global[i];
    if (parent >= 0) {
      if (std::abs(global[parent].determinant()) < S(1e-12))
        throw std::invalid_argument("Singular parent transform");
      m = global[parent].inverse() * m;
    }
    Mat3<S> r = m.template block<3, 3>(0, 0);
    auto &t = out.local[i];
    t.translation = m.template block<3, 1>(0, 3);
    for (int k = 0; k < 3; ++k) {
      t.scale[k] = r.col(k).norm();
      if (t.scale[k] < S(1e-8))
        throw std::invalid_argument("Singular local transform");
      r.col(k) /= t.scale[k];
    }
    if (r.determinant() < 0) {
      r.col(0) *= -1;
      t.scale[0] *= -1;
    }
    if (!(r.transpose() * r).isApprox(Mat3<S>::Identity(), S(1e-4)))
      throw std::invalid_argument("Shear cannot be represented as local TRS");
    t.rotation = normalized(Quat<S>(r));
  }
  return out;
}
template <class S> std::vector<int> joint_chain(const SkeletonT<S> &s, int tip, int root) {
  if (tip < 0 || root < 0 || tip >= int(s.size()) || root >= int(s.size()))
    throw std::out_of_range("Invalid chain endpoint");
  std::vector<int> chain;
  for (int j = tip; j >= 0; j = s.joints()[j].parent) {
    chain.push_back(j);
    if (j == root) {
      std::reverse(chain.begin(), chain.end());
      return chain;
    }
  }
  throw std::invalid_argument("Chain root is not an ancestor of tip");
}
template <class S> std::vector<int> subtree(const SkeletonT<S> &s, int root) {
  if (root < 0 || root >= int(s.size()))
    throw std::out_of_range("Invalid subtree root");
  std::vector<bool> included(s.size(), false);
  std::vector<int> out;
  for (int j : s.traversal()) {
    const int p = s.joints()[j].parent;
    if (j == root || (p >= 0 && included[p])) {
      included[j] = true;
      out.push_back(j);
    }
  }
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template void forward_rotations(const SkeletonT<S> &, Span<const TransformT<S>>,                \
                                  std::vector<Quat<S>> &);                                         \
  template std::vector<Quat<S>> forward_rotations(const PoseT<S> &);                               \
  template void forward_kinematics(const SkeletonT<S> &, Span<const TransformT<S>>,                \
                                   std::vector<Mat4<S>> &);                                        \
  template std::vector<Mat4<S>> forward_kinematics(const PoseT<S> &);                              \
  template std::vector<Vec3<S>> joint_positions(const PoseT<S> &);                                 \
  template PoseT<S> local_pose(std::shared_ptr<const SkeletonT<S>>, const std::vector<Mat4<S>> &); \
  template std::vector<int> joint_chain(const SkeletonT<S> &, int, int);                           \
  template std::vector<int> subtree(const SkeletonT<S> &, int);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
