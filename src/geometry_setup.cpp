// SPDX-License-Identifier: MPL-2.0
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <anima/geometry_setup.h>
#include <anima/setup.h>
#include <anima/kinematics.h>
#include <anima/skinning.h>
#include "deformation_detail.h"
#include <numeric>
#include <set>
namespace anima {
namespace {
// Position-only calibration does not need an invertible normal transform.
template <class S> Matrix<S> world_vertices(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose) {
  const auto input = detail::prepare_deformation(mesh, pose, SkinningMethod::LinearBlend);
  const Eigen::Matrix<S, Eigen::Dynamic, 3> positions = input.source.positions;
  if (!mesh.joint_nodes.empty())
    return linear_blend_skinning(positions, mesh.weights, input.palette);
  Matrix<S> out = positions;
  for (Eigen::Index v = 0; v < out.rows(); ++v)
    out.row(v) = point_to_world(input.palette[0], Vec3<S>(positions.row(v))).transpose();
  if (!out.allFinite())
    throw std::overflow_error("Nonfinite calibration geometry");
  return out;
}
template <class S> void check_hint(const Vec3<S> &hint) {
  if (!hint.allFinite() || !(hint.norm() > S(0)))
    throw std::invalid_argument("Plane fitting needs a finite nonzero normal hint");
}
template <class S>
PlaneFitT<S> plane_from_covariance(const Vec3<S> &center, const Mat3<S> &cov, const Vec3<S> &hint) {
  Eigen::SelfAdjointEigenSolver<Mat3<S>> eig(cov);
  if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite() ||
      !(eig.eigenvalues()[2] > 0) ||
      eig.eigenvalues()[1] <= S(64) * std::numeric_limits<S>::epsilon() * eig.eigenvalues()[2] ||
      eig.eigenvalues()[1] - eig.eigenvalues()[0] <=
          S(64) * std::numeric_limits<S>::epsilon() * eig.eigenvalues()[2])
    throw std::invalid_argument("Plane support is collapsed, collinear, or has no unique normal");
  PlaneFitT<S> out;
  out.center = center;
  out.plane.normal = eig.eigenvectors().col(0);
  const S dot = out.plane.normal.dot(hint.normalized());
  out.orientation_ambiguous = std::abs(dot) <= S(64) * std::numeric_limits<S>::epsilon();
  if (out.orientation_ambiguous) {
    Eigen::Index k;
    out.plane.normal.cwiseAbs().maxCoeff(&k);
    if (out.plane.normal[k] < 0)
      out.plane.normal *= -1;
  } else if (dot < 0)
    out.plane.normal *= -1;
  out.plane.offset = out.plane.normal.dot(center);
  out.rms = std::sqrt(std::max(S(0), out.plane.normal.dot(cov * out.plane.normal)));
  return out;
}
template <class S> std::vector<int> selection(const PoseT<S> &pose, std::vector<int> joints) {
  validate(pose);
  if (joints.empty()) {
    joints.resize(pose.local.size());
    std::iota(joints.begin(), joints.end(), 0);
  }
  std::set<int> seen;
  for (int j : joints)
    if (j < 0 || j >= int(pose.local.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid or duplicate setup joint");
  return joints;
}
template <class S> std::vector<S> lengths(const PoseT<S> &pose, const std::vector<Vec3<S>> &p) {
  std::vector<S> sizes(p.size(), 0);
  std::vector<int> counts(p.size(), 0);
  S total = 0;
  int edges = 0;
  for (std::size_t j = 0; j < p.size(); ++j) {
    int parent = pose.skeleton->joints()[j].parent;
    if (parent < 0)
      continue;
    S length = (p[j] - p[std::size_t(parent)]).norm();
    if (length > S(0)) {
      sizes[j] += length;
      sizes[parent] += length;
      ++counts[j];
      ++counts[parent];
      total += length;
      ++edges;
    }
  }
  for (std::size_t j = 0; j < p.size(); ++j)
    sizes[j] = counts[j] ? sizes[j] / S(counts[j]) : (edges ? total / S(edges) : S(0));
  return sizes;
}
} // namespace
template <class S>
PlaneFitT<S> fit_plane(const Matrix<S> &p, const Vec3<S> &hint, const std::vector<S> &weights) {
  check_hint(hint);
  if (p.rows() < 3 || p.cols() != 3 || !p.allFinite() ||
      (!weights.empty() && weights.size() != std::size_t(p.rows())))
    throw std::invalid_argument("Invalid points/weights for plane fitting");
  S sum = 0;
  Vec3<S> center = Vec3<S>::Zero();
  for (Eigen::Index k = 0; k < p.rows(); ++k) {
    S w = weights.empty() ? S(1) : weights[k];
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("Invalid plane weight");
    sum += w;
    center += w * p.row(k).transpose();
  }
  if (!(sum > 0) || !std::isfinite(sum))
    throw std::invalid_argument("Empty plane support");
  center /= sum;
  Mat3<S> cov = Mat3<S>::Zero();
  for (Eigen::Index k = 0; k < p.rows(); ++k) {
    Vec3<S> d = p.row(k).transpose() - center;
    cov += (weights.empty() ? S(1) : weights[k]) * d * d.transpose() / sum;
  }
  auto out = plane_from_covariance(center, cov, hint);
  for (Eigen::Index k = 0; k < p.rows(); ++k)
    if (weights.empty() || weights[k] > 0)
      out.max_distance =
          std::max(out.max_distance, std::abs(out.plane.normal.dot(p.row(k).transpose() - center)));
  return out;
}
template <class S>
PlaneFitT<S> fit_surface_plane(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose,
                               const std::vector<int> &triangles, const Vec3<S> &hint) {
  check_hint(hint);
  validate(pose);
  validate(mesh, *pose.skeleton);
  if (triangles.empty())
    throw std::invalid_argument("Select triangles for plane fitting");
  auto p = world_vertices(mesh, pose);
  std::set<int> seen;
  std::vector<S> areas;
  S total = 0;
  Vec3<S> center = Vec3<S>::Zero();
  for (int f : triangles) {
    if (f < 0 || f >= mesh.triangles.rows() || !seen.insert(f).second)
      throw std::invalid_argument("Invalid or duplicate selected triangle");
    Vec3<S> a = p.row(mesh.triangles(f, 0)), b = p.row(mesh.triangles(f, 1)),
            c = p.row(mesh.triangles(f, 2));
    S area = (b - a).cross(c - a).norm() / S(2);
    areas.push_back(area);
    total += area;
    center += area * (a + b + c) / S(3);
  }
  if (!(total > 0) || !std::isfinite(total))
    throw std::invalid_argument("Selected surface has no finite area");
  center /= total;
  Mat3<S> cov = Mat3<S>::Zero();
  for (std::size_t k = 0; k < triangles.size(); ++k) {
    Mat3<S> v;
    for (int q = 0; q < 3; ++q)
      v.col(q) = p.row(mesh.triangles(triangles[k], q)).transpose() - center;
    Vec3<S> sum = v.rowwise().sum();
    cov += (areas[k] / (S(12) * total)) * (v * v.transpose() + sum * sum.transpose());
  }
  auto out = plane_from_covariance(center, cov, hint);
  for (std::size_t k = 0; k < triangles.size(); ++k)
    if (areas[k] > 0)
      for (int q = 0; q < 3; ++q)
        out.max_distance = std::max(
            out.max_distance, std::abs(out.plane.normal.dot(
                                  p.row(mesh.triangles(triangles[k], q)).transpose() - center)));
  return out;
}
template <class S>
ColliderSetup setup_joint_colliders(const CharacterT<S> &character, const PoseT<S> &pose,
                                    const ColliderSetupOptions &o) {
  validate(character);
  auto joints = selection(pose, o.joints);
  if (!compatible(*character.skeleton, *pose.skeleton) || !std::isfinite(o.margin) ||
      o.margin < 0 || !std::isfinite(o.fallback_ratio) || o.fallback_ratio < 0)
    throw std::invalid_argument("Invalid collider setup");
  auto p = joint_positions(pose);
  auto sizes = lengths(pose, p);
  ColliderSetup out;
  for (int j : joints)
    out.colliders.push_back({j, 0});
  out.sample_counts.resize(joints.size(), 0);
  for (const auto &mesh : character.meshes) {
    auto vertices = world_vertices(mesh, pose);
    for (Eigen::Index v = 0; v < vertices.rows(); ++v) {
      std::size_t best = 0;
      S best_weight = -1;
      S best_distance = std::numeric_limits<S>::infinity();
      for (std::size_t k = 0; k < joints.size(); ++k) {
        S weight = 0;
        for (std::size_t c = 0; c < mesh.joint_nodes.size(); ++c)
          if (mesh.joint_nodes[c] == joints[k])
            weight += mesh.weights(v, c);
        S distance = (vertices.row(v).transpose() - p[joints[k]]).norm();
        if (weight > best_weight || (weight == best_weight && distance < best_distance)) {
          best = k;
          best_weight = weight;
          best_distance = distance;
        }
      }
      if (!joints.empty()) {
        out.colliders[best].radius = std::max(out.colliders[best].radius, double(best_distance));
        ++out.sample_counts[best];
      }
    }
  }
  for (std::size_t k = 0; k < joints.size(); ++k) {
    if (out.sample_counts[k] == 0) {
      out.colliders[k].radius = o.fallback_ratio * double(sizes[joints[k]]);
      out.estimated_joints.push_back(joints[k]);
    }
    out.colliders[k].radius += o.margin;
    if (!std::isfinite(S(out.colliders[k].radius)))
      throw std::invalid_argument("Collider radius overflow");
  }
  return out;
}
template <class S>
GraphLandmarkSetupT<S> setup_graph_landmarks(const PoseT<S> &pose, const GraphLandmarkOptions &o) {
  auto joints = selection(pose, o.joints);
  auto p = joint_positions(pose);
  auto sizes = lengths(pose, p);
  if (!std::isfinite(o.offset_ratio) || o.offset_ratio <= 0 || !std::isfinite(o.center_weight) ||
      o.center_weight < 0 || o.center_weight >= 1 || !std::isfinite(o.fallback_radius) ||
      o.fallback_radius < 0)
    throw std::invalid_argument("Invalid graph landmark options");
  GraphLandmarkSetupT<S> out;
  const auto world = forward_kinematics(pose);
  for (int j : joints) {
    bool local = false;
    for (std::size_t k = 0; k < p.size(); ++k)
      if ((pose.skeleton->joints()[k].parent == j || pose.skeleton->joints()[j].parent == int(k)) &&
          (p[j] - p[k]).norm() > 0)
        local = true;
    if (!local)
      out.fallback_joints.push_back(j);
    S radius = sizes[j] > 0 ? S(o.offset_ratio) * sizes[j] : S(o.fallback_radius);
    if (!(radius > 0) || !std::isfinite(radius))
      throw std::invalid_argument("Collapsed skeleton needs a positive graph fallback radius");
    if (o.center_weight > 0)
      out.landmarks.push_back({j, Vec3<S>::Zero(), S(o.center_weight)});
    for (int axis = 0; axis < 3; ++axis)
      for (int sign : {-1, 1}) {
        Vec3<S> offset = Vec3<S>::Zero();
        const S axis_length = world[j].template topLeftCorner<3, 3>().col(axis).stableNorm();
        if (!(axis_length > S(0)) || !std::isfinite(axis_length))
          throw std::invalid_argument("Graph probe axis is collapsed or nonfinite at joint " +
                                      std::to_string(j));
        offset[axis] = S(sign) * (radius / axis_length);
        if (!offset.allFinite())
          throw std::invalid_argument("Graph probe local offset overflow");
        out.landmarks.push_back({j, offset, S((1 - o.center_weight) / 6)});
      }
  }
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template PlaneFitT<S> fit_plane(const Matrix<S> &, const Vec3<S> &, const std::vector<S> &);     \
  template PlaneFitT<S> fit_surface_plane(const SkinnedMeshT<S> &, const PoseT<S> &,               \
                                          const std::vector<int> &, const Vec3<S> &);              \
  template ColliderSetup setup_joint_colliders(const CharacterT<S> &, const PoseT<S> &,            \
                                               const ColliderSetupOptions &);                      \
  template GraphLandmarkSetupT<S> setup_graph_landmarks(const PoseT<S> &,                          \
                                                        const GraphLandmarkOptions &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
