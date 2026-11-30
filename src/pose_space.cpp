// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <anima/kinematics.h>
#include <anima/pose_space.h>
#include <anima/rotations.h>
#include <set>
namespace anima {
template <class S>
Eigen::VectorXd pose_parameters(const PoseT<S> &pose, const std::vector<int> &drivers) {
  validate(pose);
  if (drivers.empty())
    throw std::invalid_argument("Pose space needs driver joints");
  Eigen::VectorXd v(6 * drivers.size());
  std::set<int> seen;
  for (size_t i = 0; i < drivers.size(); ++i) {
    int j = drivers[i];
    if (j < 0 || size_t(j) >= pose.local.size() || !seen.insert(j).second)
      throw std::invalid_argument("Invalid pose driver");
    v.segment(6 * i, 6) = rotation_6d(pose.local[j].rotation).template cast<double>();
  }
  return v;
}
template <class S>
std::vector<int> corrective_frames(const SkinnedMeshT<S> &mesh, const SkeletonT<S> &sk) {
  validate(mesh, sk);
  std::vector<int> frames(size_t(mesh.positions.rows()), mesh.mesh_node);
  if (!mesh.joint_nodes.empty())
    for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
      Eigen::Index best = 0;
      mesh.weights.row(v).maxCoeff(&best);
      frames[size_t(v)] = mesh.joint_nodes[size_t(best)];
    }
  return frames;
}
namespace {
template <class S> Mat3<S> frame_linear(const std::vector<Mat4<S>> &global, int frame) {
  if (frame < -1 || frame >= int(global.size()))
    throw std::invalid_argument("Invalid corrective frame");
  if (frame == -1)
    return Mat3<S>::Identity();
  return global[size_t(frame)].template block<3, 3>(0, 0);
}
} // namespace
template <class S>
PoseSpaceModelT<S> fit_pose_space(const SkinnedMeshT<S> &mesh, const std::vector<PoseT<S>> &poses,
                                  const std::vector<Matrix<S>> &sculpts,
                                  const std::vector<int> &drivers, double width,
                                  const Eigen::VectorXd &scales, const std::vector<int> &frames,
                                  SkinningMethod method) {
  if (poses.empty() || poses.size() != sculpts.size())
    throw std::invalid_argument("Pose sculpt count");
  validate(poses.front());
  validate(mesh, *poses.front().skeleton);
  if (mesh.positions.rows() == 0)
    throw std::invalid_argument("Empty corrective mesh");
  PoseSpaceModelT<S> out;
  out.mesh = mesh;
  out.skeleton = poses.front().skeleton;
  out.drivers = drivers;
  out.skinning = method;
  out.frames = frames.empty() ? corrective_frames(mesh, *out.skeleton) : frames;
  if (out.frames.size() != size_t(mesh.positions.rows()))
    throw std::invalid_argument("Corrective frame count");
  Eigen::MatrixXd parameters(poses.size(), 6 * drivers.size());
  out.corrections.resize(poses.size(), 3 * mesh.positions.rows());
  for (size_t i = 0; i < poses.size(); ++i) {
    parameters.row(i) = pose_parameters(poses[i], drivers);
    if (!compatible(*out.skeleton, *poses[i].skeleton) ||
        sculpts[i].rows() != mesh.positions.rows() || sculpts[i].cols() != 3 ||
        !sculpts[i].allFinite())
      throw std::invalid_argument("Invalid pose sculpt");
    auto base = deform_mesh(mesh, poses[i], method);
    auto global = forward_kinematics(poses[i]);
    for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
      auto a = frame_linear(global, out.frames[size_t(v)]);
      Eigen::FullPivLU<Mat3<S>> lu(a);
      if (!lu.isInvertible())
        throw std::invalid_argument("Singular corrective frame");
      Vec3<S> delta = lu.solve(Vec3<S>((sculpts[i].row(v) - base.positions.row(v)).transpose()));
      out.corrections.block(i, 3 * v, 1, 3) = delta.template cast<double>().transpose();
    }
  }
  RBFOptions options;
  options.width = width;
  options.polynomial = RBFPolynomial::None;
  options.scales = scales.size() ? scales : Eigen::VectorXd::Ones(parameters.cols());
  out.interpolation = fit_rbf(parameters, options);
  return out;
}
template <class S>
Matrix<S> pose_space_displacements(const PoseSpaceModelT<S> &m, const PoseT<S> &p) {
  validate(p);
  if (!m.skeleton || !compatible(*m.skeleton, *p.skeleton))
    throw std::invalid_argument("Pose space skeleton mismatch");
  validate(m.mesh, *m.skeleton);
  if (m.frames.size() != size_t(m.mesh.positions.rows()) ||
      m.corrections.cols() != 3 * m.mesh.positions.rows())
    throw std::invalid_argument("Pose space vertex count");
  auto values = interpolate_rbf(m.interpolation, m.corrections, pose_parameters(p, m.drivers));
  auto global = forward_kinematics(p);
  Matrix<S> result(m.mesh.positions.rows(), 3);
  for (Eigen::Index v = 0; v < result.rows(); ++v)
    result.row(v) = (frame_linear(global, m.frames[size_t(v)]) *
                     Vec3<S>(values.segment(3 * v, 3).template cast<S>()))
                        .transpose();
  if (!result.allFinite())
    throw std::invalid_argument("Pose corrective overflow");
  return result;
}
template <class S>
DeformedMeshT<S> deform_pose_space(const PoseSpaceModelT<S> &m, const PoseT<S> &p) {
  auto delta = pose_space_displacements(m, p);
  auto out = deform_mesh(m.mesh, p, m.skinning);
  out.positions += delta;
  out.normals = vertex_normals(out.positions, m.mesh.triangles);
  if (m.mesh.texcoords.size())
    out.tangents = vertex_tangents(out.positions, out.normals, m.mesh.texcoords, m.mesh.triangles);
  else
    out.tangents.resize(0, 0);
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template Eigen::VectorXd pose_parameters(const PoseT<S> &, const std::vector<int> &);            \
  template std::vector<int> corrective_frames(const SkinnedMeshT<S> &, const SkeletonT<S> &);      \
  template PoseSpaceModelT<S> fit_pose_space(                                                      \
      const SkinnedMeshT<S> &, const std::vector<PoseT<S>> &, const std::vector<Matrix<S>> &,      \
      const std::vector<int> &, double, const Eigen::VectorXd &, const std::vector<int> &,         \
      SkinningMethod);                                                                             \
  template Matrix<S> pose_space_displacements(const PoseSpaceModelT<S> &, const PoseT<S> &);       \
  template DeformedMeshT<S> deform_pose_space(const PoseSpaceModelT<S> &, const PoseT<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
