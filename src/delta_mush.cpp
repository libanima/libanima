// SPDX-License-Identifier: MPL-2.0
#include <Eigen/SVD>
#include <Eigen/SparseLU>
#include <algorithm>
#include <anima/delta_mush.h>
#include <anima/kinematics.h>
#include <cmath>
#include <limits>
#include <set>
namespace anima {
namespace {
constexpr int rows[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
constexpr int cols[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
using Sparse = Eigen::SparseMatrix<double>;
using Solver = Eigen::SparseLU<Sparse>;
Eigen::VectorXd controls(const Eigen::VectorXd &v, Eigen::Index n) {
  if (!v.size())
    return Eigen::VectorXd::Ones(n);
  if (v.size() != n || !v.allFinite() || (v.array() < 0).any() || (v.array() > 1).any())
    throw std::invalid_argument("Invalid Delta Mush vertex controls");
  return v;
}
Sparse smoother(const std::vector<std::set<int>> &neighbors, double amount,
                const Eigen::VectorXd &local) {
  std::vector<Eigen::Triplet<double>> entries;
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    const double a = neighbors[i].empty() ? 0 : amount * local[Eigen::Index(i)];
    entries.emplace_back(int(i), int(i), 1 + a);
    for (int j : neighbors[i])
      entries.emplace_back(int(i), j, -a / double(neighbors[i].size()));
  }
  Sparse a(neighbors.size(), neighbors.size());
  a.setFromTriplets(entries.begin(), entries.end());
  return a;
}
Eigen::MatrixXd diffuse(const Solver &solver, Eigen::MatrixXd v, int iterations) {
  for (int k = 0; k < iterations; ++k) {
    v = solver.solve(v).eval();
    if (solver.info() != Eigen::Success || !v.allFinite())
      throw std::runtime_error("Delta Mush implicit solve failed");
  }
  return v;
}
template <class S> Mat4<S> unpack(const std::array<S, 10> &a) {
  Mat4<S> m;
  for (int k = 0; k < 10; ++k)
    m(rows[k], cols[k]) = m(cols[k], rows[k]) = a[std::size_t(k)];
  return m;
}
template <class S> void rigid(const Mat4<S> &m) {
  const Mat3<S> r = m.template block<3, 3>(0, 0);
  if (!m.allFinite() || !m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6)) ||
      !(r.transpose() * r).isApprox(Mat3<S>::Identity(), S(1e-5)) ||
      std::abs(r.determinant() - S(1)) > S(1e-5))
    throw std::invalid_argument("Direct Delta Mush requires proper rigid skin matrices");
}
template <class S> std::vector<S> morph_values(const SkinnedMeshT<S> &m, const PoseT<S> &p) {
  const auto it = p.morph_weights.find(m.mesh_node);
  const auto &values = it == p.morph_weights.end() ? m.morph_defaults : it->second;
  if (values.size() != m.morph_targets.size())
    throw std::invalid_argument("Delta Mush morph count mismatch");
  for (S value : values)
    if (!std::isfinite(value))
      throw std::invalid_argument("Nonfinite Delta Mush morph value");
  return values;
}
} // namespace

template <class S>
DeltaMushDataT<S>
prepare_delta_mush(const Matrix<S> &positions,
                   const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                   const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                   const DeltaMushOptions &o) {
  const auto n = positions.rows();
  if (!n || positions.cols() != 3 || !positions.allFinite() || weights.rows() != n ||
      !weights.cols() || !weights.allFinite() || (weights.array() < 0).any() || o.iterations < 0 ||
      !std::isfinite(o.rotation_smoothing) || o.rotation_smoothing < 0 ||
      !std::isfinite(o.translation_smoothing) || o.translation_smoothing < 0 ||
      !std::isfinite(o.translation_blend) || o.translation_blend < 0 || o.translation_blend >= 1 ||
      n > std::numeric_limits<int>::max() || weights.cols() > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid Direct Delta Mush inputs");
  for (Eigen::Index i = 0; i < n; ++i)
    if (std::abs(weights.row(i).sum() - S(1)) > S(1e-5))
      throw std::invalid_argument("Delta Mush weights must sum to one");
  const auto rw = controls(o.rotation_weights, n);
  const auto tw = controls(o.translation_weights, n);
  const auto bw = controls(o.blend_weights, n);
  std::vector<std::set<int>> neighbors(static_cast<std::size_t>(n));
  const auto edge = [&](int a, int b) {
    if (a < 0 || b < 0 || a >= n || b >= n || a == b)
      throw std::invalid_argument("Invalid Delta Mush mesh edge");
    neighbors[std::size_t(a)].insert(b);
    neighbors[std::size_t(b)].insert(a);
  };
  for (Eigen::Index f = 0; f < triangles.rows(); ++f) {
    const int a = triangles(f, 0), b = triangles(f, 1), c = triangles(f, 2);
    edge(a, b);
    edge(b, c);
    edge(c, a);
    const Eigen::Vector3d ab = (positions.row(b) - positions.row(a)).template cast<double>();
    const Eigen::Vector3d ac = (positions.row(c) - positions.row(a)).template cast<double>();
    if (ab.cross(ac).squaredNorm() <= std::numeric_limits<double>::epsilon() *
                                          std::numeric_limits<double>::epsilon() *
                                          ab.squaredNorm() * ac.squaredNorm())
      throw std::invalid_argument("Degenerate Delta Mush triangle");
  }
  for (Eigen::Index e = 0; e < o.additional_edges.rows(); ++e)
    edge(o.additional_edges(e, 0), o.additional_edges(e, 1));
  Solver rotation, translation;
  rotation.compute(smoother(neighbors, o.rotation_smoothing, rw));
  if (rotation.info() != Eigen::Success)
    throw std::runtime_error("Delta Mush rotation factorization failed");
  if (o.translation_blend > 0) {
    translation.compute(smoother(neighbors, o.translation_smoothing, tw));
    if (translation.info() != Eigen::Success)
      throw std::runtime_error("Delta Mush translation factorization failed");
  }
  DeltaMushDataT<S> out;
  out.positions = positions;
  out.origin = positions.colwise().mean().transpose();
  out.joint_count = std::size_t(weights.cols());
  out.influences.resize(std::size_t(n));
  out.translation_blend.resize(std::size_t(n));
  for (Eigen::Index i = 0; i < n; ++i)
    out.translation_blend[std::size_t(i)] = S(o.translation_blend * bw[i]);
  Eigen::MatrixXd homogeneous(n, 4);
  homogeneous.leftCols(3) = (positions.rowwise() - out.origin.transpose()).template cast<double>();
  homogeneous.col(3).setOnes();
  Eigen::MatrixXd products(n, 10);
  for (int k = 0; k < 10; ++k)
    products.col(k) = homogeneous.col(rows[k]).cwiseProduct(homogeneous.col(cols[k]));
  // Eqs. 6b and 11-12: smooth each joint's ten symmetric moment channels.
  // This costs O(n*j) retained coefficients, never O(n*n) smoothing storage.
  for (Eigen::Index j = 0; j < weights.cols(); ++j) {
    Eigen::MatrixXd rhs =
        products.array().colwise() * weights.col(j).template cast<double>().array();
    Eigen::MatrixXd moments = diffuse(rotation, std::move(rhs), o.iterations);
    Eigen::VectorXd translated;
    if (o.translation_blend > 0)
      translated = diffuse(translation, weights.col(j).template cast<double>(), o.iterations);
    for (Eigen::Index i = 0; i < n; ++i) {
      DeltaMushInfluenceT<S> influence;
      influence.joint = int(j);
      for (int k = 0; k < 10; ++k) {
        influence.moment[std::size_t(k)] = S(moments(i, k));
        if (!std::isfinite(influence.moment[std::size_t(k)]))
          throw std::overflow_error("Delta Mush coefficient overflow");
      }
      influence.translation_weight =
          o.translation_blend > 0 ? S(translated[i]) : influence.moment[9];
      if (!std::isfinite(influence.translation_weight) || influence.translation_weight < S(0))
        throw std::runtime_error("Invalid Delta Mush translation weight");
      // A nonnegative implicit smoother has zero mass exactly on unreachable
      // components. No approximate coefficient pruning or influence cap.
      if (influence.moment[9] < S(0))
        throw std::runtime_error("Negative Delta Mush implicit weight");
      if (influence.moment[9] > S(0) || influence.translation_weight > S(0))
        out.influences[std::size_t(i)].push_back(influence);
    }
  }
  // Normalize the accepted skin-weight tolerance and sparse-solve roundoff.
  for (auto &influences : out.influences) {
    S mass = 0, translation_mass = 0;
    for (const auto &influence : influences) {
      mass += influence.moment[9];
      translation_mass += influence.translation_weight;
    }
    if (!(mass > 0) || !std::isfinite(mass) || !(translation_mass > 0) ||
        !std::isfinite(translation_mass))
      throw std::runtime_error("Invalid Delta Mush coefficient mass");
    for (auto &influence : influences) {
      for (S &value : influence.moment)
        value /= mass;
      influence.translation_weight /= translation_mass;
    }
  }
  return out;
}

template <class S>
Matrix<S> delta_mush_skinning(const DeltaMushDataT<S> &data,
                              const std::vector<Mat4<S>> &skin_matrices,
                              std::vector<int> *rank_deficient_vertices) {
  if (!data.positions.rows() || data.positions.cols() != 3 || !data.positions.allFinite() ||
      !data.origin.allFinite() || !data.joint_count || skin_matrices.size() != data.joint_count ||
      data.influences.size() != std::size_t(data.positions.rows()) ||
      data.translation_blend.size() != data.influences.size())
    throw std::invalid_argument("Invalid prepared Delta Mush data");
  if (rank_deficient_vertices)
    rank_deficient_vertices->clear();
  std::vector<Mat4<S>> matrices = skin_matrices;
  for (const auto &m : matrices)
    rigid(m);
  const Vec3<S> output_origin =
      matrices[0].template block<3, 3>(0, 0) * data.origin + matrices[0].template block<3, 1>(0, 3);
  for (auto &m : matrices)
    m.template block<3, 1>(0, 3) += m.template block<3, 3>(0, 0) * data.origin - output_origin;
  Matrix<S> result(data.positions.rows(), 3);
  for (Eigen::Index i = 0; i < result.rows(); ++i) {
    Mat4<S> omega = Mat4<S>::Zero(), posed = Mat4<S>::Zero(), translation = Mat4<S>::Zero();
    const S alpha = data.translation_blend[std::size_t(i)];
    if (!std::isfinite(alpha) || alpha < S(0) || alpha > S(1))
      throw std::invalid_argument("Invalid Delta Mush prepared blend");
    S largest = -1;
    int reference = 0, previous = -1;
    for (const auto &influence : data.influences[std::size_t(i)]) {
      if (influence.joint <= previous || influence.joint < 0 ||
          std::size_t(influence.joint) >= matrices.size())
        throw std::invalid_argument("Invalid Delta Mush influence palette");
      previous = influence.joint;
      const auto moment = unpack(influence.moment);
      if (!moment.allFinite() || moment(3, 3) < 0 || !std::isfinite(influence.translation_weight) ||
          influence.translation_weight < 0)
        throw std::invalid_argument("Invalid Delta Mush moments");
      if (moment(3, 3) > largest) {
        largest = moment(3, 3);
        reference = influence.joint;
      }
      omega += moment;
      posed.noalias() += matrices[std::size_t(influence.joint)] * moment;
      translation += influence.translation_weight * matrices[std::size_t(influence.joint)];
    }
    if (std::abs(omega(3, 3) - S(1)) > S(1e-4) || std::abs(translation(3, 3) - S(1)) > S(1e-4))
      throw std::invalid_argument("Delta Mush moments must have unit total mass");
    const Vec3<S> p = omega.template block<3, 1>(0, 3);
    const Vec3<S> q = posed.template block<3, 1>(0, 3);
    const Mat3<S> c = posed.template block<3, 3>(0, 0) - q * p.transpose();
    const Mat3<S> reference_rotation = matrices[std::size_t(reference)].template block<3, 3>(0, 0);
    // Work relative to a bone to keep the null-space policy equivariant under
    // any common rigid change of output coordinates, even at antiparallel axes.
    const Mat3<S> local = reference_rotation.transpose() * c;
    Eigen::JacobiSVD<Mat3<S>> svd(local, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto sigma = svd.singularValues();
    const S threshold = S(64) * std::numeric_limits<S>::epsilon() * sigma[0];
    const int rank = sigma[0] > S(0) ? int((sigma.array() > threshold).count()) : 0;
    Mat3<S> rotation;
    if (rank == 0) {
      rotation = reference_rotation;
    } else if (rank == 1) {
      rotation =
          reference_rotation *
          Quat<S>::FromTwoVectors(svd.matrixV().col(0), svd.matrixU().col(0)).toRotationMatrix();
    } else {
      Mat3<S> correction = Mat3<S>::Identity();
      correction(2, 2) =
          (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? S(-1) : S(1);
      rotation = reference_rotation * svd.matrixU() * correction * svd.matrixV().transpose();
    }
    if (rank < 2 && rank_deficient_vertices)
      rank_deficient_vertices->push_back(int(i));
    // Eq. 11 changes the centroid but leaves the proper rotation unchanged.
    // Keeping Psi and w' separate avoids the (1-alpha) covariance cancellation.
    const Vec3<S> centroid =
        (S(1) - alpha) * q + alpha * (translation.template block<3, 3>(0, 0) * p +
                                      translation.template block<3, 1>(0, 3));
    result.row(i) = (output_origin + centroid +
                     rotation * (Vec3<S>(data.positions.row(i).transpose()) - data.origin - p))
                        .transpose();
  }
  if (!result.allFinite())
    throw std::runtime_error("Nonfinite Delta Mush deformation");
  return result;
}

template <class S>
DeltaMushModelT<S> prepare_delta_mush(const SkinnedMeshT<S> &mesh, const PoseT<S> &bind_pose,
                                      const DeltaMushOptions &options) {
  validate(bind_pose);
  validate(mesh, *bind_pose.skeleton);
  DeltaMushModelT<S> out;
  out.mesh = mesh;
  out.skeleton = bind_pose.skeleton;
  out.morph_weights = morph_values(mesh, bind_pose);
  Matrix<S> positions = mesh.positions;
  for (std::size_t k = 0; k < out.morph_weights.size(); ++k)
    if (mesh.morph_targets[k].positions.size())
      positions += out.morph_weights[k] * mesh.morph_targets[k].positions;
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> weights = mesh.weights;
  if (mesh.joint_nodes.empty())
    weights = decltype(weights)::Ones(positions.rows(), 1);
  out.data = prepare_delta_mush(positions, mesh.triangles, weights, options);
  return out;
}
template <class S>
DeformedMeshT<S> deform_delta_mush(const DeltaMushModelT<S> &m, const PoseT<S> &pose,
                                   std::vector<int> *rank_deficient_vertices) {
  validate(pose);
  if (!m.skeleton || !compatible(*m.skeleton, *pose.skeleton))
    throw std::invalid_argument("Delta Mush skeleton mismatch");
  validate(m.mesh, *m.skeleton);
  if (morph_values(m.mesh, pose) != m.morph_weights)
    throw std::invalid_argument("Delta Mush morph shape changed; prepare the new shape first");
  const auto global = forward_kinematics(pose);
  std::vector<Mat4<S>> matrices;
  if (m.mesh.joint_nodes.empty())
    matrices.push_back(global[std::size_t(m.mesh.mesh_node)]);
  else
    for (std::size_t j = 0; j < m.mesh.joint_nodes.size(); ++j)
      matrices.push_back(global[std::size_t(m.mesh.joint_nodes[j])] * m.mesh.inverse_bind[j]);
  DeformedMeshT<S> out;
  out.positions = delta_mush_skinning(m.data, matrices, rank_deficient_vertices);
  out.normals = vertex_normals(out.positions, m.mesh.triangles);
  if (m.mesh.texcoords.size())
    out.tangents = vertex_tangents(out.positions, out.normals, m.mesh.texcoords, m.mesh.triangles);
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template DeltaMushDataT<S> prepare_delta_mush(                                                   \
      const Matrix<S> &, const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &,           \
      const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &, const DeltaMushOptions &);         \
  template Matrix<S> delta_mush_skinning(const DeltaMushDataT<S> &, const std::vector<Mat4<S>> &,  \
                                         std::vector<int> *);                                      \
  template DeltaMushModelT<S> prepare_delta_mush(const SkinnedMeshT<S> &, const PoseT<S> &,        \
                                                 const DeltaMushOptions &);                        \
  template DeformedMeshT<S> deform_delta_mush(const DeltaMushModelT<S> &, const PoseT<S> &,        \
                                              std::vector<int> *);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
