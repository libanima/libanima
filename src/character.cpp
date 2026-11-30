// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "deformation_detail.h"
#include <Eigen/LU>
#include <anima/character.h>
#include <anima/kinematics.h>
#include <anima/skinning.h>
#include <cmath>
namespace anima {
template <class S>
Matrix<S> vertex_normals(const Matrix<S> &p,
                         const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &faces) {
  if (p.cols() != 3 || !p.allFinite())
    throw std::invalid_argument("Invalid vertices");
  Matrix<S> n = Matrix<S>::Zero(p.rows(), 3);
  for (Eigen::Index f = 0; f < faces.rows(); ++f) {
    for (int k = 0; k < 3; ++k)
      if (faces(f, k) < 0 || faces(f, k) >= p.rows())
        throw std::invalid_argument("Invalid triangle index");
    Vec3<S> a = (p.row(faces(f, 1)) - p.row(faces(f, 0))).transpose(),
            b = (p.row(faces(f, 2)) - p.row(faces(f, 0))).transpose(), v = a.cross(b);
    for (int k = 0; k < 3; ++k)
      n.row(faces(f, k)) += v.transpose();
  }
  for (Eigen::Index i = 0; i < n.rows(); ++i) {
    S length = n.row(i).norm();
    if (length > S(0))
      n.row(i) /= length;
  }
  return n;
}
template <class S>
Matrix<S> vertex_tangents(const Matrix<S> &p, const Matrix<S> &n, const Matrix<S> &uv,
                          const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &f) {
  if (p.cols() != 3 || n.rows() != p.rows() || n.cols() != 3 || uv.rows() != p.rows() ||
      uv.cols() != 2 || !p.allFinite() || !n.allFinite() || !uv.allFinite())
    throw std::invalid_argument("Invalid tangent geometry");
  Matrix<S> tangent = Matrix<S>::Zero(p.rows(), 3), bitangent = tangent;
  for (Eigen::Index j = 0; j < f.rows(); ++j) {
    const int a = f(j, 0), b = f(j, 1), c = f(j, 2);
    if (std::min({a, b, c}) < 0 || std::max({a, b, c}) >= p.rows())
      throw std::out_of_range("Tangent triangle index");
    Vec3<S> e = p.row(b) - p.row(a), g = p.row(c) - p.row(a);
    Eigen::Matrix<S, 2, 1> u = uv.row(b) - uv.row(a), v = uv.row(c) - uv.row(a);
    const S det = u.x() * v.y() - u.y() * v.x();
    if (std::abs(det) <= std::numeric_limits<S>::epsilon() * u.stableNorm() * v.stableNorm())
      continue;
    const S w = e.cross(g).stableNorm() / det;
    for (auto k : {a, b, c}) {
      tangent.row(k) += (w * (v.y() * e - u.y() * g)).transpose();
      bitangent.row(k) += (w * (u.x() * g - v.x() * e)).transpose();
    }
  }
  Matrix<S> out(p.rows(), 4);
  for (Eigen::Index j = 0; j < p.rows(); ++j) {
    Vec3<S> normal = n.row(j), t = tangent.row(j), b = bitangent.row(j);
    if (normal.squaredNorm() == 0) {
      out.row(j) << 0, 0, 0, 1;
      continue;
    }
    normal.normalize();
    t -= normal * t.dot(normal);
    if (t.stableNorm() > 0)
      t.normalize();
    else
      t = normal.unitOrthogonal();
    out.row(j).template head<3>() = t.transpose();
    out(j, 3) = normal.cross(t).dot(b) < 0 ? S(-1) : S(1);
  }
  if (!out.allFinite())
    throw std::overflow_error("Tangent frame overflow");
  return out;
}
template Matrix<float>
vertex_tangents(const Matrix<float> &, const Matrix<float> &, const Matrix<float> &,
                const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &);
template Matrix<double>
vertex_tangents(const Matrix<double> &, const Matrix<double> &, const Matrix<double> &,
                const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &);
template <class S> void validate(const SkinnedMeshT<S> &m, const SkeletonT<S> &skeleton) {
  const auto n = m.positions.rows();
  if (m.mesh_node < 0 || m.mesh_node >= int(skeleton.size()) || n < 1 || m.positions.cols() != 3 ||
      !m.positions.allFinite())
    throw std::invalid_argument("Invalid mesh vertices/node");
  auto attribute = [&](const Matrix<S> &a, int dim) {
    if (a.size() && (a.rows() != n || a.cols() != dim || !a.allFinite()))
      throw std::invalid_argument("Invalid vertex attribute");
  };
  attribute(m.normals, 3);
  attribute(m.tangents, 4);
  attribute(m.texcoords, 2);
  attribute(m.colors, 4);
  for (Eigen::Index f = 0; f < m.triangles.rows(); ++f)
    for (int k = 0; k < 3; ++k)
      if (m.triangles(f, k) < 0 || m.triangles(f, k) >= n)
        throw std::invalid_argument("Invalid triangle index");
  if (m.joint_nodes.size() != m.inverse_bind.size())
    throw std::invalid_argument("Skin palette mismatch");
  if (!m.joint_nodes.empty()) {
    if (m.weights.rows() != n || m.weights.cols() != Eigen::Index(m.joint_nodes.size()) ||
        !m.weights.allFinite() || (m.weights.array() < 0).any())
      throw std::invalid_argument("Invalid skin weights");
    for (Eigen::Index i = 0; i < n; ++i)
      if (std::abs(m.weights.row(i).sum() - S(1)) > S(1e-4))
        throw std::invalid_argument("Skin weights must sum to one");
    for (size_t j = 0; j < m.joint_nodes.size(); ++j)
      if (m.joint_nodes[j] < 0 || m.joint_nodes[j] >= int(skeleton.size()) ||
          !m.inverse_bind[j].allFinite() ||
          !m.inverse_bind[j].row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-5)))
        throw std::invalid_argument("Invalid skin joint/inverse bind");
  } else if (m.weights.size())
    throw std::invalid_argument("Weights without a skin");
  if (m.morph_targets.size() != m.morph_defaults.size())
    throw std::invalid_argument("Morph target/default mismatch");
  for (size_t k = 0; k < m.morph_targets.size(); ++k) {
    if (!std::isfinite(m.morph_defaults[k]))
      throw std::invalid_argument("Nonfinite morph default");
    attribute(m.morph_targets[k].positions, 3);
    attribute(m.morph_targets[k].normals, 3);
    attribute(m.morph_targets[k].tangents, 3);
  }
  if (!m.material.base_color.allFinite())
    throw std::invalid_argument("Invalid material color");
  const auto &material = m.material;
  if (!std::isfinite(material.metallic) || material.metallic < 0 || material.metallic > 1 ||
      !std::isfinite(material.roughness) || material.roughness < 0 || material.roughness > 1 ||
      !std::isfinite(material.alpha_cutoff) || material.alpha_cutoff < 0 ||
      material.alpha_cutoff > 1 ||
      (material.alpha_mode != AlphaMode::Opaque && material.alpha_mode != AlphaMode::Mask &&
       material.alpha_mode != AlphaMode::Blend) ||
      (material.wrap_s != 33071 && material.wrap_s != 33648 && material.wrap_s != 10497) ||
      (material.wrap_t != 33071 && material.wrap_t != 33648 && material.wrap_t != 10497) ||
      (material.mag_filter != 9728 && material.mag_filter != 9729))
    throw std::invalid_argument("Invalid material factors/sampler");
  attribute(m.normal_texcoords, 2);
  attribute(m.metallic_roughness_texcoords, 2);
  auto texture = [&](const std::shared_ptr<const Image> &image, const Matrix<S> &uv) {
    if (!image)
      return;
    if (image->width < 1 || image->height < 1 ||
        std::size_t(image->width) >
            std::numeric_limits<std::size_t>::max() / 4 / std::size_t(image->height) ||
        image->rgba.size() != std::size_t(image->width) * image->height * 4 || uv.rows() != n)
      throw std::invalid_argument("Invalid texture image/UVs");
  };
  if (!std::isfinite(material.normal_scale))
    throw std::invalid_argument("Invalid normal map scale");
  for (const auto &sampler : {material.normal_sampler, material.metallic_roughness_sampler}) {
    for (int wrap : {sampler.wrap_s, sampler.wrap_t})
      if (wrap != 33071 && wrap != 33648 && wrap != 10497)
        throw std::invalid_argument("Invalid texture wrap");
    if (sampler.mag_filter != 9728 && sampler.mag_filter != 9729)
      throw std::invalid_argument("Invalid texture filter");
  }
  texture(material.base_color_image, m.texcoords);
  texture(material.normal_image, m.normal_texcoords.size() ? m.normal_texcoords : m.texcoords);
  texture(material.metallic_roughness_image,
          m.metallic_roughness_texcoords.size() ? m.metallic_roughness_texcoords : m.texcoords);
}
template <class S> void validate(const CharacterT<S> &c) {
  if (!c.skeleton)
    throw std::invalid_argument("Missing character skeleton");
  for (const auto &m : c.meshes)
    validate(m, *c.skeleton);
  for (const auto &clip : c.clips) {
    validate(clip);
    if (!compatible(*clip.skeleton, *c.skeleton))
      throw std::invalid_argument("Character clip skeleton mismatch");
  }
}
template <class S>
DeformedMeshT<S> deform_mesh(const SkinnedMeshT<S> &m, const PoseT<S> &p, SkinningMethod method) {
  const auto input = detail::prepare_deformation(m, p, method);
  const auto &source = input.source;
  const auto &matrices = input.palette;
  DeformedMeshT<S> out;
  const auto count = source.positions.rows();
  out.positions.resize(count, 3);
  out.normals.resize(count, 3);
  if (source.tangents.size())
    out.tangents.resize(count, 4);
  for (Eigen::Index i = 0; i < count; ++i) {
    Mat3<S> linear;
    Vec3<S> translation;
    if (!m.joint_nodes.empty() && method == SkinningMethod::DualQuaternion) {
      Eigen::Index reference;
      m.weights.row(i).maxCoeff(&reference);
      const Quat<S> ref(matrices[reference].template block<3, 3>(0, 0));
      Quat<S> real(0, 0, 0, 0), dual(0, 0, 0, 0);
      for (size_t j = 0; j < matrices.size(); ++j) {
        const auto &g = matrices[j];
        const Quat<S> q(g.template block<3, 3>(0, 0));
        const Quat<S> d = Quat<S>(0, g(0, 3), g(1, 3), g(2, 3)) * q;
        const S weight = m.weights(i, j) * (ref.dot(q) < 0 ? S(-1) : S(1));
        real.coeffs() += weight * q.coeffs();
        dual.coeffs() += S(.5) * weight * d.coeffs();
      }
      const S norm = real.norm();
      if (norm < S(1e-8))
        throw std::domain_error("Degenerate dual-quaternion blend");
      real.coeffs() /= norm;
      dual.coeffs() /= norm;
      dual.coeffs() -= real.coeffs() * real.dot(dual);
      linear = real.toRotationMatrix();
      translation = S(2) * (dual * real.conjugate()).vec();
      out.normals.row(i) = (linear * source.normals.row(i).transpose()).transpose();
    } else {
      linear = detail::blended_linear(m, matrices, i);
      translation.setZero();
      if (m.joint_nodes.empty())
        translation = matrices[0].template block<3, 1>(0, 3);
      else
        for (size_t j = 0; j < matrices.size(); ++j)
          translation += m.weights(i, j) * matrices[j].template block<3, 1>(0, 3);
      out.normals.row(i) = source.normals.row(i) * linear.inverse();
    }
    out.positions.row(i) = (linear * source.positions.row(i).transpose() + translation).transpose();
    const S length = out.normals.row(i).norm();
    if (length > S(0))
      out.normals.row(i) /= length;
    if (source.tangents.size()) {
      const Vec3<S> normal = out.normals.row(i).transpose();
      Vec3<S> tangent = linear * source.tangents.row(i).head(3).transpose();
      tangent -= normal * normal.dot(tangent);
      if (tangent.norm() <= S(1e-12))
        throw std::domain_error("Degenerate deformed tangent");
      out.tangents.row(i).head(3) = tangent.normalized().transpose();
      out.tangents(i, 3) = source.tangents(i, 3) * (linear.determinant() < 0 ? S(-1) : S(1));
    }
  }
  if (!out.positions.allFinite() || !out.normals.allFinite() || !out.tangents.allFinite())
    throw std::domain_error("Nonfinite deformed geometry");
  return out;
}
#define I(S)                                                                                       \
  template void validate(const SkinnedMeshT<S> &, const SkeletonT<S> &);                           \
  template void validate(const CharacterT<S> &);                                                   \
  template Matrix<S> vertex_normals(                                                               \
      const Matrix<S> &, const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &);          \
  template DeformedMeshT<S> deform_mesh(const SkinnedMeshT<S> &, const PoseT<S> &, SkinningMethod);
I(float) I(double)
#undef I
} // namespace anima
