// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "clip.h"
#include <cstdint>
namespace anima {
struct Image {
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgba;
};
enum class AlphaMode { Opaque, Mask, Blend };
struct TextureSampler {
  int wrap_s = 10497, wrap_t = 10497, mag_filter = 9729;
};
struct Material {
  std::string name;
  Eigen::Vector4d base_color = Eigen::Vector4d::Ones();
  std::shared_ptr<const Image> base_color_image;
  int wrap_s = 10497, wrap_t = 10497, mag_filter = 9729;
  double metallic = 1, roughness = 1, alpha_cutoff = .5;
  AlphaMode alpha_mode = AlphaMode::Opaque;
  bool double_sided = false, unlit = false;
  std::shared_ptr<const Image> normal_image, metallic_roughness_image;
  double normal_scale = 1;
  TextureSampler normal_sampler, metallic_roughness_sampler;
};
template <class S> struct MorphTargetT {
  Matrix<S> positions, normals, tangents;
};
/// Geometry in source mesh coordinates. Skin matrices produce world coordinates.
/// For a skinned mesh mesh_node affects morph weights, not its world transform.
template <class S> struct SkinnedMeshT {
  std::string name;
  int mesh_node = -1;
  Matrix<S> positions, normals, tangents, texcoords, colors;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> triangles;
  std::vector<int> joint_nodes;
  std::vector<Mat4<S>> inverse_bind;
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> weights;
  std::vector<MorphTargetT<S>> morph_targets;
  std::vector<S> morph_defaults;
  Material material;
  Matrix<S> normal_texcoords, metallic_roughness_texcoords; // Empty uses texcoords.
};
template <class S> struct CharacterT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<SkinnedMeshT<S>> meshes;
  std::vector<MotionClipT<S>> clips;
  std::vector<std::string> source_node_names, warnings;
  std::string name;
  // Per-take libanima.contacts documents in library coordinates. Scene adapters transport
  // these verbatim. load_asset resolves the selected document onto the imported rig.
  std::map<std::size_t, std::string> clip_contact_annotations;
};
enum class SkinningMethod { LinearBlend, DualQuaternion };
template <class S> struct DeformedMeshT {
  Matrix<S> positions, normals;
  /// N x 4 tangent direction and handedness, or empty when absent from the source.
  Matrix<S> tangents;
};
template <class S> void validate(const SkinnedMeshT<S> &mesh, const SkeletonT<S> &skeleton);
template <class S> void validate(const CharacterT<S> &character);
template <class S>
Matrix<S> vertex_normals(const Matrix<S> &positions,
                         const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles);
/// Rebuild tangent directions and handedness from the deformed surface and its UVs.
template <class S>
Matrix<S> vertex_tangents(const Matrix<S> &positions, const Matrix<S> &normals, const Matrix<S> &uv,
                          const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles);
/// Morphs first, then skins. Normals use inverse transpose for linear blending.
/// Tangents transform as vectors, are orthogonalized against the resulting normal,
/// and preserve handedness with a sign flip under reflection. Morph tangent deltas
/// affect xyz only. Degenerate normal transforms or tangent frames are errors.
template <class S>
DeformedMeshT<S> deform_mesh(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose,
                             SkinningMethod method = SkinningMethod::LinearBlend);
using SkinnedMesh = SkinnedMeshT<double>;
using Character = CharacterT<double>;
using DeformedMesh = DeformedMeshT<double>;
using SkinnedMeshf = SkinnedMeshT<float>;
using Characterf = CharacterT<float>;
} // namespace anima
