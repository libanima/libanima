// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "fbx.h"
#include <set>
namespace anima {
struct ObjOptions {
  double unit_scale = 1; // OBJ declares no units: source units expressed in metres.
  Eigen::Matrix3d basis = Eigen::Matrix3d::Identity(); // Orthogonal source-to-library axes.
  std::filesystem::path material_file;                 // Empty: use mtllib in the OBJ.
  FbxOptions resources; // Shared resource limits and texture resolution options.
};
/// Optional anima::obj adapter. Imports polygon meshes, split corner attributes,
/// object groups, MTL material factors, and base-color images. Polygons are
/// triangulated; unsupported material maps are reported. No skeletal animation.
template <class S = double>
CharacterT<S> load_obj(const std::filesystem::path &path, const ObjOptions &options = {});
struct ObjExportReport {
  std::size_t meshes = 0, triangles = 0, textures = 0;
  std::vector<std::string> warnings;
};
/// Save the deformed pose as static triangle geometry, with UVs, normals, vertex
/// colors, MTL factors, and base-color PNG images. Lengths are expressed in metres.
/// Existing side files with different contents are preserved by selecting separate names.
template <class S>
ObjExportReport save_obj(const std::filesystem::path &, const CharacterT<S> &, const PoseT<S> &);
/// Protect source files from replacement by the geometry, material, and texture outputs.
template <class S>
ObjExportReport save_obj(const std::filesystem::path &, const CharacterT<S> &, const PoseT<S> &,
                         const std::set<std::filesystem::path> &protected_sources);
template <class S>
ObjExportReport save_obj(const std::filesystem::path &path, const CharacterT<S> &character) {
  return save_obj(path, character, rest_pose(character.skeleton));
}
} // namespace anima
