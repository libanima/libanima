// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "mesh_collision.h"
#include <filesystem>
namespace anima {
struct AssetScanOptions {
  bool recursive = true;
  std::size_t max_files = 10000;
  int max_depth = 16;
  std::vector<std::string> extensions = {".bvh",  ".anima", ".gltf", ".glb",    ".fbx",
                                         ".obj",  ".asf",   ".amc",  ".usd",    ".usda",
                                         ".usdc", ".usdz",  ".c3d",  ".animmap"};
};
struct AssetEntry {
  std::filesystem::path path;
  std::uintmax_t bytes = 0;
};
struct AssetScan {
  std::vector<AssetEntry> entries;
  std::vector<std::string> warnings;
  bool complete = true;
};
/// Deterministic path-sorted inventory; never loads assets, follows directory
/// symlinks, or guesses a search root. Limits and filesystem errors are reported.
AssetScan scan_animation_assets(const std::filesystem::path &directory,
                                const AssetScanOptions &options = {});
/// Case-insensitive substring match on the complete path. Empty query returns all.
std::vector<AssetEntry> filter_assets(const AssetScan &scan, const std::string &query);
struct MeshDiagnostics {
  std::string name;
  std::size_t vertices = 0, triangles = 0, skin_joints = 0, unused_skin_joints = 0,
              max_influences = 0, morph_targets = 0;
  double max_weight_sum_error = 0;
  bool normals = false, texcoords = false, texture = false;
  MeshTopology topology;
};
/// Geometry/topology and skin-weight summary at the supplied pose. Open boundaries
/// are descriptive, not automatically errors. Does not certify appearance,
/// embeddedness, skinning quality, or absence of collisions.
template <class S>
std::vector<MeshDiagnostics> inspect_meshes(const CharacterT<S> &character, const PoseT<S> &pose);
} // namespace anima
