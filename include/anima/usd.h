// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include <filesystem>
namespace anima {
struct UsdOptions {
  std::string skeleton_path; // Empty requires one unambiguous Skeleton prim.
  std::vector<std::string>
      animation_paths; // Empty loads the authored take list or the bound animation variants.
  double fps = 60;     // Bake rate in seconds, in addition to source keys.
  std::size_t max_nodes = 10000, max_vertices = 2000000, max_values = 50000000;
  std::size_t max_file_bytes = 268435456;
  // Evaluate the selected character or unrigged polygon stage at a time in seconds.
  // Returns world-space geometry in metres with a single identity root.
  std::optional<double> geometry_sample_time;
  // Uniform tessellation at the subdivision limit surface. Zero requests the original polygons.
  unsigned subdivision_level = 2;
};
struct UsdReadReport {
  std::string source_skeleton_path;
  std::vector<std::string> animation_paths; // One prim path per returned clip.
  std::vector<std::string> joint_paths;
  double meters_per_unit = 1, time_codes_per_second = 24;
  std::string up_axis;
  std::size_t sampled_frames = 0, sampled_values = 0;
  std::vector<std::string> warnings;
};
/// Optional anima::usd adapter using the official OpenUSD C++ SDK. Imports one
/// selected skeleton and its bound meshes into right-handed Y-up metres.
/// Skeleton placement becomes a parent node. Linear skinning, sparse/reordered
/// joint palettes, polygon corner attributes, and blend-shape in-betweens are
/// converted to owned native data. Animation is sampled at fps and source keys.
/// Unsupported deformation semantics fail explicitly. Array budgets apply to
/// imported owned data; they do not bound the SDK's stage-composition memory.
template <class S = double>
CharacterT<S> load_usd(const std::filesystem::path &path, const UsdOptions &options = {},
                       UsdReadReport *report = nullptr);
struct UsdWriteOptions {
  double fps = 60, meters_per_unit = 1;
  std::string up_axis = "Y";
  std::size_t max_values = 50000000;
};
struct UsdWriteReport {
  std::vector<std::string> warnings;
  std::size_t bytes = 0, sampled_frames = 0;
  double max_float_absolute_error =
      0; // Largest float/half component conversion error, not a surface error.
};
/// Retime the composed take through a root-layer override, retaining referenced assets.
void retime_usd_animation(const std::filesystem::path &, const std::string &prim, double speed,
                          const MotionClip &result, const std::string &contacts);
void retime_usd_animation(const std::filesystem::path &, const std::string &prim, double speed,
                          const MotionClip &, const std::string &contacts,
                          const UsdOptions &selection);
/// Edit a selected skeletal animation in its source stage, retaining scene composition and other
/// takes.
void replace_usd_animation(const std::filesystem::path &, const std::string &prim,
                           const Character &, std::size_t take, double fps = 60);
void replace_usd_animation(const std::filesystem::path &, const std::string &prim,
                           const Character &, std::size_t take, double fps,
                           const std::string &skeleton_path);

/// Writes standard UsdSkel animation samples. Export precision and any native
/// interpolation conversion are reported; this is character interchange rather
/// than a lossless round trip of an arbitrary composed USD stage.
template <class S>
UsdWriteReport save_usd(const std::filesystem::path &path, const CharacterT<S> &character,
                        const UsdWriteOptions &options = {});
} // namespace anima
