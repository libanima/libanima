// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "character.h"
#include <filesystem>
#include <optional>
namespace anima {
struct FbxOptions {
  double bake_rate = 60;
  std::size_t max_file_bytes = 268435456,
              max_memory_bytes = 536870912; // Per ufbx allocator, not process RSS.
  std::size_t max_nodes = 10000, max_vertices = 2000000, max_keys = 5000000;
  std::size_t max_values = 50000000; // Owned mesh scalar values, including dense weights.
  std::size_t max_image_pixels = 16777216, max_morph_targets = 256;
  std::filesystem::path texture_directory; // Optional override for relocated image files.
  bool load_textures = true, strict_textures = false;
  bool reject_unsupported_deformers = true;
  // When specified, evaluate the source animation, including external vertex
  // caches, at this time in seconds and return static world-space geometry.
  std::optional<double> geometry_sample_time;
  std::size_t geometry_animation = 0;
};
struct FbxMeshSource {
  std::size_t node = 0;
  std::vector<std::size_t> corners; // Source polygon-corner indices for output vertices.
};
struct FbxReport {
  std::vector<FbxMeshSource> meshes;
  std::size_t baked_keys = 0;
  double source_unit_meters = 1, max_weight_sum_correction = 0;
  std::vector<std::string> warnings;
};
/// Optional anima::fbx adapter, using ufbx's FBX evaluation/baking.
/// Converts to metres and right-handed Y-up coordinates. Geometry/inheritance
/// helpers become ordinary skeleton nodes; polygons triangulate with split corner
/// attributes. Linear skin bindings/weights and material factors are imported.
/// Imports base-color images and blend shapes, including in-between targets and
/// animated weights. Missing/unsupported textures warn, or fail in strict mode.
/// Cache deformers fail unless explicitly allowed with a reported omission.
/// Baking returns linear quaternion/TRS channels at the configured resampling rate.
/// Dense source keys remain available; this rate is not an approximation guarantee.
template <class S = double>
CharacterT<S> load_fbx(const std::filesystem::path &path, const FbxOptions &options = {},
                       FbxReport *report = nullptr);
struct FbxExportAccuracy {
  double position_tolerance = 1e-4, orientation_tolerance = 1e-4; // Metres, radians.
  double scale_tolerance = 1e-5, morph_tolerance = 1e-5;          // Absolute channel error.
  // Conservative derivative envelopes over each interval, including cubic
  // channels. Normalized cubic rotations need a positive quaternion-norm lower
  // bound. Failed envelopes refine or report failure within the same budgets.
  // Bounds describe the continuous curve model evaluated in floating point,
  // not formally verified floating-point execution or arbitrary FBX importers.
  bool bound_intervals = false;
  bool check_vertices = false; // LBS vertex positions also use position_tolerance.
  int probes_per_interval = 3, max_refinements = 12;
  std::size_t max_evaluations = 1000000;
  bool require_tolerance = true; // Failure leaves an existing output untouched.
};
struct FbxClipAccuracy {
  std::string clip;
  double position_error = 0, orientation_error = 0, scale_error = 0, morph_error = 0,
         vertex_error = 0;
  std::size_t evaluations = 0, samples = 0;
  int refinements = 0;
  bool tolerances_met = false;
  bool interval_bounds_checked = false, interval_bounds_met = false;
  double position_bound = 0, orientation_bound = 0, scale_bound = 0, morph_bound = 0,
         vertex_bound = 0;
};
struct FbxWriteOptions {
  double bake_rate = 60;
  std::size_t max_keys = 5000000, max_file_bytes = 268435456;
  std::optional<FbxExportAccuracy> accuracy; // Opt into adaptive error-controlled baking.
};
/// True when the original file is an unmodified libanima character export.
bool fbx_character_export_matches(const std::filesystem::path &path, std::size_t max_bytes);
/// Source-space scalar curves. IDs refer to objects in this FBX document.
struct FbxSourceCurve {
  std::int64_t id = 0;
  std::string node, property;
  int component = 0;
  std::vector<double> times, values;
};
std::vector<FbxSourceCurve> fbx_source_curves(const std::filesystem::path &, std::size_t take = 0,
                                              std::size_t max_bytes = 268435456);
/// Source object IDs. The overload without a take updates every binding of each named curve.
struct FbxCurveValues {
  std::int64_t id = 0;
  std::vector<double> values;
};
void edit_fbx_curve_values(const std::filesystem::path &, const std::vector<FbxCurveValues> &,
                           std::size_t max_bytes = 268435456);
/// Replace values only on this take. Shared bindings are isolated and receive new source IDs.
/// Requery fbx_source_curves() to address those keys again. Other curves retain their IDs.
void edit_fbx_curve_values(const std::filesystem::path &, std::size_t take,
                           const std::vector<FbxCurveValues> &, std::size_t max_bytes = 268435456);
/// Change the clock of a selected FBX 7.x take in its original scene.
void retime_fbx_animation(const std::filesystem::path &, std::size_t take, double speed,
                          std::size_t max_bytes = 268435456);
struct FbxWriteReport {
  std::size_t bytes = 0, keys = 0;
  std::vector<std::string> warnings;
  std::vector<FbxClipAccuracy> accuracy;
};
/// Native binary FBX 7.4 export, in metres and right-handed Y-up coordinates.
/// Writes skeletons, triangle geometry, LBS bindings, morph shapes, vertex colors,
/// normals, UVs, base-color images, and animation stacks. TRS and morph animation
/// is baked at the requested rate plus source key times; rotations use continuous
/// Euler branches. Between-key FBX Euler interpolation approximates quaternion
/// interpolation. Source step channels retain step interpolation.
/// Optional accuracy checking reconstructs float-valued FBX curves, checks every
/// key and uniformly spaced interior probes, and bisects failing intervals.
/// Reports world joint positions, rotation-channel orientations, local scales,
/// morph weights, and optionally LBS vertices. By default, tolerances describe
/// those probes. Set bound_intervals to additionally bound errors between probes
/// using derivative envelopes. Precision and refinement budgets are explicit;
/// an unmet request throws by default before replacing the output.
/// Phong preview approximates metallic/roughness. Exact material factors,
/// alpha mode/cutoff, sidedness, unlit intent, and sampler settings round trip in
/// libanima properties, alongside events and semantic labels. Other applications
/// may ignore those properties. No Autodesk SDK required.
template <class S>
FbxWriteReport save_fbx(const std::filesystem::path &path, const CharacterT<S> &character,
                        const FbxWriteOptions &options = {});
} // namespace anima
