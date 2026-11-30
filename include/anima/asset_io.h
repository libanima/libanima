// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "acclaim.h"
#include "bvh.h"
#include "c3d.h"
#include "features.h"
#include "gltf.h"
#include "obj.h"
#include "time_map.h"
#include "usd.h"
namespace anima {
/// Resolve a specified rig, the matching ASF filename, or the CMU subject's ASF.
std::filesystem::path acclaim_companion(const std::filesystem::path &amc,
                                        const std::filesystem::path &requested = {});
struct AssetLoadOptions {
  std::size_t clip = 0;
  // Inclusive frames × joints limit on the selected sampled motion, including a rest pose.
  // Format-specific file, geometry, key, and decoder limits apply separately.
  std::size_t max_decoded_transforms = 10000000;
  double fps = 60; // Sampling of keyed clips; BVH/native retain their timing.
  std::filesystem::path asf_path; // AMC companion; empty uses same stem or CMU subject prefix.
  BvhOptions bvh;
  bool auto_bvh_up = false; // Opt-in humanoid heuristic; ambiguous evidence requires explicit axes.
  AsfOptions asf;
  AmcOptions amc; // Explicit AMC rate, default 120 Hz.
  FbxOptions fbx;
  GltfOptions gltf;
  ObjOptions obj;
  UsdOptions usd;
  bool bvh_companion = false; // Open the matching lossless companion written by save_bvh_exchange.
  C3dOptions c3d;
  std::filesystem::path c3d_rig; // Encoded libanima skeleton JSON, in library coordinates.
  std::map<std::string, C3dBinding> c3d_bindings;
  MotionFitOptions c3d_fit;
  bool prefer_bvh_companion = true; // Use a matching pair with default source coordinates.
};
/// Coordinate conventions for inputs with no declared basis. Accepts file, auto (BVH),
/// and all six signed axes. The basis maps source up to positive Y.
void set_source_up(AssetLoadOptions &, const std::filesystem::path &input, const std::string &up);
/// Set a common sampling/baking rate across keyed, FBX, USD, and AMC inputs.
void set_import_rate(AssetLoadOptions &, double fps);
template <class S> struct ImportedAssetT {
  CharacterT<S> character; // Full character and all clips, or a skeleton-only character.
  MotionAssetT<S> motion;  // Selected clip/rest pose plus available native metadata.
  std::filesystem::path source;
  std::vector<std::string> warnings;
  std::size_t selected_clip = 0;
  std::vector<std::filesystem::path> resources;
  std::string source_animation_path; // USD prim of the selected take, when available.
  std::string source_skeleton_path;  // USD Skeleton prim used to interpret that take.
};
using ImportedAsset = ImportedAssetT<double>;
using ImportedAssetf = ImportedAssetT<float>;
/// Edit the selected authored take and rebuild its sampled view. Contact intervals follow the
/// authored clock, including time after the last grid sample. Both scalar types use these edits.
/// On the same grid, direct changes to frame values become pose corrections on the authored take.
template <class S>
ImportedAssetT<S> crop(ImportedAssetT<S>, std::size_t first_frame, std::size_t past_last_frame);
template <class S> ImportedAssetT<S> reverse(ImportedAssetT<S>);
template <class S> ImportedAssetT<S> smooth(ImportedAssetT<S>, int radius);
template <class S> ImportedAssetT<S> make_loop(ImportedAssetT<S>, std::size_t window_frames);
template <class S> ImportedAssetT<S> retime(ImportedAssetT<S>, double speed);
template <class S> ImportedAssetT<S> repeat(ImportedAssetT<S>, std::size_t count);
template <class S> ImportedAssetT<S> resample(ImportedAssetT<S>, double fps);
template <class S> ImportedAssetT<S> time_warp(ImportedAssetT<S>, const TimeMap &, double fps);
/// Resolve local source files, format companions, external geometry and images, and USD layers.
std::vector<std::filesystem::path> asset_dependencies(const std::filesystem::path &,
                                                      const AssetLoadOptions & = {});
/// Replace the selected take while preserving the character's other animations.
template <class S>
void update_selected_clip(CharacterT<S> &character, std::size_t selected,
                          const SampledMotionT<S> &motion);

/// Prepare one or all takes for character interchange. use_keys retains interpolation and off-grid
/// keys when they agree with the sampled motion. Sample edits take precedence. Contacts follow the take.
template <class S>
CharacterT<S> character_for_export(CharacterT<S> character, const MotionAssetT<S> &asset,
                                   std::size_t selected, bool use_keys, bool single_clip);
/// Save the selected authored curves alongside their samples in a native motion archive.
template <class S>
void save_motion(const std::filesystem::path &, const MotionAssetT<S> &, const MotionClipT<S> &);
/// Identify a native exchange companion at the adjacent .bvh.anima path.
bool bvh_has_companion(const std::filesystem::path &path);
/// Write conventional BVH joint-origin motion plus an exact .bvh.anima companion.
/// Both are published together. The BVH preserves sampled world joint positions
/// and rotation-channel orientations. The native companion retains affine scales,
/// rest data, original names, time origin, events, morphs, and contact annotations.
template <class S>
void save_bvh_exchange(const std::filesystem::path &bvh, const MotionAssetT<S> &asset);
/// The companion preserves authored interpolation and key times alongside the BVH sample
/// projection.
template <class S>
void save_bvh_exchange(const std::filesystem::path &, const MotionAssetT<S> &,
                       const MotionClipT<S> &);
/// Shared anima::import entry point, used by viewer and CLI. Recognizes extensions
/// case-insensitively. Missing optional adapters produce an actionable error.
/// OBJ and ASF alone return a single rest pose. AMC companion discovery never
/// selects an arbitrary ASF in the directory. Formats without physical units
/// use documented defaults with explicit overrides.
template <class S = double>
ImportedAssetT<S> load_asset(const std::filesystem::path &, const AssetLoadOptions & = {});
/// Supported extensions for this build; no filesystem scanning or loading.
std::vector<std::string> import_extensions();
} // namespace anima
