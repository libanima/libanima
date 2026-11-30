// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "surface_retarget.h"

namespace anima {
enum class AtlasStatus {
  Matched,
  Supplied,
  Skipped,
  Unmapped,
  TopologyMismatch,
  ZeroLength,
  AmbiguousFrame,
  MissingSurface,
  MultipleSurfaces,
  OutsideSurface,
  GrazingSurface
};
/// Short stable diagnostic label; unknown enum values return "unknown".
const char *atlas_status_name(AtlasStatus status);
/// Stable identity within the caller's sampling layout. bone is a TARGET child
/// joint; its parent-to-child segment defines the cross-section axis.
struct AtlasKey {
  int bone = -1, station = 0, angle = 0;
  bool operator<(const AtlasKey &b) const;
};
struct AtlasFrameHint {
  int target_bone = -1;
  std::optional<Eigen::Vector3d> source_radial, target_radial; // Calibration WORLD vectors.
};
template <class S> struct AtlasOverrideT {
  AtlasKey key;
  std::optional<SurfaceCorrespondenceT<S>> correspondence; // Empty explicitly skips this sample.
};
enum class AtlasLayer { RequireUnique, InnermostOutward, OutermostOutward };
template <class S> struct SurfaceAtlasOptionsT {
  std::vector<int> target_bones; // Empty selects all nonroot segments, including end sites.
  std::vector<double> stations{.2, .5, .8}; // Strictly increasing fractions inside (0,1).
  int radial_samples = 8;
  double min_influence = .5;         // Barycentric weight on either segment endpoint.
  double max_radius_ratio = 1.5;     // Ray length / segment length.
  double merge_tolerance = 1e-5;     // Same-mesh seam hit tolerance / segment length.
  double min_normal_alignment = .05; // Outward face normal dot outward ray.
  std::size_t max_samples = 100000, max_candidates = 64;
  Eigen::Quaterniond world_alignment = Eigen::Quaterniond::Identity();
  std::vector<std::size_t> source_meshes, target_meshes; // Empty uses all meshes.
  std::vector<AtlasFrameHint> frames;
  std::vector<AtlasOverrideT<S>> overrides;
  AtlasLayer source_layer = AtlasLayer::RequireUnique, target_layer = AtlasLayer::RequireUnique;
};
template <class S> struct AtlasHitT {
  MeshLandmark landmark;
  Vec3<S> position, normal;
  S radius = 0, influence = 0;
};
template <class S> struct AtlasSampleT {
  AtlasKey key;
  int source_bone = -1;
  AtlasStatus status = AtlasStatus::MissingSurface;
  AtlasStatus source_status = AtlasStatus::MissingSurface;
  AtlasStatus target_status = AtlasStatus::MissingSurface;
  int correspondence = -1; // Index in result.correspondences, or -1 if unresolved/skipped.
  std::vector<AtlasHitT<S>> source_hits, target_hits; // Inspection, not a confidence probability.
  int selected_source = -1, selected_target = -1;
};
template <class S> struct SurfaceAtlasT {
  std::vector<SurfaceCorrespondenceT<S>> correspondences;
  std::vector<AtlasSampleT<S>> samples;
  std::size_t matched = 0, supplied = 0, skipped = 0, unresolved = 0;
};
/// Samples shared longitudinal/radial coordinates on mapped parent-child bones.
/// Calibration poses must describe corresponding anatomy; affine scales are retained.
/// world_alignment rotates source calibration WORLD directions into the target
/// frame. Minimal swing aligns each bone direction, without inferring anatomical
/// twist. Supply radial frame hints when rest conventions or twist differ.
/// Rays require a single outward-facing surface in the selected skin region.
/// Layered surfaces, reversed winding, missing skin regions, zero bones, and
/// antiparallel frame ambiguity are reported rather than silently matched.
/// Returned barycentric points remain bound to material triangles during LBS
/// and morph evaluation. No topology equality between MESHES is required; mapped
/// skeleton edges must be direct parent-child pairs. This is a finite sampling
/// scheme, not a whole-surface bijection or an anatomical/semantic guarantee.
template <class S>
SurfaceAtlasT<S> build_surface_atlas(const CharacterT<S> &source, const PoseT<S> &source_pose,
                                     const CharacterT<S> &target, const PoseT<S> &target_pose,
                                     const SkeletonMap &map,
                                     const SurfaceAtlasOptionsT<S> &options = {});
/// Convenience overload using each skeleton's rest pose and mesh morph defaults.
template <class S>
SurfaceAtlasT<S> build_surface_atlas(const CharacterT<S> &source, const CharacterT<S> &target,
                                     const SkeletonMap &map,
                                     const SurfaceAtlasOptionsT<S> &options = {});
using SurfaceAtlas = SurfaceAtlasT<double>;
using SurfaceAtlasOptions = SurfaceAtlasOptionsT<double>;
using AtlasOverride = AtlasOverrideT<double>;
} // namespace anima
