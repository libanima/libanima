// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include "surface_retarget.h"
#include <limits>
#include <optional>

namespace anima {
struct SkeletonEstimateOptions {
  std::size_t bands = 12, max_joints = 4096;
  std::vector<int> root_vertices;            // Optional one seed per connected component.
  std::optional<Eigen::Vector3d> slice_axis; // Otherwise use edge geodesic distance from the seed.
};
template <class S> struct SkeletonEstimateT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<int> vertex_joints; // Surface region assigned to each estimated joint.
};
/// Propose a geometric hierarchy from connected components of distance bands.
/// Each region contributes its vertex centroid. A rooted spanning tree resolves
/// cycles in the region graph. Semantic roles and anatomical axes require calibration.
template <class S>
SkeletonEstimateT<S>
estimate_skeleton(const Matrix<S> &positions,
                  const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                  const SkeletonEstimateOptions & = {});

/// Locks preserve values from the supplied input weights exactly. A row lock
/// supersedes entry locks. Empty arrays mean no locks; nonempty arrays must match.
struct SkinWeightLocks {
  std::vector<bool> vertices;
  Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic> entries;
};
struct SkinWeightSmoothingOptions {
  int iterations = 8;
  double strength = .25; // Convex blend with the previous iteration's neighbors.
  SkinWeightLocks locks;
};
/// Positive inverse-edge-length Jacobi smoothing on triangle adjacency. No
/// spatial links across disconnected surfaces. Coincident linked vertices have
/// bounded conductance; isolated vertices retain their input weights. Locked
/// entries retain input values, and only unlocked mass is redistributed. If a
/// free proposal has zero mass, its original free proportions are retained.
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>
smooth_skin_weights(const Matrix<S> &positions,
                    const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                    const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                    const SkinWeightSmoothingOptions &options = {});

/// Paint one influence toward the target weight at a spatial brush center.
/// Cubic radial falloff preserves the support radius. Locked weights are held
/// exactly and free weights retain their relative proportions when possible.
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>
paint_skin_weights(const Matrix<S> &positions,
                   const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights, int column,
                   const Vec3<S> &center, double radius, double target_weight, double opacity = 1,
                   const SkinWeightLocks &locks = {});
enum class SkinBindingDistance { SurfaceGraph, Euclidean };
template <class S> struct SkinBindingOptionsT {
  /// Default selects all non-end-site joints. Order defines weight columns.
  std::vector<int> joints;
  /// automatic_skin_weights defaults to identity. bind_skin defaults to the
  /// bind pose's mesh_node transform, or identity for mesh_node == -1.
  std::optional<Mat4<S>> mesh_to_world;
  SkinBindingDistance distance = SkinBindingDistance::SurfaceGraph;
  double distance_power = 4;
  double relative_softening = .01; // Fraction of world-space mesh diagonal.
  int smoothing_iterations = 4;
  double smoothing_strength = .25;
  std::size_t max_influences = 4; // Zero retains all influences.
};
template <class S> struct SkinBindingT {
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> weights;
  std::vector<int> joint_nodes;
  std::vector<Mat4<S>> inverse_bind;
  Eigen::Matrix<S, Eigen::Dynamic, 1> nearest_bone_distance;
  std::size_t connected_components = 0, isolated_vertices = 0;
  /// Number of closest-bone owner vertices for each palette entry. A zero count
  /// identifies a handle with no direct support in this mesh.
  std::vector<std::size_t> owner_vertices;
  /// Number of component/handle pairs seeded only by their closest vertex,
  /// because that component had no closest-bone owner for that handle.
  std::size_t fallback_seeds = 0;
};
/// Distance binding for a supplied rig, not bounded biharmonic or heat weights.
/// A joint owns its outgoing segments (including end sites); leaves are point
/// handles. SurfaceGraph propagates along triangle edges from vertices owned by
/// their nearest bone. Each otherwise unseeded component/handle pair receives
/// its nearest vertex, with Euclidean distance as initial cost. Distances become
/// inverse-power weights, then topology smoothing and optional pruning apply.
/// This surface graph approximation is not a volumetric anatomical model; inspect
/// ambiguous nearby bones and use explicit joints/manual weight edits as needed.
template <class S>
SkinBindingT<S>
automatic_skin_weights(const Matrix<S> &positions,
                       const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                       const PoseT<S> &bind_pose, const SkinBindingOptionsT<S> &options = {});
/// Preserve geometry/material/morphs, replace the skin palette and weights.
/// The bind pose reproduces mesh_to_world * positions. With mesh_node == -1,
/// the first selected joint becomes the morph-weight node. No rig is invented.
template <class S>
SkinnedMeshT<S> bind_skin(const SkinnedMeshT<S> &mesh, const PoseT<S> &bind_pose,
                          const SkinBindingOptionsT<S> &options = {});

/// Keep the original deformed bind shape and skin weights after calibrating a rig
/// with the same named hierarchy. Re-express inverse binds in the new joint frames.
template <class S>
SkinnedMeshT<S> rebind_skin(const SkinnedMeshT<S> &mesh, const PoseT<S> &old_bind,
                            const PoseT<S> &new_bind);
template <class S> struct SkinWeightTransferOptionsT {
  Mat4<S> source_to_target = Mat4<S>::Identity();
  /// Source palette column -> target palette column. Empty is identity. -1
  /// explicitly drops a source influence; duplicate destinations accumulate.
  std::vector<int> columns;
  std::size_t target_columns = 0; // Zero infers from mapping (or source count).
  double maximum_distance = std::numeric_limits<double>::infinity();
  SkinWeightLocks locks;
};
template <class S> struct SkinWeightTransferT {
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> weights;
  std::vector<MeshLandmark> source_landmarks;
  Eigen::Matrix<S, Eigen::Dynamic, 1> distances, discarded_mass;
};
/// Closest-triangle barycentric transfer after explicit source-to-target affine
/// alignment. Target vertices may have unrelated topology. Empty target_weights
/// is allowed without locks. Locks retain supplied target_weights values. Missing
/// surface matches, distance excess, or wholly dropped rows throw; no silent
/// nearest-joint substitution. Joint correspondence is an explicit column map.
template <class S>
SkinWeightTransferT<S> transfer_skin_weights(
    const Matrix<S> &source_positions,
    const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &source_triangles,
    const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &source_weights,
    const Matrix<S> &target_positions, const SkinWeightTransferOptionsT<S> &options = {},
    const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &target_weights = {});

using SkinBindingOptions = SkinBindingOptionsT<double>;
using SkinBinding = SkinBindingT<double>;
using SkinWeightTransferOptions = SkinWeightTransferOptionsT<double>;
using SkinWeightTransfer = SkinWeightTransferT<double>;
} // namespace anima
