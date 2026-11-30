// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include "geometry.h"
#include "motion_graph.h"
namespace anima {
template <class S> struct PlaneFitT {
  PlaneT<S> plane;
  Vec3<S> center = Vec3<S>::Zero();
  S rms = 0, max_distance = 0;
  bool orientation_ambiguous = false;
};
/// Weighted least-squares plane in the input frame. Nonnegative weights;
/// collapsed/collinear support is rejected. preferred_normal chooses the sign,
/// not the fitted direction. A perpendicular hint reports ambiguity.
template <class S>
PlaneFitT<S> fit_plane(const Matrix<S> &points, const Vec3<S> &preferred_normal = Vec3<S>::UnitY(),
                       const std::vector<S> &weights = {});
/// Fit the selected deformed triangles in world coordinates, with equal surface
/// area weighting independent of vertex duplication. Empty selection is an error.
/// Exact triangle surface moments are used; zero-area triangles are skipped.
template <class S>
PlaneFitT<S> fit_surface_plane(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose,
                               const std::vector<int> &triangles,
                               const Vec3<S> &preferred_normal = Vec3<S>::UnitY());
struct ColliderSetupOptions {
  std::vector<int> joints;    // Empty uses all joints.
  double margin = 0;          // Metres; added to every radius.
  double fallback_ratio = .1; // Fraction of world bone length when no mesh support.
};
struct ColliderSetup {
  std::vector<JointCollider> colliders; // Editable; directly accepted by penetrations().
  std::vector<std::size_t> sample_counts;
  std::vector<int> estimated_joints; // No assigned vertices: skeleton-based estimate.
};
/// Approximate joint spheres. Each deformed vertex belongs to the selected joint
/// with greatest skin weight (nearest joint breaks ties); rigid meshes use nearest
/// joint. Radius encloses assigned vertices in this calibration pose only.
/// Radii are world distances, including affine pose scales; they are not scaled again.
/// Unobserved joints use mean adjacent nonzero bone length, or the skeleton mean.
/// These are broad geometric proxies, not anatomical or swept-surface guarantees.
template <class S>
ColliderSetup setup_joint_colliders(const CharacterT<S> &character, const PoseT<S> &pose,
                                    const ColliderSetupOptions &options = {});
struct GraphLandmarkOptions {
  std::vector<int> joints; // Empty uses all joints.
  double offset_ratio = .15, center_weight = .5;
  double fallback_radius = 0; // Required only for a completely collapsed skeleton.
};
template <class S> struct GraphLandmarkSetupT {
  std::vector<GraphLandmarkT<S>> landmarks;
  std::vector<int> fallback_joints;
};
/// Joint origin plus six signed local-axis probes, with total weight one per
/// selected joint. Radius scales with mean adjacent nonzero bone length.
/// Offsets follow local axes and are calibrated to that world radius under the
/// pose's affine transforms, including nonuniform and signed scale and shear.
/// A zero-length transformed axis is rejected; select other joints or supply manual
/// landmarks when a collapsed direction should be omitted. Future poses may change radii.
/// Helpers without local length use the skeleton mean or explicit fallback_radius.
/// Axis probes measure orientation; they do not infer anatomical axes.
template <class S>
GraphLandmarkSetupT<S> setup_graph_landmarks(const PoseT<S> &pose,
                                             const GraphLandmarkOptions &options = {});
using PlaneFit = PlaneFitT<double>;
using GraphLandmarkSetup = GraphLandmarkSetupT<double>;
} // namespace anima
