// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "surface_retarget.h"

namespace anima {
namespace detail {
template <class S> struct CollisionData;
struct CollisionAccess;
} // namespace detail
struct MeshTopology {
  std::size_t triangles = 0, degenerate_triangles = 0;
  std::size_t boundary_edges = 0, nonmanifold_edges = 0, inconsistent_edges = 0;
  /// Exact coincident vertices within each mesh are welded for this check only.
  /// This checks edge topology/orientation, not embeddedness or anatomical validity.
  bool closed_oriented() const;
};
template <class S> class CollisionSurfaceT {
public:
  CollisionSurfaceT();
  /// Standalone world-space triangle geometry; material landmarks use mesh index 0.
  CollisionSurfaceT(const Matrix<S> &positions,
                    const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles);
  /// Preserve original mesh/triangle identities when assembling deformed surfaces.
  CollisionSurfaceT(const Matrix<S> &positions,
                    const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                    const std::vector<MeshLandmark> &materials);
  const MeshTopology &topology() const;
  const Matrix<S> &positions() const;
  const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles() const;

private:
  std::shared_ptr<const detail::CollisionData<S>> data_;
  friend struct detail::CollisionAccess;
};
/// Immutable LBS/morph snapshot with BVH acceleration. Rebuild after changing pose,
/// morphs, or geometry; queries cannot silently use a mutated/stale public array.
/// Empty selection uses all meshes. Degenerate faces are counted and excluded.
template <class S>
CollisionSurfaceT<S> collision_surface(const CharacterT<S> &character, const PoseT<S> &pose,
                                       const std::vector<std::size_t> &meshes = {});
enum class MeshPointLocation { Unknown, Outside, Inside, Boundary };
template <class S> struct MeshRayHitT {
  MeshLandmark landmark;
  Vec3<S> point = Vec3<S>::Zero(), normal = Vec3<S>::Zero();
  S distance = 0;
};
/// Closest two-sided ray hit in [0,max_distance], in world meters. Direction is
/// normalized internally; the normal retains triangle winding. Edge ties choose
/// the lowest internal triangle index. Empty surfaces or misses return nullopt.
template <class S>
std::optional<MeshRayHitT<S>> raycast(const CollisionSurfaceT<S> &surface, const Vec3<S> &origin,
                                      const Vec3<S> &direction, double max_distance);
/// First entering contact of a moving sphere with either face, an edge, or a vertex.
template <class S>
std::optional<MeshRayHitT<S>> sphere_cast(const CollisionSurfaceT<S> &, const Vec3<S> &origin,
                                          const Vec3<S> &direction, double max_distance,
                                          double radius);
template <class S> struct MeshDistanceT {
  MeshLandmark landmark;
  Vec3<S> point = Vec3<S>::Zero(), normal = Vec3<S>::Zero();
  S distance = 0;                   // Unsigned Euclidean distance.
  std::optional<S> signed_distance; // Negative inside; unavailable for open/inconsistent meshes.
  MeshPointLocation location = MeshPointLocation::Unknown;
};
/// Closest material point. Closed oriented input uses |winding number| > 1/2
/// for interior classification, including wholly reversed orientation. Nested
/// shells use their supplied orientation (opposing shells describe cavities).
/// Tolerance is an absolute world distance. Empty surfaces return nullopt.
template <class S>
std::optional<MeshDistanceT<S>> mesh_distance(const CollisionSurfaceT<S> &surface,
                                              const Vec3<S> &point, double tolerance = 1e-6);
struct MeshCollisionOptions {
  double clearance = 0, tolerance = 1e-6;
  std::size_t max_pairs = 100000, max_witnesses = 100000;
  bool containment = true;
  bool exclude_adjacent = true; // Self query: skip faces sharing a welded vertex.
  std::vector<std::pair<std::size_t, std::size_t>> ignored_mesh_pairs; // Self query only.
};
template <class S> struct MeshPairT {
  MeshLandmark first, second;
  Vec3<S> first_position = Vec3<S>::Zero(), second_position = Vec3<S>::Zero();
  S distance = 0;
  bool touching = false; // Triangle distance <= tolerance, including intersections.
};
template <class S> struct MeshWitnessT {
  bool first_inside_second = true;
  MeshLandmark point, boundary;
  Vec3<S> position = Vec3<S>::Zero(), boundary_position = Vec3<S>::Zero();
  Vec3<S> outward = Vec3<S>::Zero();
  S depth = 0; // Distance of this witness to the other surface, not global penetration depth.
};
template <class S> struct MeshCollisionReportT {
  std::vector<MeshPairT<S>> pairs;
  std::vector<MeshWitnessT<S>> penetrations;
  bool first_volume_tested = false, second_volume_tested = false;
  std::size_t triangle_tests = 0;
  S deepest_witness = 0;
  bool has_intersections() const;
};
/// BVH triangle-pair proximity plus containment witnesses at vertices and inside
/// edge intervals split by triangle crossings. Detects crossings with no interior
/// vertices and containment with no boundary crossing. Floating-point discrete
/// queries, not exact predicates, continuous collision detection, or a maximum
/// penetration-depth computation. Budgets throw instead of truncating evidence.
template <class S>
MeshCollisionReportT<S> mesh_collisions(const CollisionSurfaceT<S> &first,
                                        const CollisionSurfaceT<S> &second,
                                        const MeshCollisionOptions &options = {});
/// Triangle proximity/intersection within one snapshot. No volume classification
/// against the surface itself. Explicit mesh-pair exclusions include intentional
/// intersections between separate pieces; neighboring faces are skipped by default.
template <class S>
MeshCollisionReportT<S> self_mesh_collisions(const CollisionSurfaceT<S> &surface,
                                             const MeshCollisionOptions &options = {});
struct MeshCorrectionOptions {
  MeshCollisionOptions collision;
  PriorityIKOptions solver;
  std::vector<std::size_t> meshes;
  int max_iterations = 12;
  std::size_t max_constraints = 256;
  /// Additional coherent escape trials, with local refinement per trial. Zero
  /// retains the local-only solve. Candidates use nearby obstacle-face normals.
  int max_escape_attempts = 12;
};
template <class S> struct MeshCorrectionT {
  PoseT<S> pose;
  std::vector<MeshCollisionReportT<S>> before, after;
  std::vector<IKPriorityReportT<S>> preserved;
  SolverStatus status = SolverStatus::Stalled;
  int iterations = 0;
  bool collision_free = false;
  int escape_attempts = 0;
};
/// Rotational kinematic correction against fixed closed oriented obstacle snapshots.
/// Generates local separation planes from actual triangle witnesses, runs priority
/// IK, and re-queries full surfaces before accepting a step. Caller preservation
/// priorities precede collision correction and retain their achieved residuals.
/// Preservation/limit initialization occurs before correction. Local planes add
/// solver.position_tolerance to the clearance target to account for IK stopping;
/// final reports always use the requested geometric clearance. max_constraints
/// limits the deepest-first local solve, not the final full-surface query.
/// Bounded escape trials move the contact patch toward one obstacle supporting
/// plane at a time, starting from the initialized pose. A lower-priority rotation
/// reference reduces unnecessary deformation. Fully clear candidates are ranked
/// by squared joint rotation from that pose; unresolved candidates by geometric
/// violation. Each candidate is checked against every obstacle and preservation
/// bound. max_iterations applies to each local refinement; iterations counts
/// accepted steps on the returned path, and escape_attempts counts attempted trials.
/// Only selected character meshes participate. Local translations/scales/morphs
/// remain fixed. Joint limits and active joints are explicit.
/// Self-intersections are queried separately. No physical response, global
/// feasibility guarantee, or protection against collisions between queried poses.
template <class S>
MeshCorrectionT<S> correct_mesh_collisions(const CharacterT<S> &character, const PoseT<S> &pose,
                                           const std::vector<CollisionSurfaceT<S>> &obstacles,
                                           const std::vector<IKPriorityT<S>> &preserve = {},
                                           const MeshCorrectionOptions &options = {});
using CollisionSurface = CollisionSurfaceT<double>;
using MeshDistance = MeshDistanceT<double>;
using MeshCollisionReport = MeshCollisionReportT<double>;
using MeshCorrection = MeshCorrectionT<double>;
struct SelfCollisionOptions {
  MeshCollisionOptions collision;
  PriorityIKOptions solver;
  std::vector<std::size_t> meshes;
  int max_iterations = 24;
  std::size_t max_constraints = 128;
  double max_step_radians = .15, max_total_radians = 1.2;
};
/// Local rotational correction with both material contact points moving under
/// their own skinning Jacobians. Rebuilds and rechecks the complete selected
/// surface after each accepted step. Higher-priority residual bounds are retained.
/// The first report is the self surface query; additional reports test containment
/// between distinct closed mesh pieces (when collision.containment is true).
/// Use ignored_mesh_pairs for intentional overlaps. No volume classification
/// within a single self-intersecting mesh, continuous collision detection, or
/// global feasibility guarantee. collision_free refers to these explicit queries.
/// Local translations/scales/morphs stay fixed. Requires unit pose scales.
template <class S>
MeshCorrectionT<S> correct_self_mesh_collisions(const CharacterT<S> &character,
                                                const PoseT<S> &pose,
                                                const std::vector<IKPriorityT<S>> &preserve = {},
                                                const SelfCollisionOptions &options = {});
} // namespace anima
