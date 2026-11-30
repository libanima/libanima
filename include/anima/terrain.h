// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "contact_schedule.h"
#include "footskate.h"
#include "mesh_collision.h"
namespace anima {
struct TerrainFootOptions {
  Eigen::Vector3d up = Eigen::Vector3d::UnitY();
  double ray_above = .5, ray_below = 1, max_slope = .8, clearance = .005;
  // Optional per-limb ankle-local sole normals. Empty derives them from rest pose and up.
  std::vector<Eigen::Vector3d> local_up;
  // Optional sole half-width in world metres per limb, or a fraction of the observed
  // heel-to-toe length shared by all limbs. Explicit widths take precedence.
  std::vector<double> sole_half_widths;
  double sole_half_width_ratio = 0;
};
enum class TerrainPlantStatus { Placed, NoSurface, TooSteep, DegenerateHeading };
template <class S> struct TerrainPlantReportT {
  std::size_t contact = 0;
  TerrainPlantStatus status = TerrainPlantStatus::NoSurface;
  Vec3<S> normal = Vec3<S>::Zero();
  S heel_gap = 0, toe_gap = 0; // Along up, after maintaining rigid sole length.
  S footprint_lift = 0;        // Extra lift required by an obstacle inside the footprint.
};
template <class S> struct TerrainPlantsT {
  std::vector<FootPlantT<S>> plants;
  std::vector<TerrainPlantReportT<S>> reports; // One per supplied contact, including failures.
  bool complete = true;
};
/// Project the observed mean foot placement for each supplied contact onto a
/// static triangle surface. Center-hit normal sets tilt; mean heading sets yaw.
/// A rigid pair of heel/toe anchors is lifted along up until both sampled endpoints
/// have clearance. Reports retain gaps when a foot bridges uneven triangles.
/// Open terrain meshes and either winding are supported. Missing/steep support
/// is reported and omitted, never silently replaced by a horizontal floor.
/// Use cleanup_footskate() for limb solving, bounded pelvis shifts, and fades.
/// Scaled rigs retain the observed world sole length and use heel/toe anchors
/// without a rotation-channel target; roll remains near the input pose. Animated
/// scales can make fixed anchors infeasible, which cleanup reports explicitly.
/// With positive sole width, clip terrain triangles to the projected rectangular
/// sole and the vertical search band. The highest intersection sets the clearance.
/// Holes can leave parts unsupported. Swing trajectories use separate constraints.
template <class S>
TerrainPlantsT<S>
terrain_footplants(const SampledMotionT<S> &motion, const std::vector<FootLimbT<S>> &limbs,
                   const ContactTrackT<S> &contacts, const CollisionSurfaceT<S> &terrain,
                   const TerrainFootOptions &options = {});
template <class S> struct MovingTerrainResultT {
  TerrainPlantsT<S> placements;   // Anchors and normals in the support frame.
  FootskateResultT<S> correction; // Motion and root displacement in world coordinates.
};
/// Place the observed feet on one rigid moving support. Terrain, up, clearance,
/// and optional correction ground height use the support coordinate system.
/// Each solved world sample follows the measured support at that sample time.
template <class S>
MovingTerrainResultT<S> plant_on_moving_terrain(const SampledMotionT<S> &motion,
                                                const std::vector<FootLimbT<S>> &limbs,
                                                const ContactTrackT<S> &contacts,
                                                const CollisionSurfaceT<S> &support_surface,
                                                const ReferenceFrameT<S> &world_from_support,
                                                const TerrainFootOptions &placement = {},
                                                const FootskateOptions &correction = {});
using TerrainPlants = TerrainPlantsT<double>;
} // namespace anima
