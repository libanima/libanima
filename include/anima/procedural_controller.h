// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "gait.h"
#include "runtime.h"
#include "terrain.h"
#include <cmath>

namespace anima {
struct GaitControl {
  double speed = .45;     // Signed distance/second along the current heading.
  double turn_rate = 0;   // Radians/second about the rig's up direction.
  double period = 1;      // Seconds per stride; integrated, never used to reset phase.
  double foot_lift = .10; // Captured at liftoff, so edits do not move an airborne foot abruptly.
};
struct GaitRouteOptions {
  double arrival_radius = .04, turn_gain = 3, maximum_turn_rate = 2;
};
/// Shortest walkable route by Euclidean edge length on a caller's navigation graph.
/// Connections are directed. An empty path denotes an unreachable goal.
std::vector<std::size_t> gait_route(const std::vector<Eigen::Vector3d> &points,
                                    const std::vector<std::pair<std::size_t, std::size_t>> &edges,
                                    std::size_t start, std::size_t goal);
enum class GaitIdleMode { StepInPlace, Plant };
struct GaitControllerOptions {
  GaitIdleMode idle = GaitIdleMode::Plant;
  double response_time = .25;   // Seconds for a smooth speed/yaw command response.
  double idle_threshold = 1e-4; // Applied separately to speed and turn rate.
};
enum class GaitTerrainStatus {
  NotRequested,
  Placed,
  NoSurface,
  TooSteep,
  StepTooHigh,
  SwingBlocked
};
template <class S> struct GaitTerrainT {
  CollisionSurfaceT<S> surface;
  // Empty resolves landmarks from the calibration skeleton. Supply the result
  // of setup_foot_landmarks(..., meshes).limbs() for geometry-derived soles.
  std::vector<FootLimbT<S>> feet;
  TerrainFootOptions placement; // Up follows the gait rig; local_up stays editable.
  int swing_samples = 32;
  double max_step_height = .4, max_lift = .5;
  double body_height_softness = .01; // Metres, smooth approach to leg-reach height bounds.
};
template <class S> struct GaitControllerFrameT : ControllerFrameT<S> {
  std::vector<Vec3<S>> foot_targets;
  std::vector<double> phases;
  std::vector<bool> stance;
  std::vector<S> residuals;
  bool accepted = true; // False: closest pose returned, controller state unchanged, no events.
  bool idle = false;
  std::vector<GaitTerrainStatus> terrain_status;
  S terrain_body_shift = 0;
};
/// Kinematic, continuously cycling controller on the calibration ground plane.
/// Integrates forward motion, yaw, and stride phase; locks stance feet and plans
/// each swing at liftoff using the current command. At zero speed, the idle mode
/// controls whether the feet plant or step in place. Turns, speed, and period
/// may change between calls. transition_gait() changes the pattern on the same rig.
/// Optional terrain fits sole endpoints, plans swing lift, and adjusts body height.
/// Use gait_route() and follow_route() to travel along a navigation graph.
/// Copying the controller saves a deterministic checkpoint; reset restarts it.
template <class S> class ProceduralGaitControllerT {
public:
  ProceduralGaitControllerT(const GaitRigT<S> &rig, const GaitPattern &pattern);
  /// Opt into planted idle and smooth speed/yaw changes. Existing two-argument
  /// construction retains continuously cycling controls. With Plant, a stop
  /// suppresses new liftoffs, lets airborne feet land, and then holds every foot.
  ProceduralGaitControllerT(const GaitRigT<S> &rig, const GaitPattern &pattern,
                            const GaitControllerOptions &options);
  ProceduralGaitControllerT(const GaitRigT<S> &rig, const GaitPattern &pattern,
                            const GaitControllerOptions &options, const GaitTerrainT<S> &terrain);
  /// dt in [0,10] seconds. Integration splits at support events and at most 1/120 s.
  /// Unreachable IK at any internal step rejects the whole update atomically.
  /// accepted=false returns the failed candidate for diagnostics, not committed motion.
  /// Initial commands determine the initial cyclic pose. Later dt=0 calls leave it fixed.
  GaitControllerFrameT<S> update(const GaitControl &input, double dt);
  /// Follow supplied world waypoints in order, braking and turning in the rig's
  /// ground plane. The cursor advances only after an accepted controller update.
  GaitControllerFrameT<S> follow_route(const std::vector<Vec3<S>> &points, std::size_t &cursor,
                                       const GaitControl &control, double dt,
                                       const GaitRouteOptions &options = {});
  /// Blend footfall schedules over stride cycles without resetting phase or
  /// moving planted feet. Existing swings and scheduled liftoffs are retained;
  /// later steps progressively align to the requested pattern. A foot can take
  /// up to two further strides to settle after the interpolation interval.
  /// A new request replaces the pending target from the current schedule.
  void transition_gait(const GaitPattern &pattern, double cycles = 1);
  bool transitioning() const;
  void reset();
  double time() const { return time_; }
  double phase() const { return phase_ - std::floor(phase_); }
  const GaitRigT<S> &rig() const { return rig_; }
  const GaitPattern &pattern() const { return pattern_; }

private:
  struct Foot {
    Vec3<S> start = Vec3<S>::Zero(), end = Vec3<S>::Zero();
    Quat<S> start_rotation = Quat<S>::Identity(), end_rotation = Quat<S>::Identity();
    double lift = 0;
    bool stance = true;
    double swing_begin = 0, swing_duration = 1, next_liftoff = 0;
    GaitTerrainStatus terrain_status = GaitTerrainStatus::NotRequested;
  };
  struct Response {
    double start = 0, slope = 0, target = 0, elapsed = 0;
  };
  GaitControllerOptions options_;
  Response speed_response_, turn_response_;
  bool idle_ = true;
  GaitControllerFrameT<S> update_planted(const GaitControl &input, double dt);
  GaitRigT<S> rig_;
  GaitPattern pattern_, initial_pattern_;
  struct PatternTransition {
    GaitPattern from, target;
    double begin = 0, cycles = 1;
  };
  std::optional<PatternTransition> pattern_transition_;
  GaitPattern pattern_at(double phase) const;
  void schedule_stance(std::size_t foot);
  std::vector<Vec3<S>> nominal_;
  std::vector<Quat<S>> foot_rotation_;
  std::vector<Foot> feet_;
  Vec3<S> origin_, center_;
  Quat<S> heading_ = Quat<S>::Identity();
  double time_ = 0, phase_ = 0;
  bool initialized_ = false;
  std::optional<GaitTerrainT<S>> terrain_;
  std::vector<Vec3<S>> sole_up_;
  void initialize_terrain();
  void plan_terrain_swing(std::size_t foot);
  GaitTerrainStatus project_terrain(std::size_t foot, Vec3<S> &position, Quat<S> &rotation) const;
  std::optional<MeshRayHitT<S>> terrain_hit(const Vec3<S> &point) const;
  S terrain_height() const;
  void initialize(const GaitControl &input);
  void advance_root(const GaitControl &input, double dt);
  GaitControllerFrameT<S> solve() const;
};
using GaitControllerFrame = GaitControllerFrameT<double>;
using ProceduralGaitController = ProceduralGaitControllerT<double>;
using GaitTerrain = GaitTerrainT<double>;
} // namespace anima
