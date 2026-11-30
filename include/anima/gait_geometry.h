// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion_geometry.h"
#include "procedural_controller.h"
namespace anima {
template <class S> struct GaitRecordingT {
  SampledMotionT<S> motion;
  ContactScheduleT<S> contacts;
};
/// Record a copy of a controller, preserving the caller's checkpoint. Commands
/// are sampled at output times and held until the next output time. Internal
/// steps capture exact controller stance events and their position/orientation
/// anchors, including terrain placement. Rejects failed controller updates.
/// Duration must be a positive integral number of output intervals. Budgets
/// bound both stored poses and internal steps. No dynamics or route planning.
template <class S>
GaitRecordingT<S> record_gait(ProceduralGaitControllerT<S> controller,
                              const std::function<GaitControl(double)> &commands, double duration,
                              double fps = 60, std::size_t max_steps = 1000000);
template <class S> struct GaitObstacleT {
  CharacterT<S> character;
  SampledMotionT<S> motion; // Same output grid as the gait recording.
};
struct GaitClearanceOptions {
  GeometryMotionOptions geometry;
  // Empty selects all actor meshes. Exclude intended touching pairs, such as
  // soles against their support surface. Obstacles retain all their meshes.
  std::vector<std::size_t> actor_meshes;
  bool self_collision = false; // Uses the mesh query's adjacency/exclusion policy.
};
template <class S> struct GaitClearanceResultT {
  SampledMotionT<S> motion;          // Corrected actor channels on the original skeleton.
  MotionAssemblyT<S> scene;          // Source actor and obstacles, useful for comparison.
  GeometryMotionResultT<S> geometry; // Corrected scene and interval/constraint reports.
};
/// Optional batch/rolling-window mesh correction for recorded procedural motion.
/// Recorded stance anchors take priority over clearance. Only actor variables
/// may change; obstacle transforms, scales, and morphs remain prescribed. Defaults
/// select the actor's body/root variables. Explicit variables and limits remain
/// available through options.geometry. The solver can insert samples; returned
/// contacts/clearance status distinguishes success from budget exhaustion or
/// incompatible targets. It makes no real-time or dynamic-balance guarantee.
template <class S>
GaitClearanceResultT<S> refine_gait_motion(const CharacterT<S> &, const GaitRecordingT<S> &,
                                           const std::vector<GaitObstacleT<S>> &,
                                           const GaitClearanceOptions & = {});
using GaitRecording = GaitRecordingT<double>;
using GaitObstacle = GaitObstacleT<double>;
using GaitClearanceResult = GaitClearanceResultT<double>;
} // namespace anima
