// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "surface_retarget.h"

namespace anima {
struct TemporalOptions {
  PriorityIKOptions solver;
  int max_iterations = 20;
  double pose_weight = 1, velocity_weight = 0, acceleration_weight = .001;
  double damping = 1e-6, max_step_radians = .15, relative_tolerance = 1e-6;
  bool pin_endpoints = true;
  std::vector<std::size_t> fixed_frames;
};
struct TemporalMeasures {
  double pose_rms = 0, angular_speed_rms = 0, angular_acceleration_rms = 0;
  double objective = 0;
};
template <class S> using FrameConstraintsT = std::vector<std::vector<IKPriorityT<S>>>;
template <class S> struct TemporalResultT {
  SampledMotionT<S> initialized, motion;
  TemporalMeasures before, after; // Before temporal refinement, after contact initialization.
  std::vector<double> objective_history; // Initial cost and each accepted coupled step.
  std::vector<std::vector<IKPriorityReportT<S>>> constraints;
  std::vector<std::vector<SurfaceContactReportT<S>>> contacts; // Surface convenience overload only.
  SolverStatus status = SolverStatus::Converged;               // Temporal optimization termination.
  bool constraints_satisfied = true; // Distinct from temporal convergence.
  int iterations = 0;
};
/// Simultaneous sparse Gauss-Newton refinement over all unpinned frames. The
/// objective is dt times weighted sums of local rotation deviation (rad),
/// parent-frame angular velocity (rad/s), and angular acceleration (rad/s^2),
/// each squared. Weights therefore carry relative units; the default penalizes
/// acceleration and deviation, with no velocity penalty.
///
/// First initialize each free frame using its priority constraints. Optimize in
/// their linearized null spaces, project limits/contacts, then accept only a
/// decreasing whole-sequence objective that preserves every initialized residual
/// at its achieved value or solver tolerance, whichever is larger, plus roundoff.
/// Fixed frames remain exact, including unresolved requests; pinned poses outside
/// the requested joint limits are rejected. Default active joints exclude roots
/// and end sites. Local translations, scales, events, and morph tracks are fixed.
///
/// Requires >=3 frames. Finite signed and zero scale channels stay fixed at each
/// sample. Interframe rotations use the shortest
/// branch (<pi); no unique recovery of faster spins. This is a native discrete
/// trajectory optimizer, not the published hand-retargeting spline algorithm.
template <class S>
TemporalResultT<S> refine_temporal(const SampledMotionT<S> &motion,
                                   const FrameConstraintsT<S> &constraints = {},
                                   const TemporalOptions &options = {});
template <class S> struct SurfaceContactScheduleT {
  std::vector<SurfaceLandmarkT<S>> landmarks;
  std::vector<SurfaceContactT<S>> contacts;   // correspondence indexes landmarks.
  std::vector<SurfaceObstacleT<S>> obstacles; // correspondence indexes landmarks.
};
/// Compile per-frame contact/clearance goals, including morph-dependent skin
/// points. Fade goals are anchored to this input motion, not repeatedly recomputed
/// from intermediate solved poses. Every contact interval must lie in the clip.
template <class S>
FrameConstraintsT<S> surface_constraints(const CharacterT<S> &character,
                                         const SampledMotionT<S> &motion,
                                         const SurfaceContactScheduleT<S> &schedule);
/// Couples the above surface goals across time and reports requested/effective
/// contact errors and object-relative speed from the final motion. Existing
/// retargeting results can be passed directly as the input motion.
template <class S>
TemporalResultT<S> refine_surface_contacts(const CharacterT<S> &character,
                                           const SampledMotionT<S> &motion,
                                           const SurfaceContactScheduleT<S> &schedule,
                                           const TemporalOptions &options = {});
using FrameConstraints = FrameConstraintsT<double>;
using SurfaceContactSchedule = SurfaceContactScheduleT<double>;
using TemporalResult = TemporalResultT<double>;
} // namespace anima
