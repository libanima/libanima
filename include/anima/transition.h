// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "contact_schedule.h"
#include "footskate.h"
#include "motion_clearance.h"
#include "whole_body.h"

namespace anima {
template <class S> struct TransitionConstraintsT {
  std::optional<ContactScheduleT<S>> contacts;
  std::vector<PointSeparationT<S>> clearances;
  FrameConstraintsT<S> frames; // Optional additional priorities for each sample.
  // Optional deterministic constraints evaluated at every grid time, including
  // inserted samples. Existing frames are retained at their original times.
  std::function<std::vector<IKPriorityT<S>>(double)> at_time;
};
struct TransitionRefinementOptions {
  WholeBodyTemporalOptions temporal = [] {
    WholeBodyTemporalOptions o;
    o.acceleration_weight = .0001;
    o.world_acceleration_weight = .001;
    o.solver.position_tolerance = 1e-5;
    return o;
  }();
  bool preserve_root_motion = true;
  // Two boundary samples preserve the incoming/outgoing finite-difference
  // velocity as well as the boundary poses. Include surrounding source samples.
  std::size_t boundary_frames = 2;
  bool check_intervals = true;
  MotionClearanceOptions clearance = [] {
    MotionClearanceOptions o;
    o.tolerance = 1e-4;
    return o;
  }();
  int max_refinements = 4;
  std::size_t max_frames = 4097;
};
template <class S> struct TransitionRefinementT {
  WholeBodyTemporalResultT<S> trajectory;
  std::vector<ContactDiagnosticT<S>> contacts;
  std::vector<std::vector<ContactConflict>> conflicts;
  MotionClearanceReportT<S> clearance;
  bool intervals_checked = false;
  int refinements = 0;
};
/// Heel/toe ground constraints from the automatic foot-landmark setup, or from
/// caller-edited landmarks. Ground is a Y-up plane in motion coordinates.
template <class S>
std::vector<PointSeparationT<S>> foot_clearances(const std::vector<FootLimbT<S>> &feet,
                                                 S ground_height = S(0));
/// Jointly refine world joint acceleration and pose deviation while protecting
/// held contacts and clearance. PreserveContact ramps are free to adjust their
/// approach/release trajectory; the declared contact interval remains a hard
/// target. FadeInside retains its explicitly faded per-frame targets.
/// Root motion and boundary samples are locked by default. Bone translations,
/// scale channels, events, and morph tracks retain the input values by default.
/// Contacts and extra priorities apply at stored samples. Clearance also checks
/// the interpolated intervals by default. Failed interval checks can trigger
/// midpoint insertion and another joint solve, within explicit budgets. The
/// returned grid can be finer; events, morphs, fixed times, and the original
/// boundary samples are retained. Inserted samples within the boundary intervals
/// may move, so instantaneous endpoint derivatives are not locked. Use at_time
/// for additional continuous schedules.
/// Inspect trajectory.constraints_satisfied and clearance.clear() separately;
/// exhausted bounds or invalid fixed poses must not be interpreted as clearance.
/// intervals_checked distinguishes a disabled interval check from an empty report.
template <class S>
TransitionRefinementT<S> refine_transition(const SampledMotionT<S> &motion,
                                           const TransitionConstraintsT<S> &constraints = {},
                                           const TransitionRefinementOptions &options = {});
using TransitionConstraints = TransitionConstraintsT<double>;
using TransitionRefinement = TransitionRefinementT<double>;
} // namespace anima
