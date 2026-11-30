// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "contact_schedule.h"
#include "priority_ik.h"

namespace anima {
template <class S> struct SpliceOptionsT {
  std::vector<S> mask;      // Required per-joint rotation mask, in [0,1].
  std::vector<S> influence; // Empty means 1; otherwise one [0,1] value per frame.
  int root = 0;             // Must be top-level; defines donor-to-base spatial correspondence.
  std::vector<int> preserve_joints; // Base world positions and, optionally, orientations.
  std::vector<int> action_joints; // Goals from unmasked pose interpolation in the base root frame.
  bool preserve_orientations = true, action_orientations = true;
  bool preserve_posture = true; // Lowest-priority preference for the masked overlay.
  EventPolicy events = EventPolicy::First;
  PriorityIKOptions ik;
};
template <class S> struct SpliceFrameReportT {
  std::size_t frame = 0;
  SolverStatus status = SolverStatus::Converged;
  std::vector<IKPriorityReportT<S>> levels;
  int contact_level = -1, support_level = -1, action_level = -1, posture_level = -1;
  std::vector<ContactConflict> contact_conflicts;
};
template <class S> struct SpliceResultT {
  SampledMotionT<S> overlay; // Masked rotations before constraint correction.
  SampledMotionT<S> motion;
  std::vector<SpliceFrameReportT<S>> reports;
  std::vector<ContactDiagnosticT<S>> contacts;
};
/// Requires compatible skeletons and identical sample grids; timing registration
/// and retargeting are explicit preceding operations. Every top-level transform,
/// all local translations/scales, and morph weights come from base. Other local
/// rotations use shortest-arc masked SLERP. Event selection is explicit.
/// Action goals use FK of unmasked pose interpolation after root alignment;
/// influence interpolates translations and local rotations before taking FK.
///
/// Goals are solved in this order: supplied contact schedule, preserved base
/// joints, root-aligned action joints, overlay posture. Every root is excluded
/// from correction. Schedules must cover the same timeline. Schedule and IK
/// limits must not specify the same joint; contradictory requests remain visible
/// in reports. Correction is per frame, not a dynamics or temporal optimizer.
/// This composable workflow is not a reproduction of the 2006 splicing methods.
template <class S>
SpliceResultT<S> splice_motion(const SampledMotionT<S> &base, const SampledMotionT<S> &action,
                               const SpliceOptionsT<S> &options,
                               const ContactScheduleT<S> *contacts = nullptr);
using SpliceOptions = SpliceOptionsT<double>;
using SpliceResult = SpliceResultT<double>;
} // namespace anima
