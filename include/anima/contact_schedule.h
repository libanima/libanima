// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "contacts.h"
#include "rigid.h"
namespace anima {
/// Rigid world reference frame: linear translation and shortest-arc SLERP.
/// A single key is constant for all times; multiple keys clamp outside their span.
template <class S> struct ReferenceFrameT {
  std::vector<double> times{0};
  std::vector<TransformT<S>> transforms{TransformT<S>{}};
};
template <class S> void validate(const ReferenceFrameT<S> &frame);
template <class S> TransformT<S> sample(const ReferenceFrameT<S> &frame, double time);
/// FadeInside preserves the original soft-contact behavior. PreserveContact places
/// quintic approach/release ramps outside [begin,end] and holds the requested
/// attachment throughout that interval. Ramps are clipped by the motion domain.
enum class ContactTransition { FadeInside, PreserveContact };
template <class S> struct AttachmentT {
  double begin = 0, end = 0, fade_in = 0, fade_out = 0;
  IKTargetT<S> local_target; // Position/orientation relative to the reference frame.
  ReferenceFrameT<S> reference;
  ContactTransition transition = ContactTransition::FadeInside;
};
/// Activation weight, including the selected transition support.
template <class S> double contact_strength(const AttachmentT<S> &attachment, double time);
template <class S> struct ContactScheduleT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  double start = 0, end = 0;
  std::vector<AttachmentT<S>> attachments;
  std::vector<JointLimit> limits;
};
template <class S> void validate(const ContactScheduleT<S> &schedule);
template <class S> ContactScheduleT<S> contact_schedule(const ConstraintSetT<S> &constraints);
template <class S> ContactScheduleT<S> contact_schedule(const ContactTrackT<S> &contacts);
/// Uniform retiming about schedule.start, including fades and moving reference keys.
template <class S> ContactScheduleT<S> retime(const ContactScheduleT<S> &schedule, double speed);
struct ContactConflict {
  std::size_t first = 0, second = 0; // Indices into schedule.attachments.
  int joint = -1;
  double position_error = 0, orientation_error = 0;
};
template <class S> struct ContactTargetsT {
  std::vector<IKTargetT<S>> requested, effective;
  std::vector<std::size_t> indices;
  std::vector<double> strengths;
  std::vector<ContactConflict> conflicts;
};
enum class ContactConflictPolicy { Reject, KeepFirst, KeepLast };
template <class S> struct ContactTargetSelectionT {
  std::vector<IKTargetT<S>> targets;
  std::vector<std::size_t> retained_attachments, omitted_attachments;
  std::vector<ContactConflict> conflicts;
  bool accepted = true;
};
/// Explicit recovery from reported same-joint conflicts. Reject returns no
/// targets when conflicts exist. KeepFirst/KeepLast greedily retain compatible
/// requests in attachment order and list every omitted request. Inputs and the
/// schedule are unchanged. This does not establish geometric feasibility;
/// inspect the subsequent solver residuals for reach/limit/contact conflicts.
template <class S>
ContactTargetSelectionT<S>
resolve_contact_conflicts(const ContactTargetsT<S> &targets,
                          ContactConflictPolicy policy = ContactConflictPolicy::Reject);
/// Positions use affine forward kinematics; orientations use forward_rotations(),
/// the product of local rotation channels, also with signed or singular scales.
/// The reference frames remain rigid. Numerical IK retains the supplied scales;
/// explicit analytic solver choices retain their own scale requirements.
/// Transitions interpolate from the input pose toward
/// requested targets; PreserveContact keeps the target exact throughout contact.
/// Changing only IK weights would not soften an isolated target. Zero-strength targets omitted.
/// Conflicts identify disagreeing effective targets on the same joint, not all
/// possible geometric incompatibilities. Residuals identify unresolved requests.
template <class S>
ContactTargetsT<S> contact_targets(const PoseT<S> &pose, const ContactScheduleT<S> &schedule,
                                   double time, double position_tolerance = 1e-4,
                                   double orientation_tolerance = 1e-4);
template <class S> struct ContactDiagnosticT {
  std::size_t frame = 0, attachment = 0;
  double strength = 0;
  S position_error = 0, orientation_error = 0;
  S sliding_speed = 0, angular_speed = 0; // In the moving reference frame, per second.
  bool velocity_valid = false;            // First active sample has no backward difference.
  bool in_contact = false;                // Time is in the declared [begin,end] interval.
};
/// Evaluate the overlapping time domain; frame indexes remain relative to motion.
/// This also supports short transition windows within a longer contact schedule.
template <class S>
std::vector<ContactDiagnosticT<S>> contact_diagnostics(const SampledMotionT<S> &motion,
                                                       const ContactScheduleT<S> &schedule);
template <class S> struct ScheduledFrameReportT {
  std::size_t frame = 0;
  ContactTargetsT<S> targets;
  SolverStatus status = SolverStatus::Converged;
  std::vector<S> position_residuals, orientation_residuals, limit_residuals; // Effective targets.
};
template <class S> struct ScheduledCorrectionT {
  SampledMotionT<S> motion;
  std::vector<ScheduledFrameReportT<S>> reports;
  std::vector<ContactDiagnosticT<S>> diagnostics; // Requested targets, including fades.
};
template <class S>
ScheduledCorrectionT<S> correct_contacts(const SampledMotionT<S> &motion,
                                         const ContactScheduleT<S> &schedule,
                                         const IKOptions &options = {});
using ReferenceFrame = ReferenceFrameT<double>;
using Attachment = AttachmentT<double>;
using ContactSchedule = ContactScheduleT<double>;
} // namespace anima
