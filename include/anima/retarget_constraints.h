// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "contact_schedule.h"
#include "retarget.h"
namespace anima {
struct RetargetChain {
  std::string name;                // Caller-defined semantic role, unique within the mapping.
  std::vector<int> source, target; // Consecutive root-to-tip joint indices.
  double position_scale = 0;       // Zero uses target/source rest chain length.
  bool match_orientation = true;
};
struct MappingReport {
  std::vector<int> unmapped_source_joints, unmapped_target_joints;
  std::vector<std::string> unsupported;
  bool valid() const { return unsupported.empty(); }
};
template <class S>
MappingReport inspect_mapping(const SkeletonT<S> &source, const SkeletonT<S> &target,
                              const SkeletonMap &map,
                              const std::vector<RetargetChain> &chains = {});
/// Equal-size chains map each joint; unequal chains map endpoints only. Explicit
/// conflicts with the supplied base map are rejected, not overwritten.
template <class S>
SkeletonMap map_chains(const SkeletonT<S> &source, const SkeletonT<S> &target,
                       const std::vector<RetargetChain> &chains, const SkeletonMap &base = {});
/// Median target/source rest arc-length ratio of the supplied chains. This is an
/// explicit scale suggestion, not inferred anatomical semantics.
template <class S>
double chain_scale(const SkeletonT<S> &source, const SkeletonT<S> &target,
                   const std::vector<RetargetChain> &chains);
template <class S> struct RetargetPoseResultT {
  PoseT<S> pose;
  MappingReport mapping;
  SolverStatus status = SolverStatus::Converged;
  std::vector<IKTargetT<S>> targets;
  std::vector<S> position_residuals, orientation_residuals, limit_residuals;
  Vec3<S> translation_adjustment = Vec3<S>::Zero(); // Sum of explicit world-space adjustments.
};
template <class S>
RetargetPoseResultT<S> retarget_pose(const PoseT<S> &source,
                                     std::shared_ptr<const SkeletonT<S>> target,
                                     const SkeletonMap &map, const RetargetOptions &options = {});
enum class RetargetTargetPolicy { OverrideEndEffector, Combine };
struct ConstrainedRetargetOptions {
  RetargetOptions transfer;
  std::vector<RetargetChain> chains;
  IKOptions solver; // DLS required for simultaneous endpoint/contact targets.
  RetargetTargetPolicy target_policy = RetargetTargetPolicy::OverrideEndEffector;
  int translation_joint = -1;  // Optional root/pelvis translation DOF; -1 disables.
  double max_translation = .1; // Norm bound on cumulative explicit world adjustment.
  int translation_iterations = 4;
};
/// Endpoint goals use target rest offsets plus scaled/aligned source displacement
/// relative to each chain's source rest offset. Rest poses remain the reference;
/// arbitrary differing rest axes/topologies do not imply equivalent semantics.
/// Extra targets are already in the target world frame, e.g., contact_targets().
/// OverrideEndEffector replaces only matching position/orientation components
/// of chain goals; Combine retains both requests and reports their residuals.
template <class S>
RetargetPoseResultT<S>
retarget_pose_constrained(const PoseT<S> &source, std::shared_ptr<const SkeletonT<S>> target,
                          const SkeletonMap &map, const ConstrainedRetargetOptions &options,
                          const std::vector<IKTargetT<S>> &extra_targets = {},
                          IKStateT<S> *state = nullptr);
template <class S> struct RetargetFrameReportT {
  std::size_t frame = 0;
  SolverStatus status = SolverStatus::Converged;
  std::vector<IKTargetT<S>> targets;
  std::vector<S> position_residuals, orientation_residuals, limit_residuals;
  Vec3<S> translation_adjustment = Vec3<S>::Zero();
  std::vector<ContactConflict> contact_conflicts;
};
template <class S> struct ConstrainedRetargetResultT {
  SampledMotionT<S> motion;
  MappingReport mapping;
  std::vector<RetargetFrameReportT<S>> reports;
  std::vector<ContactDiagnosticT<S>> contact_diagnostics;
};
template <class S>
ConstrainedRetargetResultT<S>
retarget_constrained(const SampledMotionT<S> &source, std::shared_ptr<const SkeletonT<S>> target,
                     const SkeletonMap &map, const ConstrainedRetargetOptions &options,
                     const ContactScheduleT<S> *contacts = nullptr);
template <class S> struct RetargetContactsT {
  ContactTrackT<S> contacts;
  std::vector<std::size_t> unmapped; // Indices into source.contacts.
};
/// Maps specified observed anchors with explicit source/target motion roots,
/// root_scale, world alignment, and rest-axis correction. Classification is
/// marked invalid after transfer; call contact_schedule() to request preservation.
template <class S>
RetargetContactsT<S> retarget_contacts(const ContactTrackT<S> &source,
                                       std::shared_ptr<const SkeletonT<S>> target,
                                       const SkeletonMap &map, const RetargetOptions &options);
} // namespace anima
