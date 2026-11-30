// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "foot_landmarks.h"
#include "retarget_constraints.h"
namespace anima {
enum class MappingEvidence {
  Unmapped,
  ExactName,
  NormalizedName,
  Label,
  CommonRole,
  Manual,
  Ambiguous,
  NamedRole,
  RestGeometry
};
struct MappingOverride {
  int target = -1, source = -1;
}; // source -1 explicitly leaves a joint unmapped.
struct NamedJointRole {
  std::string joint, role; // Exact joint name; role omits the "role." label prefix.
};
struct MappingSuggestionOptions {
  bool normalize_names = true, common_roles = true;
  std::vector<MappingOverride> overrides;
  // Caller roles replace labels/aliases for the named joint without changing the rig.
  // An empty role disables role inference; exact/normalized name matching remains.
  // Names must identify one joint exactly and may appear only once per hint list.
  std::vector<NamedJointRole> source_roles, target_roles;
  bool rest_geometry = true; // Use mutually distinct rest branches below paired parents.
};
struct JointMappingSuggestion {
  MappingEvidence evidence = MappingEvidence::Unmapped;
  std::vector<int> candidates;
  std::string explanation;
};
struct MappingSuggestions {
  SkeletonMap map;
  std::vector<JointMappingSuggestion> joints; // Target order.
  std::vector<std::string> source_roles, target_roles;
  int source_root = -1, target_root = -1; // Suggestions only; -1 means unresolved.
};
/// Exact names, normalized namespaces/prefixes, matching role.* labels, then
/// conservative common humanoid aliases. Equal candidates and duplicate assignments
/// retain their candidate lists. Unnamed branches use rotation- and scale-invariant rest
/// geometry and ancestry. Indistinguishable branches remain available for manual pairing.
/// Explicit overrides take precedence, including -1 exclusions. Duplicate manual
/// source assignments throw. Unknown/nonhumanoid rigs retain ordinary name matching.
/// Named role hints are explicit semantics and work even when common_roles is false.
/// Conflicting nonempty roles exclude an inferred pair; explicit pair overrides win.
template <class S>
MappingSuggestions suggest_mapping(const SkeletonT<S> &source, const SkeletonT<S> &target,
                                   const MappingSuggestionOptions &options = {});
struct ReferenceCalibrationOptions {
  Eigen::Quaterniond world_alignment = Eigen::Quaterniond::Identity();
  std::vector<int> target_joints; // Empty selects every mapped joint.
  bool preserve_terminal_orientation = true;
};
enum class ReferenceEdgeStatus { BypassedAncestor, NoCompatibleAncestor };
struct ReferenceEdgeDiagnostic {
  int target_parent = -1, target_child = -1, source_parent = -1, source_child = -1;
  ReferenceEdgeStatus status = ReferenceEdgeStatus::NoCompatibleAncestor;
};
template <class S> struct ReferenceCalibrationT {
  PoseT<S> source;
  std::vector<int> adjusted, twist_unconstrained, skipped;
  std::vector<S> direction_residuals; // Radians, final residual per target edge below.
  std::vector<std::array<int, 2>> target_edges;
  // Candidate mapped edges bypassed during ancestry search, not fitted edges.
  // NoCompatibleAncestor follows exhausted mapped candidates; parent indices are -1.
  // A joint with no mapped target ancestors needs no edge and emits no diagnostic.
  std::vector<ReferenceEdgeDiagnostic> edge_diagnostics;
};
/// Align source reference bone directions to corresponding target reference
/// directions. Each mapped child uses the nearest mapped target ancestor whose
/// source counterpart is also its ancestor. Bypassed candidates are reported.
/// Uses shortest-arc rotation for a
/// single direction and proper least-squares rotation for branching directions
/// in source-parent coordinates. Affine parent transforms must be invertible.
/// Local translations/scales stay fixed; final world direction errors are reported.
/// Single/collinear directions cannot determine twist; those joints are reported.
/// Terminal rotation-channel world orientations can be retained.
/// This edits a separate reference pose, never source motion or a skin binding.
template <class S>
ReferenceCalibrationT<S> calibrate_reference(const PoseT<S> &source, const PoseT<S> &target,
                                             const SkeletonMap &map,
                                             const ReferenceCalibrationOptions &options = {});
template <class S> struct RetargetProfileT {
  PoseT<S> source_reference, target_reference;
  SkeletonMap map;
  RetargetOptions options;
  std::vector<FootLimbT<S>> feet; // Target ankle-local landmarks, editable after automatic setup.
  FootskateOptions cleanup;
};
/// Initialize references from rest poses. Roots, alignment, and scale remain
/// explicit in options; suggest_mapping() proposes roots without applying them.
template <class S>
RetargetProfileT<S> make_retarget_profile(std::shared_ptr<const SkeletonT<S>> source,
                                          std::shared_ptr<const SkeletonT<S>> target,
                                          const SkeletonMap &map,
                                          const RetargetOptions &options = {});
template <class S> void validate(const RetargetProfileT<S> &profile);
/// Reference rotations replace the baseline's rest rotations; output still uses
/// the original target skeleton and its unchanged skin bindings. Reference root
/// translations are allowed; nonroot translations must equal the original rest
/// translations. Morph references are excluded. Samples and input rigs are intact.
template <class S>
RetargetResultT<S> retarget(const SampledMotionT<S> &source, const RetargetProfileT<S> &profile);
/// Height/speed detection at the mean of explicit heel/toe points. Returns ankle
/// intervals on the original skeleton, with no invented orientation observation.
template <class S>
ContactTrackT<S> detect_foot_contacts(const SampledMotionT<S> &motion,
                                      const std::vector<FootLimbT<S>> &feet,
                                      const ContactDetectionOptions &options = {});
template <class S> struct RetargetPreviewT {
  SampledMotionT<S> baseline, motion;
  ContactTrackT<S> target_contacts;
  std::vector<FootPlantT<S>> plants;
  std::vector<FootskateFrameReportT<S>> reports;
  std::vector<std::size_t> unmapped_contacts;
  bool contacts_applied = false, satisfied = true;
};
/// Transfer first, then optionally preserve supplied source contact intervals on
/// configured target feet. Anchors are observed on the baseline, not copied across
/// coordinate frames. Returns both motions and explicit unsatisfied cleanup reports.
/// Does not automatically accept a failed correction or infer contact intervals.
template <class S>
RetargetPreviewT<S> preview_retarget(const SampledMotionT<S> &source,
                                     const RetargetProfileT<S> &profile,
                                     const ContactTrackT<S> *contacts = nullptr);
using RetargetProfile = RetargetProfileT<double>;
using RetargetProfilef = RetargetProfileT<float>;
using ReferenceCalibration = ReferenceCalibrationT<double>;
using RetargetPreview = RetargetPreviewT<double>;
} // namespace anima
