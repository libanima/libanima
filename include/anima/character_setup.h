// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "character.h"
namespace anima {
enum class CharacterIssueSeverity { Information, Warning, Error };
enum class CharacterIssueCode {
  MissingSkeleton,
  InvalidMesh,
  InvalidClip,
  InvalidRestSurface,
  NonfiniteRestTransform,
  SingularRestTransform,
  ReflectedRestTransform,
  IllConditionedRestTransform,
  ScaledJoint,
  ShearedRestTransform,
  MultipleRoots,
  ZeroLengthLink,
  NoSkin,
  ExistingClips,
  ScaleChannels,
  ImportWarning
};
struct CharacterIssue {
  CharacterIssueSeverity severity = CharacterIssueSeverity::Information;
  CharacterIssueCode code = CharacterIssueCode::ImportWarning;
  int joint = -1, mesh = -1, clip = -1; // -1 means the diagnostic is not item-specific.
  std::string message;
};
struct CharacterPreparationOptions {
  double minimum_scale = 1e-8, maximum_condition = 1e6;
  double position_tolerance = 1e-5;  // Metres, maximum rest-joint/vertex change.
  double direction_tolerance = 1e-4; // Maximum normal/tangent-vector change.
};
struct CharacterInspection {
  std::size_t joints = 0, skinned_meshes = 0, rigid_meshes = 0, clips = 0;
  std::vector<int> roots, scaled_joints;
  std::vector<CharacterIssue> issues;
  bool rigid_rest = false; // Local scales satisfy the rigid solvers' unit-scale requirement.
  bool can_prepare_target =
      false; // Structural/rest-surface checks passed, not a motion-quality claim.
};
/// Inspect an already imported character without changing it. Invalid character
/// data produces item-specific issues; invalid options throw. Positive, invertible
/// rest scale/shear can be absorbed into skin bindings. Reflections, singular or
/// ill-conditioned transforms, and invalid rest deformation are reported as errors.
/// Does not infer anatomical roles, physical units, up/forward axes, or a root role.
/// Import adapters and caller-specified conventions establish the coordinate frame.
template <class S>
CharacterInspection inspect_character(const CharacterT<S> &character,
                                      const CharacterPreparationOptions &options = {});
template <class S> struct PreparedRetargetTargetT {
  CharacterT<S> character; // Unit local scales, original hierarchy, no animation clips.
  std::vector<MotionClipT<S>> original_clips; // Unchanged; still use the INPUT skeleton.
  CharacterInspection inspection;
  std::vector<int> rigid_meshes_bound; // Former rigid attachments converted to one-joint skins.
  S max_joint_position_error = 0, max_vertex_position_error = 0;
  S max_normal_error = 0, max_tangent_error = 0;
};
/// Prepare a static target for retarget()/IK, retaining the input unchanged.
/// Uses each rest-world matrix's proper polar rotation and original position;
/// new local transforms have unit scale. Inverse binds compensate the change,
/// preserving rest LBS deformation, including morphs and normal/tangent frames.
/// Rigid attached meshes receive a one-joint binding with the same compensation.
/// Mesh coordinates, topology, weights of existing skins, materials, and indices
/// stay intact. This is NOT automatic rigging or a conversion of animated scales.
/// Existing clips are returned separately on their original skeleton; attach newly
/// retargeted motion to result.character. Unit joints do not guarantee rigid skin
/// matrices for dual-quaternion skinning. LBS remains the appropriate default.
/// Throws on inspection errors or if measured rest-preservation errors exceed the
/// supplied tolerances. Position checks use metres already established at import.
template <class S>
PreparedRetargetTargetT<S> prepare_retarget_target(const CharacterT<S> &character,
                                                   const CharacterPreparationOptions &options = {});
using PreparedRetargetTarget = PreparedRetargetTargetT<double>;
using PreparedRetargetTargetf = PreparedRetargetTargetT<float>;
} // namespace anima
