// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <Eigen/SVD>
#include <algorithm>
#include <anima/character_setup.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <cmath>
namespace anima {
namespace {
void check_options(const CharacterPreparationOptions &o) {
  if (!std::isfinite(o.minimum_scale) || o.minimum_scale <= 0 ||
      !std::isfinite(o.maximum_condition) || o.maximum_condition < 1 ||
      !std::isfinite(o.position_tolerance) || o.position_tolerance <= 0 ||
      !std::isfinite(o.direction_tolerance) || o.direction_tolerance <= 0)
    throw std::invalid_argument("Invalid character preparation options");
}
bool errors(const CharacterInspection &r) {
  return std::any_of(r.issues.begin(), r.issues.end(),
                     [](const auto &i) { return i.severity == CharacterIssueSeverity::Error; });
}
template <class S>
CharacterInspection inspect(const CharacterT<S> &c, const CharacterPreparationOptions &o,
                            std::vector<Mat4<S>> &globals, std::vector<Mat4<S>> &rigid) {
  check_options(o);
  CharacterInspection out;
  auto issue = [&](CharacterIssueSeverity severity, CharacterIssueCode code,
                   const std::string &message, int joint = -1, int mesh = -1, int clip = -1) {
    out.issues.push_back({severity, code, joint, mesh, clip, message});
  };
  using Severity = CharacterIssueSeverity;
  using Code = CharacterIssueCode;
  out.clips = c.clips.size();
  if (!c.skeleton) {
    issue(Severity::Error, Code::MissingSkeleton,
          "Import a character with a valid skeleton first.");
    return out;
  }
  out.joints = c.skeleton->size();
  out.rigid_rest = true;
  const auto rest = rest_pose(c.skeleton);
  globals = forward_kinematics(rest);
  rigid.resize(globals.size());
  for (int j : c.skeleton->traversal()) {
    const auto &node = c.skeleton->joints()[j];
    const auto name = "Joint '" + node.name + "': ";
    if (node.parent < 0)
      out.roots.push_back(j);
    else if (node.rest.translation.norm() <= S(o.minimum_scale))
      issue(Severity::Information, Code::ZeroLengthLink,
            name + "coincident parent/child; do not select this link as an IK limb segment.", j);
    if (!node.rest.scale.isApprox(Vec3<S>::Ones(), S(1e-6))) {
      out.scaled_joints.push_back(j);
      out.rigid_rest = false;
      issue(Severity::Information, Code::ScaledJoint,
            name + "nonunit rest scale; prepare the target before using rigid retargeting/IK.", j);
    }
    if (!globals[j].allFinite()) {
      issue(Severity::Error, Code::NonfiniteRestTransform,
            name + "rest hierarchy overflows; correct source transforms or units before import.",
            j);
      continue;
    }
    // Double-precision analysis avoids determinant underflow on small float unit scales.
    const Eigen::Matrix3d a = globals[j].template block<3, 3>(0, 0).template cast<double>();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(a, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const double small = svd.singularValues().minCoeff(), large = svd.singularValues().maxCoeff();
    if (small <= o.minimum_scale) {
      issue(Severity::Error, Code::SingularRestTransform,
            name + "rest scale is zero or below minimum_scale; repair it in the source asset.", j);
      continue;
    }
    if (large / small > o.maximum_condition) {
      issue(Severity::Error, Code::IllConditionedRestTransform,
            name + "rest transform exceeds maximum_condition; inspect extreme anisotropic scale.",
            j);
      continue;
    }
    const Eigen::Matrix3d rotation = svd.matrixU() * svd.matrixV().transpose();
    if (rotation.determinant() < 0) {
      issue(Severity::Error, Code::ReflectedRestTransform,
            name +
                "reflected rest frame; correct the mirrored rig and binding in the source asset.",
            j);
      continue;
    }
    const Eigen::Matrix3d stretch = rotation.transpose() * a;
    if ((stretch - stretch.diagonal().asDiagonal().toDenseMatrix()).norm() > 1e-6 * stretch.norm())
      issue(Severity::Warning, Code::ShearedRestTransform,
            name +
                "rest-world shear will be absorbed into the binding; review the polar joint axes.",
            j);
    rigid[j] = Mat4<S>::Identity();
    rigid[j].template block<3, 3>(0, 0) = rotation.template cast<S>();
    rigid[j].template block<3, 1>(0, 3) = globals[j].template block<3, 1>(0, 3);
  }
  if (out.roots.size() > 1)
    issue(Severity::Warning, Code::MultipleRoots,
          "Multiple top-level nodes are retained. Select the motion root explicitly; foot cleanup "
          "requires one root.");
  const bool world_valid = !errors(out);
  for (std::size_t m = 0; m < c.meshes.size(); ++m) {
    c.meshes[m].joint_nodes.empty() ? ++out.rigid_meshes : ++out.skinned_meshes;
    try {
      validate(c.meshes[m], *c.skeleton);
    } catch (const std::exception &e) {
      issue(Severity::Error, Code::InvalidMesh, e.what(), -1, int(m));
      continue;
    }
    // Deformation also checks blended inverse-transpose and tangent frames.
    if (world_valid)
      try {
        (void)deform_mesh(c.meshes[m], rest);
      } catch (const std::exception &e) {
        issue(Severity::Error, Code::InvalidRestSurface, e.what(), -1, int(m));
      }
  }
  if (!out.skinned_meshes)
    issue(Severity::Warning, Code::NoSkin,
          "No skin bindings supplied. Skeletons and rigid attachments can be prepared, but this "
          "does not create deforming weights.");
  for (std::size_t k = 0; k < c.clips.size(); ++k) {
    try {
      validate(c.clips[k]);
      if (!compatible(*c.clips[k].skeleton, *c.skeleton))
        throw std::invalid_argument("Clip skeleton differs from the character skeleton.");
    } catch (const std::exception &e) {
      issue(Severity::Error, Code::InvalidClip, e.what(), -1, -1, int(k));
      continue;
    }
    if (std::any_of(c.clips[k].channels.begin(), c.clips[k].channels.end(),
                    [](const auto &ch) { return ch.property == ChannelProperty::Scale; }))
      issue(Severity::Information, Code::ScaleChannels,
            "Clip contains scale channels; target preparation does not convert its animation.", -1,
            -1, int(k));
  }
  if (!c.clips.empty())
    issue(Severity::Information, Code::ExistingClips,
          "Existing clips are retained separately in original_clips on the input skeleton. "
          "Retarget new motion onto the prepared character.");
  for (const auto &warning : c.warnings)
    issue(Severity::Warning, Code::ImportWarning, warning);
  out.can_prepare_target = !errors(out);
  return out;
}
template <class S> S maximum_rows(const Matrix<S> &a, const Matrix<S> &b) {
  return a.rows() ? S((a - b).rowwise().norm().maxCoeff()) : S(0);
}
} // namespace
template <class S>
CharacterInspection inspect_character(const CharacterT<S> &c,
                                      const CharacterPreparationOptions &o) {
  std::vector<Mat4<S>> globals, rigid;
  return inspect(c, o, globals, rigid);
}
template <class S>
PreparedRetargetTargetT<S> prepare_retarget_target(const CharacterT<S> &c,
                                                   const CharacterPreparationOptions &o) {
  PreparedRetargetTargetT<S> out;
  std::vector<Mat4<S>> globals, rigid;
  out.inspection = inspect(c, o, globals, rigid);
  for (const auto &issue : out.inspection.issues)
    if (issue.severity == CharacterIssueSeverity::Error)
      throw std::invalid_argument("Cannot prepare retarget target: " + issue.message);
  out.character = c;
  out.original_clips = c.clips;
  out.character.clips.clear();
  auto joints = c.skeleton->joints();
  for (int j : c.skeleton->traversal()) {
    const int parent = joints[j].parent;
    const Quat<S> world(rigid[j].template block<3, 3>(0, 0));
    const Quat<S> parent_rotation =
        parent < 0 ? Quat<S>::Identity() : Quat<S>(rigid[parent].template block<3, 3>(0, 0));
    const Vec3<S> position = rigid[j].template block<3, 1>(0, 3);
    joints[j].rest.translation =
        parent < 0 ? position
                   : Vec3<S>(parent_rotation.conjugate() *
                             Vec3<S>(position - rigid[parent].template block<3, 1>(0, 3)));
    joints[j].rest.rotation = normalized(Quat<S>(parent_rotation.conjugate() * world));
    joints[j].rest.scale.setOnes();
  }
  out.character.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  // Use reconstructed globals, including float rounding, in the compensation.
  const auto prepared = rest_pose(out.character.skeleton);
  const auto new_globals = forward_kinematics(prepared);
  std::vector<Mat4<S>> compensation;
  for (std::size_t j = 0; j < globals.size(); ++j) {
    compensation.push_back(Mat4<S>(new_globals[j].inverse() * globals[j]));
    out.max_joint_position_error = std::max(
        out.max_joint_position_error,
        S((new_globals[j].template block<3, 1>(0, 3) - globals[j].template block<3, 1>(0, 3))
              .norm()));
  }
  for (std::size_t m = 0; m < out.character.meshes.size(); ++m) {
    auto &mesh = out.character.meshes[m];
    if (mesh.joint_nodes.empty()) {
      mesh.joint_nodes = {mesh.mesh_node};
      mesh.inverse_bind = {compensation[mesh.mesh_node]};
      mesh.weights =
          Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(mesh.positions.rows(), 1);
      out.rigid_meshes_bound.push_back(int(m));
    } else
      for (std::size_t k = 0; k < mesh.joint_nodes.size(); ++k)
        mesh.inverse_bind[k] = compensation[mesh.joint_nodes[k]] * mesh.inverse_bind[k];
    const auto before = deform_mesh(c.meshes[m], rest_pose(c.skeleton));
    const auto after = deform_mesh(mesh, prepared);
    out.max_vertex_position_error =
        std::max(out.max_vertex_position_error, maximum_rows(before.positions, after.positions));
    out.max_normal_error =
        std::max(out.max_normal_error, maximum_rows(before.normals, after.normals));
    out.max_tangent_error =
        std::max(out.max_tangent_error, maximum_rows(before.tangents, after.tangents));
  }
  if (out.max_joint_position_error > S(o.position_tolerance) ||
      out.max_vertex_position_error > S(o.position_tolerance) ||
      out.max_normal_error > S(o.direction_tolerance) ||
      out.max_tangent_error > S(o.direction_tolerance))
    throw std::runtime_error("Character preparation exceeded rest-preservation tolerances; inspect "
                             "input conditioning and units.");
  validate(out.character);
  return out;
}
#define I(S)                                                                                       \
  template CharacterInspection inspect_character(const CharacterT<S> &,                            \
                                                 const CharacterPreparationOptions &);             \
  template PreparedRetargetTargetT<S> prepare_retarget_target(                                     \
      const CharacterT<S> &, const CharacterPreparationOptions &);
I(float) I(double)
#undef I
} // namespace anima
