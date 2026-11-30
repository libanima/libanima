// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/kinematics.h>
#include <anima/clip.h>
#include <array>
#include <algorithm>

namespace examples {
struct RunningPostureRig {
  int root = -1, torso = -1;
  std::array<std::array<int, 3>, 2> arms{{{-1, -1, -1}, {-1, -1, -1}}}; // Shoulder, elbow, wrist.
  std::vector<int> protected_joints;     // Leg roots must remain outside the torso subtree.
};
struct RunningPostureOptions {
  Eigen::Vector3d forward = Eigen::Vector3d::UnitZ(), up = Eigen::Vector3d::UnitY();
  double torso_lean = .17453292519943295; // 10 degrees about the torso pivot.
  double arm_swing_scale = .65;
  double elbow_flexion = 1.4835298641951802; // 85 degrees, with source variation below.
  double elbow_variation = .3;
  double minimum_arm_clearance_angle = .14;
};

// Explicit artistic editing after retargeting. These settings are a running
// posture preset, not inferred anatomy or a claim of physical balance. Angles
// and swing scale are editable. Directions follow the motion root's yaw;
// joint-local axes come from the rig geometry rather than joint naming/signs.
inline anima::SampledMotion edit_running_posture(
    const anima::SampledMotion &motion, const RunningPostureRig &rig,
    const RunningPostureOptions &options = {}) {
  using namespace anima;
  validate(motion);
  const auto &joints = motion.skeleton->joints();
  auto valid = [&](int j) { return j >= 0 && j < int(joints.size()); };
  auto below = [&](int j, int ancestor) {
    while (j >= 0 && j != ancestor) j = joints[j].parent;
    return j == ancestor;
  };
  if (motion.frames() == 0 || !valid(rig.root) || !valid(rig.torso) ||
      rig.root == rig.torso || !below(rig.torso, rig.root) ||
      !options.up.allFinite() || !options.forward.allFinite() ||
      options.up.norm() < 1e-8 || options.forward.norm() < 1e-8 ||
      !std::isfinite(options.torso_lean) || std::abs(options.torso_lean) > .5 ||
      !std::isfinite(options.arm_swing_scale) || options.arm_swing_scale < 0 ||
      options.arm_swing_scale > 1 || !std::isfinite(options.elbow_flexion) ||
      options.elbow_flexion < .5 || options.elbow_flexion > 2 ||
      !std::isfinite(options.elbow_variation) || options.elbow_variation < 0 ||
      options.elbow_variation > 1 || !std::isfinite(options.minimum_arm_clearance_angle) ||
      options.minimum_arm_clearance_angle < 0 || options.minimum_arm_clearance_angle > .5)
    throw std::invalid_argument("Running posture needs a valid torso, heading, and bounded angles");
  for (const auto &arm : rig.arms)
    if (!valid(arm[0]) || !valid(arm[1]) || !valid(arm[2]) ||
        joints[arm[1]].parent != arm[0] || joints[arm[2]].parent != arm[1] ||
        !below(arm[0], rig.torso))
      throw std::invalid_argument("Running posture needs two consecutive arm chains below the torso");
  if (rig.arms[0][0] == rig.arms[1][0])
    throw std::invalid_argument("Running posture needs distinct arms");
  for (int joint : rig.protected_joints)
    if (!valid(joint) || below(joint, rig.torso))
      throw std::invalid_argument("Running posture torso must not move a protected leg branch");
  for (const auto &local : motion.local)
    if (!local.scale.isApprox(Eigen::Vector3d::Ones(), 1e-6))
      throw std::invalid_argument("Running posture needs unit pose scales");
  const Eigen::Vector3d up = options.up.normalized();
  Eigen::Vector3d forward = options.forward - up.dot(options.forward)*up;
  if (forward.norm() < 1e-8)
    throw std::invalid_argument("Running posture heading must differ from the up axis");
  forward.normalize();
  const auto first = sample(motion, motion.start);
  const Eigen::Vector3d local_forward = forward_rotations(first)[rig.root].conjugate()*forward;
  auto result = motion;
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    auto pose = sample(motion, motion.start + f*motion.interval);
    const auto original = joint_positions(pose);
    forward = forward_rotations(pose)[rig.root]*local_forward;
    forward -= up.dot(forward)*up;
    if (forward.norm() < 1e-8)
      throw std::invalid_argument("Running posture root has no horizontal heading");
    forward.normalize();
    const Eigen::Vector3d right = up.cross(forward).normalized();
    auto rotate_world = [&](int joint, const Eigen::Quaterniond &delta) {
      const auto rotations = forward_rotations(pose);
      const int parent = joints[joint].parent;
      const Eigen::Quaterniond parent_rotation = parent < 0
          ? Eigen::Quaterniond::Identity() : rotations[parent];
      pose.local[joint].rotation = (parent_rotation.conjugate()*delta*rotations[joint]).normalized();
    };
    rotate_world(rig.torso, Eigen::Quaterniond(Eigen::AngleAxisd(options.torso_lean, right)));
    for (const auto &arm : rig.arms) {
      const Eigen::Vector3d old_upper = original[arm[1]] - original[arm[0]];
      const Eigen::Vector3d old_lower = original[arm[2]] - original[arm[1]];
      if (old_upper.norm() < 1e-8 || old_lower.norm() < 1e-8)
        throw std::invalid_argument("Running posture needs nonzero arm segments");
      const double side = (original[arm[0]]-original[rig.root]).dot(right) >= 0 ? 1 : -1;
      const double swing = options.arm_swing_scale*std::atan2(old_upper.dot(forward), -old_upper.dot(up));
      const double spread = std::max(options.minimum_arm_clearance_angle,
          std::asin(std::clamp(side*old_upper.normalized().dot(right), 0., .3)));
      const Eigen::Vector3d upper = std::cos(spread)*(-std::cos(swing)*up + std::sin(swing)*forward)
                                   + side*std::sin(spread)*right;
      auto positions = joint_positions(pose);
      rotate_world(arm[0], Eigen::Quaterniond::FromTwoVectors(positions[arm[1]]-positions[arm[0]], upper));
      const double original_flexion = std::acos(std::clamp(old_upper.normalized().dot(old_lower.normalized()), -1., 1.));
      const double flexion = std::clamp(options.elbow_flexion + options.elbow_variation*(original_flexion-.4363323129985824), .5, 2.);
      Eigen::Vector3d bend_axis = upper.cross(forward);
      if (bend_axis.norm() < 1e-8)
        throw std::invalid_argument("Running posture arm is parallel to its forward bend direction");
      bend_axis.normalize();
      const Eigen::Vector3d lower = Eigen::AngleAxisd(flexion, bend_axis)*upper;
      positions = joint_positions(pose);
      rotate_world(arm[1], Eigen::Quaterniond::FromTwoVectors(positions[arm[2]]-positions[arm[1]], lower));
    }
    std::copy(pose.local.begin(), pose.local.end(), result.frame(f).begin());
  }
  return result;
}
} // namespace examples
