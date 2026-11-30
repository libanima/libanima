// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "workflow_common.h"
#include <anima/motion_fitting.h>

namespace examples {
// Original synthetic motion, retained only as observation source and reference
// for error measurement. The fitter starts from a repeated standing pose.
struct FittingScene {
  anima::SampledMotion truth, initial;
  anima::MotionObservations observations;
  anima::MotionFitOptions options;
};
inline FittingScene fitting_scene(bool corrupt = true) {
  using namespace anima;
  auto fixture = locomotion("humanoid", 0, 1, 15);
  auto neutral = workflows::standing(fixture);
  auto find = [&](const std::string &name) { return neutral.skeleton->find_joint(name); };
  FittingScene scene;
  scene.truth = workflows::recording(neutral.skeleton, 15);
  scene.initial = scene.truth;
  PoseVariables variables;
  variables.translations = {0};
  for (auto side : {std::string("Left"), std::string("Right")}) {
    const double sign = side == "Left" ? 1 : -1;
    neutral.local[find(side + "Hip")].rotation = rotation_exp<double>({-.12, 0, 0});
    neutral.local[find(side + "Knee")].rotation = rotation_exp<double>({.24, 0, 0});
    neutral.local[find(side + "Ankle")].rotation = rotation_exp<double>({-.12, 0, 0});
    neutral.local[find(side + "Elbow")].rotation = rotation_exp<double>({0, -sign * .18, 0});
    for (auto part : {"Hip", "Knee", "Ankle", "Shoulder", "Elbow"})
      variables.rotations.push_back(find(side + part));
    scene.options.solver.limits.push_back(
        {find(side + "Knee"), Eigen::Vector3d::UnitX(), 0, 0, 2.4});
    scene.options.solver.limits.push_back({find(side + "Elbow"), Eigen::Vector3d::UnitY(), 0,
                                           sign > 0 ? -2.4 : 0, sign > 0 ? 0 : 2.4});
  }
  neutral = ground_stick_pose(std::move(neutral), fixture.feet);
  variables.rotations.push_back(find("Chest"));
  scene.options.solver.variables = variables;
  scene.options.position_scale = .025;
  scene.options.pose_weight = .0002;
  scene.options.acceleration_weight = .00002;
  scene.options.linear_acceleration_weight = .001;
  scene.options.max_iterations = 60;
  scene.options.solver.max_rotation_step = .15;
  const std::vector<std::string> measured = {
      "Root",      "Chest",      "HeadTip",    "LeftShoulder", "RightShoulder",
      "LeftElbow", "RightElbow", "LeftWrist",  "RightWrist",   "LeftKnee",
      "RightKnee", "LeftAnkle",  "RightAnkle", "LeftToe",      "RightToe"};
  for (std::size_t f = 0; f <= 180; ++f) {
    const double time = f / 15.;
    int action = std::min(2, int(time / 4));
    const double u = (time - action * 4) / 4;
    const double pulse = 64 * std::pow(u * (1 - u), 3);
    auto pose = neutral;
    pose.local[find("Chest")].rotation = rotation_exp<double>({0, (action - 1) * .12 * pulse, 0});
    for (auto side : {std::string("Left"), std::string("Right")}) {
      double sign = side == "Left" ? 1 : -1;
      double amount = action == 0 || (action == 1 && sign > 0) || (action == 2 && sign < 0)
                          ? pulse
                          : .25 * pulse;
      pose.local[find(side + "Shoulder")].rotation =
          neutral.local[find(side + "Shoulder")].rotation *
          rotation_exp<double>({0, -sign * .85 * amount, 0});
      pose.local[find(side + "Elbow")].rotation =
          rotation_exp<double>({0, -sign * (.18 + .45 * amount), 0});
    }
    workflows::append(scene.truth, pose);
    workflows::append(scene.initial, neutral);
    auto positions = joint_positions(pose);
    for (const auto &name : measured) {
      int joint = find(name);
      // One absent left-arm interval, then a corrupted right-wrist interval.
      if (corrupt && (name == "LeftWrist" || name == "LeftElbow") && time >= 5.6 && time <= 6.1)
        continue;
      Eigen::Vector3d noise;
      for (int axis = 0; axis < 3; ++axis)
        noise[axis] = .004 * std::sin(1.73 * f + .91 * joint + 2.13 * axis);
      Eigen::Vector3d target = positions[joint] + noise;
      if (corrupt && name == "RightWrist" && time >= 9.4 && time <= 9.8)
        target += Eigen::Vector3d(.28, .16, .12);
      double confidence = name == "HeadTip" ? .6 : 1.;
      scene.observations.positions.push_back(
          {f, joint_point<double>(joint), target, confidence, name});
    }
  }
  return scene;
}
inline double fitting_joint_error(const anima::SampledMotion &a, const anima::SampledMotion &b) {
  double sum = 0;
  for (std::size_t f = 0; f < a.frames(); ++f) {
    auto ap = anima::joint_positions(anima::sample(a, a.start + f * a.interval));
    auto bp = anima::joint_positions(anima::sample(b, b.start + f * b.interval));
    for (std::size_t j = 0; j < ap.size(); ++j)
      sum += (ap[j] - bp[j]).squaredNorm();
  }
  return std::sqrt(sum / (a.frames() * a.skeleton->size()));
}
} // namespace examples
