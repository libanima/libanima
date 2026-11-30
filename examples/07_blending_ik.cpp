// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#ifdef ANIMA_BLENDING_VIEWER
#include <anima/viewer.h>
#endif
#include <cmath>
#include <iostream>

int main(int argc, char **argv) {
  try {
    if (argc < 2)
      throw std::invalid_argument(
          "Usage: anima_blend_ik reach.bvh [--view | --capture output.ppm time]");
    const auto original = anima::load_bvh(argv[1]);
    auto output = original;
    const int shoulder = original.skeleton->find_joint("LeftShoulder"),
              elbow = original.skeleton->find_joint("LeftElbow"),
              wrist = original.skeleton->find_joint("LeftWrist");
    if (shoulder < 0 || elbow < 0 || wrist < 0 || original.frames() < 2)
      throw std::invalid_argument(
          "Example requires the supplied reach fixture's left arm and multiple frames");
    const auto reference = anima::rest_pose(original.skeleton);
    auto delta = reference;
    delta.local[shoulder].rotation = anima::rotation_exp<double>(Eigen::Vector3d(0, -.35, 0));
    delta.local[elbow].rotation = anima::rotation_exp<double>(Eigen::Vector3d(0, 0, .12));
    const double begin = original.start + .2 * original.duration(),
                 duration = .35 * original.duration();
    auto destination = [&](double time) {
      auto source = anima::sample(original, time);
      auto variant = anima::additive_blend(source, delta, reference, 1.0);
      return anima::blend_space_1d<double>({source, variant}, {0, 1}, .8);
    };
    const auto source = anima::sample(original, begin), target = destination(begin);
    const auto source_velocity = anima::pose_velocity(
        anima::sample(original, begin - original.interval), source, original.interval);
    const auto target_velocity =
        anima::pose_velocity(destination(begin - original.interval), target, original.interval);
    const auto transition =
        anima::begin_inertialization(source, source_velocity, target, target_velocity, duration);
    double max_error = 0, max_bone_error = 0, max_unchanged_error = 0, max_joint_step = 0;
    std::size_t solved = 0;
    std::vector<anima::Mat4<double>> previous;
    for (std::size_t f = 0; f < original.frames(); ++f) {
      const double time = original.start + f * original.interval;
      auto pose = anima::sample(original, time);
      if (time >= begin) {
        pose = anima::inertialize(transition, destination(time), time - begin);
        const auto globals = anima::forward_kinematics(pose);
        const Eigen::Vector3d root = globals[shoulder].block<3, 1>(0, 3),
                              hand = globals[wrist].block<3, 1>(0, 3);
        const double weight = anima::transition_weight(time - begin, duration);
        anima::IKTarget goal;
        goal.joint = wrist;
        goal.position = hand + weight * (-.04 * (hand - root) + Eigen::Vector3d(0, .02, 0));
        goal.orientation = anima::from_rotation_matrix<double>(globals[wrist].block<3, 3>(0, 0));
        const auto ik = anima::two_bone_options(anima::setup_limb(pose, wrist));
        const auto result = anima::solve_ik(pose, std::vector<anima::IKTarget>{goal}, ik);
        if (result.status != anima::SolverStatus::Converged)
          throw std::runtime_error("Example wrist target did not converge");
        max_error = std::max(max_error, result.position_residuals[0]);
        pose = result.pose;
        ++solved;
      }
      const auto globals = anima::forward_kinematics(pose);
      const auto original_globals = anima::forward_kinematics(anima::sample(original, time));
      for (std::size_t j = 0; j < pose.local.size(); ++j) {
        output.local[f * pose.local.size() + j] = pose.local[j];
        max_bone_error =
            std::max(max_bone_error, std::abs(pose.local[j].translation.norm() -
                                              original.frame(f)[j].translation.norm()));
        // Only this arm's local rotations change; source support and other limbs remain intact.
        if (int(j) != shoulder && int(j) != elbow && int(j) != wrist)
          max_unchanged_error = std::max(
              max_unchanged_error, (pose.local[j].matrix() - original.frame(f)[j].matrix()).norm());
        if (!previous.empty())
          max_joint_step =
              std::max(max_joint_step,
                       (globals[j].block<3, 1>(0, 3) - previous[j].block<3, 1>(0, 3)).norm());
        if (original.skeleton->joints()[j].name.find("Ankle") != std::string::npos &&
            (globals[j] - original_globals[j]).norm() > 1e-10)
          throw std::runtime_error("Arm edit changed foot support");
      }
      previous = globals;
    }
    anima::validate(output);
    if (max_bone_error > 1e-10 || max_unchanged_error > 1e-10)
      throw std::runtime_error("Arm edit changed protected transforms");
    std::cout << output.frames() << " frames; " << solved << " wrist solves; maximum residual "
              << max_error << " m; bone-length change " << max_bone_error
              << " m; unchanged-joint error " << max_unchanged_error
              << "; maximum joint displacement per frame " << max_joint_step << " m\n";
    if (argc > 2) {
#ifdef ANIMA_BLENDING_VIEWER
      anima::ViewerOptions options;
      options.title = "libanima | Blending and IK";
      double time = begin + duration;
      const std::string option = argv[2];
      if (option == "--capture" && argc == 5) {
        options.visible = false;
        options.frame_limit = 2;
        options.capture = argv[3];
        std::size_t used = 0;
        time = std::stod(argv[4], &used);
        if (used != std::string(argv[4]).size() || !std::isfinite(time) || time < original.start ||
            time > original.end())
          throw std::invalid_argument("Invalid capture time");
      } else if (option != "--view" || argc != 3)
        throw std::invalid_argument("Unknown blending viewer option");
      anima::Viewer viewer;
      viewer.add_motion(original, "Original");
      viewer.add_motion(output, "Additive blend + inertial transition + IK");
      viewer.set_color(0, Eigen::Vector3f(.48f, .51f, .55f));
      viewer.set_color(1, Eigen::Vector3f(.30f, .46f, .64f));
      viewer.set_time(time);
      viewer.set_playing(options.visible);
      viewer.launch(options);
#else
      throw std::invalid_argument("Build the viewer to use --view or --capture");
#endif
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
