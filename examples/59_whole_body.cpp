// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("humanoid", 0, 12, 12);
    auto pose = workflows::standing(fixture);
    auto find = [&](const std::string &name) { return pose.skeleton->find_joint(name); };
    WholeBodyTemporalOptions options;
    PoseVariables variables;
    variables.translations = {0};
    for (auto name : {"Root", "Spine", "Chest"}) {
      int j = find(name);
      variables.rotations.push_back(j);
      options.solver.limits.push_back({j, Eigen::Vector3d::UnitY(), .25, -.25, .25});
    }
    for (auto side : {std::string("Left"), std::string("Right")}) {
      for (auto name : {"Hip", "Knee", "Ankle", "Shoulder", "Elbow"})
        variables.rotations.push_back(find(side + name));
      pose.local[find(side + "Hip")].rotation = rotation_exp<double>({-.12, 0, 0});
      pose.local[find(side + "Knee")].rotation = rotation_exp<double>({.24, 0, 0});
      pose.local[find(side + "Ankle")].rotation = rotation_exp<double>({-.12, 0, 0});
      options.solver.limits.push_back({find(side + "Knee"), Eigen::Vector3d::UnitX(), 0, 0, 2.4});
      options.solver.limits.push_back(
          {find(side + "Shoulder"), Eigen::Vector3d::UnitX(), 1.8, -1.2, 1.2});
      options.solver.limits.push_back({find(side + "Elbow"), Eigen::Vector3d::UnitY(), 0,
                                       side == "Left" ? -2.4 : 0, side == "Left" ? 0 : 2.4});
    }
    pose.local[0].translation.y() -= joint_positions(pose)[fixture.feet.front()].y() - .025;
    options.solver.variables = variables;
    options.solver.max_iterations = 120;
    options.max_iterations = 8;
    options.linear_acceleration_weight = .005;
    options.solver.translation_bounds = {
        {0, pose.local[0].translation + Eigen::Vector3d(-.08, -.12, -.05),
         pose.local[0].translation + Eigen::Vector3d(.08, .01, .08)}};
    auto motion = workflows::recording(pose.skeleton, 12);
    FrameConstraints constraints;
    auto positions = joint_positions(pose);
    auto globals = forward_kinematics(pose);
    // Three four-second reaches: both hands, left-led, then right-led.
    const int frames_per_reach = 48;
    for (int f = 0; f <= 3 * frames_per_reach; ++f) {
      workflows::append(motion, pose);
      IKPriority feet, hands;
      for (int foot : fixture.feet) {
        IKTarget goal;
        goal.joint = foot;
        goal.position = positions[foot];
        goal.orientation = Quat<double>(globals[foot].topLeftCorner<3, 3>());
        feet.targets.push_back(goal);
      }
      const int reach = std::min(f / frames_per_reach, 2);
      const double u = double(f - reach * frames_per_reach) / frames_per_reach;
      // A smooth pulse has zero first and second derivatives at each transition.
      const double blend = 64 * std::pow(u * (1 - u), 3);
      for (auto side : {std::string("Left"), std::string("Right")}) {
        int wrist = find(side + "Wrist");
        const bool leading = (reach == 1 && side == "Left") || (reach == 2 && side == "Right");
        const Eigen::Vector3d offset = reach == 0 ? Eigen::Vector3d(0, .18, .38)
                                       : leading  ? Eigen::Vector3d(0, .12, .38)
                                                  : Eigen::Vector3d(0, .05, .15);
        hands.targets.push_back({wrist, positions[wrist] + blend * offset});
      }
      constraints.push_back({feet, hands});
    }
    auto result = refine_whole_body(motion, constraints, options);
    for (std::size_t f = 0; f < result.constraints.size(); ++f)
      for (std::size_t k = 0; k < result.constraints[f].size(); ++k)
        if (!result.constraints[f][k].satisfied)
          std::cerr << "Unresolved frame " << f << ", priority " << k << ", objective "
                    << result.constraints[f][k].objective << '\n';
    workflows::require(result.constraints_satisfied, "Whole-body contacts/reach unresolved");
    double maximum_root_displacement = 0;
    for (std::size_t f = 0; f < result.motion.frames(); ++f)
      maximum_root_displacement =
          std::max(maximum_root_displacement,
                   (result.motion.frame(f)[0].translation - pose.local[0].translation).norm());
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "whole-body.bvh", result.motion);
    write_json(args.output / "result.json",
               {{"constraints_satisfied", result.constraints_satisfied},
                {"iterations", result.iterations},
                {"duration_seconds", result.motion.end() - result.motion.start},
                {"reach_actions", 3},
                {"maximum_root_displacement", maximum_root_displacement},
                {"objective_before", result.before.objective},
                {"objective_after", result.after.objective}});
    std::cout << "Planted feet and reaching targets satisfied; root displacement "
              << maximum_root_displacement << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(motion, "Input");
      v.add_motion(result.motion, "Whole-body reach");
      workflows::style(v);
      v.set_color(0, {.48f, .55f, .62f});
      v.set_color(1, {.30f, .46f, .64f});
      v.set_root_trails_visible(false);
      workflows::show(v, args, 2);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
