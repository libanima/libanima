// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    // A moving one-metre link has clear stored poses, but its interpolated tip
    // crosses the floor. Translation is allowed so the link can pass above it.
    std::vector<Joint> joints(2);
    joints[0].name = "base";
    joints[1].name = "tip";
    joints[1].parent = 0;
    joints[1].rest.translation = {0, -1, 0};
    SampledMotion input;
    input.skeleton = std::make_shared<const Skeleton>(joints);
    input.interval = 1;
    for (double angle : {-.7, -.7, .7, .7, .7}) {
      auto pose = rest_pose(input.skeleton);
      pose.local[0].translation = {0, .9, 0};
      pose.local[0].rotation = rotation_exp<double>({0, 0, angle});
      input.local.insert(input.local.end(), pose.local.begin(), pose.local.end());
    }
    TransitionConstraints constraints;
    constraints.clearances = {{joint_point<double>(1), Plane{}, 0, 1}};
    const auto before = motion_clearance(input, constraints.clearances);
    TransitionRefinementOptions options;
    options.preserve_root_motion = false;
    options.boundary_frames = 1;
    options.temporal.solver.variables = PoseVariables{{}, {0}};
    options.temporal.world_acceleration_weight = 0;
    options.max_refinements = 8;
    const auto result = refine_transition(input, constraints, options);
    workflows::require(before.has_violation(), "Expected interframe floor crossing");
    workflows::require(result.trajectory.constraints_satisfied && result.clearance.clear(),
                       "Transition clearance unresolved");
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "input.bvh", input);
    save_bvh(args.output / "refined.bvh", result.trajectory.motion);
    std::ofstream csv(args.output / "tip-height.csv");
    csv << "time,input_height,refined_height\n";
    for (int f = 0; f <= 400; ++f) {
      const double t = f * .01;
      csv << t << ',' << skin_point(sample(input, t), constraints.clearances[0].point).y() << ','
          << skin_point(sample(result.trajectory.motion, t), constraints.clearances[0].point).y()
          << '\n';
    }
    std::cout << "Interframe crossing detected; refined intervals clear within "
              << options.clearance.tolerance << " m; subdivisions " << result.refinements
              << "; output frames " << result.trajectory.motion.frames() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
