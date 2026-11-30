// SPDX-License-Identifier: MPL-2.0
#include "fitting_scene.h"
#include <anima/skeleton_calibration.h>
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto scene = examples::fitting_scene(false);
    auto joints = scene.truth.skeleton->joints();
    std::vector<int> bones, rotating;
    for (auto side : {std::string("Left"), std::string("Right")}) {
      for (auto part : {"Elbow", "Wrist"}) {
        int j = scene.truth.skeleton->find_joint(side + part);
        bones.push_back(j);
        joints[j].rest.translation *= .78;
      }
      rotating.push_back(scene.truth.skeleton->find_joint(side + "Shoulder"));
      rotating.push_back(scene.truth.skeleton->find_joint(side + "Elbow"));
    }
    auto initial = scene.truth;
    initial.skeleton = std::make_shared<const Skeleton>(joints);
    for (std::size_t f = 0; f < initial.frames(); ++f) {
      for (int j : bones)
        initial.frame(f)[j].translation = joints[j].rest.translation;
      // Approximate pose estimates plus measured orientations. The position
      // observations identify lengths, shared over all 181 frames.
      for (int j : rotating)
        initial.frame(f)[j].rotation =
            initial.frame(f)[j].rotation * rotation_exp<double>({0, .045, 0});
      auto globals = forward_kinematics(sample(scene.truth, f * scene.truth.interval));
      for (int j : rotating)
        scene.observations.orientations.push_back(
            {f, j, Quat<double>(globals[j].topLeftCorner<3, 3>()), 1, joints[j].name});
    }
    CalibratedMotionFitOptions options;
    options.fitting = scene.options;
    options.fitting.solver.variables = PoseVariables{rotating, {}};
    auto &limits = options.fitting.solver.limits;
    limits.erase(std::remove_if(limits.begin(), limits.end(),
                                [&](const JointLimit &limit) {
                                  return std::find(rotating.begin(), rotating.end(), limit.joint) ==
                                         rotating.end();
                                }),
                 limits.end());
    options.fitting.orientation_weight = .2;
    options.fitting.pose_weight = .0001;
    options.fitting.acceleration_weight = .000005;
    options.fitting.max_iterations = 20;
    options.calibration.joints = std::vector<SkeletonCalibrationJoint>{};
    for (int j : bones) {
      SkeletonCalibrationJoint variable;
      variable.joint = j;
      variable.mode = SkeletonCalibrationMode::Length;
      variable.minimum_length = .15;
      variable.maximum_length = .4;
      options.calibration.joints->push_back(variable);
    }
    options.calibration.offset_weight = .01;
    auto result = fit_motion_with_calibration(initial, scene.observations, options);
    workflows::require(result.objective_history.back() <= result.objective_history.front(),
                       "Calibrated fitting increased its objective");
    validate(result.motion);
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "calibrated.bvh", result.motion);
    std::ofstream out(args.output / "calibration.txt");
    out << "synthetic_example 1\norientation_observations "
        << scene.observations.orientations.size() << "\nconditional_data_rank "
        << result.calibration.data_rank << "\nshape_degrees_of_freedom "
        << result.calibration.degrees_of_freedom << "\nobjective_before "
        << result.objective_history.front() << "\nobjective_after "
        << result.objective_history.back() << "\ninitial_truth_rms_m "
        << examples::fitting_joint_error(initial, scene.truth) << "\ncalibrated_truth_rms_m "
        << examples::fitting_joint_error(result.motion, scene.truth) << '\n';
    out << "joint initial_length_m fitted_length_m true_length_m\n";
    for (int j : bones)
      out << joints[j].name << ' ' << joints[j].rest.translation.norm() << ' '
          << result.skeleton->joints()[j].rest.translation.norm() << ' '
          << scene.truth.skeleton->joints()[j].rest.translation.norm() << '\n';
    if (!out)
      throw std::runtime_error("Cannot write calibration diagnostics");
    std::cout << "Calibration conditional data rank " << result.calibration.data_rank << '/'
              << result.calibration.degrees_of_freedom << "; synthetic truth joint RMS "
              << examples::fitting_joint_error(result.motion, scene.truth) << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(initial, "Initial proportions");
      v.add_motion(result.motion, "Calibrated proportions");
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
