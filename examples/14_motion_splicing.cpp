// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "procedural.h"
#ifdef ANIMA_SPLICING_VIEWER
#include <anima/viewer.h>
#endif
#include <filesystem>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto fixture = examples::locomotion("humanoid", .35, 3, 30);
    const auto &base = fixture.motion;
    auto action = examples::locomotion("humanoid", 0, 3, 30).motion;
    const auto &skeleton = *base.skeleton;
    const int spine = skeleton.find_joint("Spine"), chest = skeleton.find_joint("Chest"),
              head = skeleton.find_joint("Head"), shoulder = skeleton.find_joint("LeftShoulder"),
              elbow = skeleton.find_joint("LeftElbow"), wrist = skeleton.find_joint("LeftWrist");
    SpliceOptions options;
    options.mask = subtree_mask(skeleton, spine);
    options.mask[spine] = .35;
    options.mask[chest] = .5;
    options.preserve_joints = fixture.feet;
    options.preserve_joints.push_back(head);
    options.action_joints = {wrist};
    options.action_orientations = false;
    JointLimit wrist_limit;
    wrist_limit.joint = wrist;
    wrist_limit.axis = bone_axis(skeleton, wrist);
    wrist_limit.max_swing = .6;
    wrist_limit.min_twist = -.6;
    wrist_limit.max_twist = .6;
    options.ik.limits = {wrist_limit};
    options.ik.max_iterations = 100;
    for (std::size_t f = 0; f < action.frames(); ++f) {
      const double t = f * action.interval;
      options.influence.push_back(transition_weight(std::min(t, action.end() - t), .6));
      auto frame = action.frame(f);
      frame[0].translation = {4, .88, -2};
      frame[0].rotation = rotation_exp<double>(Eigen::Vector3d(0, .8, 0));
      frame[spine].rotation = rotation_exp<double>(Eigen::Vector3d(0, .18, 0));
      frame[chest].rotation = rotation_exp<double>(Eigen::Vector3d(0, .12, 0));
      frame[shoulder].rotation = Eigen::Quaterniond::FromTwoVectors(
          Eigen::Vector3d::UnitX(), Eigen::Vector3d(.8, .15, .45).normalized());
      frame[elbow].rotation = rotation_exp<double>(Eigen::Vector3d(0, 0, 1.1));
      frame[wrist].rotation = rotation_exp<double>(Eigen::Vector3d(0, 0, .15 * std::sin(6 * t)));
    }
    const auto result = splice_motion(base, action, options);
    double support_error = 0, action_error = 0, root_error = 0, bone_error = 0, joint_step = 0;
    std::size_t unresolved = 0;
    std::vector<Mat4<double>> previous;
    for (std::size_t f = 0; f < base.frames(); ++f) {
      const auto &report = result.reports[f];
      // Overall status also includes the intentionally competing posture prior.
      if (report.status != SolverStatus::Converged)
        ++unresolved;
      for (double e : report.levels[report.support_level].position_residuals)
        support_error = std::max(support_error, e);
      for (double e : report.levels[report.action_level].position_residuals)
        action_error = std::max(action_error, e);
      root_error = std::max(
          root_error, (base.frame(f)[0].matrix() - result.motion.frame(f)[0].matrix()).norm());
      for (std::size_t j = 0; j < skeleton.size(); ++j)
        bone_error =
            std::max(bone_error,
                     (base.frame(f)[j].translation - result.motion.frame(f)[j].translation).norm());
      auto globals = forward_kinematics(sample(result.motion, base.start + f * base.interval));
      if (!previous.empty())
        for (std::size_t j = 0; j < globals.size(); ++j)
          joint_step = std::max(
              joint_step, (globals[j].block<3, 1>(0, 3) - previous[j].block<3, 1>(0, 3)).norm());
      previous = std::move(globals);
    }
    validate(result.motion);
    std::cout << std::setprecision(8) << result.motion.frames() << " frames; support error "
              << support_error << " m; action error " << action_error << " m; root error "
              << root_error << "; bone offset error " << bone_error << " m; max joint step "
              << joint_step << " m; " << unresolved << " frames retain a task residual\n";
    if (support_error > 1.01e-4 || action_error > 1.01e-4 || root_error > 1e-10 ||
        bone_error > 1e-10 || joint_step > .12)
      throw std::runtime_error("Splicing example exceeded its geometric/continuity checks");
    if (argc > 1) {
      const std::string mode = argv[1];
      if (mode == "--export" && argc == 3) {
        save_bvh(argv[2], result.motion);
      } else {
#ifdef ANIMA_SPLICING_VIEWER
        ViewerOptions view;
        view.width = 1440;
        view.title = "libanima | Motion splicing";
        double time = 1.5;
        if (mode == "--capture" && (argc == 3 || argc == 4)) {
          view.visible = false;
          view.frame_limit = 2;
          view.capture = argv[2];
          if (argc == 4)
            time = std::stod(argv[3]);
        } else if (mode == "--sequence" && (argc == 3 || argc == 4)) {
          view.visible = false;
          view.frame_limit = int(base.frames());
          view.fixed_step = base.interval;
          view.sequence = argv[2];
          time = base.start;
          view.show_controls = false;
        } else if (mode != "--view" || argc != 2) {
          throw std::invalid_argument(
              "Use --view, --capture file [time], --sequence dir [yaw], or --export file");
        }
        if (!std::isfinite(time) || time < base.start || time > base.end())
          throw std::invalid_argument("Capture time outside clip");
        view.throw_on_render_error = true;
        Viewer viewer;
        viewer.add_motion(base, "Locomotion");
        viewer.add_motion(result.overlay, "Masked overlay");
        viewer.add_motion(result.motion, "Spliced with head and foot preservation");
        viewer.set_color(0, {.48f, .51f, .55f});
        viewer.set_color(1, {.43f, .53f, .65f});
        viewer.set_color(2, {.26f, .43f, .63f});
        viewer.set_time(time);
        viewer.set_playing(mode == "--sequence" || mode == "--view");
        viewer.fit_camera();
        auto camera = viewer.camera();
        camera.center = {0, .9f, float(.35 * base.duration() / 2)};
        camera.distance = 4.1f;
        viewer.set_camera(camera);
        if (mode == "--sequence" && argc == 4) {
          camera.yaw = std::stof(argv[3]);
          if (!std::isfinite(camera.yaw))
            throw std::invalid_argument("Nonfinite camera yaw");
          viewer.set_camera(camera);
        }
        viewer.launch(view);
#else
        throw std::invalid_argument("Build the viewer to display this example");
#endif
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
