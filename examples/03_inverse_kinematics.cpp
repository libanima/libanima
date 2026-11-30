// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <iostream>
#ifdef ANIMA_IK_VIEWER
#include <anima/viewer.h>
#endif
int main(int argc, char **argv) {
  try {
    std::vector<anima::Joint> joints(3);
    joints[0].name = "shoulder";
    joints[1].name = "elbow";
    joints[1].parent = 0;
    joints[1].rest.translation = {.3, 0, 0};
    joints[2].name = "wrist";
    joints[2].parent = 1;
    joints[2].rest.translation = {.3, 0, 0};
    std::shared_ptr<const anima::Skeleton> skeleton =
        std::make_shared<const anima::Skeleton>(joints);
    auto pose = anima::rest_pose(skeleton);
    anima::IKTarget target;
    target.joint = skeleton->find_joint("wrist");
    target.position = Eigen::Vector3d(.35, .25, 0);
    auto result = anima::solve_ik(pose, std::vector<anima::IKTarget>{target});
    std::cout << "Wrist residual: " << result.position_residuals[0] << " metres\n";
    if (argc > 1) {
#ifdef ANIMA_IK_VIEWER
      anima::SampledMotion before, after;
      before.skeleton = after.skeleton = skeleton;
      before.local = pose.local;
      after.local = result.pose.local;
      anima::Viewer viewer;
      viewer.add_motion(before, "Initial chain");
      viewer.add_motion(after, "Solved chain");
      viewer.set_color(0, {.49f, .53f, .59f});
      viewer.set_color(1, {.26f, .43f, .63f});
      viewer.set_head_joint(0, -1);
      viewer.set_head_joint(1, -1);
      viewer.set_playing(false);
      anima::ViewerTarget marker;
      marker.target = target;
      viewer.set_targets(0, {marker});
      viewer.set_targets(1, {marker});
      viewer.fit_camera();
      auto camera = viewer.camera();
      camera.yaw = 0;
      camera.pitch = .4f;
      viewer.set_camera(camera);
      anima::ViewerOptions options;
      options.width = 1100;
      options.height = 600;
      options.show_controls = false;
      options.throw_on_render_error = true;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        options.visible = false;
        options.frame_limit = 2;
        options.capture = argv[2];
      } else if (argc != 2 || std::string(argv[1]) != "--view")
        throw std::invalid_argument("Use --view or --capture file.ppm");
      viewer.launch(options);
#else
      throw std::invalid_argument("Build the viewer for --view or --capture");
#endif
    }
    return result.status == anima::SolverStatus::Converged ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
