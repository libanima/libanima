// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    std::vector<Joint> joints(5);
    for (int j = 0; j < 5; ++j) {
      joints[j].name = std::array<const char *, 5>{"Shoulder", "UpperHelper", "Elbow",
                                                   "LowerHelper", "Wrist"}[j];
      joints[j].parent = j - 1;
      joints[j].rest.translation = j ? Eigen::Vector3d(.2, 0, 0) : Eigen::Vector3d(-.4, .8, 0);
    }
    auto rig = std::make_shared<const Skeleton>(joints);
    auto pose = rest_pose(rig);
    pose.local[0].rotation = Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitZ());
    pose.local[2].rotation = Eigen::AngleAxisd(-.6, Eigen::Vector3d::UnitZ());
    IKTarget target;
    target.joint = 4;
    target.position = Eigen::Vector3d(.35, .95, 0);
    IKOptions options;
    options.method = IKMethod::TwoBone;
    options.chain = {0, 2, 4}; // Helpers retain their local transforms.
    auto hard = solve_ik(pose, std::vector<IKTarget>{target}, options);
    options.soften_ratio = .65;
    auto soft = solve_ik(pose, std::vector<IKTarget>{target}, options);
    options.twist_angle = .6;
    auto twisted = solve_ik(pose, std::vector<IKTarget>{target}, options);
    if (hard.position_residuals[0] > 1e-6 || soft.position_residuals[0] < .01)
      throw std::runtime_error("Unexpected extension result");
    std::cout << "Hard reach residual: " << hard.position_residuals[0]
              << " m\nSoft reach residual: " << soft.position_residuals[0]
              << " m\nSoft/twisted residual: " << twisted.position_residuals[0] << " m\n";
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      Viewer viewer;
      for (const auto &entry : std::vector<std::pair<const char *, Pose>>{
               {"Hard reach", hard.pose},
               {"Soft extension", soft.pose},
               {"Soft extension with twist", twisted.pose}}) {
        SampledMotion motion;
        motion.skeleton = rig;
        motion.local = entry.second.local;
        auto layer = viewer.add_motion(motion, entry.first);
        viewer.set_head_joint(layer, -1);
        viewer.set_color(layer, layer == 0 ? Eigen::Vector3f(.48f, .55f, .62f)
                                           : Eigen::Vector3f(.3f, .46f, .64f));
        ViewerTarget marker;
        marker.target = target;
        viewer.set_targets(layer, {marker});
      }
      auto env = viewer_style(ViewerStyle::Studio);
      env.grid = false;
      viewer.set_environment(env);
      viewer.set_camera({{0, .93f, 0}, 0, .25f, 1.3f});
      viewer.set_playing(false);
      ViewerOptions display;
      display.title = "libanima | Soft two-bone IK";
      display.width = 1500;
      display.height = 500;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        display.visible = false;
        display.frame_limit = 3;
        display.show_controls = false;
        display.capture = argv[2];
        display.throw_on_render_error = true;
      } else if (argc != 2 || std::string(argv[1]) != "--view")
        throw std::invalid_argument("Use --view or --capture file.png");
      viewer.launch(display);
    }
#else
    if (argc > 1)
      throw std::invalid_argument("Enable the viewer for display");
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
