// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    std::vector<Joint> joints(3);
    for (int j = 0; j < 3; ++j) {
      joints[j].name = "Joint" + std::to_string(j);
      joints[j].parent = j - 1;
      joints[j].rest.translation = j ? Eigen::Vector3d(1, 0, 0) : Eigen::Vector3d(-1, .8, 0);
    }
    SampledMotion original;
    original.skeleton = std::make_shared<const Skeleton>(joints);
    original.interval = .05;
    for (int f = 0; f <= 40; ++f) {
      auto pose = rest_pose(original.skeleton);
      pose.local[0].rotation =
          Eigen::AngleAxisd(.08 * std::sin(std::acos(-1.) * f / 40), Eigen::Vector3d::UnitZ());
      original.local.insert(original.local.end(), pose.local.begin(), pose.local.end());
    }
    KeyReductionOptions local;
    local.angular_tolerance = .1;
    auto independent = reduce_keys(original, local);
    HierarchyReductionOptions settings;
    settings.local = local;
    settings.world.position_tolerance = .002;
    auto reduced = reduce_keys_hierarchy(original, settings);
    if (!reduced.within_tolerance)
      throw std::runtime_error("Hierarchy tolerance exceeded");
    std::cout << "Retained source times: " << reduced.retained_frames.size() << " / "
              << original.frames() << "\nMaximum world probe error: " << reduced.max_world_error
              << " m\n";
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      Viewer viewer;
      viewer.add_motion(original, "Source");
      viewer.add_motion(resample(independent, 20), "Local tolerance only");
      viewer.add_motion(resample(reduced.clip, 20), "Hierarchy tolerance");
      for (std::size_t i = 0; i < 3; ++i) {
        viewer.set_head_joint(i, -1);
        viewer.set_color(i, i == 1 ? Eigen::Vector3f(.48f, .55f, .62f)
                                   : Eigen::Vector3f(.3f, .46f, .64f));
      }
      viewer.set_time(1);
      viewer.set_playing(false);
      viewer.set_camera({{0, .87f, 0}, 0, .15f, 3});
      auto env = viewer_style(ViewerStyle::Studio);
      env.grid = false;
      viewer.set_environment(env);
      ViewerOptions display;
      display.title = "libanima | Hierarchy-aware reduction";
      display.width = 1500;
      display.height = 500;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        display.visible = false;
        display.frame_limit = 3;
        display.show_controls = false;
        display.capture = argv[2];
        display.throw_on_render_error = true;
      } else if (argc == 2 && std::string(argv[1]) == "--view")
        viewer.set_playing(true);
      else
        throw std::invalid_argument("Use --view or --capture file.png");
      viewer.launch(display);
    }
#else
    if (argc > 1)
      throw std::invalid_argument("Enable viewer for display");
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
