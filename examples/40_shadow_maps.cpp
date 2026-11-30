// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#include <anima/viewer.h>
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto fixture = examples::locomotion("humanoid", 0, 1);
    auto pose = sample(fixture.motion, .4);
    auto rest = rest_pose(fixture.motion.skeleton);
    for (const auto &leg : fixture.legs)
      for (int j : leg)
        pose.local[j] = rest.local[j];
    double low = 1e10;
    for (int j : fixture.feet)
      low = std::min(low, joint_positions(pose)[j].y());
    pose.local[0].translation.y() += .025 - low;
    for (std::size_t f = 0; f < fixture.motion.frames(); ++f)
      std::copy(pose.local.begin(), pose.local.end(), fixture.motion.frame(f).begin());
    Viewer viewer;
    viewer.add_motion(fixture.motion, "Shadow maps");
    viewer.add_plane(5, 5);
    Transform placement;
    placement.translation = {.7, 0, -.3};
    viewer.add_object(examples::box({.4, .65, .4}, {.64, .68, .73, 1}), "Block", placement);
    placement.translation = {0, 0, -.65};
    viewer.add_object(examples::box({2.5, 2.2, .12}, {.78, .81, .85, 1}), "Backdrop", placement);
    viewer.look_at({2.6f, 1.8f, 4}, {0, 1, 0});
    viewer.set_playing(false);
    auto environment = viewer_style(ViewerStyle::Studio);
    environment.grid = false;
    environment.shadow_mode = ViewerShadowMode::ShadowMap;
    environment.shadow_resolution = 2048;
    environment.shadow_samples = 16;
    environment.shadow_opacity = .34f;
    environment.light_direction = {-.6f, 1.4f, 1};
    viewer.set_environment(environment);
    if (argc == 3 && std::string(argv[1]) == "--capture") {
      std::filesystem::path output = argv[2];
      std::filesystem::create_directories(output);
      ViewerCapture capture;
      capture.width = 1200;
      capture.height = 850;
      viewer.capture_image(output / "shadow-map.png", capture);
      environment.shadows = false;
      viewer.set_environment(environment);
      viewer.capture_image(output / "no-shadow.png", capture);
      environment.shadows = true;
      environment.shadow_mode = ViewerShadowMode::Projected;
      viewer.set_environment(environment);
      viewer.capture_image(output / "projected.png", capture);
      environment.shadow_mode = ViewerShadowMode::ShadowMap;
      environment.light_direction.x() = .8f;
      viewer.set_environment(environment);
      viewer.capture_image(output / "moved-light.png", capture);
      Transform scene;
      scene.translation = {.2, .1, -.3};
      scene.rotation = Quat<double>(Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY()));
      viewer.set_scene_transform(scene);
      viewer.capture_image(output / "moved-scene.png", capture);
    } else if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--view")) {
      ViewerOptions options;
      options.title = "libanima | Shadow maps";
      viewer.launch(options);
    } else
      throw std::invalid_argument("Use --view or --capture directory");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
