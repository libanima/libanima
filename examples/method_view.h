// SPDX-License-Identifier: MPL-2.0
#pragma once
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/kinematics.h>
#include <anima/viewer.h>
#include <string>
inline void method_view(anima::Viewer &viewer, int argc, char **argv, double time = .8) {
  // Frame the character before adding a presentation floor. Large floors should
  // not determine the scale of an algorithm demonstration.
  const auto points = anima::joint_positions(anima::sample(viewer.motion(0), time));
  Eigen::Vector3d lo = points.front(), hi = points.front();
  for (const auto &point : points) {
    lo = lo.cwiseMin(point);
    hi = hi.cwiseMax(point);
  }
  viewer.add_plane(200, 200);
  auto environment = anima::viewer_style(anima::ViewerStyle::Studio);
  environment.grid = true;
  environment.shadow_samples = 16;
  viewer.set_environment(environment);
  viewer.set_time(time);
  viewer.set_playing(false);
  viewer.fit_camera();
  auto camera = viewer.camera();
  camera.center = ((lo + hi) * .5).cast<float>();
  camera.distance = float(std::max(hi.y() - lo.y(), 1.) * 2.5);
  camera.yaw = .45f;
  camera.pitch = .22f;
  viewer.set_camera(camera);
  for (std::size_t layer = 0; layer < viewer.layer_count(); ++layer)
    viewer.set_color(layer, layer == 1 ? Eigen::Vector3f(.30f, .46f, .64f)
                                       : Eigen::Vector3f(.48f, .55f, .62f));
  if (argc == 3 && std::string(argv[1]) == "--capture") {
    anima::ViewerCapture capture;
    capture.width = 1500;
    capture.height = 850;
    capture.begin = time;
    viewer.capture_image(argv[2], capture);
  } else if (argc == 3 && std::string(argv[1]) == "--sequence") {
    anima::ViewerCapture capture;
    capture.width = 960;
    capture.height = 600;
    capture.begin = viewer.motion(0).start;
    capture.end = viewer.motion(0).end();
    capture.fps = 30;
    viewer.capture_sequence(argv[2], capture);
  } else if (argc == 2 && std::string(argv[1]) == "--view") {
    viewer.set_playing(true);
    anima::ViewerOptions options;
    options.title = "libanima | Motion methods";
    options.samples = 8;
    viewer.launch(options);
  } else
    throw std::invalid_argument("Use --view, --capture output.png, or --sequence directory");
}
#endif
