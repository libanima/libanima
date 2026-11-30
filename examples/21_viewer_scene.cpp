// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "procedural.h"
#include <anima/viewer.h>
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    constexpr double duration = 12;
    auto fixture = examples::locomotion("humanoid", .32, duration, 30);
    auto neutral = examples::locomotion("humanoid", 0, 1.1, 30);
    auto rig = setup_gait(sample(neutral.motion, 0), neutral.feet);
    ProceduralGaitController controller(rig, biped_gait(BipedGait::Walk));
    auto curved = fixture.motion;
    curved.events.clear();
    double maximum_residual = 0, stance_drift = 0, maximum_step = 0;
    std::vector<Eigen::Vector3d> previous;
    std::vector<bool> previous_stance;
    for (std::size_t frame = 0; frame < curved.frames(); ++frame) {
      const double time = frame * curved.interval;
      GaitControl command;
      command.speed = .32;
      command.period = 1.1;
      command.turn_rate =
          time > 3 && time < 9 ? .24 * std::sin(std::acos(-1.) * (time - 3) / 6) : 0;
      auto result = controller.update(command, frame ? curved.interval : 0);
      if (!result.accepted)
        throw std::runtime_error("Camera-follow gait exceeded leg reach");
      // Preserve the source's modest arm swing while the controller locks the feet through the
      // turn.
      auto source = sample(fixture.motion, time);
      for (const auto &name : {"LeftShoulder", "LeftElbow", "RightShoulder", "RightElbow"}) {
        const int joint = curved.skeleton->find_joint(name);
        result.pose.local[joint].rotation = source.local[joint].rotation;
      }
      const auto positions = joint_positions(result.pose);
      for (std::size_t foot = 0; foot < fixture.feet.size(); ++foot) {
        maximum_residual = std::max(maximum_residual, double(result.residuals[foot]));
        if (!previous.empty() && result.stance[foot] && previous_stance[foot])
          stance_drift = std::max(
              stance_drift, (positions[fixture.feet[foot]] - previous[fixture.feet[foot]]).norm());
      }
      if (!previous.empty())
        for (std::size_t j = 0; j < positions.size(); ++j)
          maximum_step = std::max(maximum_step, (positions[j] - previous[j]).norm());
      previous = positions;
      previous_stance = result.stance;
      std::copy(result.pose.local.begin(), result.pose.local.end(), curved.frame(frame).begin());
    }
    const double travel =
        (curved.frame(curved.frames() - 1)[0].translation - curved.frame(0)[0].translation).norm();
    std::cout << "Camera-follow sequence: " << duration << " s; travel " << travel
              << " m; foot residual " << maximum_residual << " m; stance drift " << stance_drift
              << " m; maximum joint step " << maximum_step << " m\n";
    if (maximum_residual > 1e-4 || stance_drift > 1e-4 || maximum_step > .08 || travel < 3)
      throw std::runtime_error("Camera-follow demonstration exceeded motion checks");
    fixture.motion = std::move(curved);
    if (argc == 2 && std::string(argv[1]) == "--check")
      return 0;
    Viewer viewer;
    auto actor = viewer.add_motion(fixture.motion, "Character");
    auto floor = viewer.add_plane(3, 3);
    viewer.set_plane_size(floor, 200, 200);
    auto environment = viewer_style(ViewerStyle::Studio);
    environment.grid = true;
    environment.grid_spacing = .5f;
    environment.shadow_samples = 16;
    viewer.set_environment(environment);
    viewer.set_camera({{0, .85f, .2f}, .65f, .24f, 3.7f});
    viewer.set_follow_target({actor, -1, {0, .85f, 0}});
    viewer.set_time(.9);
    viewer.set_playing(false);
    ViewerCapture capture;
    capture.width = 1600;
    capture.height = 1000;
    capture.begin = .9;
    if (argc == 3 && std::string(argv[1]) == "--capture-dir") {
      std::filesystem::create_directories(argv[2]);
      for (const auto &[style, name] : std::vector<std::pair<ViewerStyle, std::string>>{
               {ViewerStyle::Preview, "preview"},
               {ViewerStyle::Studio, "studio"},
               {ViewerStyle::Technical, "technical"}}) {
        auto settings = viewer_style(style);
        settings.grid = false;
        settings.shadow_samples = 16;
        viewer.set_environment(settings);
        viewer.capture_image(std::filesystem::path(argv[2]) / (name + ".png"), capture);
        if (viewer.time() != .9)
          throw std::runtime_error("Still capture changed playback time");
      }
    } else if (argc == 4 && std::string(argv[1]) == "--video") {
      capture.width = 1280;
      capture.height = 720;
      capture.begin = 0;
      capture.end = duration;
      capture.fps = 15;
      viewer.set_follow(true);
      viewer.capture_video(argv[2], capture, argv[3]);
      if (viewer.time() != .9)
        throw std::runtime_error("Video capture changed playback time");
    } else if (argc == 3 && std::string(argv[1]) == "--sequence") {
      capture.width = 1280;
      capture.height = 720;
      capture.begin = 0;
      capture.end = duration;
      capture.fps = 15;
      viewer.set_follow(true);
      viewer.capture_sequence(argv[2], capture);
      capture.begin = 6;
      viewer.capture_image(std::filesystem::path(argv[2]).parent_path() / "poster.png", capture);
    } else if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--view")) {
      ViewerOptions options;
      options.title = "libanima | Scene and rendering";
      options.samples = 8;
      viewer.launch(options);
    } else
      throw std::invalid_argument("Use --view, --check, --capture-dir directory, --sequence "
                                  "directory, or --video file.mp4 ffmpeg-path");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
