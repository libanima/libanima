// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto original = examples::locomotion("humanoid", .4, 3, 60).motion;
    auto packed = compress_motion(original);
    const auto &stats = packed.statistics();
    std::cout << "Source TRS/morph values: " << stats.source_value_bytes
              << " bytes\nPacked values and descriptors: "
              << stats.encoded_value_bytes + stats.descriptor_bytes
              << " bytes\nMaximum local position error: " << stats.max_position_error
              << " m\nMaximum local angular error: " << stats.max_angular_error << " rad\n";
    SampledMotion decoded = original;
    double world_error = 0;
    for (std::size_t f = 0; f < original.frames(); ++f) {
      double time = original.start + f * original.interval;
      auto pose = sample(packed, time);
      std::copy(pose.local.begin(), pose.local.end(), decoded.frame(f).begin());
      auto a = joint_positions(sample(original, time)), b = joint_positions(pose);
      for (std::size_t j = 0; j < a.size(); ++j)
        world_error = std::max(world_error, (a[j] - b[j]).norm());
    }
    std::cout << "Maximum sampled joint position error: " << world_error << " m\n";
    if (world_error > 1e-3)
      throw std::runtime_error("Example reconstruction error exceeded");
    PlaybackState state;
    PlaybackOptions playback;
    playback.extract_root = true;
    auto frame = update_player(packed, state, 1. / 60, playback);
    std::cout << "Runtime pose joints: " << frame.pose.local.size() << "\n";
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      Viewer viewer;
      viewer.add_motion(original, "Source");
      viewer.add_motion(decoded, "Packed samples");
      viewer.set_color(0, {.48f, .55f, .62f});
      viewer.set_color(1, {.3f, .46f, .64f});
      viewer.set_time(1.2);
      viewer.set_playing(false);
      viewer.set_camera({{0, .9f, .5f}, -.65f, .2f, 2.9f});
      auto env = viewer_style(ViewerStyle::Studio);
      env.grid = false;
      viewer.set_environment(env);
      ViewerOptions display;
      display.title = "libanima | Compressed sampling";
      display.width = 1450;
      display.height = 750;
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
