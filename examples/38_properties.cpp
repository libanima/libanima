// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto motion = examples::locomotion("humanoid", .2, 2).motion;
    PropertyTracks properties;
    properties.start = 0;
    properties.end = 2;
    Curve pulse;
    pulse.times = {0, 1, 2};
    pulse.values.resize(3, 1);
    pulse.values << 0, 1, 0;
    properties.tracks["highlight"] = pulse;
    auto crossings = threshold_crossings(pulse, .5);
    auto events = crossing_events(crossings, "highlight_on", "highlight_off");
    motion.events.insert(motion.events.end(), events.begin(), events.end());
    for (const auto &e : events)
      std::cout << e.name << ": " << e.begin << " s\n";
    int hand = motion.skeleton->find_joint("LeftHand");
    auto initial = sample(motion, 0);
    auto world = joint_frame(initial, hand);
    const auto wrist = joint_frame(initial, motion.skeleton->find_joint("LeftWrist"));
    world.translation += .07 * (world.translation - wrist.translation).normalized();
    world.translation -= world.rotation * Eigen::Vector3d(0, .0225, 0);
    auto attachment = capture_prop_attachment(initial, hand, world);
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      auto pose = sample(motion, f * motion.interval);
      auto placement = prop_placement(pose, attachment);
      if ((joint_frame(pose, hand).rotation.conjugate() *
               (placement.translation - joint_frame(pose, hand).translation) -
           attachment.local.translation)
              .norm() > 1e-8)
        throw std::runtime_error("Prop tracking error");
    }
    // Sample the attachment boundary itself, even when a step crosses both events.
    auto event_demo = [&](double step) {
      PlaybackState playback;
      PlaybackOptions options;
      options.loop = false;
      std::optional<PropAttachment> active;
      Transform placed = world;
      double elapsed = 0;
      while (elapsed < 1.7 - 1e-10) {
        const double dt = std::min(step, 1.7 - elapsed);
        auto frame = update_player(motion, playback, dt, options);
        for (const auto &e : frame.events) {
          auto boundary_pose = sample(motion, motion.start + e.playback_time);
          if (e.name == "highlight_on")
            active = capture_prop_attachment(boundary_pose, hand, placed);
          else if (e.name == "highlight_off" && active) {
            placed = prop_placement(boundary_pose, *active);
            active.reset(); // Release holds the last placement; no dynamics are implied.
          }
        }
        if (active)
          placed = prop_placement(frame.pose, *active);
        elapsed += dt;
      }
      return placed;
    };
    if (!event_demo(1.7).matrix().isApprox(event_demo(1. / 60).matrix(), 1e-10))
      throw std::runtime_error("Attachment depends on event update step");
    std::cout << "Attach/release placement agrees for coarse and 60 Hz event steps\n";
    PlaybackState state;
    auto frame = update_player(motion, state, 1.7);
    std::cout << frame.events.size() << " motion/property events crossed\n";
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      Viewer viewer;
      viewer.add_motion(motion, "Named properties and a hand attachment");
      auto object = viewer.add_object(examples::box({.045, .045, .045}, {.48, .55, .62, 1}),
                                      "Attached marker", world);
      viewer.on_frame = [&](Viewer &v, double) {
        double time = std::min(motion.end(), v.time());
        auto pose = sample(motion, time);
        v.set_object_placement(object, prop_placement(pose, attachment));
        double w = sample_properties(properties, time).at("highlight")[0];
        v.set_color(0, Eigen::Vector3f(.48f, .55f, .62f) * float(1 - w) +
                           Eigen::Vector3f(.3f, .46f, .64f) * float(w));
      };
      viewer.set_time(1);
      viewer.set_playing(false);
      viewer.set_camera({{0, .9f, .2f}, -.65f, .2f, 2.9f});
      auto env = viewer_style(ViewerStyle::Studio);
      env.grid = false;
      viewer.set_environment(env);
      ViewerOptions display;
      display.title = "libanima | Properties and prop capture";
      display.width = 1000;
      display.height = 750;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        display.visible = false;
        display.frame_limit = 3;
        display.show_controls = false;
        display.capture = argv[2];
        display.throw_on_render_error = true;
      } else if (argc == 3 && std::string(argv[1]) == "--sequence") {
        // Fixed-rate capture below.
      } else if (argc == 2 && std::string(argv[1]) == "--view")
        viewer.set_playing(true);
      else
        throw std::invalid_argument("Use --view, --capture file.png, or --sequence directory");
      if (argc == 3 && std::string(argv[1]) == "--sequence") {
        ViewerCapture sequence;
        sequence.width = 1000;
        sequence.height = 600;
        sequence.fps = 30;
        sequence.begin = 0;
        sequence.end = 2;
        viewer.capture_sequence(argv[2], sequence);
      } else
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
