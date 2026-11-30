// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#ifdef ANIMA_EDITING_VIEWER
#include <anima/viewer.h>
#endif
#include <cmath>
#include <iostream>
#include <limits>
int main(int argc, char **argv) {
  try {
    if (argc < 2)
      throw std::invalid_argument("Usage: anima_edit_motion reach.bvh [--view | --capture "
                                  "output.ppm time | --export directory]");
    const auto original = anima::load_bvh(argv[1]);
    // Two interior markers change pacing without changing the clip duration.
    const double a = original.start, duration = original.duration();
    const anima::TimeMap timing{{a, a + .35 * duration, a + .7 * duration, original.end()},
                                {a, a + .5 * duration, a + .8 * duration, original.end()}};
    const auto paced = anima::time_warp(original, timing, 1 / original.interval);
    const auto reduced = anima::reduce_keys(paced);
    const auto edited = anima::resample(reduced, 1 / original.interval);
    // A second concise workflow demonstrates phase-independent clip assembly.
    const auto closed = anima::make_loop(edited, std::min<std::size_t>(31, edited.frames()));
    const auto sequence = anima::stitch(closed, closed, std::min<std::size_t>(16, closed.frames()),
                                        anima::EventPolicy::Merge);
    std::size_t keys = 0;
    for (const auto &c : reduced.channels)
      keys += c.times.size();
    double max_position = 0, max_angle = 0, max_bone_error = 0,
           min_height = std::numeric_limits<double>::infinity();
    const auto rest = anima::rest_pose(original.skeleton);
    std::vector<anima::Mat4<double>> global;
    for (std::size_t f = 0; f < edited.frames(); ++f) {
      const auto expected = anima::sample(paced, edited.start + f * edited.interval);
      for (std::size_t j = 0; j < original.skeleton->size(); ++j) {
        max_position = std::max(
            max_position, (expected.local[j].translation - edited.frame(f)[j].translation).norm());
        max_angle = std::max(max_angle, anima::angular_distance(expected.local[j].rotation,
                                                                edited.frame(f)[j].rotation));
        max_bone_error = std::max(max_bone_error, std::abs(edited.frame(f)[j].translation.norm() -
                                                           rest.local[j].translation.norm()));
      }
      anima::forward_kinematics(*edited.skeleton, edited.frame(f), global);
      for (const auto &g : global)
        min_height = std::min(min_height, g(1, 3));
    }
    std::cout << "Edited " << edited.frames() << " frames; " << keys
              << " retained channel keys; stitched sequence " << sequence.frames() << " frames\n"
              << "Maximum local reduction errors: " << max_position << " m, " << max_angle
              << " rad; bone-length deviation: " << max_bone_error
              << " m; minimum joint height: " << min_height << " m\n";
    if (max_position > 1.001e-4 || max_angle > 1.001e-3)
      throw std::runtime_error("Key reduction exceeded source-sample tolerance");
    if (argc > 2) {
      std::string option = argv[2];
      if (option == "--export" && argc == 4) {
        std::filesystem::path dir = argv[3];
        std::filesystem::create_directories(dir);
        anima::save_bvh(dir / "edited.bvh", edited);
        anima::save_time_map(dir / "timing.csv", timing);
        anima::save_rigid_transform(dir / "placement.csv", anima::Transform{});
      }
#ifdef ANIMA_EDITING_VIEWER
      else {
        anima::ViewerOptions options;
        double time = a + .6;
        options.title = "libanima | Motion editing";
        if (option == "--capture" && argc == 5) {
          options.visible = false;
          options.frame_limit = 2;
          options.capture = argv[3];
          std::size_t used = 0;
          time = std::stod(argv[4], &used);
          if (used != std::string(argv[4]).size() || !std::isfinite(time) || time < a ||
              time > original.end())
            throw std::invalid_argument("Invalid capture time");
        } else if (option != "--view" || argc != 3)
          throw std::invalid_argument("Unknown editing viewer option");
        anima::Viewer viewer;
        viewer.add_motion(original, "Original timing");
        viewer.add_motion(edited, "Retimed + reduced keys");
        viewer.set_color(0, Eigen::Vector3f(.48f, .51f, .55f));
        viewer.set_color(1, Eigen::Vector3f(.30f, .46f, .64f));
        viewer.set_time(time);
        viewer.set_playing(options.visible);
        viewer.launch(options);
      }
#else
      else
        throw std::invalid_argument("Build the viewer to use --view or --capture");
#endif
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
