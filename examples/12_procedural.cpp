// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "procedural.h"
#ifdef ANIMA_PROCEDURAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
int main(int argc, char **argv) {
  try {
    const std::string kind = argc > 1 ? argv[1] : "humanoid";
    auto example = kind == "hand" ? examples::hand() : examples::locomotion(kind);
    anima::ContactDetectionOptions detection;
    detection.max_height = .05;
    auto contacts = anima::detect_contacts(example.motion, example.feet, detection);
    double below = 0;
    for (std::size_t f = 0; f < example.motion.frames(); ++f)
      for (const auto &p :
           anima::joint_positions(anima::sample(example.motion, f * example.motion.interval)))
        below = std::max(below, -p.y());
    if (below > 1e-8)
      throw std::runtime_error("Procedural skeleton penetrates ground");
    std::cout << kind << ": " << example.motion.skeleton->size() << " joints, "
              << example.motion.frames() << " frames, " << contacts.contacts.size()
              << " detected stance intervals\n";
    if (argc == 4 && std::string(argv[2]) == "--export") {
      // BVH stores skeletal motion but cannot retain the generated stance events.
      auto exported = example.motion;
      exported.events.clear();
      anima::save_bvh(argv[3], exported);
      std::cout << "Saved skeletal motion to " << argv[3] << " (BVH omits stance events)\n";
      return 0;
    }
    if (argc > 2) {
#ifdef ANIMA_PROCEDURAL_VIEWER
      anima::Viewer viewer;
      auto layer = viewer.add_motion(example.motion, kind);
      viewer.set_contacts(layer, contacts);
      auto camera = viewer.camera();
      if (kind == "hand") {
        camera.pitch = 1.15f;
        camera.yaw = .05f;
        camera.distance *= .8f;
      } else if (kind != "humanoid" && kind != "humanoid-hands") {
        camera.yaw = 1.15f;
        camera.pitch = .20f;
        camera.distance *= .8f;
      }
      viewer.set_camera(camera);
      if (kind != "hand")
        viewer.set_follow(true);
      anima::ViewerOptions options;
      options.title = "libanima | Original procedural characters";
      options.width = 960;
      options.height = 720;
      std::string mode = argv[2];
      if (mode == "--capture" && argc == 5) {
        options.visible = false;
        options.frame_limit = 1;
        options.capture = argv[3];
        options.show_controls = false;
        options.show_labels = false;
        viewer.set_playing(false);
        viewer.set_time(std::stod(argv[4]));
      } else if (mode == "--sequence" && argc == 4) {
        options.visible = false;
        options.frame_limit = int(example.motion.frames());
        options.fixed_step = example.motion.interval;
        options.sequence = argv[3];
        options.show_controls = false;
        options.show_labels = false;
      } else if (mode != "--view")
        throw std::invalid_argument(
            "Expected --view, --capture file.ppm time, or --sequence directory");
      viewer.launch(options);
#else
      throw std::runtime_error("Build with ANIMA_BUILD_VIEWER=ON");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
