// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
#include <anima/anima.h>
#ifdef STARTER_WITH_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>

int main(int argc, char **argv) {
  try {
    if (argc < 3 || argc > 4) {
      std::cerr << "Usage: anima_starter input.bvh output.bvh [--view]\n";
      return 2;
    }
    const bool show = argc == 4 && std::string(argv[3]) == "--view";
    if (argc == 4 && !show)
      throw std::invalid_argument("Expected --view");
#ifndef STARTER_WITH_VIEWER
    if (show)
      throw std::invalid_argument("Configure with STARTER_WITH_VIEWER=ON to display motion");
#endif
    auto motion = anima::load_bvh(argv[1]);
    auto edited = anima::smooth(motion, 4);
    anima::save_bvh(argv[2], edited);
    std::cout << edited.frames() << " frames; " << edited.skeleton->size() << " joints; saved "
              << argv[2] << '\n';
#ifdef STARTER_WITH_VIEWER
    if (show) {
      anima::Viewer viewer;
      auto original = viewer.add_motion(motion, "Original");
      auto smoothed = viewer.add_motion(edited, "Smoothed");
      viewer.set_color(original, Eigen::Vector3f(.48f, .51f, .55f));
      viewer.set_color(smoothed, Eigen::Vector3f(.30f, .46f, .64f));
      viewer.launch();
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
