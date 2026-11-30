// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "deformation_scene.h"
#include <iostream>
#ifdef ANIMA_DEFORMATION_VIEWER
#include <anima/viewer.h>
#endif
int main(int argc, char **argv) {
  try {
    const auto scene = deformation_scene();
    double maximum_difference = 0;
    for (std::size_t f = 0; f < scene.second.frames(); ++f) {
      const auto pose = anima::sample(scene.second, f * scene.second.interval);
      const auto linear = anima::deform_mesh(scene.first.meshes[0], pose);
      const auto dual =
          anima::deform_mesh(scene.first.meshes[0], pose, anima::SkinningMethod::DualQuaternion);
      maximum_difference = std::max(
          maximum_difference, (linear.positions - dual.positions).rowwise().norm().maxCoeff());
    }
    std::cout << scene.second.frames() << " poses; max LBS/DQ vertex difference "
              << maximum_difference << " m\n";
    if (argc > 1) {
#ifdef ANIMA_DEFORMATION_VIEWER
      anima::ViewerOptions options;
      options.title = "libanima | Deformation comparison";
      options.throw_on_render_error = true;
      double time = 1;
      bool backends = false;
      for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--view") {
        } else if (a == "--backends")
          backends = true;
        else if (a == "--capture" && i + 2 < argc) {
          options.visible = false;
          options.frame_limit = 1;
          options.capture = argv[++i];
          time = std::stod(argv[++i]);
        } else
          throw std::invalid_argument(
              "Usage: anima_deformation [--view | --capture image.ppm seconds] [--backends]");
      }
      anima::Viewer viewer;
      const auto a = viewer.add_character(scene.first, scene.second, "Linear | CPU");
      const auto b = viewer.add_character(scene.first, scene.second,
                                          backends ? "Linear | GPU" : "Dual quaternion | GPU");
      viewer.set_deformation(a, anima::SkinningMethod::LinearBlend);
      viewer.set_deformation(
          b, backends ? anima::SkinningMethod::LinearBlend : anima::SkinningMethod::DualQuaternion,
          anima::SkinningBackend::GPU);
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      viewer.set_time(time);
      if (!options.visible)
        viewer.set_playing(false);
      viewer.launch(options);
#else
      throw std::invalid_argument("Enable ANIMA_BUILD_VIEWER for rendering");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
