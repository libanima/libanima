// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/asset_io.h>
#include <anima/viewer.h>
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: anima_character model.{glb,gltf,fbx,obj} [--clip N] [--time seconds] [--capture "
                   "image.ppm] [--hidden] [--compare] [--mesh] [--gpu] [--dq]\n";
      return 1;
    }
    anima::ViewerOptions options;
    size_t clip = 0;
    double time = 0;
    bool compare = false, mesh = false, gpu = false, dq = false;
    std::string head_joint;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--hidden") {
        options.visible = false;
        options.throw_on_render_error = true;
        options.frame_limit = 2;
      } else if (a == "--clip" && i + 1 < argc)
        clip = std::stoul(argv[++i]);
      else if (a == "--time" && i + 1 < argc)
        time = std::stod(argv[++i]);
      else if (a == "--capture" && i + 1 < argc)
        options.capture = argv[++i];
      else if (a == "--head-joint" && i + 1 < argc)
        head_joint = argv[++i];
      else if (a == "--gpu")
        gpu = true;
      else if (a == "--dq")
        dq = true;
      else if (a == "--mesh")
        mesh = true;
      else if (a == "--compare")
        compare = true;
      else
        throw std::invalid_argument("Unknown/incomplete argument");
    }
    auto character = anima::load_asset(argv[1]).character;
    std::cout << character.name << ": " << character.skeleton->size() << " nodes, "
              << character.meshes.size() << " meshes, " << character.clips.size() << " clips\n";
    for (const auto &warning : character.warnings)
      std::cout << warning << '\n';
    anima::Viewer viewer;
    viewer.add_character(character, clip);
    if (compare)
      viewer.add_character(character, anima::smooth(viewer.motion(0), 5), "Smoothed");
    for (std::size_t layer = 0; layer < (compare ? 2u : 1u); ++layer)
      viewer.set_deformation(
          layer, dq ? anima::SkinningMethod::DualQuaternion : anima::SkinningMethod::LinearBlend,
          gpu ? anima::SkinningBackend::GPU : anima::SkinningBackend::CPU);
    if (!head_joint.empty())
      viewer.set_head_joint(0, character.skeleton->find_joint(head_joint));
    viewer.set_mesh_visible(mesh);
    viewer.set_skeleton_visible(!mesh);
    viewer.set_time(time);
    if (!options.visible)
      viewer.set_playing(false);
    viewer.launch(options);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
