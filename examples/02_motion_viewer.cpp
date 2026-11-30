// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/anima.h>
#include <anima/viewer.h>
#include <cctype>
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: anima_view "
                   "asset.{bvh,fbx,glb,gltf,obj,asf,amc,c3d,usd,usdz,anima,animmap} [--compare] "
                   "[--unit-scale value] [--up auto|x|y|z|-x|-y|-z] [--hidden] "
                   "[--frames n] [--capture frame.ppm] [--time seconds] [--overlay] "
                   "[--four-views] [--clip n] [--asf skeleton.asf] [--c3d-rig skeleton.json] "
                   "[--geometry-time seconds] "
                   "[--bvh-companion] [--fps rate] [--textures directory]\n";
      return 2;
    }
    anima::ViewerOptions options;
    anima::AssetLoadOptions import;
    import.auto_bvh_up = true;
    bool comparison = false, overlay = false, four_views = false;
    double time = 0;
    std::optional<double> scale, geometry_time;
    std::optional<std::string> source_up;
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--compare")
        comparison = true;
      else if (arg == "--four-views")
        four_views = true;
      else if (arg == "--hidden")
        options.visible = false;
      else if (arg == "--overlay")
        overlay = true;
      else if (arg == "--frames" && i + 1 < argc)
        options.frame_limit = std::stoi(argv[++i]);
      else if (arg == "--capture" && i + 1 < argc)
        options.capture = argv[++i];
      else if (arg == "--geometry-time" && i + 1 < argc)
        geometry_time = std::stod(argv[++i]);
      else if (arg == "--unit-scale" && i + 1 < argc)
        scale = std::stod(argv[++i]);
      else if (arg == "--up" && i + 1 < argc) {
        const std::string up = argv[++i];
        source_up = up;
        anima::set_source_up(import, argv[1], up);
      } else if (arg == "--clip" && i + 1 < argc)
        import.clip = std::stoul(argv[++i]);
      else if (arg == "--asf" && i + 1 < argc)
        import.asf_path = argv[++i];
      else if (arg == "--c3d-rig" && i + 1 < argc)
        import.c3d_rig = argv[++i];
      else if (arg == "--bvh-companion") {
        import.bvh_companion = true;
        import.auto_bvh_up = false;
      } else if (arg == "--usd-skeleton" && i + 1 < argc)
        import.usd.skeleton_path = argv[++i];
      else if (arg == "--usd-animation" && i + 1 < argc)
        import.usd.animation_paths.emplace_back(argv[++i]);
      else if (arg == "--textures" && i + 1 < argc) {
        import.fbx.texture_directory = argv[++i];
        import.obj.resources.texture_directory = import.fbx.texture_directory;
      } else if (arg == "--fps" && i + 1 < argc) {
        anima::set_import_rate(import, std::stod(argv[++i]));
      } else if (arg == "--time" && i + 1 < argc)
        time = std::stod(argv[++i]);
      else
        throw std::invalid_argument("Unknown or incomplete option: " + arg);
    }
    if (!options.visible && options.frame_limit <= 0)
      throw std::invalid_argument("Hidden viewing requires a positive --frames limit");
    if (scale || source_up || geometry_time) {
      auto ext = std::filesystem::path(argv[1]).extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(),
                     [](unsigned char c) { return char(std::tolower(c)); });
      if (geometry_time) {
        if (ext == ".fbx") {
          import.fbx.geometry_sample_time = geometry_time;
          import.fbx.geometry_animation = import.clip;
        } else if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz")
          import.usd.geometry_sample_time = geometry_time;
        else
          throw std::invalid_argument("--geometry-time requires FBX or USD");
        import.clip = 0;
      }
      if (scale && ext == ".bvh")
        import.bvh.unit_scale = *scale;
      else if (scale && ext == ".obj")
        import.obj.unit_scale = *scale;
      else if (scale && (ext == ".asf" || ext == ".amc"))
        import.asf.unit_scale = *scale;
      else if (scale && ext == ".c3d")
        import.c3d.metres_per_unit = *scale;
      else if (scale)
        throw std::invalid_argument("--unit-scale applies to BVH, OBJ, ASF/AMC, and C3D");
    }
    auto asset = anima::load_asset(argv[1], import);
    for (const auto &warning : asset.warnings)
      std::cerr << warning << '\n';
    if (const auto up = asset.motion.metadata.find("source_up_axis");
        up != asset.motion.metadata.end())
      options.title = "libanima | " + std::filesystem::path(argv[1]).filename().string() +
                      " | inferred " + up->second + " up, displayed Y up";
    anima::Viewer viewer;
    viewer.add_character(asset.character, asset.motion.motion, "Original");
    if (comparison)
      viewer.add_character(asset.character, anima::smooth(asset.motion.motion, 4), "Smoothed");
    if (!asset.character.meshes.empty()) {
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
    }
    viewer.set_time(time);
    viewer.set_overlay(overlay);
    if (four_views) viewer.set_layout(anima::ViewerLayout::FourViews);
    if (!options.visible) {
      viewer.set_playing(false);
      options.fixed_step = 1.0 / 60.0;
    }
    viewer.launch(options);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
