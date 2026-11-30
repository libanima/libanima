// SPDX-License-Identifier: MPL-2.0
#include <anima/asset_io.h>
#include <anima/io.h>
#include <iostream>
#ifdef ANIMA_EXAMPLE_VIEWER
#include <anima/viewer.h>
#endif
int main(int argc, char **argv) {
  try {
    std::filesystem::path input = "assets/interchange/arm.amc", output, capture;
    anima::AssetLoadOptions options;
    // The original example was authored at 30 Hz. Set the rate of your own AMC.
    options.amc.fps = 30;
    bool view = false;
    if (argc > 1)
      input = argv[1];
    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--view")
        view = true;
      else if (arg == "--asf" && i + 1 < argc)
        options.asf_path = argv[++i];
      else if (arg == "--fps" && i + 1 < argc)
        options.amc.fps = options.fps = options.fbx.bake_rate = options.usd.fps = std::stod(argv[++i]);
      else if (arg == "--usd-skeleton" && i + 1 < argc)
        options.usd.skeleton_path = argv[++i];
      else if (arg == "--usd-animation" && i + 1 < argc)
        options.usd.animation_paths.push_back(argv[++i]);
      else if (arg == "--clip" && i + 1 < argc)
        options.clip = std::stoul(argv[++i]);
      else if (arg == "--save" && i + 1 < argc)
        output = argv[++i];
      else if (arg == "--capture" && i + 1 < argc)
        capture = argv[++i];
      else
        throw std::invalid_argument("Use ASSET [--asf SKELETON] [--fps RATE] [--clip N] [--save "
                                    "MOTION.anima] [--usd-skeleton PRIM] [--usd-animation PRIM] "
                                    "[--capture IMAGE.png] [--view]");
    }
    const auto asset = anima::load_asset(input, options);
    std::cout << asset.character.skeleton->size() << " joints, " << asset.character.meshes.size()
              << " meshes, " << asset.character.clips.size() << " clips, "
              << asset.motion.motion.frames() << " selected samples\n";
    for (const auto &warning : asset.warnings)
      std::cout << warning << '\n';
    if (!output.empty())
      anima::save_motion(output, asset.motion);
    if (view || !capture.empty()) {
#ifdef ANIMA_EXAMPLE_VIEWER
      anima::Viewer viewer;
      viewer.import_motion(input, options);
      if (!asset.character.meshes.empty()) {
        viewer.set_mesh_visible(true);
        viewer.set_skeleton_visible(false);
      }
      viewer.set_time(asset.motion.motion.end());
      viewer.fit_camera();
      if (!capture.empty()) {
        anima::ViewerCapture image;
        image.width = 960;
        image.height = 640;
        image.begin = asset.motion.motion.end();
        viewer.capture_image(capture, image);
      }
      if (view)
        viewer.launch();
#else
      throw std::runtime_error("Rebuild with ANIMA_BUILD_VIEWER=ON for --view");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
