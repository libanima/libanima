// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/viewer.h>
#include <imgui.h>
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    if (argc != 2 && argc != 4)
      return 1;
    Viewer v;
    v.add_motion(examples::locomotion("humanoid", .2, 1).motion);
    v.set_asset_directory(argv[1]);
    if (v.asset_library().entries.empty())
      throw std::runtime_error("Empty source inventory");
    v.begin_edit("Import motion");
    auto layer = v.import_motion(std::filesystem::path(argv[1]) / "reach.bvh");
    v.commit_edit();
    if (layer != 1 || v.motion(1).frames() < 2 || !v.can_undo())
      throw std::runtime_error("Import failed");
    v.undo();
    if (v.layer_count() != 1)
      throw std::runtime_error("Import undo");
    v.redo();
    if (v.layer_count() != 2)
      throw std::runtime_error("Import redo");
    v.load_character = [](const auto &) { return examples::box({.2, .3, .4}); };
    auto c = v.import_motion("custom.fixture");
    if (c != 2)
      throw std::runtime_error("Custom adapter rest pose import");
    if (argc == 4 && std::string(argv[2]) == "--capture") {
      Viewer display;
      display.add_motion(examples::locomotion("humanoid", .2, 1).motion, "Motion library");
      display.set_asset_directory(argv[1]);
      display.set_playing(false);
      display.set_time(.4);
      display.on_controls = [](Viewer &) {
        ImGui::GetStateStorage()->SetInt(ImGui::GetID("Motion library"), 1);
      };
      ViewerOptions options;
      options.width = 1450;
      options.height = 1100;
      options.frame_limit = 3;
      options.visible = false;
      options.throw_on_render_error = true;
      options.capture = argv[3];
      display.launch(options);
      display.begin_edit("Inspect curves");
      display.on_controls = [](Viewer &) {
        ImGui::GetStateStorage()->SetInt(ImGui::GetID("Curves and keys"), 1);
      };
      options.capture.clear();
      display.launch(options);
      display.commit_edit();
      if (display.can_undo())
        throw std::runtime_error("Curve inspection created undo history");
    }
    std::cout << "Viewer inventory, BVH import, undo/redo, and custom loader passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
