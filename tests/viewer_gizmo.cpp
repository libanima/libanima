// SPDX-License-Identifier: MPL-2.0
// Native hidden-window pointer replay. Requires a window server.
#include "../examples/procedural.h"
#include <anima/viewer.h>
#include <imgui.h>
#include <iostream>
using namespace anima;
void require(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 1;
    Viewer v;
    v.add_motion(examples::locomotion("humanoid", .2, 1, 30).motion);
    Transform t;
    t.translation = {.65, 0, .3};
    auto object = v.add_object(examples::box({.35, .55, .35}), "Prop", t);
    v.set_camera({{.2f, .8f, .2f}, .65f, .2f, 3.7f});
    v.set_playing(false);
    v.set_time(.3);
    v.select({ViewerSelectionKind::Object, 0, object});
    ViewerViewport viewport{350, 0, 1100, 900};
    Eigen::Vector2d start, end;
    Transform base = t;
    int frame = 0;
    bool moved = false, rotated = false, scaled = false, cancelled = false;
    auto cursor = [&](Eigen::Vector2d p) {
      ImGui::GetIO().AddMousePosEvent(float(p.x()), float(p.y()));
    };
    auto begin_axis = [&](ViewerTransformMode mode, double amount) {
      v.set_transform_mode(mode);
      base = v.object(object).placement;
      auto projected = v.project(base.translation, viewport);
      double length = projected->z() * 2 * std::tan(.42) * 72 / viewport.height;
      Eigen::Vector3d axis = mode == ViewerTransformMode::Scale
                                 ? base.rotation * Eigen::Vector3d::UnitX()
                                 : Eigen::Vector3d::UnitX();
      start = v.project(base.translation + .65 * length * axis, viewport)->head<2>();
      end = v.project(
                 base.translation +
                     (.65 * length + amount * (mode == ViewerTransformMode::Scale ? length : 1)) *
                         axis,
                 viewport)
                ->head<2>();
      cursor(start);
    };
    v.on_controls = [&](Viewer &viewer) {
      auto &io = ImGui::GetIO();
      ++frame;
      if (frame == 2)
        begin_axis(ViewerTransformMode::Translate, .2);
      if (frame == 4 || frame == 14 || frame == 24 || frame == 34)
        io.AddMouseButtonEvent(0, true);
      if (frame == 6 || frame == 16 || frame == 26 || frame == 36)
        cursor(end);
      if (frame == 8 || frame == 18 || frame == 28 || frame == 39)
        io.AddMouseButtonEvent(0, false);
      if (frame == 10) {
        require(std::abs(viewer.object(object).placement.translation.x() -
                         (t.translation.x() + .2)) < .002,
                "Native translate drag failed");
        require(viewer.can_undo(), "Native drag missing undo");
        moved = true;
      }
      if (frame == 12) {
        viewer.set_transform_mode(ViewerTransformMode::Rotate);
        base = viewer.object(object).placement;
        double length = viewer.project(base.translation, viewport)->z() * 2 * std::tan(.42) * 72 /
                        viewport.height;
        Eigen::Vector3d radial = length * Eigen::Vector3d(std::cos(.7), 0, std::sin(.7));
        start = viewer.project(base.translation + radial, viewport)->head<2>();
        end = viewer
                  .project(base.translation +
                               Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitY()) * radial,
                           viewport)
                  ->head<2>();
        cursor(start);
      }
      if (frame == 20) {
        auto q =
            Eigen::Quaterniond(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitY())) * base.rotation;
        require(viewer.object(object).placement.rotation.angularDistance(q) < .01,
                "Native rotation ring failed");
        rotated = true;
      }
      if (frame == 22)
        begin_axis(ViewerTransformMode::Scale, .25);
      if (frame == 30) {
        require(std::abs(viewer.object(object).placement.scale.x() - 1.25) < .01,
                "Native local-axis scale failed");
        scaled = true;
      }
      if (frame == 32)
        begin_axis(ViewerTransformMode::Translate, .15);
      if (frame == 38)
        io.AddKeyEvent(ImGuiKey_Escape, true);
      if (frame == 40)
        io.AddKeyEvent(ImGuiKey_Escape, false);
      if (frame == 42) {
        require(viewer.object(object).placement.matrix().isApprox(base.matrix(), 1e-8),
                "Escape failed to cancel native drag");
        cancelled = true;
        viewer.select({ViewerSelectionKind::Object, 0, object});
      }
    };
    ViewerOptions options;
    options.width = 1450;
    options.height = 900;
    options.visible = false;
    options.frame_limit = 44;
    options.fixed_step = 1. / 60;
    options.capture = argv[1];
    options.throw_on_render_error = true;
    v.launch(options);
    require(moved && rotated && scaled && cancelled, "Native replay incomplete");
    require(v.undo() && v.undo() && v.undo(), "Expected three undo steps");
    require(v.object(object).placement.matrix().isApprox(t.matrix(), 1e-8),
            "One undo per drag did not restore initial prop");
    require(!v.can_undo(), "Drag created extra undo steps");
    std::cout << "Native translation, rotation, local scale, Escape cancellation, and gesture "
                 "history passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
