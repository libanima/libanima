// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/viewer.h>
#include <imgui.h>
#include <iostream>
using namespace anima;
void require(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
int main(int argc, char **argv) {
  try {
    Viewer v;
    v.add_motion(examples::locomotion("humanoid", .2, 1, 30).motion);
    v.set_playing(false);
    v.set_time(.3);
    v.set_camera({{0, .85f, 0}, .7f, .25f, 3.3f});
    v.set_layout(ViewerLayout::FourViews);
    const auto original = v.camera();
    for (auto view :
         {ViewerView::Front, ViewerView::Top, ViewerView::Side, ViewerView::Perspective}) {
      ViewerViewport rect{400, 30, 700, 450, view};
      const Eigen::Vector3d point(.1, .8, .1);
      auto p = v.project(point, rect);
      require(bool(p), "Projection failed");
      auto ray = v.screen_ray(p->head<2>(), rect);
      require(ray.direction.cross(point - ray.origin).norm() < 1e-6, "Projection/ray mismatch");
      if (view != ViewerView::Perspective) {
        auto other = v.screen_ray({500, 200}, rect);
        require(ray.direction.isApprox(other.direction, 1e-9), "Orthographic rays not parallel");
        auto c = v.view_camera(view);
        c.center.x() += .2f;
        c.distance = 2.7f;
        v.set_view_camera(view, c);
        require(v.camera().center.isApprox(original.center),
                "Ortho navigation changed perspective");
      }
    }
    for (int axis = 0; axis < 3; ++axis)
      for (int sign : {-1, 1}) {
        v.orient_camera(axis, sign);
        auto direction = (v.camera_position() - v.camera_target()).normalized();
        require(direction.isApprox(sign * Eigen::Vector3f::Unit(axis), 1e-6f), "Cube axis snap");
        auto p = v.project({0, .85, 0}, {0, 0, 800, 600});
        require(p && p->allFinite(), "Exact pole projection is singular");
      }
    for (int x : {-1, 0, 1})
      for (int y : {-1, 0, 1})
        for (int z : {-1, 0, 1}) {
          if (!(x || y || z))
            continue;
          Eigen::Vector3f requested{float(x), float(y), float(z)};
          v.orient_camera(requested);
          require((v.camera_position() - v.camera_target())
                      .normalized()
                      .isApprox(requested.normalized(), 1e-6f),
                  "Face, edge, or corner direction snap");
          require(v.camera().center.isApprox(original.center) &&
                      v.camera().distance == original.distance,
                  "Direction snap changed focus or zoom");
        }
    if (argc > 1) {
      std::filesystem::path out = argv[1];
      std::filesystem::create_directories(out);
      v.save_session(out / "session.json");
      Viewer loaded;
      loaded.load_session(out / "session.json");
      require(loaded.layout() == ViewerLayout::FourViews, "Layout session lost");
      require(loaded.view_camera(ViewerView::Top)
                  .center.isApprox(v.view_camera(ViewerView::Top).center),
              "Camera session lost");
      if (argc > 2 && std::string(argv[2]) == "--render") {
        v.set_layout(ViewerLayout::Comparison);
        v.set_camera(original);
        int frame = 0;
        ViewerCamera before_drag, front_before;
        std::size_t prop = 0;
        Transform prop_start;
        Eigen::Vector2d end;
        v.on_controls = [&](Viewer &viewer) {
          auto &io = ImGui::GetIO();
          ++frame;
          // 1450x900 window. Front face center of the original perspective cube.
          if (frame == 2)
            io.AddMousePosEvent(1374 - 34 * std::sin(original.yaw),
                                80 + 34 * std::sin(original.pitch) * std::cos(original.yaw));
          if (frame == 4)
            io.AddMouseButtonEvent(0, true);
          if (frame == 6)
            io.AddMouseButtonEvent(0, false);
          if (frame == 8) {
            require(std::abs(viewer.camera().yaw) < 1e-5 && std::abs(viewer.camera().pitch) < 1e-5,
                    "Cube face click failed");
            require(viewer.selection().kind == ViewerSelectionKind::None,
                    "Cube click selected scene");
            before_drag = viewer.camera();
            io.AddMousePosEvent(1374, 80);
          }
          if (frame == 10)
            io.AddMouseButtonEvent(0, true);
          if (frame == 12)
            io.AddMousePosEvent(1404, 98);
          if (frame == 14)
            io.AddMouseButtonEvent(0, false);
          if (frame == 16) {
            require(std::abs(viewer.camera().yaw - before_drag.yaw) > .1f, "Cube drag failed");
            require(!viewer.can_undo(), "Navigation entered document undo history");
            viewer.set_layout(ViewerLayout::FourViews);
            front_before = viewer.view_camera(ViewerView::Front);
            before_drag = viewer.camera();
            io.AddMousePosEvent(600, 180);
          }
          if (frame == 18)
            io.AddMouseButtonEvent(1, true);
          if (frame == 20)
            io.AddMousePosEvent(630, 205);
          if (frame == 22)
            io.AddMouseButtonEvent(1, false);
          if (frame == 24) {
            require(!viewer.view_camera(ViewerView::Front).center.isApprox(front_before.center),
                    "Front pan failed");
            require(viewer.camera().center.isApprox(before_drag.center),
                    "Front pan changed perspective");
            viewer.set_view_camera(ViewerView::Front, front_before);
          }
          ViewerViewport front{350, 0, 550, 450, ViewerView::Front};
          if (frame == 26) {
            prop_start.translation = {.6, .8, .25};
            prop = viewer.add_object(examples::box({.15, .15, .15}), "Navigation test", prop_start);
            viewer.select({ViewerSelectionKind::Object, 0, prop});
            auto start = viewer.project(prop_start.translation, front)->head<2>().eval();
            end = viewer.project(prop_start.translation + Eigen::Vector3d(.12, .08, 0), front)
                      ->head<2>();
            io.AddMousePosEvent(float(start.x()), float(start.y()));
          }
          if (frame == 28)
            io.AddMouseButtonEvent(0, true);
          if (frame == 30)
            io.AddMousePosEvent(float(end.x()), float(end.y()));
          if (frame == 32)
            io.AddMouseButtonEvent(0, false);
          if (frame == 34) {
            require((viewer.object(prop).placement.translation - prop_start.translation -
                     Eigen::Vector3d(.12, .08, 0))
                            .norm() < 2 * viewer.view_camera(ViewerView::Front).distance *
                                          std::tan(.42) / front.height,
                    "Front edit routed incorrectly");
            require(viewer.undo(), "Four-view edit missing undo");
            viewer.select({});
          }
          auto cube_point = [&](const Eigen::Vector3f &point) {
            Eigen::Vector3f right(std::cos(original.yaw), 0, -std::sin(original.yaw));
            Eigen::Vector3f outward(std::cos(original.pitch) * std::sin(original.yaw),
                                    std::sin(original.pitch),
                                    std::cos(original.pitch) * std::cos(original.yaw));
            auto up = outward.cross(right);
            io.AddMousePosEvent(1374 + 34 * right.dot(point), 80 - 34 * up.dot(point));
          };
          if (frame == 36) {
            viewer.set_layout(ViewerLayout::Comparison);
            viewer.set_camera(original);
            cube_point({.86f, 0, .86f});
          }
          if (frame == 38)
            io.AddMouseButtonEvent(0, true);
          if (frame == 40)
            io.AddMouseButtonEvent(0, false);
          if (frame == 42) {
            require((viewer.camera_position() - viewer.camera_target())
                        .normalized()
                        .isApprox(Eigen::Vector3f(1, 0, 1).normalized(), 1e-5f),
                    "Cube edge click failed");
            viewer.set_camera(original);
            cube_point(Eigen::Vector3f::Constant((1 + 2 * .72f) / 3));
          }
          if (frame == 44)
            io.AddMouseButtonEvent(0, true);
          if (frame == 46)
            io.AddMouseButtonEvent(0, false);
          if (frame == 48) {
            require((viewer.camera_position() - viewer.camera_target())
                        .normalized()
                        .isApprox(Eigen::Vector3f::Ones().normalized(), 1e-5f),
                    "Cube corner click failed");
            viewer.orient_camera(2, -1);
            io.AddMousePosEvent(1324, 28);
          }
          if (frame == 50)
            io.AddMouseButtonEvent(0, true);
          if (frame == 52)
            io.AddMouseButtonEvent(0, false);
          if (frame == 54) {
            require((viewer.camera_position() - viewer.camera_target())
                        .normalized()
                        .isApprox(Eigen::Vector3f::Ones().normalized(), 1e-5f),
                    "Cube Home click failed");
            viewer.set_layout(ViewerLayout::FourViews);
            io.AddMousePosEvent(350, 400);
          }
        };
        ViewerOptions options;
        options.visible = false;
        options.width = 1450;
        options.height = 900;
        options.frame_limit = 58;
        options.capture = out / "four-views.png";
        options.throw_on_render_error = true;
        v.launch(options);
      }
    }
    std::cout << "Camera navigation checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
