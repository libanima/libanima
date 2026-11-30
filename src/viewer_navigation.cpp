// SPDX-License-Identifier: MPL-2.0
// Original libanima camera navigation and orientation widget.
#include "viewer_internal.h"
#include <algorithm>
#include <cmath>
#include <imgui.h>
namespace anima {
namespace {
int view_index(ViewerView v) {
  int i = int(v);
  if (i < 0 || i > 3)
    throw std::invalid_argument("Unknown camera view");
  return i;
}
Eigen::Vector3f outward(const ViewerCamera &c) {
  return {std::cos(c.pitch) * std::sin(c.yaw), std::sin(c.pitch),
          std::cos(c.pitch) * std::cos(c.yaw)};
}
bool contains(const ViewerViewport &v, ImVec2 p) {
  return p.x >= v.x && p.x < v.x + v.width && p.y >= v.y && p.y < v.y + v.height;
}
} // namespace
ViewerCamera Viewer::view_camera(ViewerView view) const {
  int i = view_index(view);
  if (!i)
    return camera();
  auto c = impl_->ortho_cameras[i - 1];
  c.yaw = view == ViewerView::Side ? float(std::acos(-1.) / 2) : 0;
  c.pitch = view == ViewerView::Top ? float(std::acos(-1.) / 2) : 0;
  return c;
}
void Viewer::set_view_camera(ViewerView view, const ViewerCamera &c) {
  int i = view_index(view);
  if (!i) {
    set_camera(c);
    return;
  }
  if (!c.center.allFinite() || !std::isfinite(c.distance) || c.distance <= 0)
    throw std::invalid_argument("Invalid orthographic camera");
  impl_->ortho_cameras[i - 1] = c;
}
void Viewer::set_layout(ViewerLayout layout) {
  if (layout != ViewerLayout::Comparison && layout != ViewerLayout::FourViews)
    throw std::invalid_argument("Unknown viewer layout");
  impl_->layout = layout;
  impl_->navigation_view = -1;
}
ViewerLayout Viewer::layout() const {
  return impl_->layout;
}
void Viewer::set_orientation_cube_visible(bool visible) {
  impl_->orientation_cube = visible;
}
bool Viewer::orientation_cube_visible() const {
  return impl_->orientation_cube;
}
void Viewer::orient_camera(int axis, int sign) {
  if (axis < 0 || axis > 2 || (sign != -1 && sign != 1))
    throw std::invalid_argument("Expected a signed camera axis");
  orient_camera(Eigen::Vector3f(sign * Eigen::Vector3f::Unit(axis)));
}
void Viewer::orient_camera(const Eigen::Vector3f &direction) {
  const float magnitude = direction.cwiseAbs().maxCoeff();
  if (!direction.allFinite() || !(magnitude > 0))
    throw std::invalid_argument("Expected a finite nonzero camera direction");
  const auto d = (direction / magnitude).normalized().eval();
  auto c = camera();
  c.pitch = std::asin(std::clamp(d.y(), -1.f, 1.f));
  c.yaw = d.x() == 0 && d.z() == 0 ? 0 : std::atan2(d.x(), d.z());
  set_camera(c);
}
Eigen::Vector3f Viewer::camera_target(ViewerView view) const {
  return view == ViewerView::Perspective ? camera_target() : view_camera(view).center;
}
Eigen::Vector3f Viewer::camera_position(ViewerView view) const {
  auto c = view_camera(view);
  return camera_target(view) + c.distance * outward(c);
}
void Viewer::Impl::navigate(Viewer &v, const ViewerViewport &rect) {
  auto &io = ImGui::GetIO();
  bool inside = contains(rect, io.MousePos);
  if (!ImGui::IsMouseDown(0) && !ImGui::IsMouseDown(1) && !ImGui::IsMouseDown(2))
    navigation_view = -1;
  if (inside && !io.WantCaptureMouse && !cube_drag &&
      (ImGui::IsMouseClicked(0) || ImGui::IsMouseClicked(1) || ImGui::IsMouseClicked(2)))
    navigation_view = viewport_id;
  if (io.WantCaptureMouse || cube_drag)
    return;
  auto c = v.view_camera(rect.view);
  bool changed = false;
  if (navigation_view == viewport_id) {
    bool orbit =
        (ImGui::IsMouseDragging(0) && (io.KeyAlt || !viewport_input)) || ImGui::IsMouseDragging(2);
    if (orbit && rect.view == ViewerView::Perspective) {
      c.yaw -= io.MouseDelta.x * .008f;
      c.pitch = std::clamp(c.pitch + io.MouseDelta.y * .008f, -float(std::acos(-1.) / 2),
                           float(std::acos(-1.) / 2));
      changed = true;
    }
    if (ImGui::IsMouseDragging(1) || (orbit && rect.view != ViewerView::Perspective)) {
      Eigen::Vector3f right(std::cos(c.yaw), 0, -std::sin(c.yaw));
      Eigen::Vector3f up = outward(c).cross(right);
      Eigen::Vector3f shift = (-right * io.MouseDelta.x + up * io.MouseDelta.y) *
                              (2 * c.distance * std::tan(.42f) / float(rect.height));
      if (follow && rect.view == ViewerView::Perspective)
        follow_target.offset +=
            (scene_transform.rotation.conjugate() * shift.cast<double>()).cast<float>();
      else
        c.center += shift;
      changed = true;
    }
  }
  if (inside && io.MouseWheel != 0) {
    c.distance = std::clamp(c.distance * std::exp(-io.MouseWheel * .12f), .02f, 100000.f);
    changed = true;
  }
  if (changed)
    v.set_view_camera(rect.view, c);
}
void Viewer::Impl::orientation_widget(Viewer &viewer, const ViewerViewport &rect) {
  if (!orientation_cube || rect.view != ViewerView::Perspective || rect.width < 160 ||
      rect.height < 170)
    return;
  auto &io = ImGui::GetIO();
  const float cx = float(rect.x + rect.width - 76), cy = float(rect.y + 80), scale = 34;
  auto c = viewer.camera();
  auto z = outward(c);
  Eigen::Vector3f right(std::cos(c.yaw), 0, -std::sin(c.yaw)), up = z.cross(right);
  auto screen = [&](const Eigen::Vector3f &p) {
    return ImVec2(cx + scale * right.dot(p), cy - scale * up.dot(p));
  };
  struct Patch {
    std::vector<ImVec2> points;
    Eigen::Vector3f direction;
    int axis = -1; // Faces have text; chamfered edges and corners have their own snap direction.
    float depth = 0;
  };
  std::vector<Patch> patches;
  auto add = [&](std::vector<Eigen::Vector3f> vertices, Eigen::Vector3f normal, int axis = -1) {
    if (normal.normalized().dot(z) <= 1e-5f)
      return;
    Patch patch;
    patch.direction = normal;
    patch.axis = axis;
    for (const auto &p : vertices) {
      patch.points.push_back(screen(p));
      patch.depth += z.dot(p);
    }
    patch.depth /= float(vertices.size());
    float area = 0;
    for (std::size_t i = 0; i < patch.points.size(); ++i) {
      const auto &a = patch.points[i], &b = patch.points[(i + 1) % patch.points.size()];
      area += a.x * b.y - b.x * a.y;
    }
    if (area < 0)
      std::reverse(patch.points.begin(), patch.points.end());
    patches.push_back(std::move(patch));
  };
  const float bevel = .72f;
  for (int axis = 0; axis < 3; ++axis)
    for (int sign : {-1, 1}) {
      Eigen::Vector3f n = sign * Eigen::Vector3f::Unit(axis);
      Eigen::Vector3f a = bevel * Eigen::Vector3f::Unit((axis + 1) % 3),
                      b = bevel * Eigen::Vector3f::Unit((axis + 2) % 3);
      add({n - a - b, n + a - b, n + a + b, n - a + b}, n, axis);
    }
  for (int axis = 0; axis < 3; ++axis)
    for (int first : {-1, 1})
      for (int second : {-1, 1}) {
        const int a = (axis + 1) % 3, b = (axis + 2) % 3;
        Eigen::Vector3f n = first * Eigen::Vector3f::Unit(a) + second * Eigen::Vector3f::Unit(b);
        Eigen::Vector3f v =
            first * Eigen::Vector3f::Unit(a) + second * bevel * Eigen::Vector3f::Unit(b);
        Eigen::Vector3f w =
            first * bevel * Eigen::Vector3f::Unit(a) + second * Eigen::Vector3f::Unit(b);
        Eigen::Vector3f tip = bevel * Eigen::Vector3f::Unit(axis);
        add({v - tip, w - tip, w + tip, v + tip}, n);
      }
  for (int x : {-1, 1})
    for (int y : {-1, 1})
      for (int zsign : {-1, 1})
        add({{float(x), y * bevel, zsign * bevel},
             {x * bevel, float(y), zsign * bevel},
             {x * bevel, y * bevel, float(zsign)}},
            Eigen::Vector3f(float(x), float(y), float(zsign)));
  std::stable_sort(patches.begin(), patches.end(),
                   [](const auto &a, const auto &b) { return a.depth < b.depth; });
  int hit = -1;
  if (!io.WantCaptureMouse)
    for (std::size_t i = 0; i < patches.size(); ++i) {
      bool positive = false, negative = false;
      const auto &p = patches[i].points;
      for (std::size_t k = 0; k < p.size(); ++k) {
        auto a = p[k], b = p[(k + 1) % p.size()];
        float cross = (b.x - a.x) * (io.MousePos.y - a.y) - (b.y - a.y) * (io.MousePos.x - a.x);
        positive |= cross > 0;
        negative |= cross < 0;
      }
      if (!(positive && negative))
        hit = int(i);
    }
  ViewerViewport home{cx - 62, cy - 64, 25, 25};
  const bool home_hover = !io.WantCaptureMouse && contains(home, io.MousePos);
  auto *draw = ImGui::GetBackgroundDrawList();
  draw->PushClipRect(ImVec2(float(rect.x), float(rect.y)),
                     ImVec2(float(rect.x + rect.width), float(rect.y + rect.height)), true);
  // Soft compact shadow, then a neutral chamfered solid. Geometry and hit regions are identical.
  std::array<ImVec2, 24> shadow;
  for (std::size_t k = 0; k < shadow.size(); ++k) {
    float angle = float(k) * 2 * float(std::acos(-1.)) / float(shadow.size());
    shadow[k] = {cx + 40 * std::cos(angle), cy + 52 + 5 * std::sin(angle)};
  }
  draw->AddConvexPolyFilled(shadow.data(), int(shadow.size()), IM_COL32(45, 59, 76, 14));
  const char *labels[3][2] = {{"LEFT", "RIGHT"}, {"BOTTOM", "TOP"}, {"BACK", "FRONT"}};
  for (std::size_t i = 0; i < patches.size(); ++i) {
    const auto &patch = patches[i];
    const auto n = patch.direction.normalized().eval();
    float light =
        std::clamp(.76f + .17f * n.dot(z) + .12f * n.dot(up) - .06f * n.dot(right), .68f, 1.f);
    int value = int(246 * light);
    const bool selected = int(i) == hit;
    ImU32 fill = selected
                     ? IM_COL32(127, 184, 229, 255)
                     : IM_COL32(value, std::min(255, value + 3), std::min(255, value + 7), 255);
    draw->AddConvexPolyFilled(patch.points.data(), int(patch.points.size()), fill);
    draw->AddPolyline(patch.points.data(), int(patch.points.size()),
                      selected ? IM_COL32(55, 119, 174, 255) : IM_COL32(114, 126, 140, 255),
                      ImDrawFlags_Closed, 1.f);
    if (patch.axis < 0 || n.dot(z) < .18f)
      continue;
    const int sign = patch.direction[patch.axis] > 0 ? 1 : -1;
    Eigen::Vector3f u, v;
    if (patch.axis == 0) {
      u = -sign * Eigen::Vector3f::UnitZ();
      v = Eigen::Vector3f::UnitY();
    } else if (patch.axis == 1) {
      u = Eigen::Vector3f::UnitX();
      v = -sign * Eigen::Vector3f::UnitZ();
    } else {
      u = sign * Eigen::Vector3f::UnitX();
      v = Eigen::Vector3f::UnitY();
    }
    const auto label = labels[patch.axis][sign > 0];
    float font_size = 16;
    auto size = ImGui::GetFont()->CalcTextSizeA(font_size, FLT_MAX, 0, label);
    font_size *= std::min(1.f, (2 * bevel * scale - 6) / size.x);
    size = ImGui::GetFont()->CalcTextSizeA(font_size, FLT_MAX, 0, label);
    // Transform glyph vertices into each face plane, so adjoining labels cannot collide.
    const int first_vertex = draw->VtxBuffer.Size;
    draw->AddText(ImGui::GetFont(), font_size, ImVec2(cx - size.x / 2, cy - size.y / 2),
                  IM_COL32(43, 53, 65, 255), label);
    for (int j = first_vertex; j < draw->VtxBuffer.Size; ++j) {
      const auto p = draw->VtxBuffer[j].pos;
      draw->VtxBuffer[j].pos = screen(n + u * ((p.x - cx) / scale) - v * ((p.y - cy) / scale));
    }
  }
  if (home_hover)
    draw->AddRectFilled(ImVec2(float(home.x), float(home.y)),
                        ImVec2(float(home.x + home.width), float(home.y + home.height)),
                        IM_COL32(214, 231, 245, 240), 4);
  ImU32 ink = home_hover ? IM_COL32(49, 101, 145, 255) : IM_COL32(101, 115, 130, 230);
  const float hx = float(home.x + 12), hy = float(home.y + 12);
  draw->AddLine({hx - 8, hy}, {hx, hy - 7}, ink, 1.7f);
  draw->AddLine({hx, hy - 7}, {hx + 8, hy}, ink, 1.7f);
  draw->AddPolyline(
      std::array<ImVec2, 4>{
          {{hx - 5, hy - 1}, {hx - 5, hy + 7}, {hx + 5, hy + 7}, {hx + 5, hy - 1}}}
          .data(),
      4, ink, ImDrawFlags_None, 1.7f);
  draw->AddRectFilled({hx - 1.5f, hy + 2}, {hx + 1.5f, hy + 7}, ink);
  const char *mode = "PERSPECTIVE";
  const float size = 10;
  auto extent = ImGui::GetFont()->CalcTextSizeA(size, FLT_MAX, 0, mode);
  draw->AddText(ImGui::GetFont(), size, {cx - extent.x / 2, cy + 62}, IM_COL32(100, 113, 128, 255),
                mode);
  draw->PopClipRect();
  if (hit >= 0 || home_hover)
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  if ((hit >= 0 || home_hover) && ImGui::IsMouseClicked(0)) {
    cube_drag_view = viewport_id;
    cube_drag = true;
    cube_home_pressed = home_hover;
    viewport_input = true;
    navigation_view = -1;
  }
  if (cube_drag && cube_drag_view == viewport_id) {
    viewport_input = true;
    if (!cube_home_pressed && ImGui::IsMouseDragging(0)) {
      c.yaw -= io.MouseDelta.x * .008f;
      c.pitch = std::clamp(c.pitch + io.MouseDelta.y * .008f, -float(std::acos(-1.) / 2),
                           float(std::acos(-1.) / 2));
      viewer.set_camera(c);
    }
    if (ImGui::IsMouseReleased(0)) {
      if (io.MouseDragMaxDistanceSqr[0] < 16) {
        if (cube_home_pressed && home_hover)
          viewer.orient_camera(Eigen::Vector3f(1, 1, 1));
        else if (!cube_home_pressed && hit >= 0)
          viewer.orient_camera(patches[std::size_t(hit)].direction);
      }
      cube_drag = false;
      cube_home_pressed = false;
      viewport_input = true;
    }
  }
}
} // namespace anima
