// SPDX-License-Identifier: MPL-2.0
// Original libanima viewport widgets; no ImGuizmo source or dependency.
#include "viewer_internal.h"
#include <algorithm>
#include <anima/setup.h>
#include <cmath>
#include <imgui.h>
namespace anima {
namespace {
ImVec2 pixel(const Eigen::Vector3d &v) {
  return ImVec2(float(v.x()), float(v.y()));
}
double segment_distance(const Eigen::Vector2d &p, const Eigen::Vector2d &a,
                        const Eigen::Vector2d &b) {
  Eigen::Vector2d d = b - a;
  double u = d.squaredNorm() > 1e-8 ? std::clamp((p - a).dot(d) / d.squaredNorm(), 0., 1.) : 0;
  return (p - a - u * d).norm();
}
std::optional<Eigen::Vector3d> plane_point(const ViewerRay &ray, const Eigen::Vector3d &center,
                                           const Eigen::Vector3d &normal) {
  double d = normal.dot(ray.direction);
  if (std::abs(d) < 1e-5)
    return {};
  double t = normal.dot(center - ray.origin) / d;
  if (t < 0)
    return {};
  return ray.origin + t * ray.direction;
}
std::optional<double> axis_parameter(const ViewerRay &ray, const Eigen::Vector3d &center,
                                     const Eigen::Vector3d &axis) {
  double b = axis.dot(ray.direction), den = 1 - b * b;
  if (den < 1e-5)
    return {};
  Eigen::Vector3d delta = ray.origin - center;
  return (axis.dot(delta) - b * ray.direction.dot(delta)) / den;
}
} // namespace
void Viewer::Impl::viewport_controls(Viewer &viewer) {
  bool undo_now = false, redo_now = false;
  ImGui::BeginDisabled(!viewer.can_undo());
  undo_now = ImGui::Button("Undo");
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(!viewer.can_redo());
  redo_now = ImGui::Button("Redo");
  ImGui::EndDisabled();
  if (undo_now || redo_now) {
    viewer.commit_edit();
    ui_edit = false;
    if (undo_now)
      viewer.undo();
    else
      viewer.redo();
  }
  if (ImGui::CollapsingHeader("Viewport editing", ImGuiTreeNodeFlags_DefaultOpen)) {
    int mode = int(transform_mode);
    if (ImGui::Combo("Tool", &mode, "Move\0Rotate\0Scale objects\0"))
      viewer.set_transform_mode(ViewerTransformMode(mode));
    ImGui::Checkbox("Local axes", &local_axes);
    if (!layers.empty() && layers.at(selected).character &&
        !layers.at(selected).character->meshes.empty()) {
      ImGui::Checkbox("Paint skin weights", &paint_skin);
      if (paint_skin) {
        const auto &bones = layers.at(selected).motion.skeleton->joints();
        joint = std::clamp(joint, 0, int(bones.size()) - 1);
        if (ImGui::BeginCombo("Brush joint", bones[joint].name.c_str())) {
          for (std::size_t i = 0; i < bones.size(); ++i)
            if (ImGui::Selectable(bones[i].name.c_str(), int(i) == joint))
              joint = int(i);
          ImGui::EndCombo();
        }
        ImGui::InputDouble("Brush radius (m)", &skin_brush_radius, .005, .05);
        ImGui::SliderFloat("Target weight", &skin_brush_weight, 0, 1);
        ImGui::SliderFloat("Brush opacity", &skin_brush_opacity, 0, 1);
      }
    }
    if (selection.kind != ViewerSelectionKind::None) {
      const char *name = selection.kind == ViewerSelectionKind::Object           ? "Object"
                         : selection.kind == ViewerSelectionKind::Target         ? "IK target"
                         : selection.kind == ViewerSelectionKind::ReferenceJoint ? "Reference joint"
                         : selection.kind == ViewerSelectionKind::FootHeel       ? "Heel landmark"
                         : selection.kind == ViewerSelectionKind::FootToe        ? "Toe landmark"
                                                                                 : "Joint";
      ImGui::Text("Selected: %s", name);
      if (selection.kind == ViewerSelectionKind::Joint ||
          selection.kind == ViewerSelectionKind::ReferenceJoint)
        ImGui::TextWrapped(
            "%s",
            layers.at(selection.layer).motion.skeleton->joints().at(selection.index).name.c_str());
      if (ImGui::Button("Clear selection"))
        viewer.select({});
    }
    ImGui::TextWrapped("Click to select. Drag an axis or rotation ring. Move center: screen plane. "
                       "Ctrl: snap. Escape: cancel.");
    if (selection.kind == ViewerSelectionKind::ReferenceJoint)
      ImGui::TextWrapped("Calibration joints: rotate only.");
    if (selection.kind == ViewerSelectionKind::Joint)
      ImGui::TextWrapped(
          "Move uses limb IK; root movement is direct. Edit one frame or use IK influence radius.");
  }
}
void Viewer::Impl::viewport_interaction(Viewer &viewer, const ViewerViewport &v,
                                        std::size_t layer) {
  auto &io = ImGui::GetIO();
  Eigen::Vector2d mouse(io.MousePos.x, io.MousePos.y);
  bool inside = mouse.x() >= v.x && mouse.x() < v.x + v.width && mouse.y() >= v.y &&
                mouse.y() < v.y + v.height;
  bool selectable = !io.WantCaptureMouse && !io.KeyAlt && !cube_drag && !viewport_input &&
                    (playing || layers.at(layer).trace_step < 0);
  auto *draw = ImGui::GetBackgroundDrawList();
  draw->PushClipRect(ImVec2(float(v.x), float(v.y)),
                     ImVec2(float(v.x + v.width), float(v.y + v.height)), true);
  if (show_targets && mapping && layer == mapping->target) {
    const auto pose = display_pose(layers[layer], time);
    for (const auto &foot : mapping->feet) {
      auto frame = joint_frame(pose, foot.chain[2]);
      for (int k = 0; k < 2; ++k) {
        auto p = viewer.project(frame.translation + frame.rotation * (k ? foot.toe : foot.heel), v);
        if (p) {
          draw->AddCircleFilled(pixel(*p), 4, IM_COL32(245, 248, 252, 255));
          draw->AddCircle(pixel(*p), 4, IM_COL32(61, 91, 126, 255), 12, 1.5f);
          draw->AddText(ImVec2(float(p->x() + 6), float(p->y() - 6)), IM_COL32(38, 65, 95, 255),
                        k ? "Toe" : "Heel");
        }
      }
    }
  }
  int hover = -2;
  Transform transform;
  const bool active =
      selection.kind != ViewerSelectionKind::None &&
      (overlay || layout == ViewerLayout::FourViews || selection.layer == layer || selection.kind == ViewerSelectionKind::Object);
  double length = .1 * distance;
  if (active) {
    try {
      transform = viewer.selection_transform();
      auto center = viewer.project(transform.translation, v);
      if (center) {
        length = (v.view == ViewerView::Perspective ? center->z() : viewer.view_camera(v.view).distance) * 2 * std::tan(.42) * 72 / v.height;
        std::array<ImU32, 3> colors = {IM_COL32(205, 67, 68, 255), IM_COL32(52, 147, 88, 255),
                                       IM_COL32(54, 111, 206, 255)};
        double best = 9;
        for (int axis = 0; axis < 3; ++axis) {
          Eigen::Vector3d direction = Eigen::Vector3d::Unit(axis);
          if (local_axes || transform_mode == ViewerTransformMode::Scale)
            direction = transform.rotation * direction;
          if (transform_mode == ViewerTransformMode::Rotate) {
            Eigen::Vector3d u = direction.unitOrthogonal(), w = direction.cross(u);
            std::optional<Eigen::Vector3d> previous;
            for (int k = 0; k <= 64; ++k) {
              double angle = k * 2 * std::acos(-1.) / 64;
              auto p = viewer.project(
                  transform.translation + length * (std::cos(angle) * u + std::sin(angle) * w), v);
              if (p && previous) {
                auto c = drag_axis == axis ? IM_COL32(225, 165, 40, 255) : colors[axis];
                draw->AddLine(pixel(*previous), pixel(*p), c, 2.5f);
                double d = segment_distance(mouse, previous->head<2>(), p->head<2>());
                if (d < best) {
                  best = d;
                  hover = axis;
                }
              }
              previous = p;
            }
          } else {
            auto end = viewer.project(transform.translation + length * direction, v);
            if (!end || (end->head<2>() - center->head<2>()).norm() < 14)
              continue;
            Eigen::Vector2d a = center->head<2>(), b = end->head<2>(), unit = (b - a).normalized();
            auto c = drag_axis == axis ? IM_COL32(225, 165, 40, 255) : colors[axis];
            draw->AddLine(pixel(*center), pixel(*end), c, 3);
            if (transform_mode == ViewerTransformMode::Scale)
              draw->AddRectFilled(ImVec2(float(b.x() - 4), float(b.y() - 4)),
                                  ImVec2(float(b.x() + 4), float(b.y() + 4)), c);
            else {
              Eigen::Vector2d n(-unit.y(), unit.x()), p = b - 11 * unit;
              draw->AddTriangleFilled(ImVec2(float(b.x()), float(b.y())),
                                      ImVec2(float(p.x() + 4 * n.x()), float(p.y() + 4 * n.y())),
                                      ImVec2(float(p.x() - 4 * n.x()), float(p.y() - 4 * n.y())),
                                      c);
            }
            draw->AddText(ImVec2(float(b.x() + 5), float(b.y() - 12)), c,
                          axis == 0   ? "X"
                          : axis == 1 ? "Y"
                                      : "Z");
            double d = segment_distance(mouse, a + 12 * unit, b);
            if (d < best) {
              best = d;
              hover = axis;
            }
          }
        }
        draw->AddCircle(pixel(*center), 6, IM_COL32(42, 53, 69, 255), 16, 2);
        if (transform_mode == ViewerTransformMode::Translate &&
            (center->head<2>() - mouse).norm() < 8)
          hover = -1;
      }
    } catch (const std::exception &e) {
      selection = {};
      status = e.what();
    }
  }
  if (selectable && inside && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
    if (paint_skin && layers.at(layer).character && !layers.at(layer).character->meshes.empty()) {
      try {
        playing = false;
        const bool touched =
            viewer.paint_weights(layer, viewer.screen_ray(mouse, v), joint, skin_brush_radius,
                                 skin_brush_weight, skin_brush_opacity);
        status = touched ? "Skin weights updated" : "No weights changed within the brush";
      } catch (const std::exception &e) {
        status = e.what();
      }
      viewport_input = true;
    } else if (active && hover != -2) {
      try {
        if (viewer.editing())
          viewer.commit_edit();
        ui_edit = false;
        auto ray = viewer.screen_ray(mouse, v);
        drag_transform = transform;
        drag_scale = length;
        drag_axis = hover;
        drag_view = viewport_id;
        drag_direction = hover < 0 ? ray.direction : Eigen::Vector3d::Unit(hover);
        if (hover >= 0 && (local_axes || transform_mode == ViewerTransformMode::Scale))
          drag_direction = transform.rotation * drag_direction;
        if (transform_mode == ViewerTransformMode::Rotate || hover < 0) {
          auto p = plane_point(ray, transform.translation, drag_direction);
          if (!p)
            drag_axis = -2;
          else
            drag_start = *p - transform.translation;
        } else {
          auto a = axis_parameter(ray, transform.translation, drag_direction);
          if (!a)
            drag_axis = -2;
          else
            drag_parameter = *a;
        }
        if (drag_axis != -2) {
          viewer.begin_edit("Viewport transform");
          playing = false;
          viewport_input = true;
        }
      } catch (const std::exception &e) {
        drag_axis = -2;
        status = e.what();
      }
    } else {
      std::optional<ViewerPick> hit;
      if (overlay || layout == ViewerLayout::FourViews) {
        for (std::size_t i = 0; i < layers.size(); ++i) {
          auto h = viewer.pick(mouse, v, i);
          if (h && (!hit ||
                    (h->selection.kind != ViewerSelectionKind::Object &&
                     hit->selection.kind == ViewerSelectionKind::Object) ||
                    ((h->selection.kind == ViewerSelectionKind::Object) ==
                         (hit->selection.kind == ViewerSelectionKind::Object) &&
                     h->distance < hit->distance)))
            hit = h;
        }
      } else
        hit = viewer.pick(mouse, v, layer);
      if (hit) {
        viewer.select(hit->selection);
        playing = false;
        viewport_input = true;
      } else
        viewer.select({});
    }
  }
  if (drag_axis != -2 && drag_view == viewport_id) {
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
      viewer.commit_edit();
      drag_axis = -2;
      viewport_input = false;
    } else if (ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
               (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
      auto ray = viewer.screen_ray(mouse, v);
      auto edited = drag_transform;
      bool valid = true;
      if (transform_mode == ViewerTransformMode::Rotate) {
        auto p = plane_point(ray, drag_transform.translation, drag_direction);
        if (!p)
          valid = false;
        else {
          Eigen::Vector3d a = drag_start, b = *p - drag_transform.translation;
          double angle = std::atan2(drag_direction.dot(a.cross(b)), a.dot(b));
          if (io.KeyCtrl)
            angle = std::round(angle / (std::acos(-1.) / 12)) * (std::acos(-1.) / 12);
          edited.rotation = Eigen::Quaterniond(Eigen::AngleAxisd(angle, drag_direction)) *
                            drag_transform.rotation;
        }
      } else if (drag_axis < 0) {
        auto p = plane_point(ray, drag_transform.translation, drag_direction);
        if (!p)
          valid = false;
        else {
          Eigen::Vector3d d = *p - drag_transform.translation - drag_start;
          if (io.KeyCtrl)
            d = (d.array() / .1).round().matrix() * .1;
          edited.translation += d;
        }
      } else {
        auto a = axis_parameter(ray, drag_transform.translation, drag_direction);
        if (!a)
          valid = false;
        else {
          double delta = *a - drag_parameter;
          if (transform_mode == ViewerTransformMode::Translate) {
            if (io.KeyCtrl)
              delta = std::round(delta / .1) * .1;
            edited.translation += delta * drag_direction;
          } else {
            double ratio = std::max(.001, 1 + delta / drag_scale);
            if (io.KeyCtrl)
              ratio = std::max(.1, std::round(ratio / .1) * .1);
            edited.scale[drag_axis] *= ratio;
          }
        }
      }
      if (valid)
        try {
          viewer.transform_selection(edited, transform_mode, {}, influence);
        } catch (const std::exception &e) {
          status = e.what();
          viewer.cancel_edit();
          drag_axis = -2;
        }
    }
  }
  draw->PopClipRect();
}
} // namespace anima
