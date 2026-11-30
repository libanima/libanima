// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "file_extension.h"
#include "viewer_internal.h"
#include <algorithm>
#include <anima/anima.h>
#include <anima/io.h>
#include <anima/setup.h>
#include <imgui.h>
namespace anima {
namespace {
void plot(const char *label, const std::vector<float> &v) {
  if (!v.empty())
    ImGui::PlotLines(label, v.data(), int(v.size()), 0, nullptr, FLT_MAX, FLT_MAX, ImVec2(0, 75));
}
void time_plot(const char *label, const std::vector<double> &times,
               const std::vector<float> &values) {
  if (times.empty() || times.size() != values.size())
    return;
  const auto bounds = std::minmax_element(values.begin(), values.end());
  const double lo = *bounds.first, hi = *bounds.second;
  const auto origin = ImGui::GetCursorScreenPos();
  const float width = ImGui::GetContentRegionAvail().x, height = 80;
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin, ImVec2(origin.x + width, origin.y + height),
                      IM_COL32(239, 242, 246, 255));
  auto point = [&](std::size_t k) {
    return ImVec2(
        origin.x +
            float((times[k] - times.front()) / std::max(1e-12, times.back() - times.front())) *
                width,
        origin.y + height - 5 - float(hi > lo ? (values[k] - lo) / (hi - lo) : .5) * (height - 10));
  };
  for (std::size_t k = 1; k < values.size(); ++k)
    draw->AddLine(point(k - 1), point(k), IM_COL32(77, 117, 163, 255), 1.5f);
  ImGui::Dummy(ImVec2(width, height));
  ImGui::Text("%s | %.4g to %.4g", label, lo, hi);
  ImGui::Text("%.3f to %.3f s", times.front(), times.back());
}
void interval_bar(double begin, double end, double start, double duration, bool active) {
  auto p = ImGui::GetCursorScreenPos();
  const float width = ImGui::GetContentRegionAvail().x;
  const float a = float(std::clamp((begin - start) / std::max(1e-9, duration), 0., 1.)),
              b = float(std::clamp((end - start) / std::max(1e-9, duration), 0., 1.));
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(p, ImVec2(p.x + width, p.y + 6), IM_COL32(231, 235, 240, 255));
  draw->AddRectFilled(ImVec2(p.x + width * a, p.y), ImVec2(p.x + width * b + 1, p.y + 6),
                      active ? IM_COL32(77, 117, 163, 255) : IM_COL32(170, 182, 196, 255));
  ImGui::Dummy(ImVec2(width, 10));
}
bool transform_controls(Transform &t, int kind = 0) {
  float p[3], r[3], scale[3];
  auto angles = to_euler(t.rotation, {0, 1, 2});
  for (int k = 0; k < 3; ++k) {
    p[k] = float(t.translation[k]);
    r[k] = float(angles[k] * 180 / std::acos(-1.));
    scale[k] = float(t.scale[k]);
  }
  bool changed = ImGui::DragFloat3("Position (m)", p, .01f);
  changed = ImGui::DragFloat3("Rotation (deg)", r, .5f) || changed;
  if (kind == 1) {
    float size[2] = {scale[0], scale[2]};
    if (ImGui::DragFloat2("Width / depth (m)", size, .05f, .001f, 100000.f, "%.3f",
                          ImGuiSliderFlags_AlwaysClamp)) {
      scale[0] = size[0];
      scale[2] = size[1];
      changed = true;
    }
  } else if (kind == 0)
    changed = ImGui::DragFloat3("Scale", scale, .01f) || changed;
  if (changed) {
    for (int k = 0; k < 3; ++k) {
      t.translation[k] = p[k];
      t.scale[k] = scale[k];
      angles[k] = r[k] * std::acos(-1.) / 180;
    }
    t.rotation = from_euler(angles, {0, 1, 2});
  }
  return changed;
}
} // namespace
void Viewer::Impl::controls(Viewer &viewer) {
  auto attempt = [&](const std::function<void()> &action) {
    try {
      action();
    } catch (const std::exception &e) {
      status = e.what();
    }
  };
  browser_controls(viewer);
  auto &l = layers.at(selected);
  joint = std::clamp(joint, 0, int(l.motion.skeleton->size()) - 1);
  auto snapshot = [&]() { this->snapshot(l); };
  ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .48f);
  if (ImGui::CollapsingHeader("Scene and background")) {
    auto e = environment;
    bool changed = false;
    changed = ImGui::Checkbox("Sky gradient", &e.gradient) || changed;
    changed = ImGui::ColorEdit3("Sky top", e.sky_top.data()) || changed;
    changed = ImGui::ColorEdit3("Background / horizon", e.sky_bottom.data()) || changed;
    changed = ImGui::Checkbox("Grid", &e.grid) || changed;
    if (e.grid) {
      changed = ImGui::ColorEdit3("Grid color", e.grid_color.data()) || changed;
      changed =
          ImGui::DragFloat("Grid spacing (0 auto)", &e.grid_spacing, .01f, 0, 1000) || changed;
      changed = ImGui::SliderInt("Grid extent", &e.grid_lines, 1, 100) || changed;
    }
    if (changed)
      attempt([&] { viewer.set_environment(e); });
    auto placement = scene_transform;
    if (transform_controls(placement, 2))
      attempt([&] { viewer.set_scene_transform(placement); });
    if (ImGui::Button("Reset scene placement"))
      viewer.set_scene_transform({});
  }
  if (ImGui::CollapsingHeader("Camera")) {
    bool track = follow;
    if (ImGui::Checkbox("Follow character", &track))
      viewer.set_follow(track);
    if (follow) {
      auto target = follow_target;
      bool changed = false;
      if (ImGui::BeginCombo("Character", layers.at(target.layer).label.c_str())) {
        for (std::size_t i = 0; i < layers.size(); ++i)
          if (ImGui::Selectable(layers[i].label.c_str(), target.layer == i)) {
            target.layer = i;
            target.joint = -1;
            changed = true;
          }
        ImGui::EndCombo();
      }
      const auto &joints = layers[target.layer].motion.skeleton->joints();
      if (ImGui::BeginCombo("Track", target.joint < 0 ? "Root on ground"
                                                      : joints[target.joint].name.c_str())) {
        if (ImGui::Selectable("Root on ground", target.joint < 0)) {
          target.joint = -1;
          changed = true;
        }
        for (std::size_t j = 0; j < joints.size(); ++j)
          if (ImGui::Selectable(joints[j].name.c_str(), target.joint == int(j))) {
            target.joint = int(j);
            changed = true;
          }
        ImGui::EndCombo();
      }
      changed = ImGui::DragFloat3("Follow offset (m)", target.offset.data(), .01f) || changed;
      if (changed)
        attempt([&] { viewer.set_follow_target(target); });
    }
    float angles[2] = {yaw * 180.f / float(std::acos(-1.)), pitch * 180.f / float(std::acos(-1.))};
    if (ImGui::DragFloat2("Yaw / pitch (deg)", angles, .5f)) {
      yaw = angles[0] * float(std::acos(-1.)) / 180;
      pitch = std::clamp(angles[1] * float(std::acos(-1.)) / 180, -1.4f, 1.4f);
    }
    ImGui::DragFloat("Distance (m)", &distance, .02f, .02f, 100000, "%.3f",
                     ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Front")) {
      yaw = 0;
      pitch = .15f;
    }
    ImGui::SameLine();
    if (ImGui::Button("Side")) {
      yaw = float(std::acos(-1.) / 2);
      pitch = .15f;
    }
    ImGui::SameLine();
    if (ImGui::Button("Back")) {
      yaw = float(std::acos(-1.));
      pitch = .15f;
    }
    if (ImGui::Button("Three-quarter")) {
      yaw = .7f;
      pitch = .25f;
    }
    ImGui::SameLine();
    if (ImGui::Button("Top oblique")) {
      yaw = 0;
      pitch = 1.4f;
    }
    if (!follow) {
      auto eye = viewer.camera_position();
      auto target = center;
      bool changed = ImGui::DragFloat3("Eye position (m)", eye.data(), .02f);
      changed = ImGui::DragFloat3("Look at (m)", target.data(), .02f) || changed;
      if (changed)
        attempt([&] { viewer.look_at(eye, target); });
    } else {
      const auto eye = viewer.camera_position();
      ImGui::Text("Eye: %.3f %.3f %.3f", eye.x(), eye.y(), eye.z());
    }
  }
  if (ImGui::CollapsingHeader("Rendering")) {
    if (ImGui::Combo("Style", &style, "Preview\0Studio\0Technical\0"))
      viewer.set_environment(viewer_style(ViewerStyle(style)));
    auto e = environment;
    bool changed = false;
    changed = ImGui::Checkbox("Lighting", &e.lighting) || changed;
    changed = ImGui::SliderFloat("Ambient", &e.ambient, 0, 1) || changed;
    changed = ImGui::SliderFloat("Key light", &e.key, 0, 1) || changed;
    changed = ImGui::SliderFloat("Fill light", &e.fill, 0, 1) || changed;
    changed = ImGui::DragFloat3("Light direction", e.light_direction.data(), .01f) || changed;
    changed = ImGui::Checkbox("Shadows", &e.shadows) || changed;
    if (e.shadows) {
      int mode = int(e.shadow_mode);
      if (ImGui::Combo("Shadow method", &mode, "Projected floor\0Shadow map\0")) {
        e.shadow_mode = ViewerShadowMode(mode);
        changed = true;
      }
      if (e.shadow_mode == ViewerShadowMode::ShadowMap) {
        changed = ImGui::SliderInt("Map resolution", &e.shadow_resolution, 256, 8192) || changed;
        changed =
            ImGui::DragFloat("Depth bias", &e.shadow_bias, .00001f, 0, .05f, "%.5f") || changed;
      }
      changed = ImGui::SliderFloat("Shadow opacity", &e.shadow_opacity, 0, 1) || changed;
      changed = ImGui::SliderFloat("Shadow softness", &e.shadow_softness, 0, .3f) || changed;
      changed = ImGui::SliderInt("Shadow samples", &e.shadow_samples, 1, 16) || changed;
    }
    if (changed)
      attempt([&] { viewer.set_environment(e); });
    ImGui::TextWrapped(
        e.shadow_mode == ViewerShadowMode::Projected
            ? "Projected shadows are received by built-in floor planes."
            : "Shadow maps add mutual occlusion for opaque meshes and sticks. Softness is in scene "
              "units. Transparent materials and annotations are excluded.");
  }
  if (ImGui::CollapsingHeader("Scene objects")) {
    if (ImGui::Button("Add floor plane"))
      attempt([&] {
        selected_object = int(viewer.add_plane());
        status = "Floor added";
      });
    ImGui::InputText("Asset", object_path, sizeof(object_path));
    if (ImGui::Button("Import static object"))
      attempt([&] {
        viewer.import_object(object_path);
        status = "Object imported at its rest pose";
      });
    for (std::size_t i = 0; i < objects.size(); ++i) {
      ImGui::PushID(int(i));
      if (ImGui::Selectable(objects[i].label.c_str(), selected_object == int(i)))
        selected_object = int(i);
      ImGui::PopID();
    }
    if (!objects.empty()) {
      selected_object = std::clamp(selected_object, 0, int(objects.size()) - 1);
      auto &o = objects[selected_object];
      ImGui::Checkbox("Visible", &o.visible);
      auto p = o.placement;
      if (transform_controls(p, o.plane ? 1 : 0))
        attempt([&] { viewer.set_object_placement(selected_object, p); });
      ImGui::TextWrapped(
          "Targets use this object's translation and rotation. Mesh scale is separate.");
    }
  }
  ImGui::PopItemWidth();
  if (ImGui::CollapsingHeader("Hierarchy and coordinates")) {
    ImGui::Checkbox("Selected joint trail", &joint_trail);
    ImGui::Checkbox("Joint coordinate frame", &axes);
    ImGui::Checkbox("Rest pose overlay", &rest);
    const auto &joints = l.motion.skeleton->joints();
    if (ImGui::BeginChild("hierarchy", ImVec2(0, 140)))
      for (int j : l.motion.skeleton->traversal()) {
        int depth = 0;
        for (int p = joints[j].parent; p >= 0; p = joints[p].parent)
          ++depth;
        ImGui::Indent(10.f * depth);
        if (ImGui::Selectable(joints[j].name.c_str(), joint == j))
          joint = j;
        ImGui::Unindent(10.f * depth);
      }
    ImGui::EndChild();
    const auto &r = joints[joint].rest;
    ImGui::Text("Rest local: %.3f %.3f %.3f", r.translation.x(), r.translation.y(),
                r.translation.z());
    if (joints[joint].parent >= 0)
      ImGui::TextWrapped("Parent: %s", joints[joints[joint].parent].name.c_str());
    else
      ImGui::TextUnformatted("Top-level joint");
  }
  if (ImGui::CollapsingHeader("Events and contacts")) {
    const double absolute = l.motion.start + time;
    for (const auto &e : l.motion.events) {
      ImGui::Text("%s%s [%.3f, %.3f]", absolute >= e.begin && absolute <= e.end ? "> " : "",
                  e.name.c_str(), e.begin, e.end);
      float a = float((e.begin - l.motion.start) / std::max(1e-9, l.motion.duration()));
      float b = float((e.end - l.motion.start) / std::max(1e-9, l.motion.duration()));
      auto p = ImGui::GetCursorScreenPos();
      float w = ImGui::GetContentRegionAvail().x;
      ImGui::GetWindowDrawList()->AddRectFilled(
          ImVec2(p.x + w * a, p.y), ImVec2(p.x + w * b + 1, p.y + 5), IM_COL32(77, 117, 163, 255));
      ImGui::Dummy(ImVec2(w, 8));
    }
    if (l.contacts) {
      ImGui::TextUnformatted(l.contacts->detection_valid
                                 ? "Contact observations"
                                 : "Contact observations require recomputation");
      for (const auto &c : l.contacts->contacts) {
        ImGui::Text("%s [%.3f, %.3f]", l.motion.skeleton->joints()[c.joint].name.c_str(), c.begin,
                    c.end);
        interval_bar(c.begin, c.end, l.motion.start, l.motion.duration(),
                     absolute >= c.begin && absolute <= c.end);
      }
    }
    if (l.schedule)
      for (const auto &a : l.schedule->attachments)
        ImGui::Text("Requested: %s [%.3f, %.3f]",
                    l.motion.skeleton->joints()[a.local_target.joint].name.c_str(), a.begin, a.end);
    if (ImGui::Button("Detect selected joint contacts"))
      attempt([&] { viewer.set_contacts(selected, detect_contacts(l.motion, {joint})); });
  }
  if (ImGui::CollapsingHeader("Curves and keys")) {
    if (!l.keys)
      l.keys = to_clip(l.motion);
    auto &clip = *l.keys;
    if (!clip.channels.empty()) {
      curve_channel = std::clamp(curve_channel, 0, int(clip.channels.size()) - 1);
      if (ImGui::BeginCombo("Channel", std::to_string(curve_channel).c_str())) {
        for (std::size_t i = 0; i < clip.channels.size(); ++i) {
          const auto &c = clip.channels[i];
          const char *kind = c.property == ChannelProperty::Translation ? "position"
                             : c.property == ChannelProperty::Rotation  ? "quaternion"
                             : c.property == ChannelProperty::Scale     ? "scale"
                                                                        : "morph";
          const auto label = l.motion.skeleton->joints()[c.joint].name + " / " + kind;
          if (ImGui::Selectable(label.c_str(), curve_channel == int(i))) {
            curve_channel = int(i);
            curve_key = 0;
          }
        }
        ImGui::EndCombo();
      }
      const auto c = clip.channels[curve_channel];
      curve_component = std::clamp(curve_component, 0, int(c.values.cols()) - 1);
      ImGui::SliderInt("Component", &curve_component, 0, int(c.values.cols()) - 1);
      std::vector<float> values;
      std::vector<double> times;
      for (int n = 0; n <= 128; ++n) {
        const double t = clip.start + (clip.end - clip.start) * n / 128.;
        auto pose = sample(clip, t);
        times.push_back(t);
        double value = 0;
        const auto &local = pose.local[c.joint];
        if (c.property == ChannelProperty::Translation)
          value = local.translation[curve_component];
        else if (c.property == ChannelProperty::Rotation)
          value = local.rotation.coeffs()[curve_component];
        else if (c.property == ChannelProperty::Scale)
          value = local.scale[curve_component];
        else
          value = pose.morph_weights.at(c.joint)[curve_component];
        values.push_back(float(value));
      }
      time_plot("Evaluated curve", times, values);
      curve_key = std::clamp(curve_key, 0, int(c.times.size()) - 1);
      ImGui::SliderInt("Key", &curve_key, 0, int(c.times.size()) - 1);
      ImGui::Text("Key time: %.6f s", c.times[curve_key]);
      double value = c.values(curve_key, curve_component);
      if (ImGui::InputDouble("Value", &value, .01, .1, "%.6f"))
        attempt([&] {
          std::vector<double> v(c.values.cols());
          for (std::size_t k = 0; k < v.size(); ++k)
            v[k] = c.values(curve_key, k);
          v[curve_component] = value;
          std::vector<double> incoming, outgoing;
          if (c.interpolation == Interpolation::CubicSpline) {
            incoming.assign(c.in_tangents.row(curve_key).data(),
                            c.in_tangents.row(curve_key).data() + c.values.cols());
            outgoing.assign(c.out_tangents.row(curve_key).data(),
                            c.out_tangents.row(curve_key).data() + c.values.cols());
          }
          auto edited = insert_key(clip, curve_channel, c.times[curve_key], v, incoming, outgoing);
          auto sampled = resample(edited, 1 / l.motion.interval);
          snapshot();
          l.motion = std::move(sampled);
          changed(l);
          l.keys = std::move(edited);
        });
      if (ImGui::Button("Delete key"))
        attempt([&] {
          auto edited = erase_key(*l.keys, curve_channel, curve_key);
          auto sampled = resample(edited, 1 / l.motion.interval);
          snapshot();
          l.motion = std::move(sampled);
          changed(l);
          l.keys = std::move(edited);
        });
      if (ImGui::Button("Insert at current time"))
        attempt([&] {
          const double t = std::clamp(l.motion.start + time, l.keys->start, l.keys->end);
          const auto pose = sample(*l.keys, t);
          std::vector<double> v(c.values.cols());
          if (c.property == ChannelProperty::MorphWeights)
            v = pose.morph_weights.at(c.joint);
          else
            for (std::size_t k = 0; k < v.size(); ++k)
              v[k] = c.property == ChannelProperty::Translation ? pose.local[c.joint].translation[k]
                     : c.property == ChannelProperty::Scale
                         ? pose.local[c.joint].scale[k]
                         : pose.local[c.joint].rotation.coeffs()[k];
          std::vector<double> tangent;
          if (c.interpolation == Interpolation::CubicSpline)
            tangent.assign(v.size(), 0);
          auto edited = insert_key(*l.keys, curve_channel, t, v, tangent, tangent);
          auto sampled = resample(edited, 1 / l.motion.interval);
          snapshot();
          l.motion = std::move(sampled);
          changed(l);
          l.keys = std::move(edited);
          status = "Key inserted; new cubic tangents start at zero";
        });
      if (c.interpolation == Interpolation::CubicSpline) {
        double incoming = c.in_tangents(curve_key, curve_component),
               outgoing = c.out_tangents(curve_key, curve_component);
        bool change = ImGui::InputDouble("Incoming derivative", &incoming, .01);
        change = ImGui::InputDouble("Outgoing derivative", &outgoing, .01) || change;
        if (change)
          attempt([&] {
            std::vector<double> a(c.in_tangents.row(curve_key).data(),
                                  c.in_tangents.row(curve_key).data() + c.values.cols());
            std::vector<double> b(c.out_tangents.row(curve_key).data(),
                                  c.out_tangents.row(curve_key).data() + c.values.cols());
            a[curve_component] = incoming;
            b[curve_component] = outgoing;
            auto edited = set_tangents(*l.keys, curve_channel, curve_key, a, b);
            auto sampled = resample(edited, 1 / l.motion.interval);
            snapshot();
            l.motion = std::move(sampled);
            changed(l);
            l.keys = std::move(edited);
          });
      }
      ImGui::TextWrapped(
          "Rotation components are x, y, z, w. Invalid zero quaternions are rejected.");
    }
  }
  if (ImGui::CollapsingHeader("IK and attachments")) {
    ImGui::Checkbox("Show requested targets", &show_targets);
    if (ImGui::Button("Add target at selected joint"))
      attempt([&] {
        ViewerTarget t;
        t.target = capture_target(sample(l.motion, l.motion.start + time), joint);
        t.begin = l.motion.start;
        t.end = l.motion.end();
        auto targets = l.targets;
        targets.push_back(t);
        viewer.set_targets(selected, targets);
        selected_target = int(targets.size()) - 1;
      });
    if (!l.targets.empty()) {
      selected_target = std::clamp(selected_target, 0, int(l.targets.size()) - 1);
      ImGui::SliderInt("Target", &selected_target, 0, int(l.targets.size()) - 1);
      auto edited = l.targets;
      auto &t = edited[selected_target];
      bool update = false;
      int object = t.object;
      if (ImGui::InputInt("Object (-1 world)", &object)) {
        attempt([&] {
          viewer.set_target_reference(selected, selected_target, object, l.motion.start + time);
          t = viewer.targets(selected).at(selected_target);
        });
      }
      if (t.target.position) {
        float p[3];
        for (int k = 0; k < 3; ++k)
          p[k] = float((*t.target.position)[k]);
        if (ImGui::DragFloat3("Target position", p, .005f)) {
          t.target.position = Eigen::Vector3d(p[0], p[1], p[2]);
          update = true;
        }
      }
      bool orientation = t.target.orientation.has_value();
      if (ImGui::Checkbox("Orientation target", &orientation)) {
        attempt([&] {
          if (orientation) {
            const double now = l.motion.start + time;
            const auto frame = t.object < 0 ? ReferenceFrame{} : viewer.object_reference(t.object);
            t.target.orientation =
                target_to_local(capture_target(sample(l.motion, now), t.target.joint, true), frame,
                                now)
                    .orientation;
          } else
            t.target.orientation.reset();
          update = true;
        });
      }
      if (t.target.orientation) {
        auto angles = to_euler(*t.target.orientation, {0, 1, 2});
        float p[3];
        for (int k = 0; k < 3; ++k)
          p[k] = float(angles[k] * 180 / std::acos(-1.));
        if (ImGui::DragFloat3("Orientation (deg)", p, .5f)) {
          for (int k = 0; k < 3; ++k)
            angles[k] = p[k] * std::acos(-1.) / 180;
          t.target.orientation = from_euler(angles, {0, 1, 2});
          update = true;
        }
      }
      update = ImGui::InputDouble("Begin (s)", &t.begin, .01) || update;
      update = ImGui::InputDouble("End (s)", &t.end, .01) || update;
      if (update)
        attempt([&] { viewer.set_targets(selected, edited); });
      if (ImGui::Button("Remove target")) {
        edited.erase(edited.begin() + selected_target);
        attempt([&] { viewer.set_targets(selected, edited); });
      }
    }
    ImGui::Combo("Solver", &solver_method, "Damped least squares\0CCD\0FABRIK\0Two bone\0");
    ImGui::InputInt("Chain root joint", &chain_root);
    if (solver_method == int(IKMethod::TwoBone)) {
      const auto &joints = l.motion.skeleton->joints();
      if (chain_middle >= int(joints.size()))
        chain_middle = -1;
      if (ImGui::BeginCombo("Middle joint", chain_middle < 0 ? "Automatic (three joints)"
                                                             : joints[chain_middle].name.c_str())) {
        if (ImGui::Selectable("Automatic (three joints)", chain_middle < 0))
          chain_middle = -1;
        for (std::size_t j = 0; j < joints.size(); ++j)
          if (ImGui::Selectable(joints[j].name.c_str(), chain_middle == int(j)))
            chain_middle = int(j);
        ImGui::EndCombo();
      }
      ImGui::SliderFloat("Extension softening start", &ik_soften, 0, 1);
      ImGui::SliderFloat("Bend twist (degrees)", &ik_twist, -180, 180);
      ImGui::SliderFloat("Solve weight", &ik_weight, 0, 1);
      ImGui::Checkbox("Use pole", &use_pole);
      if (use_pole)
        ImGui::DragFloat3("Pole world position", pole, .01f);
    }
    ImGui::SliderFloat("Influence radius (s)", &influence, 0, 2);
    if(ImGui::TreeNode("Solver settings")) {
      attempt([&]{edit_parameters(ik_parameters(),ik_settings);});
      ImGui::TreePop();
    }
    if (ImGui::Button("Solve and apply"))
      attempt([&] {
        IKOptions o = ik_settings;
        o.method = IKMethod(solver_method);
        if (solver_method > 0) {
          auto active = viewer.world_targets(selected, l.motion.start + time);
          if (active.size() != 1)
            throw std::invalid_argument("Chain solvers need exactly one active target");
          int tip = active[0].joint;
          while (tip >= 0) {
            o.chain.push_back(tip);
            if (tip == chain_root)
              break;
            tip = l.motion.skeleton->joints()[tip].parent;
          }
          if (tip < 0)
            throw std::invalid_argument("Chain root is not an ancestor");
          std::reverse(o.chain.begin(), o.chain.end());
          if (o.method == IKMethod::TwoBone) {
            if (chain_middle >= 0)
              o.chain = {chain_root, chain_middle, active[0].joint};
            o.soften_ratio = ik_soften;
            o.twist_angle = ik_twist * std::acos(-1.) / 180;
            o.two_bone_weight = ik_weight;
          }
        }
        if (use_pole && o.method == IKMethod::TwoBone)
          o.pole_target = Eigen::Vector3d(pole[0], pole[1], pole[2]);
        viewer.apply_ik(selected, std::min(l.motion.end(), l.motion.start + time), o, influence);
        status = "IK correction applied";
      });
    if (l.solver) {
      const auto &r = *l.solver;
      const char *names[] = {"Converged", "Iteration limit", "Stalled"};
      ImGui::Text("%s, %d iterations", names[int(r.status)], r.iterations);
      for (std::size_t i = 0; i < r.position_residuals.size(); ++i)
        ImGui::Text("Residual: %.6f m, %.6f rad", r.position_residuals[i],
                    r.orientation_residuals[i]);
      if(!r.trace.empty()) {
        std::vector<float> costs;for(const auto &step:r.trace)costs.push_back(float(step.objective));
        ImGui::PlotLines("Objective",costs.data(),int(costs.size()),0,nullptr,FLT_MAX,FLT_MAX,ImVec2(0,70));
        bool preview=l.trace_step>=0;
        if(ImGui::Checkbox("Preview solve steps",&preview))viewer.preview_solver_step(selected,preview?0:-1);
        if(preview) {
          int step=l.trace_step;
          if(ImGui::SliderInt("Solve step",&step,0,int(r.trace.size())-1))viewer.preview_solver_step(selected,step);
          const auto &row=r.trace[std::size_t(l.trace_step)];
          ImGui::Text("Iteration %d%s",row.iteration,row.final?" (returned pose)":"");
          for(std::size_t k=0;k<row.position_residuals.size();++k)
            ImGui::Text("Target %zu: %.6f m, %.6f rad",k+1,row.position_residuals[k],row.orientation_residuals[k]);
          for(double value:row.limit_residuals)ImGui::Text("Limit violation: %.6f rad",value);
        }
        ImGui::InputText("Trace file",trace_path,sizeof(trace_path));
        if(ImGui::Button("Export solve trace"))attempt([&]{write_json(trace_path,encode_ik_trace(r));status="Solve trace saved";});
      }
    }
  }
  if (ImGui::CollapsingHeader("Measurements")) {
    ImGui::Checkbox("Joint error colors vs first layer", &error_colors);
    ImGui::SliderFloat("Color scale (m)", &error_scale, .001f, 1);
    if (ImGui::Button("Evaluate motion"))
      attempt([&] {
        EvaluationContext c;
        c.motion = &l.motion;
        c.input_id = l.label;
        if (selected > 0) {
          c.reference = &layers[0].motion;
          c.reference_id = layers[0].label;
        }
        if (l.schedule)
          c.contacts = &*l.schedule;
        viewer.set_metrics(selected, evaluate_motion(c));
      });
    if (!l.metrics.metrics.empty()) {
      metric_index = std::clamp(metric_index, 0, int(l.metrics.metrics.size()) - 1);
      if (ImGui::BeginCombo("Measure", l.metrics.metrics[metric_index].name.c_str())) {
        for (std::size_t i = 0; i < l.metrics.metrics.size(); ++i)
          if (ImGui::Selectable(l.metrics.metrics[i].name.c_str(), metric_index == int(i)))
            metric_index = int(i);
        ImGui::EndCombo();
      }
      const auto &m = l.metrics.metrics[metric_index];
      std::vector<float> v;
      for (const auto &f : summarize_frames(m))
        if (f.second.mean)
          v.push_back(float(*f.second.mean));
      plot(m.unit.c_str(), v);
      auto summary = summarize(m);
      if (summary.mean)
        ImGui::Text("Mean %.6g | max %.6g", *summary.mean, *summary.maximum);
      for (const auto &w : l.metrics.warnings)
        ImGui::TextWrapped("%s", w.c_str());
    }
  }
  if (ImGui::CollapsingHeader("Motion matching")) {
    std::vector<float> q;
    for (auto x : l.query)
      q.push_back(float(x));
    plot("Query features", q);
    ImGui::Text("%zu visited | %s", l.candidates.visited,
                l.candidates.exact ? "exact" : "approximate");
    for (const auto &n : l.candidates.neighbors) {
      ImGui::TextWrapped("%s / %.3f s / distance %.6g", n.source.source_id.c_str(), n.source.time,
                         n.distance);
      ImGui::PushID(int(n.row));
      if (ImGui::Button("Inspect source time")) {
        bool found = false;
        for (const auto &source : layers)
          if (source.label == n.source.source_id || source.motion.name == n.source.source_id) {
            viewer.set_time(n.source.time - source.motion.start);
            playing = false;
            found = true;
            break;
          }
        if (!found)
          status = "Add the candidate source motion as a layer to inspect it";
      }
      ImGui::PopID();
    }
  }
  if (ImGui::CollapsingHeader("Processing and intermediate outputs")) {
    ImGui::SliderFloat("Retime speed", &edit_speed, .1f, 4);
    ImGui::SliderFloat("Sample rate", &edit_fps, 1, 240);
    if (ImGui::Button("Retime"))
      attempt([&] {
        viewer.retime_layer(selected, edit_speed);
        status = "Retimed motion, targets, and reference frames; contact classification is stale";
      });
    ImGui::SameLine();
    if (ImGui::Button("Resample"))
      attempt([&] {
        auto m = resample(l.motion, edit_fps);
        snapshot();
        l.motion = std::move(m);
        changed(l);
      });
    ImGui::Text("%zu undo / %zu redo steps", undo_steps.size(), redo_steps.size());
    if (!l.intermediates.empty() && ImGui::Button("Compare previous input")) {
      auto copy = l.intermediates.back().motion;
      viewer.add_motion(copy, "Previous input");
      return;
    }
  }
  if (ImGui::CollapsingHeader("Session, images, and video")) {
    ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .48f);
    ImGui::InputText("Session", session_path, sizeof(session_path));
    if (ImGui::Button("Save session"))
      attempt([&] {
        viewer.save_session(session_path);
        status = "Session saved";
      });
    ImGui::SameLine();
    if (ImGui::Button("Load session")) {
      std::string path = session_path;
      attempt([&] {
        viewer.load_session(path);
        status = "Session loaded";
      });
      ImGui::PopItemWidth();
      return;
    }
    ImGui::InputInt("Capture width", &capture_width);
    ImGui::InputInt("Capture height", &capture_height);
    ImGui::InputDouble("Capture fps", &capture_fps);
    ImGui::Checkbox("Clean capture (no controls)", &capture_clean);
    ImGui::InputText("Image (.png/.ppm)", image_path, sizeof(image_path));
    auto valid_capture = [&] {
      if (capture_width < 640 || capture_height < 360 || capture_width > 8192 ||
          capture_height > 8192 || !std::isfinite(capture_fps) || capture_fps <= 0 ||
          capture_fps > 240)
        throw std::invalid_argument("Capture requires 640x360 to 8192x8192 and fps in (0,240]");
    };
    if (ImGui::Button("Capture screenshot"))
      attempt([&] {
        valid_capture();
        requested_capture = image_path;
        resize_requested = true;
      });
    ImGui::Checkbox("Include scene objects and other layers", &capture_scene_materials);
    if (ImGui::Button("Preview materials"))
      attempt([&] {
        viewer.show_material_preview(
            capture_scene_materials ? std::nullopt : std::optional<std::size_t>(selected));
      });
    if (ImGui::Button("Save material render (PNG)"))
      attempt([&] {
        valid_capture();
        if (detail::file_extension(image_path) != ".png")
          throw std::invalid_argument("CPU capture uses PNG");
        auto img = capture_scene_materials
                       ? viewer.render_scene(capture_width, capture_height)
                       : viewer.render_layer(std::size_t(selected), capture_width, capture_height);
        save_png(image_path, img);
        status = "PNG saved";
      });
    ImGui::InputText("Sequence directory", sequence_path, sizeof(sequence_path));
    if (ImGui::Button(recording ? "Stop recording" : "Record frames"))
      attempt([&] {
        if (recording) {
          finish_recording();
        } else {
          valid_capture();
          recording = std::make_unique<detail::FrameRecording>(sequence_path, true);
          recorded_frames = 0;
          record_png = true;
          recording_start = true;
          playing = true;
          loop = false;
          speed = 1;
          resize_requested = true;
        }
      });
    ImGui::InputText("Video (.mp4)", video_path, sizeof(video_path));
    ImGui::InputText("FFmpeg executable", ffmpeg_path, sizeof(ffmpeg_path));
    if (ImGui::Button("Encode captured frames to MP4"))
      attempt([&] {
        if (recording)
          throw std::invalid_argument("Stop recording before encoding");
        encode_video(sequence_path, video_path, capture_fps, ffmpeg_path);
        status = "MP4 saved";
      });
    ImGui::PopItemWidth();
  }
  retarget_controls(viewer);
}
} // namespace anima
