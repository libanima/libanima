// SPDX-License-Identifier: MPL-2.0
#include "viewer_internal.h"
#include <algorithm>
#include <anima/clip_edit.h>
#include <anima/io.h>
namespace anima {
namespace {
struct Signature {
  std::string bytes;
  template <class T> void scalar(const T &v) {
    bytes.append(reinterpret_cast<const char *>(&v), sizeof(v));
  }
  void text(const std::string &v) {
    scalar(v.size());
    bytes += v;
  }
  template <class D> void matrix(const Eigen::MatrixBase<D> &m) {
    scalar(m.rows());
    scalar(m.cols());
    for (Eigen::Index i = 0; i < m.rows(); ++i)
      for (Eigen::Index j = 0; j < m.cols(); ++j)
        scalar(m(i, j));
  }
  void transform(const Transform &t) {
    matrix(t.translation);
    matrix(t.rotation.coeffs());
    matrix(t.scale);
  }
  void motion(const SampledMotion &m) {
    validate(m);
    scalar(m.skeleton.get());
    scalar(m.start);
    scalar(m.interval);
    text(m.name);
    scalar(m.local.size());
    for (const auto &t : m.local)
      transform(t);
    scalar(m.events.size());
    for (const auto &e : m.events) {
      text(e.name);
      scalar(e.begin);
      scalar(e.end);
    }
    scalar(m.morph_weights.size());
    for (const auto &w : m.morph_weights) {
      scalar(w.first);
      matrix(w.second);
    }
  }
};
} // namespace
std::string Viewer::Impl::document_signature(const Viewer &viewer) const {
  Signature s;
  s.scalar(layers.size());
  for (const auto &l : layers) {
    s.motion(l.motion);
    s.text(l.label);
    s.scalar(l.character.get());
    s.text(l.asset.string());
    s.matrix(l.color);
    s.scalar(l.skinning);
    s.scalar(l.backend);
    s.scalar(l.head_joint);
    s.text(l.contacts ? encode(*l.contacts).dump() : "");
    s.text(l.schedule ? encode(*l.schedule).dump() : "");
    s.scalar(l.targets.size());
    for (const auto &v : l.targets) {
      s.scalar(v.target.joint);
      s.scalar(v.object);
      s.scalar(v.begin);
      s.scalar(v.end);
      s.scalar(v.target.position.has_value());
      if (v.target.position)
        s.matrix(*v.target.position);
      s.scalar(v.target.orientation.has_value());
      if (v.target.orientation)
        s.matrix(v.target.orientation->coeffs());
      s.scalar(v.target.position_weight);
      s.scalar(v.target.orientation_weight);
    }
    {
      // Lazy curve materialization is not an edit. Hash the same canonical keys
      // before and after the user first opens the curve panel.
      auto keys = l.keys ? *l.keys : to_clip(l.motion);
      s.scalar(keys.channels.size());
      for (const auto &c : keys.channels) {
        s.scalar(c.joint);
        s.scalar(c.property);
        s.scalar(c.interpolation);
        s.scalar(c.times.size());
        for (auto t : c.times)
          s.scalar(t);
        s.matrix(c.values);
        s.matrix(c.in_tangents);
        s.matrix(c.out_tangents);
      }
    }
  }
  s.scalar(objects.size());
  for (const auto &o : objects) {
    s.scalar(o.character.skeleton.get());
    s.text(o.asset.string());
    s.text(o.label);
    s.transform(o.placement);
    s.scalar(o.visible);
    s.scalar(o.plane);
  }
  s.scalar(mapping.has_value());
  if (mapping) {
    s.scalar(mapping->source);
    s.scalar(mapping->target);
    s.text(encode(viewer.mapping_profile()).dump());
  }
  s.transform(scene_transform);
  const auto &e = environment;
  s.matrix(e.sky_top);
  s.matrix(e.sky_bottom);
  s.matrix(e.grid_color);
  s.matrix(e.light_direction);
  s.scalar(e.gradient);
  s.scalar(e.grid);
  s.scalar(e.shadows);
  s.scalar(e.lighting);
  s.scalar(e.grid_spacing);
  s.scalar(e.grid_lines);
  s.scalar(int(e.shadow_mode));
  s.scalar(e.shadow_resolution);
  s.scalar(e.shadow_bias);
  s.scalar(e.shadow_samples);
  s.scalar(e.shadow_opacity);
  s.scalar(e.shadow_softness);
  s.scalar(e.ambient);
  s.scalar(e.key);
  s.scalar(e.fill);
  return std::move(s.bytes);
}
Viewer::Impl::Document Viewer::Impl::document(const Viewer &viewer) const {
  return {layers,
          objects,
          mapping,
          environment,
          scene_transform,
          mapping_reference_preview,
          document_signature(viewer)};
}
void Viewer::Impl::restore(const Document &d) {
  layers = d.layers;
  objects = d.objects;
  mapping = d.mapping;
  environment = d.environment;
  scene_transform = d.scene_transform;
  mapping_reference_preview = d.reference_preview;
  mapping_result.reset();
  mapping_motion_preview = false;
  mapping_suggestions.reset();
  mapping_foot_setup.reset();
  mapping_roots_pending = false;
  mapping_ankles.clear();
  if (mapping) {
    mapping_source = int(mapping->source);
    mapping_target = int(mapping->target);
    for (auto &f : mapping->feet)
      mapping_ankles.push_back(f.chain[2]);
  }
  selected = layers.empty() ? 0 : std::clamp(selected, 0, int(layers.size()) - 1);
  joint =
      layers.empty() ? 0 : std::clamp(joint, 0, int(layers[selected].motion.skeleton->size()) - 1);
  if (!layers.empty())
    follow_target.layer = std::min(follow_target.layer, layers.size() - 1);
  follow_target.joint = -1;
  selected_object = objects.empty() ? 0 : std::clamp(selected_object, 0, int(objects.size()) - 1);
  time = std::min(time, duration());
  playing = false;
  selection = {};
  drag_axis = -2;
}
void Viewer::begin_edit(const std::string &label) {
  if (editing())
    throw std::logic_error("An edit is already active");
  impl_->edit_input = Impl::HistoryEntry{impl_->document(*this), label};
}
bool Viewer::commit_edit() {
  auto &s = *impl_;
  if (!s.edit_input)
    return false;
  if (s.document_signature(*this) == s.edit_input->document.signature) {
    s.edit_input.reset();
    return false;
  }
  s.undo_steps.push_back(std::move(*s.edit_input));
  s.edit_input.reset();
  s.redo_steps.clear();
  if (s.undo_steps.size() > 32)
    s.undo_steps.erase(s.undo_steps.begin());
  return true;
}
void Viewer::cancel_edit() {
  if (!editing())
    return;
  auto document = std::move(impl_->edit_input->document);
  impl_->edit_input.reset();
  impl_->restore(document);
  impl_->ui_edit = false;
}
bool Viewer::editing() const {
  return impl_->edit_input.has_value();
}
bool Viewer::can_undo() const {
  return !impl_->undo_steps.empty();
}
bool Viewer::can_redo() const {
  return !impl_->redo_steps.empty();
}
bool Viewer::undo() {
  auto &s = *impl_;
  if (editing())
    throw std::logic_error("Commit or cancel the current edit before undo");
  if (!can_undo())
    return false;
  auto entry = std::move(s.undo_steps.back());
  s.undo_steps.pop_back();
  s.redo_steps.push_back({s.document(*this), entry.label});
  s.restore(entry.document);
  return true;
}
bool Viewer::redo() {
  auto &s = *impl_;
  if (editing())
    throw std::logic_error("Commit or cancel the current edit before redo");
  if (!can_redo())
    return false;
  auto entry = std::move(s.redo_steps.back());
  s.redo_steps.pop_back();
  s.undo_steps.push_back({s.document(*this), entry.label});
  s.restore(entry.document);
  return true;
}
void Viewer::clear_history() {
  if (editing())
    throw std::logic_error("Commit or cancel the current edit before clearing history");
  impl_->undo_steps.clear();
  impl_->redo_steps.clear();
}
} // namespace anima
