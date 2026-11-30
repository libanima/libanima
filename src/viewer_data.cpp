// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "viewer_internal.h"
#include <anima/clip_edit.h>
#include <anima/editing.h>
#include <anima/io.h>
#include <anima/setup.h>
#include <cctype>
#ifdef ANIMA_VIEWER_GLTF
#include <anima/gltf.h>
#endif
#ifdef ANIMA_VIEWER_FBX
#include <anima/fbx.h>
#endif
namespace anima {
Character viewer_load_character(const std::filesystem::path &path) {
  return load_asset(path).character;
}
ViewerCamera Viewer::camera() const {
  return {impl_->center, impl_->yaw, impl_->pitch, impl_->distance};
}
void Viewer::set_camera(const ViewerCamera &c) {
  if (!c.center.allFinite() || !std::isfinite(c.yaw) || !std::isfinite(c.pitch) ||
      !std::isfinite(c.distance) || std::abs(c.pitch) > float(std::acos(-1.) / 2) || c.distance <= 0)
    throw std::invalid_argument("Invalid viewer camera");
  impl_->center = c.center;
  impl_->yaw = c.yaw;
  impl_->pitch = c.pitch;
  impl_->distance = c.distance;
}
void Viewer::fit_camera() {
  impl_->fit();
}
void Viewer::set_follow(bool follow) {
  if (!follow && impl_->follow)
    impl_->center = impl_->camera_center();
  impl_->follow = follow;
}
std::size_t Viewer::layer_count() const {
  return impl_->layers.size();
}
std::size_t Viewer::add_object(const Character &c, const std::string &label, const Transform &p,
                               const std::filesystem::path &asset) {
  validate(c);
  encode(p);
  if (c.meshes.empty())
    throw std::invalid_argument("Scene object needs mesh geometry");
  if ((p.scale.array().abs() < 1e-12).any())
    throw std::invalid_argument("Object scale must be invertible");
  impl_->objects.push_back({c, p, label.empty() ? c.name : label, asset, true});
  return impl_->objects.size() - 1;
}
std::size_t Viewer::import_object(const std::filesystem::path &p, const Transform &t) {
  return add_object(load_character ? load_character(p) : viewer_load_character(p),
                    p.stem().string(), t, std::filesystem::absolute(p));
}
std::size_t Viewer::object_count() const {
  return impl_->objects.size();
}
const SceneObject &Viewer::object(std::size_t i) const {
  return impl_->objects.at(i);
}
void Viewer::set_object_placement(std::size_t i, const Transform &p) {
  encode(p);
  if ((p.scale.array().abs() < 1e-12).any())
    throw std::invalid_argument("Object scale must be invertible");
  if (object(i).plane && (p.scale.x() <= 0 || p.scale.z() <= 0))
    throw std::invalid_argument("Plane width/depth must be positive");
  impl_->objects.at(i).placement = p;
}
ReferenceFrame Viewer::object_reference(std::size_t i) const {
  auto p = object(i).placement;
  p.scale.setOnes();
  return {{0}, {p}};
}
void Viewer::set_targets(std::size_t i, const std::vector<ViewerTarget> &v) {
  auto &l = impl_->layers.at(i);
  ContactSchedule check;
  check.skeleton = l.motion.skeleton;
  check.start = l.motion.start;
  check.end = l.motion.end();
  for (const auto &t : v) {
    if (t.object < -1 || t.object >= int(object_count()))
      throw std::out_of_range("Target object");
    Attachment a;
    a.begin = t.begin;
    a.end = t.end;
    a.local_target = t.target;
    if (t.object >= 0)
      a.reference = object_reference(t.object);
    check.start = std::min(check.start, a.begin);
    check.end = std::max(check.end, a.end);
    check.attachments.push_back(a);
  }
  validate(check);
  l.targets = v;
  l.solver.reset();
  l.trace_step = -1;
}
const std::vector<ViewerTarget> &Viewer::targets(std::size_t i) const {
  return impl_->layers.at(i).targets;
}
void Viewer::set_target_reference(std::size_t layer, std::size_t index, int object, double time) {
  if (object < -1 || object >= int(object_count()))
    throw std::out_of_range("Target object");
  auto edited = targets(layer);
  auto &t = edited.at(index);
  const auto from = t.object < 0 ? ReferenceFrame{} : object_reference(t.object);
  const auto to = object < 0 ? ReferenceFrame{} : object_reference(object);
  t.target = reframe_target(t.target, from, to, time);
  t.object = object;
  set_targets(layer, edited);
}
std::vector<IKTarget> Viewer::world_targets(std::size_t i, double t) const {
  const auto &l = impl_->layers.at(i);
  if (!std::isfinite(t))
    throw std::invalid_argument("Invalid target time");
  std::vector<IKTarget> out;
  for (const auto &v : l.targets)
    if (t >= v.begin && t <= v.end) {
      auto target = v.target;
      if (v.object >= 0) {
        auto frame = sample(object_reference(v.object), t);
        if (target.position)
          target.position = frame.translation + frame.rotation * (*target.position);
        if (target.orientation)
          target.orientation = frame.rotation * (*target.orientation);
      }
      out.push_back(target);
    }
  if (l.schedule) {
    auto requested = contact_targets(sample(l.motion, t), *l.schedule, t).effective;
    out.insert(out.end(), requested.begin(), requested.end());
  }
  return out;
}
void Viewer::Impl::snapshot(Layer &l) {
  l.intermediates.push_back({l.motion, l.contacts, l.schedule, l.targets, l.keys});
  if (l.intermediates.size() > 8)
    l.intermediates.erase(l.intermediates.begin());
}
void Viewer::Impl::changed(Layer &l, bool invalidate_contacts) {
  validate(l.motion);
  if (mapping && (&l == &layers.at(mapping->source) || &l == &layers.at(mapping->target))) {
    mapping_result.reset();
    mapping_motion_preview = false;
  }
  l.keys.reset();
  l.metrics = {};
  l.solver.reset();
  l.trace_step = -1;
  l.query.resize(0);
  l.candidates = {};
  if (invalidate_contacts && l.contacts)
    l.contacts->detection_valid = false;
}
IKResult Viewer::apply_ik(std::size_t i, double t, const IKOptions &o, double influence) {
  auto &l = impl_->layers.at(i);
  if (!std::isfinite(t) || t < l.motion.start || t > l.motion.end() || !std::isfinite(influence) ||
      influence < 0)
    throw std::invalid_argument("Invalid IK edit time/radius");
  if (influence == 0)
    t = l.motion.start + std::round((t - l.motion.start) / l.motion.interval) * l.motion.interval;
  auto initial = sample(l.motion, t);
  auto targets = world_targets(i, t);
  if (targets.empty())
    throw std::invalid_argument("No active targets");
  auto result = solve_ik(initial, targets, o);
  auto weights = influence > 0 ? temporal_influence(l.motion.start, l.motion.interval,
                                                    l.motion.frames(), t, influence)
                               : std::vector<double>(l.motion.frames(), 0);
  if (influence == 0)
    weights[std::min(l.motion.frames() - 1,
                     std::size_t(std::llround((t - l.motion.start) / l.motion.interval)))] = 1;
  auto edited = correct_pose(l.motion, initial, result.pose, weights);
  impl_->snapshot(l);
  l.motion = std::move(edited);
  impl_->changed(l);
  l.solver = result;
  return result;
}
void Viewer::notify_motion_changed(std::size_t i) {
  impl_->changed(impl_->layers.at(i));
}
void Viewer::preview_solver_step(std::size_t i,int step) {
  auto &l=impl_->layers.at(i);
  if(step < -1 || (step>=0 && (!l.solver || step>=int(l.solver->trace.size()))))
    throw std::out_of_range("Invalid solver trace step");
  l.trace_step=step;
  if(step>=0) {
    impl_->playing=false;
    select({});
  }
}
const std::vector<IKIterationT<double>> &Viewer::solver_trace(std::size_t i) const {
  const auto &l=impl_->layers.at(i);
  static const std::vector<IKIterationT<double>> empty;
  return l.solver ? l.solver->trace : empty;
}
void Viewer::set_clip(std::size_t i, const MotionClip &clip, double fps) {
  validate(clip);
  auto &l = impl_->layers.at(i);
  if (!compatible(*clip.skeleton, *l.motion.skeleton))
    throw std::invalid_argument("Clip skeleton mismatch");
  auto m = resample(clip, fps);
  impl_->snapshot(l);
  l.motion = std::move(m);
  impl_->changed(l);
  l.keys = clip;
}
void Viewer::retime_layer(std::size_t i, double speed) {
  auto &l = impl_->layers.at(i);
  auto m = retime(l.motion, speed);
  auto keys = l.keys;
  if (keys)
    *keys = retime(std::move(*keys), speed);
  auto contacts = l.contacts;
  auto schedule = l.schedule;
  auto targets = l.targets;
  if (contacts)
    contacts = retime(*contacts, speed, l.motion.start);
  if (schedule) {
    // Reference and attachment times share the motion's origin, even for a partial schedule.
    const double shift = l.motion.start - schedule->start;
    auto retimed = retime(*schedule, speed);
    const double offset = shift * (1 - 1 / speed);
    retimed.start += offset;
    retimed.end += offset;
    for (auto &a : retimed.attachments) {
      a.begin += offset;
      a.end += offset;
      for (auto &t : a.reference.times)
        t += offset;
    }
    validate(retimed);
    schedule = std::move(retimed);
  }
  for (auto &t : targets) {
    t.begin = l.motion.start + (t.begin - l.motion.start) / speed;
    t.end = l.motion.start + (t.end - l.motion.start) / speed;
  }
  impl_->snapshot(l);
  l.motion = std::move(m);
  impl_->changed(l);
  l.keys = std::move(keys);
  l.contacts = std::move(contacts);
  l.schedule = std::move(schedule);
  l.targets = std::move(targets);
  impl_->time = std::min(impl_->time, impl_->duration());
}
void Viewer::set_contacts(std::size_t i, const ContactTrack &c) {
  validate(c);
  auto &l = impl_->layers.at(i);
  if (!compatible(*c.skeleton, *l.motion.skeleton))
    throw std::invalid_argument("Contact skeleton mismatch");
  l.contacts = c;
  if (impl_->mapping && i == impl_->mapping->source) {
    impl_->mapping_result.reset();
    impl_->mapping_motion_preview = false;
  }
}
void Viewer::set_schedule(std::size_t i, const ContactSchedule &c) {
  validate(c);
  auto &l = impl_->layers.at(i);
  if (!compatible(*c.skeleton, *l.motion.skeleton))
    throw std::invalid_argument("Schedule skeleton mismatch");
  l.schedule = c;
}
void Viewer::set_metrics(std::size_t i, const EvaluationResult &m) {
  encode(m);
  impl_->layers.at(i).metrics = m;
}
void Viewer::set_search_results(std::size_t i, const FeatureVector &q, const SearchResult &r) {
  if (!q.allFinite())
    throw std::invalid_argument("Nonfinite query");
  for (const auto &n : r.neighbors)
    if (!std::isfinite(n.distance) || n.distance < 0 || !std::isfinite(n.source.time))
      throw std::invalid_argument("Invalid search result");
  auto &l = impl_->layers.at(i);
  l.query = q;
  l.candidates = r;
}
void Viewer::set_asset_reference(std::size_t i, const std::filesystem::path &p) {
  impl_->layers.at(i).asset = p.empty() ? p : std::filesystem::absolute(p);
}
void Viewer::replay_controller(std::size_t layer, std::size_t frames, double interval,
                               const std::function<Pose()> &reset,
                               const std::function<ControllerFrame(double)> &advance,
                               const Transform &root_placement) {
  if (!reset || !advance || frames == 0 || frames > 1000000 || !std::isfinite(interval) ||
      interval <= 0)
    throw std::invalid_argument("Invalid controller replay");
  auto &l = impl_->layers.at(layer);
  auto initial = reset();
  validate(initial);
  if (!compatible(*initial.skeleton, *l.motion.skeleton))
    throw std::invalid_argument("Replay skeleton mismatch");
  SampledMotion m;
  m.skeleton = initial.skeleton;
  m.interval = interval;
  m.name = l.label;
  m.local = initial.local;
  for (const auto &w : initial.morph_weights) {
    m.morph_weights[w.first].resize(frames, w.second.size());
    for (std::size_t k = 0; k < w.second.size(); ++k)
      m.morph_weights[w.first](0, k) = w.second[k];
  }
  Transform placement = compose_rigid(Transform{}, root_placement);
  if (frames > 50000000 / initial.local.size())
    throw std::invalid_argument("Replay output exceeds transform budget");
  for (std::size_t f = 1; f < frames; ++f) {
    auto out = advance(interval);
    validate(out.pose);
    if (!compatible(*m.skeleton, *out.pose.skeleton) ||
        out.pose.morph_weights.size() != m.morph_weights.size())
      throw std::invalid_argument("Controller changed output layout");
    if (out.root_owner == RootOwnership::Separate) {
      placement = compose_rigid(placement, out.root_delta);
      out.pose = place_pose(out.pose, placement);
    } else if (out.root_owner != RootOwnership::Pose)
      throw std::invalid_argument("Invalid root ownership");
    m.local.insert(m.local.end(), out.pose.local.begin(), out.pose.local.end());
    for (const auto &w : out.pose.morph_weights) {
      auto &values = m.morph_weights.at(w.first);
      if (values.cols() != Eigen::Index(w.second.size()))
        throw std::invalid_argument("Controller morph layout changed");
      for (std::size_t k = 0; k < w.second.size(); ++k)
        values(f, k) = w.second[k];
    }
    for (const auto &e : out.events)
      m.events.push_back({e.name + (e.boundary == EventBoundary::Begin ? ":begin" : ":end"),
                          f * interval, f * interval});
  }
  validate(m);
  l.motion = std::move(m);
  impl_->changed(l);
  impl_->time = 0;
}
} // namespace anima
