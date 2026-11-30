// SPDX-License-Identifier: MPL-2.0
#include "viewer_internal.h"
#include <anima/character_setup.h>
#include <anima/io.h>
#include <anima/kinematics.h>
namespace anima {
Character viewer_load_character(const std::filesystem::path &path);
namespace {
RetargetProfile profile_for(const ViewerMapping &m, const SampledMotion &source,
                            const SampledMotion &target) {
  RetargetProfile p;
  p.source_reference = m.source_reference.value_or(rest_pose(source.skeleton));
  p.target_reference = m.target_reference.value_or(rest_pose(target.skeleton));
  p.map = m.map;
  p.options = m.options;
  p.feet = m.feet;
  p.cleanup = m.cleanup;
  validate(p);
  if (!compatible(*p.source_reference.skeleton, *source.skeleton) ||
      !compatible(*p.target_reference.skeleton, *target.skeleton))
    throw std::invalid_argument("Calibration rig differs from viewer layer");
  return p;
}
} // namespace
void Viewer::set_mapping(const ViewerMapping &m) {
  if (m.source == m.target)
    throw std::invalid_argument("Map needs separate source and target layers");
  const auto &a = impl_->layers.at(m.source).motion;
  const auto &b = impl_->layers.at(m.target).motion;
  auto p = profile_for(m, a, b);
  auto one = a;
  one.local.assign(a.frame(0).begin(), a.frame(0).end());
  one.events.clear();
  for (auto &w : one.morph_weights)
    w.second = w.second.topRows(1).eval();
  (void)retarget(one, p);
  impl_->mapping = m;
  impl_->mapping_result.reset();
  impl_->mapping_motion_preview = false;
}
const std::optional<ViewerMapping> &Viewer::mapping() const {
  return impl_->mapping;
}
RetargetProfile Viewer::mapping_profile() const {
  if (!impl_->mapping)
    throw std::invalid_argument("Choose source and target layers first");
  const auto &m = *impl_->mapping;
  return profile_for(m, impl_->layers.at(m.source).motion, impl_->layers.at(m.target).motion);
}
void Viewer::set_mapping_profile(std::size_t source, std::size_t target, const RetargetProfile &p) {
  ViewerMapping m;
  m.source = source;
  m.target = target;
  m.map = p.map;
  m.options = p.options;
  m.source_reference = p.source_reference;
  m.target_reference = p.target_reference;
  m.feet = p.feet;
  m.cleanup = p.cleanup;
  set_mapping(m);
  impl_->mapping_source = int(source);
  impl_->mapping_target = int(target);
  impl_->mapping_roots_pending = false;
  impl_->mapping_foot_setup.reset();
  impl_->mapping_ankles.clear();
  for (const auto &f : p.feet)
    impl_->mapping_ankles.push_back(f.chain[2]);
}
MappingSuggestions Viewer::configure_mapping(std::size_t source, std::size_t target) {
  auto a = impl_->layers.at(source).motion.skeleton, b = impl_->layers.at(target).motion.skeleton;
  auto r = suggest_mapping(*a, *b);
  auto p = make_retarget_profile(a, b, r.map);
  if (r.source_root >= 0 && r.target_root >= 0) {
    p.options.source_root = r.source_root;
    p.options.target_root = r.target_root;
  }
  std::vector<RetargetChain> chains;
  for (const auto &side : {std::string("left."), std::string("right.")}) {
    RetargetChain c;
    c.name = side + "leg";
    for (const auto &role : {"thigh", "shin", "foot"}) {
      auto s = std::find(r.source_roles.begin(), r.source_roles.end(), side + role),
           t = std::find(r.target_roles.begin(), r.target_roles.end(), side + role);
      if (s != r.source_roles.end() && t != r.target_roles.end()) {
        c.source.push_back(int(s - r.source_roles.begin()));
        c.target.push_back(int(t - r.target_roles.begin()));
      }
    }
    if (c.source.size() == 3 && inspect_mapping(*a, *b, p.map, {c}).valid())
      chains.push_back(c);
  }
  if (chains.size() == 2)
    p.options.root_scale = chain_scale(*a, *b, chains);
  set_mapping_profile(source, target, p);
  impl_->mapping_roots_pending = false;
  impl_->mapping_source = int(source);
  impl_->mapping_target = int(target);
  impl_->mapping_suggestions = r;
  impl_->mapping_ankles.clear();
  impl_->mapping_foot_setup.reset();
  for (std::size_t j = 0; j < r.target_roles.size(); ++j)
    if (r.target_roles[j] == "left.foot" || r.target_roles[j] == "right.foot")
      impl_->mapping_ankles.push_back(int(j));
  return r;
}
ReferenceCalibration Viewer::calibrate_mapping_reference() {
  auto p = mapping_profile();
  ReferenceCalibrationOptions o;
  o.world_alignment = p.options.world_alignment;
  auto r = calibrate_reference(p.source_reference, p.target_reference, p.map, o);
  p.source_reference = r.source;
  set_mapping_profile(impl_->mapping->source, impl_->mapping->target, p);
  return r;
}
FootSetup Viewer::setup_mapping_feet(const std::vector<int> &ankles,
                                     const FootLandmarkOptions &options) {
  if (ankles.empty())
    throw std::invalid_argument("Select at least one target ankle");
  auto p = mapping_profile();
  const auto &l = impl_->layers.at(impl_->mapping->target);
  auto setup = setup_foot_landmarks(p.target_reference, ankles, options,
                                    l.character ? l.character->meshes : std::vector<SkinnedMesh>{});
  if (setup.complete()) {
    p.feet = setup.limbs();
    set_mapping_profile(impl_->mapping->source, impl_->mapping->target, p);
  }
  impl_->mapping_foot_setup = setup;
  return setup;
}
ContactTrack Viewer::detect_mapping_contacts(const ContactDetectionOptions &o) {
  auto p = mapping_profile();
  if (p.feet.empty())
    throw std::invalid_argument("Set target foot landmarks first");
  const auto &l = impl_->layers.at(impl_->mapping->source);
  std::vector<int> ankles;
  for (const auto &f : p.feet) {
    int j = p.map.target_to_source[f.chain[2]];
    if (j < 0)
      throw std::invalid_argument("Map each selected target ankle to a source ankle");
    ankles.push_back(j);
  }
  auto feet = setup_foot_landmarks(p.source_reference, ankles, {},
                                   l.character ? l.character->meshes : std::vector<SkinnedMesh>{});
  if (!feet.complete())
    throw std::invalid_argument(
        "Source sole setup incomplete; supply an authored ContactTrack with set_contacts()");
  auto result = detect_foot_contacts(l.motion, feet.limbs(), o);
  set_contacts(impl_->mapping->source, result);
  return result;
}
RetargetPreview Viewer::preview_mapping(bool contacts) const {
  auto p = mapping_profile();
  const auto &l = impl_->layers.at(impl_->mapping->source);
  if (contacts && !l.contacts)
    throw std::invalid_argument("Detect or supply source contacts first");
  if (contacts && !l.contacts->detection_valid)
    throw std::invalid_argument("Source contact classification is stale; detect again or "
                                "explicitly supply authored contacts");
  return preview_retarget(l.motion, p, contacts ? &*l.contacts : nullptr);
}
void Viewer::show_retarget_preview(bool enabled, bool contacts) {
  if (enabled) {
    auto result = preview_mapping(contacts);
    impl_->mapping_result = std::move(result);
    impl_->mapping_reference_preview = false;
  }
  impl_->mapping_motion_preview = enabled;
}
void Viewer::apply_mapping(bool contacts) {
  auto result = preview_mapping(contacts);
  if (!result.satisfied)
    throw std::runtime_error(
        "Contact preview has unresolved frames; inspect it before changing the target motion");
  auto &dst = impl_->layers.at(impl_->mapping->target);
  impl_->snapshot(dst);
  dst.motion = result.motion;
  dst.targets.clear();
  dst.schedule.reset();
  dst.contacts.reset();
  if (result.contacts_applied)
    dst.contacts = result.target_contacts;
  impl_->changed(dst);
  impl_->mapping_result = std::move(result);
  impl_->mapping_reference_preview = false;
  impl_->mapping_motion_preview = false;
}
void Viewer::save_mapping_profile(const std::filesystem::path &path) const {
  save_retarget_profile(path, mapping_profile());
}
void Viewer::load_mapping_profile(const std::filesystem::path &path, std::size_t source,
                                  std::size_t target) {
  set_mapping_profile(source, target, load_retarget_profile(path));
  impl_->mapping_suggestions.reset();
  impl_->mapping_foot_setup.reset();
  impl_->mapping_reference_preview = false;
  impl_->mapping_ankles.clear();
  for (const auto &f : impl_->mapping->feet)
    impl_->mapping_ankles.push_back(f.chain[2]);
}
std::size_t Viewer::add_retarget_target(const Character &c, const std::string &label) {
  auto p = prepare_retarget_target(c);
  SampledMotion rest;
  rest.skeleton = p.character.skeleton;
  rest.local = rest_pose(rest.skeleton).local;
  return add_character(p.character, rest, label.empty() ? c.name + " target" : label);
}
std::size_t Viewer::import_retarget_target(const std::filesystem::path &path) {
  return add_retarget_target(load_character ? load_character(path) : viewer_load_character(path),
                             path.stem().string() + " target");
}
void Viewer::set_reference_preview(bool enabled) {
  if (enabled && !impl_->mapping)
    throw std::invalid_argument("Choose a mapping first");
  impl_->mapping_reference_preview = enabled;
  if (enabled)
    impl_->mapping_motion_preview = false;
}
bool Viewer::reference_preview() const {
  return impl_->mapping_reference_preview;
}
Pose Viewer::Impl::display_pose(const Layer &l, double elapsed) const {
  if(!playing && l.trace_step>=0 && l.solver)
    return l.solver->trace.at(std::size_t(l.trace_step)).pose;
  if (mapping_reference_preview && mapping) {
    if (&l == &layers.at(mapping->source))
      return mapping->source_reference.value_or(rest_pose(l.motion.skeleton));
    if (&l == &layers.at(mapping->target))
      return mapping->target_reference.value_or(rest_pose(l.motion.skeleton));
  }
  if (mapping_motion_preview && mapping && mapping_result && &l == &layers.at(mapping->target))
    return sample(mapping_result->motion, mapping_result->motion.start + elapsed);
  return sample(l.motion, l.motion.start + elapsed);
}
} // namespace anima
