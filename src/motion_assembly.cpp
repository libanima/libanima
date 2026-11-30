// SPDX-License-Identifier: MPL-2.0
#include "sampling_grid.h"
#include <anima/motion_assembly.h>
#include <numeric>
#include <set>
namespace anima {
template <class S> int MotionPartT<S>::joint(int j) const {
  if (!skeleton || j < 0 || j >= int(skeleton->size()))
    throw std::out_of_range("Motion part joint");
  return int(joint_begin) + j;
}
template <class S> std::size_t MotionPartT<S>::mesh(std::size_t m) const {
  if (m >= mesh_count)
    throw std::out_of_range("Motion part mesh");
  return mesh_begin + m;
}
template <class S> std::vector<std::size_t> MotionPartT<S>::meshes() const {
  std::vector<std::size_t> out(mesh_count);
  std::iota(out.begin(), out.end(), mesh_begin);
  return out;
}
template <class S>
MotionAssemblyT<S> assemble_motions(const std::vector<CharacterT<S>> &cs,
                                    const std::vector<SampledMotionT<S>> &ms,
                                    const std::vector<std::string> &names) {
  if (cs.empty() || cs.size() != ms.size() || (!names.empty() && names.size() != cs.size()))
    throw std::invalid_argument("Assembly needs one motion and optional name per character");
  MotionAssemblyT<S> out;
  std::vector<JointT<S>> joints;
  std::set<std::string> prefixes;
  for (std::size_t i = 0; i < cs.size(); ++i) {
    const auto &c = cs[i];
    const auto &m = ms[i];
    validate(c);
    validate(m);
    if (!c.source_node_names.empty() && c.source_node_names.size() != c.skeleton->size())
      throw std::invalid_argument("Source node names must match the hierarchy");
    if (!compatible(*c.skeleton, *m.skeleton) || m.frames() != ms[0].frames() ||
        std::abs(m.start - ms[0].start) > 1e-10 || std::abs(m.interval - ms[0].interval) > 1e-10)
      throw std::invalid_argument("Assembly skeleton or time grid mismatch");
    auto name = names.empty() ? "part" + std::to_string(i) : names[i];
    if (name.empty() || name.find("::") != std::string::npos || !prefixes.insert(name).second)
      throw std::invalid_argument("Assembly component names must be unique and omit ::");
    MotionPartT<S> part{
        c.skeleton,     name + "::", m.name, joints.size(), out.character.meshes.size(),
        c.meshes.size()};
    for (auto j : c.skeleton->joints()) {
      j.name = part.prefix + j.name;
      if (j.parent >= 0)
        j.parent = part.joint(j.parent);
      joints.push_back(std::move(j));
    }
    for (auto mesh : c.meshes) {
      mesh.name = part.prefix + mesh.name;
      mesh.mesh_node = part.joint(mesh.mesh_node);
      for (auto &j : mesh.joint_nodes)
        j = part.joint(j);
      out.character.meshes.push_back(std::move(mesh));
    }
    for (std::size_t j = 0; j < c.skeleton->size(); ++j)
      out.character.source_node_names.push_back(part.prefix + (c.source_node_names.empty()
                                                                   ? c.skeleton->joints()[j].name
                                                                   : c.source_node_names[j]));
    for (const auto &w : c.warnings)
      out.character.warnings.push_back(part.prefix + w);
    out.parts.push_back(part);
  }
  out.character.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  auto &m = out.motion;
  m.skeleton = out.character.skeleton;
  m.start = ms[0].start;
  m.interval = ms[0].interval;
  m.name = out.character.name = "assembly";
  m.local.resize(m.skeleton->size() * ms[0].frames());
  for (std::size_t i = 0; i < cs.size(); ++i) {
    const auto &part = out.parts[i];
    for (std::size_t f = 0; f < m.frames(); ++f)
      std::copy(ms[i].frame(f).begin(), ms[i].frame(f).end(),
                m.frame(f).begin() + part.joint_begin);
    for (const auto &e : ms[i].morph_weights)
      m.morph_weights[part.joint(e.first)] = e.second;
    const auto first_event = m.events.size();
    detail::append_aligned_events(m, ms[i]);
    for (auto k = first_event; k < m.events.size(); ++k)
      m.events[k].name.insert(0, part.prefix);
  }
  std::stable_sort(m.events.begin(), m.events.end(),
                   [](const Event &a, const Event &b) { return a.begin < b.begin; });
  validate(out.character);
  validate(m);
  return out;
}
template <class S>
MotionAssemblyT<S> assemble_motion_library(const std::vector<CharacterT<S>> &characters,
                                           const std::vector<SampledMotionT<S>> &motions,
                                           const std::vector<std::string> &names) {
  auto out = assemble_motions(characters, motions, names);
  for (std::size_t i = 0; i < characters.size(); ++i) {
    const auto &part = out.parts[i];
    for (auto clip : characters[i].clips) {
      clip.name = part.prefix + clip.name;
      clip.skeleton = out.character.skeleton;
      for (auto &channel : clip.channels)
        channel.joint = part.joint(channel.joint);
      std::map<int, std::vector<S>> defaults;
      for (auto &entry : clip.morph_defaults)
        defaults.emplace(part.joint(entry.first), std::move(entry.second));
      clip.morph_defaults = std::move(defaults);
      for (auto &e : clip.events)
        e.name = part.prefix + e.name;
      validate(clip);
      out.character.clips.push_back(std::move(clip));
    }
  }
  validate(out.character);
  return out;
}
template MotionAssemblyT<float> assemble_motion_library(const std::vector<CharacterT<float>> &,
                                                        const std::vector<SampledMotionT<float>> &,
                                                        const std::vector<std::string> &);
template MotionAssemblyT<double>
assemble_motion_library(const std::vector<CharacterT<double>> &,
                        const std::vector<SampledMotionT<double>> &,
                        const std::vector<std::string> &);
template <class S>
SampledMotionT<S> extract_motion(const MotionAssemblyT<S> &a, std::size_t i,
                                 const SampledMotionT<S> &m) {
  validate(m);
  if (!a.character.skeleton || !compatible(*m.skeleton, *a.character.skeleton))
    throw std::invalid_argument("Edited motion is not on the assembly skeleton");
  const auto &p = a.parts.at(i);
  SampledMotionT<S> out;
  out.skeleton = p.skeleton;
  out.start = m.start;
  out.interval = m.interval;
  out.name = p.motion_name;
  out.local.resize(m.frames() * p.skeleton->size());
  for (std::size_t f = 0; f < m.frames(); ++f)
    std::copy_n(m.frame(f).begin() + p.joint_begin, p.skeleton->size(), out.frame(f).begin());
  for (const auto &e : m.morph_weights)
    if (e.first >= int(p.joint_begin) && e.first < int(p.joint_begin + p.skeleton->size()))
      out.morph_weights[e.first - int(p.joint_begin)] = e.second;
  for (auto e : m.events)
    if (e.name.compare(0, p.prefix.size(), p.prefix) == 0) {
      e.name.erase(0, p.prefix.size());
      out.events.push_back(e);
    }
  validate(out);
  return out;
}
#define I(S)                                                                                       \
  template struct MotionPartT<S>;                                                                  \
  template MotionAssemblyT<S> assemble_motions(const std::vector<CharacterT<S>> &,                 \
                                               const std::vector<SampledMotionT<S>> &,             \
                                               const std::vector<std::string> &);                  \
  template SampledMotionT<S> extract_motion(const MotionAssemblyT<S> &, std::size_t,               \
                                            const SampledMotionT<S> &);
I(float) I(double)
#undef I
} // namespace anima
