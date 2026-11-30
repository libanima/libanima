// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/character.h>
#include <set>
namespace anima::detail {
// Restore an authored joint array after a scene adapter has evaluated its SDK helpers.
// Keep the expanded hierarchy when an external edit gave a helper independent motion.
template <class S>
bool restore_interchange_rig(CharacterT<S> &c, const std::vector<int> &source,
                             const std::vector<int> &map, const std::vector<std::string> &names,
                             const std::vector<std::string> &source_names,
                             const std::vector<bool> &ends,
                             const std::set<int> &binding_copies = {}) {
  if (source.empty() || source.size() != names.size() || source.size() != ends.size() ||
      map.size() != c.skeleton->size() || source.size() != source_names.size())
    return false;
  std::vector<bool> primary(map.size());
  std::set<std::string> unique;
  const auto &old = c.skeleton->joints();
  std::vector<JointT<S>> joints;
  for (size_t i = 0; i < source.size(); ++i) {
    const int j = source[i];
    if (j < 0 || size_t(j) >= map.size() || map[j] != int(i) || names[i].empty() ||
        !unique.insert(names[i]).second)
      return false;
    primary[j] = true;
    auto item = old[j];
    item.name = names[i];
    item.parent = item.parent < 0 ? -1 : map.at(item.parent);
    item.end_site = ends[i];
    joints.push_back(std::move(item));
  }
  for (const auto &j : joints)
    if (j.parent >= 0)
      joints.at(j.parent).end_site = false;
  for (size_t j = 0; j < map.size(); ++j)
    if (!primary[j]) {
      auto expected = Mat4<S>::Identity().eval();
      if (binding_copies.count(int(j))) {
        const int canonical = source.at(map.at(j));
        if (old[j].parent != old[canonical].parent)
          return false;
        expected = old[canonical].rest.matrix();
      }
      if (!old[j].rest.matrix().isApprox(expected, S(1e-7)))
        return false;
    }
  for (const auto &m : c.meshes) {
    if (m.mesh_node < 0 || map.at(m.mesh_node) < 0)
      return false;
    for (int j : m.joint_nodes)
      if (j < 0 || map.at(j) < 0)
        return false;
  }
  for (const auto &clip : c.clips) {
    std::map<std::pair<int, ChannelProperty>, const AnimationChannelT<S> *> native;
    for (const auto &ch : clip.channels)
      if (primary[ch.joint])
        native[{map.at(ch.joint), ch.property}] = &ch;
    std::map<int, const AnimationChannelT<S> *> shapes;
    for (const auto &ch : clip.channels) {
      if (ch.property == ChannelProperty::MorphWeights) {
        int j = map.at(ch.joint);
        if (j < 0)
          return false;
        const auto inserted = shapes.emplace(j, &ch);
        if (!inserted.second) {
          const auto &a = *inserted.first->second;
          if (a.interpolation != ch.interpolation || a.times != ch.times ||
              a.values.cols() != ch.values.cols() || a.values != ch.values)
            return false;
        }
      } else if (binding_copies.count(ch.joint)) {
        auto it = native.find({map.at(ch.joint), ch.property});
        if (it == native.end() || it->second->times != ch.times ||
            it->second->values != ch.values || it->second->interpolation != ch.interpolation)
          return false;
      } else if (!primary[ch.joint]) {
        if (ch.interpolation == Interpolation::CubicSpline)
          return false;
        for (Eigen::Index k = 0; k < ch.values.rows(); ++k) {
          const auto v = ch.values.row(k);
          const bool identity =
              ch.property == ChannelProperty::Rotation
                  ? v.template head<3>().isZero(S(1e-7)) && std::abs(std::abs(v[3]) - 1) < 1e-7
              : ch.property == ChannelProperty::Scale ? (v.array() - S(1)).abs().maxCoeff() < 1e-7
                                                      : v.isZero(S(1e-7));
          if (!identity)
            return false;
        }
      }
    }
    std::map<int, std::vector<S>> defaults;
    for (const auto &d : clip.morph_defaults) {
      int j = map.at(d.first);
      if (j < 0)
        return false;
      auto it = defaults.emplace(j, d.second);
      if (!it.second && it.first->second != d.second)
        return false;
    }
  }
  auto skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  for (auto &m : c.meshes) {
    if (m.mesh_node >= 0)
      m.mesh_node = map.at(m.mesh_node);
    for (auto &j : m.joint_nodes)
      j = map.at(j);
  }
  for (auto &clip : c.clips) {
    std::set<int> shapes;
    std::vector<AnimationChannelT<S>> channels;
    for (auto &ch : clip.channels) {
      int j = map.at(ch.joint);
      if (ch.property == ChannelProperty::MorphWeights) {
        if (!shapes.insert(j).second)
          continue;
      } else if (!primary[ch.joint])
        continue;
      ch.joint = j;
      channels.push_back(std::move(ch));
    }
    clip.channels = std::move(channels);
    std::map<int, std::vector<S>> defaults;
    for (auto &d : clip.morph_defaults)
      defaults.emplace(map.at(d.first), std::move(d.second));
    clip.morph_defaults = std::move(defaults);
    clip.skeleton = skeleton;
  }
  c.skeleton = std::move(skeleton);
  c.source_node_names = source_names;
  return true;
}
} // namespace anima::detail
