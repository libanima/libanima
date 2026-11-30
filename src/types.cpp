// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/types.h>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace anima {
template <class S> void validate_transform(const TransformT<S> &t) {
  const S tolerance = std::is_same<S, float>::value ? S(1e-4) : S(1e-8);
  if (!t.translation.allFinite() || !t.scale.allFinite() || !t.rotation.coeffs().allFinite() ||
      std::abs(t.rotation.squaredNorm() - S(1)) > tolerance)
    throw std::invalid_argument("Transform must be finite with a unit quaternion");
}
template <class S>
SkeletonT<S>::SkeletonT(std::vector<JointT<S>> joints) : joints_(std::move(joints)) {
  if (joints_.empty() || joints_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Skeleton must contain a supported nonzero number of joints");
  std::unordered_set<std::string> names;
  std::vector<std::vector<int>> children(size());
  for (std::size_t i = 0; i < size(); ++i) {
    const auto &j = joints_[i];
    if (j.name.empty() || !names.insert(j.name).second)
      throw std::invalid_argument("Joint names must be nonempty and unique");
    if (j.parent < -1 || j.parent >= static_cast<int>(size()) || j.parent == static_cast<int>(i))
      throw std::invalid_argument("Invalid joint parent");
    std::unordered_set<std::string> labels;
    for (const auto &label : j.labels)
      if (label.empty() || !labels.insert(label).second)
        throw std::invalid_argument("Joint labels must be nonempty and unique per joint");
    validate_transform(j.rest);
    if (j.parent < 0)
      traversal_.push_back(static_cast<int>(i));
    else
      children[j.parent].push_back(static_cast<int>(i));
  }
  for (std::size_t i = 0; i < traversal_.size(); ++i) {
    const int j = traversal_[i];
    if (joints_[j].end_site && !children[j].empty())
      throw std::invalid_argument("End Site cannot have children");
    traversal_.insert(traversal_.end(), children[j].begin(), children[j].end());
  }
  if (traversal_.size() != size())
    throw std::invalid_argument("Skeleton contains a cycle");
}
template <class S> int SkeletonT<S>::find_joint(const std::string &name) const {
  for (std::size_t i = 0; i < size(); ++i)
    if (joints_[i].name == name)
      return static_cast<int>(i);
  throw std::out_of_range("Unknown joint: " + name);
}
template <class S> Span<const TransformT<S>> SampledMotionT<S>::frame(std::size_t i) const {
  if (i >= frames())
    throw std::out_of_range("Motion frame index out of range");
  return {local.data() + i * skeleton->size(), skeleton->size()};
}
template <class S> Span<TransformT<S>> SampledMotionT<S>::frame(std::size_t i) {
  if (i >= frames())
    throw std::out_of_range("Motion frame index out of range");
  return {local.data() + i * skeleton->size(), skeleton->size()};
}
template <class S> PoseT<S> rest_pose(std::shared_ptr<const SkeletonT<S>> skeleton) {
  if (!skeleton)
    throw std::invalid_argument("Missing skeleton");
  PoseT<S> p;
  p.skeleton = std::move(skeleton);
  for (const auto &j : p.skeleton->joints())
    p.local.push_back(j.rest);
  return p;
}
template <class S> void validate(const PoseT<S> &p) {
  if (!p.skeleton || p.local.size() != p.skeleton->size())
    throw std::invalid_argument("Pose/skeleton size mismatch");
  for (const auto &t : p.local)
    validate_transform(t);
  for (const auto &entry : p.morph_weights) {
    if (entry.first < 0 || entry.first >= int(p.skeleton->size()) || entry.second.empty())
      throw std::invalid_argument("Invalid morph node/weights");
    for (S w : entry.second)
      if (!std::isfinite(w))
        throw std::invalid_argument("Nonfinite morph weight");
  }
}
template <class S> void validate(const SampledMotionT<S> &m) {
  if (!m.skeleton || m.local.empty() || m.local.size() % m.skeleton->size() != 0)
    throw std::invalid_argument("Motion must contain complete nonempty frames");
  if (!std::isfinite(m.start) || !std::isfinite(m.interval) || m.interval <= 0 ||
      !std::isfinite(m.end()) || !std::isfinite(m.duration()) ||
      (m.frames() > 1 && (m.start + m.interval <= m.start || m.end() - m.interval >= m.end())))
    throw std::invalid_argument("Invalid motion time base");
  for (const auto &t : m.local)
    validate_transform(t);
  for (const auto &entry : m.morph_weights)
    if (entry.first < 0 || entry.first >= int(m.skeleton->size()) ||
        entry.second.rows() != Eigen::Index(m.frames()) || entry.second.cols() < 1 ||
        !entry.second.allFinite())
      throw std::invalid_argument("Invalid sampled morph track");
  for (const auto &e : m.events) {
    if (e.name.empty() || !std::isfinite(e.begin) || !std::isfinite(e.end) || e.begin > e.end ||
        e.begin < m.start - 1e-9 || e.end > m.end() + 1e-9)
      throw std::invalid_argument("Event is invalid or outside the motion timeline");
  }
}
template <class S> bool compatible(const SkeletonT<S> &a, const SkeletonT<S> &b) {
  if (&a == &b)
    return true;
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const auto &x = a.joints()[i];
    const auto &y = b.joints()[i];
    if (x.name != y.name || x.parent != y.parent || x.end_site != y.end_site ||
        !x.rest.matrix().isApprox(y.rest.matrix(), S(1e-5)))
      return false;
  }
  return true;
}
#define INSTANTIATE(S)                                                                             \
  template class SkeletonT<S>;                                                                     \
  template struct SampledMotionT<S>;                                                               \
  template PoseT<S> rest_pose(std::shared_ptr<const SkeletonT<S>>);                                \
  template void validate(const PoseT<S> &);                                                        \
  template void validate(const SampledMotionT<S> &);                                               \
  template bool compatible(const SkeletonT<S> &, const SkeletonT<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
