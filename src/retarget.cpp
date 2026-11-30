// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <Eigen/LU>
#include <anima/chain_retarget.h>
#include <anima/kinematics.h>
#include <anima/retarget.h>
#include <anima/rotations.h>
#include <set>
namespace anima {
template <class S> SkeletonMap map_by_name(const SkeletonT<S> &s, const SkeletonT<S> &t) {
  SkeletonMap m;
  m.target_to_source.assign(t.size(), -1);
  for (size_t i = 0; i < t.size(); ++i)
    for (size_t j = 0; j < s.size(); ++j)
      if (t.joints()[i].name == s.joints()[j].name)
        m.target_to_source[i] = int(j);
  return m;
}
template <class S>
RetargetResultT<S> retarget(const SampledMotionT<S> &source,
                            std::shared_ptr<const SkeletonT<S>> target, const SkeletonMap &map,
                            const RetargetOptions &o) {
  validate(source);
  if (!target || map.target_to_source.size() != target->size() || !std::isfinite(o.root_scale) ||
      o.root_scale <= 0 || !o.world_alignment.coeffs().allFinite() ||
      std::abs(o.world_alignment.squaredNorm() - 1) > 1e-6)
    throw std::invalid_argument("Invalid retarget skeleton/map/options");
  const bool root = o.source_root != -1 || o.target_root != -1;
  if (root && (o.source_root < 0 || o.source_root >= int(source.skeleton->size()) ||
               o.target_root < 0 || o.target_root >= int(target->size())))
    throw std::invalid_argument("Specify valid source and target motion roots together");
  std::set<int> chain_targets;
  for (const auto &chain : o.rotation_chains) {
    if (chain.source.size() < 2 || chain.target.size() < 2)
      throw std::invalid_argument("Retarget rotation chains need two endpoints");
    for (int j : chain.target) {
      if (j < 0 || j >= int(target->size()))
        throw std::invalid_argument("Invalid chain target");
      chain_targets.insert(j);
    }
    if (chain.mode == ChainRotationMode::Twist &&
        (map.target_to_source[chain.target.front()] != chain.source.front() ||
         map.target_to_source[chain.target.back()] != chain.source.back()))
      throw std::invalid_argument("Twist chain endpoints must match the skeleton map");
  }
  std::set<int> mapped;
  for (int j : map.target_to_source)
    if (j < -1 || j >= int(source.skeleton->size()) || (j >= 0 && !mapped.insert(j).second))
      throw std::invalid_argument("Invalid/duplicate retarget source joint");
  if (o.scale_mode != RetargetScaleMode::RelativeLocal &&
      o.scale_mode != RetargetScaleMode::TargetRest)
    throw std::invalid_argument("Unknown retarget scale mode");
  auto tr = rest_pose(target), sr = rest_pose(source.skeleton);
  if (o.scale_mode == RetargetScaleMode::RelativeLocal)
    for (int j : map.target_to_source)
      if (j >= 0 && (sr.local[j].scale.array() == S(0)).any())
        throw std::invalid_argument("Relative scale transfer requires nonzero mapped reference scales");
  const auto sg0 = forward_kinematics(sr), tg0 = forward_kinematics(tr);
  const auto sq0 = forward_rotations(sr), tq0 = forward_rotations(tr);
  const Quat<S> alignment = o.world_alignment.cast<S>();
  RetargetResultT<S> result;
  auto &out = result.motion;
  out.skeleton = target;
  out.interval = source.interval;
  out.start = source.start;
  out.events = source.events;
  out.split_events = source.split_events;
  out.name = source.name + " retargeted";
  for (size_t t = 0; t < target->size(); ++t) {
    int j = map.target_to_source[t];
    if (j < 0 && !chain_targets.count(int(t)))
      result.unmapped_target_joints.push_back(int(t));
    else {
      auto it = source.morph_weights.find(j);
      if (it != source.morph_weights.end())
        out.morph_weights[int(t)] = it->second;
    }
  }
  if (!source.morph_weights.empty() && out.morph_weights.size() != source.morph_weights.size())
    result.warnings.push_back("Unmapped source morph tracks were omitted");
  ChainRotationState chain_state;
  for (size_t f = 0; f < source.frames(); ++f) {
    std::vector<Mat4<S>> sg;
    forward_kinematics(*source.skeleton, source.frame(f), sg);
    std::vector<Quat<S>> sq;
    forward_rotations(*source.skeleton, source.frame(f), sq);
    auto pose = tr;
    std::vector<Quat<S>> world(target->size(), Quat<S>::Identity());
    for (int t : target->traversal()) {
      const int parent = target->joints()[t].parent, s = map.target_to_source[t];
      const Quat<S> parent_rotation = parent < 0 ? Quat<S>::Identity() : world[parent];
      if (s >= 0) {
        world[t] = normalized<S>(alignment * sq[s] * sq0[s].conjugate() *
                                 alignment.conjugate() * tq0[t]);
        if (o.scale_mode == RetargetScaleMode::RelativeLocal) {
          pose.local[t].scale = tr.local[t].scale.cwiseProduct(
              source.frame(f)[s].scale.cwiseQuotient(sr.local[s].scale));
          if (!pose.local[t].scale.allFinite())
            throw std::overflow_error("Retarget scale transfer overflow");
        }
        pose.local[t].rotation = normalized<S>(parent_rotation.conjugate() * world[t]);
      } else
        world[t] = normalized<S>(parent_rotation * pose.local[t].rotation);
    }
    if (!o.rotation_chains.empty()) {
      PoseT<S> input;
      input.skeleton = source.skeleton;
      input.local.assign(source.frame(f).begin(), source.frame(f).end());
      pose = transfer_chain_rotations(input, sr, pose, tr, o.rotation_chains, o.world_alignment,
                                      &chain_state);
    }
    pose = enforce_joint_limits(pose, o.limits);
    if (root) {
      Vec3<S> displacement =
          S(o.root_scale) * (alignment * Vec3<S>(sg[o.source_root].template block<3, 1>(0, 3) -
                                                 sg0[o.source_root].template block<3, 1>(0, 3)));
      const Vec3<S> desired = tg0[o.target_root].template block<3, 1>(0, 3) + displacement;
      const int parent = target->joints()[o.target_root].parent;
      if (parent >= 0) {
        const auto current = forward_kinematics(pose);
        const Mat3<S> linear = current[parent].template block<3, 3>(0, 0);
        Eigen::FullPivLU<Mat3<S>> inverse(linear);
        if (!linear.allFinite() || !inverse.isInvertible())
          throw std::invalid_argument("Motion root has a singular target parent transform");
        pose.local[o.target_root].translation =
            inverse.solve(Vec3<S>(desired - current[parent].template block<3, 1>(0, 3)));
      } else
        pose.local[o.target_root].translation = desired;
    }
    out.local.insert(out.local.end(), pose.local.begin(), pose.local.end());
  }
  validate(out);
  return result;
}
#define I(S)                                                                                       \
  template SkeletonMap map_by_name(const SkeletonT<S> &, const SkeletonT<S> &);                    \
  template RetargetResultT<S> retarget(const SampledMotionT<S> &,                                  \
                                       std::shared_ptr<const SkeletonT<S>>, const SkeletonMap &,   \
                                       const RetargetOptions &);
I(float) I(double)
#undef I
} // namespace anima
