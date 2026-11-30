// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/kinematics.h>
#include <Eigen/LU>
#include <anima/retarget_constraints.h>
#include <cmath>
#include <set>
namespace anima {
namespace {
template <class S> bool valid_chain(const SkeletonT<S> &s, const std::vector<int> &c) {
  if (c.size() < 2)
    return false;
  std::set<int> seen;
  for (size_t k = 0; k < c.size(); ++k)
    if (c[k] < 0 || c[k] >= int(s.size()) || !seen.insert(c[k]).second ||
        (k && s.joints()[c[k]].parent != c[k - 1]))
      return false;
  return true;
}
template <class S> double length(const SkeletonT<S> &s, const std::vector<int> &c) {
  std::vector<TransformT<S>> local;
  for (const auto &j : s.joints())
    local.push_back(j.rest);
  std::vector<Mat4<S>> global;
  forward_kinematics(s, Span<const TransformT<S>>(local.data(), local.size()), global);
  double total = 0;
  for (size_t k = 1; k < c.size(); ++k)
    total += double((global[c[k]].template block<3, 1>(0, 3) -
                     global[c[k - 1]].template block<3, 1>(0, 3)).stableNorm());
  return total;
}
template <class S> Vec3<S> p(const Mat4<S> &g) {
  return g.template block<3, 1>(0, 3);
}
template <class S>
void require_mapping(const SkeletonT<S> &s, const SkeletonT<S> &t, const SkeletonMap &m,
                     const std::vector<RetargetChain> &chains) {
  auto report = inspect_mapping(s, t, m, chains);
  if (!report.valid())
    throw std::invalid_argument(report.unsupported.front());
}
template <class S>
RetargetPoseResultT<S> solve_frame(const PoseT<S> &source, PoseT<S> initial, const SkeletonMap &map,
                                   const ConstrainedRetargetOptions &o,
                                   const std::vector<IKTargetT<S>> &extra, IKStateT<S> &state) {
  require_mapping(*source.skeleton, *initial.skeleton, map, o.chains);
  if ((o.target_policy != RetargetTargetPolicy::OverrideEndEffector &&
       o.target_policy != RetargetTargetPolicy::Combine) ||
      o.solver.method != IKMethod::DampedLeastSquares || o.translation_joint < -1 ||
      o.translation_joint >= int(initial.local.size()) || !std::isfinite(o.max_translation) ||
      o.max_translation < 0 || o.translation_iterations < 0)
    throw std::invalid_argument("Invalid constrained retarget settings (DLS required)");
  auto sg = forward_kinematics(source), sr = forward_kinematics(rest_pose(source.skeleton)),
       tg = forward_kinematics(initial), tr = forward_kinematics(rest_pose(initial.skeleton));
  const auto target_rotations = forward_rotations(initial);
  RetargetPoseResultT<S> out;
  out.pose = initial;
  out.mapping = inspect_mapping(*source.skeleton, *initial.skeleton, map, o.chains);
  const Quat<S> alignment = o.transfer.world_alignment.cast<S>();
  std::set<int> active;
  for (const auto &c : o.chains) {
    int a = c.source.front(), b = c.source.back(), x = c.target.front(), y = c.target.back();
    S ratio = S(c.position_scale > 0
                    ? c.position_scale
                    : length(*initial.skeleton, c.target) / length(*source.skeleton, c.source));
    IKTargetT<S> t;
    t.joint = y;
    t.position = p(tg[x]) + (p(tr[y]) - p(tr[x])) +
                 ratio * (alignment * (p(sg[b]) - p(sg[a]) - p(sr[b]) + p(sr[a])));
    if (c.match_orientation)
      t.orientation = target_rotations[y];
    if (o.target_policy == RetargetTargetPolicy::OverrideEndEffector)
      for (const auto &extra_target : extra)
        if (extra_target.joint == y) {
          if (extra_target.position)
            t.position.reset();
          if (extra_target.orientation)
            t.orientation.reset();
        }
    if (t.position || t.orientation)
      out.targets.push_back(t);
    active.insert(c.target.begin(), c.target.end());
  }
  out.targets.insert(out.targets.end(), extra.begin(), extra.end());
  for (const auto &t : extra) {
    if (t.joint < 0 || t.joint >= int(initial.local.size()))
      throw std::invalid_argument("Invalid extra retarget target");
    for (int j = t.joint; j >= 0; j = initial.skeleton->joints()[j].parent)
      active.insert(j);
  }
  IKOptions solver = o.solver;
  solver.limits.insert(solver.limits.end(), o.transfer.limits.begin(), o.transfer.limits.end());
  if (solver.active_joints.empty())
    solver.active_joints.assign(active.begin(), active.end());
  if (out.targets.empty()) {
    out.pose = enforce_joint_limits(initial, solver.limits);
    state.reset();
    return out;
  }
  if (o.translation_joint >= 0) {
    bool affects = false;
    for (const auto &t : out.targets)
      if (t.position)
        for (int j = t.joint; j >= 0; j = initial.skeleton->joints()[j].parent)
          if (j == o.translation_joint)
            affects = true;
    if (!affects)
      throw std::invalid_argument("Translation joint does not affect positional targets");
  }
  auto best = out;
  double best_cost = std::numeric_limits<double>::infinity();
  Vec3<S> shift = Vec3<S>::Zero();
  int passes = o.translation_joint >= 0 ? o.translation_iterations : 0;
  for (int it = 0; it <= passes; ++it) {
    auto r = solve_ik(out.pose, out.targets, state, solver);
    out.pose = r.pose;
    out.status = r.status;
    out.position_residuals = r.position_residuals;
    out.orientation_residuals = r.orientation_residuals;
    out.limit_residuals = r.limit_residuals;
    out.translation_adjustment = shift;
    if (r.objective < best_cost) {
      best_cost = r.objective;
      best = out;
    }
    if (r.status == SolverStatus::Converged)
      return out;
    if (it == passes)
      break;
    auto g = forward_kinematics(out.pose);
    Vec3<S> delta = Vec3<S>::Zero();
    S total = 0;
    for (const auto &t : out.targets)
      if (t.position) {
        bool affected = false;
        for (int j = t.joint; j >= 0; j = out.pose.skeleton->joints()[j].parent)
          if (j == o.translation_joint)
            affected = true;
        if (affected) {
          delta += t.position_weight * (*t.position - p(g[t.joint]));
          total += t.position_weight;
        }
      }
    if (total <= 0)
      break;
    delta /= total;
    Vec3<S> desired = shift + delta;
    if (desired.stableNorm() > S(o.max_translation))
      desired *= S(o.max_translation) / desired.stableNorm();
    delta = desired - shift;
    if (delta.stableNorm() <= S(1e-9))
      break;
    shift = desired;
    int parent = out.pose.skeleton->joints()[o.translation_joint].parent;
    if (parent < 0)
      out.pose.local[o.translation_joint].translation += delta;
    else {
      const Mat3<S> linear = g[parent].template block<3, 3>(0, 0);
      Eigen::FullPivLU<Mat3<S>> inverse(linear);
      if (!linear.allFinite() || !inverse.isInvertible())
        throw std::invalid_argument("Retarget translation has a singular parent transform");
      out.pose.local[o.translation_joint].translation += inverse.solve(delta);
    }
  }
  state.previous_pose = best.pose;
  return best;
}
} // namespace
template <class S>
MappingReport inspect_mapping(const SkeletonT<S> &s, const SkeletonT<S> &t, const SkeletonMap &m,
                              const std::vector<RetargetChain> &chains) {
  MappingReport r;
  std::set<int> used;
  if (m.target_to_source.size() != t.size()) {
    r.unsupported.push_back("Retarget map size differs from target skeleton");
    return r;
  }
  for (size_t j = 0; j < t.size(); ++j) {
    int source = m.target_to_source[j];
    if (source == -1)
      r.unmapped_target_joints.push_back(int(j));
    else if (source < 0 || source >= int(s.size()))
      r.unsupported.push_back("Retarget map contains an invalid source joint");
    else if (!used.insert(source).second)
      r.unsupported.push_back("Retarget map duplicates a source joint");
  }
  for (size_t j = 0; j < s.size(); ++j)
    if (!used.count(int(j)))
      r.unmapped_source_joints.push_back(int(j));
  std::set<std::string> names;
  std::set<int> tips;
  for (const auto &c : chains) {
    if (c.name.empty() || !names.insert(c.name).second)
      r.unsupported.push_back("Chain roles must be nonempty and unique");
    if (!valid_chain(s, c.source) || !valid_chain(t, c.target)) {
      r.unsupported.push_back("Retarget chains must follow consecutive parents");
      continue;
    }
    if (!tips.insert(c.target.back()).second)
      r.unsupported.push_back("Duplicate retarget chain tip");
    if (length(s, c.source) <= 1e-8 || length(t, c.target) <= 1e-8 ||
        !std::isfinite(length(s, c.source)) || !std::isfinite(length(t, c.target)))
      r.unsupported.push_back("Degenerate rest chain length");
    if (!std::isfinite(c.position_scale) || c.position_scale < 0)
      r.unsupported.push_back("Invalid chain proportion scale");
    for (auto pair : {std::make_pair(c.target.front(), c.source.front()),
                      std::make_pair(c.target.back(), c.source.back())})
      if (m.target_to_source[pair.first] >= 0 && m.target_to_source[pair.first] != pair.second)
        r.unsupported.push_back("Chain endpoint conflicts with skeleton map");
  }
  return r;
}
template <class S>
SkeletonMap map_chains(const SkeletonT<S> &s, const SkeletonT<S> &t,
                       const std::vector<RetargetChain> &chains, const SkeletonMap &base) {
  auto m = base;
  if (m.target_to_source.empty())
    m.target_to_source.assign(t.size(), -1);
  require_mapping(s, t, m, chains);
  auto assign = [&](int target, int source) {
    int &j = m.target_to_source[target];
    if (j >= 0 && j != source)
      throw std::invalid_argument("Conflicting chain correspondence");
    j = source;
  };
  for (const auto &c : chains) {
    assign(c.target.front(), c.source.front());
    assign(c.target.back(), c.source.back());
    if (c.source.size() == c.target.size())
      for (size_t k = 0; k < c.source.size(); ++k)
        assign(c.target[k], c.source[k]);
  }
  require_mapping(s, t, m, chains);
  return m;
}
template <class S>
double chain_scale(const SkeletonT<S> &s, const SkeletonT<S> &t,
                   const std::vector<RetargetChain> &chains) {
  if (chains.empty())
    throw std::invalid_argument("Scale requires selected chains");
  SkeletonMap m;
  m.target_to_source.assign(t.size(), -1);
  require_mapping(s, t, m, chains);
  std::vector<double> scales;
  for (const auto &c : chains)
    scales.push_back(length(t, c.target) / length(s, c.source));
  std::sort(scales.begin(), scales.end());
  size_t n = scales.size();
  return n % 2 ? scales[n / 2] : .5 * scales[n / 2 - 1] + .5 * scales[n / 2];
}
template <class S>
RetargetPoseResultT<S> retarget_pose(const PoseT<S> &source,
                                     std::shared_ptr<const SkeletonT<S>> target,
                                     const SkeletonMap &map, const RetargetOptions &o) {
  validate(source);
  SampledMotionT<S> clip;
  clip.skeleton = source.skeleton;
  clip.local = source.local;
  for (const auto &x : source.morph_weights) {
    auto &v = clip.morph_weights[x.first];
    v.resize(1, x.second.size());
    for (size_t k = 0; k < x.second.size(); ++k)
      v(0, k) = x.second[k];
  }
  auto transferred = retarget(clip, target, map, o);
  RetargetPoseResultT<S> out;
  out.pose = sample(transferred.motion, 0);
  out.mapping = inspect_mapping(*source.skeleton, *target, map);
  return out;
}
template <class S>
RetargetPoseResultT<S>
retarget_pose_constrained(const PoseT<S> &source, std::shared_ptr<const SkeletonT<S>> target,
                          const SkeletonMap &map, const ConstrainedRetargetOptions &o,
                          const std::vector<IKTargetT<S>> &extra, IKStateT<S> *state) {
  auto initial = retarget_pose(source, target, map, o.transfer);
  IKStateT<S> local;
  return solve_frame(source, initial.pose, map, o, extra, state ? *state : local);
}
template <class S>
ConstrainedRetargetResultT<S>
retarget_constrained(const SampledMotionT<S> &source, std::shared_ptr<const SkeletonT<S>> target,
                     const SkeletonMap &map, const ConstrainedRetargetOptions &o,
                     const ContactScheduleT<S> *contacts) {
  auto base = retarget(source, target, map, o.transfer);
  require_mapping(*source.skeleton, *target, map, o.chains);
  if (contacts) {
    validate(*contacts);
    if (!compatible(*target, *contacts->skeleton) ||
        std::abs(contacts->start - source.start) > 1e-9 ||
        std::abs(contacts->end - source.end()) > 1e-9)
      throw std::invalid_argument("Retarget contacts require target skeleton and source timeline");
  }
  auto settings = o;
  if (contacts)
    settings.solver.limits.insert(settings.solver.limits.end(), contacts->limits.begin(),
                                  contacts->limits.end());
  ConstrainedRetargetResultT<S> out;
  out.motion = base.motion;
  out.mapping = inspect_mapping(*source.skeleton, *target, map, o.chains);
  IKStateT<S> state;
  for (size_t f = 0; f < source.frames(); ++f) {
    double time = source.start + f * source.interval;
    auto pose = sample(base.motion, time);
    ContactTargetsT<S> active;
    if (contacts)
      active = contact_targets(pose, *contacts, time, settings.solver.position_tolerance,
                               settings.solver.orientation_tolerance);
    auto r = solve_frame(sample(source, time), pose, map, settings, active.effective, state);
    std::copy(r.pose.local.begin(), r.pose.local.end(), out.motion.frame(f).begin());
    out.reports.push_back({f, r.status, r.targets, r.position_residuals, r.orientation_residuals,
                           r.limit_residuals, r.translation_adjustment, active.conflicts});
  }
  validate(out.motion);
  if (contacts)
    out.contact_diagnostics = contact_diagnostics(out.motion, *contacts);
  return out;
}
template <class S>
RetargetContactsT<S> retarget_contacts(const ContactTrackT<S> &source,
                                       std::shared_ptr<const SkeletonT<S>> target,
                                       const SkeletonMap &map, const RetargetOptions &o) {
  validate(source);
  if (o.source_root < 0 || o.target_root < 0)
    throw std::invalid_argument("Contact transfer requires explicit motion roots");
  (void)retarget_pose(rest_pose(source.skeleton), target, map, o);
  auto sr = forward_kinematics(rest_pose(source.skeleton)),
       tr = forward_kinematics(rest_pose(target));
  const auto sq = forward_rotations(rest_pose(source.skeleton)),
             tq = forward_rotations(rest_pose(target));
  RetargetContactsT<S> out;
  out.contacts = source;
  out.contacts.skeleton = target;
  out.contacts.contacts.clear();
  out.contacts.observed_joints.emplace();
  for (std::size_t j = 0; j < map.target_to_source.size(); ++j) {
    const int from = map.target_to_source[j];
    if (from >= 0 && contact_joint_observed(source, from))
      out.contacts.observed_joints->insert(int(j));
  }
  out.contacts.detection_valid = false;
  Quat<S> a = o.world_alignment.cast<S>();
  for (size_t k = 0; k < source.contacts.size(); ++k) {
    const auto &c = source.contacts[k];
    auto it = std::find(map.target_to_source.begin(), map.target_to_source.end(), c.joint);
    if (it == map.target_to_source.end()) {
      out.unmapped.push_back(k);
      continue;
    }
    auto d = c;
    d.joint = int(it - map.target_to_source.begin());
    d.position = p(tr[o.target_root]) + S(o.root_scale) * (a * (c.position - p(sr[o.source_root])));
    if (c.orientation)
      d.orientation = normalized<S>(a * *c.orientation * sq[c.joint].conjugate() *
                                    a.conjugate() * tq[d.joint]);
    out.contacts.contacts.push_back(d);
  }
  validate(out.contacts);
  return out;
}
#define I(S)                                                                                       \
  template MappingReport inspect_mapping(const SkeletonT<S> &, const SkeletonT<S> &,               \
                                         const SkeletonMap &, const std::vector<RetargetChain> &); \
  template SkeletonMap map_chains(const SkeletonT<S> &, const SkeletonT<S> &,                      \
                                  const std::vector<RetargetChain> &, const SkeletonMap &);        \
  template double chain_scale(const SkeletonT<S> &, const SkeletonT<S> &,                          \
                              const std::vector<RetargetChain> &);                                 \
  template RetargetPoseResultT<S> retarget_pose(const PoseT<S> &,                                  \
                                                std::shared_ptr<const SkeletonT<S>>,               \
                                                const SkeletonMap &, const RetargetOptions &);     \
  template RetargetPoseResultT<S> retarget_pose_constrained(                                       \
      const PoseT<S> &, std::shared_ptr<const SkeletonT<S>>, const SkeletonMap &,                  \
      const ConstrainedRetargetOptions &, const std::vector<IKTargetT<S>> &, IKStateT<S> *);       \
  template ConstrainedRetargetResultT<S> retarget_constrained(                                     \
      const SampledMotionT<S> &, std::shared_ptr<const SkeletonT<S>>, const SkeletonMap &,         \
      const ConstrainedRetargetOptions &, const ContactScheduleT<S> *);                            \
  template RetargetContactsT<S> retarget_contacts(const ContactTrackT<S> &,                        \
                                                  std::shared_ptr<const SkeletonT<S>>,             \
                                                  const SkeletonMap &, const RetargetOptions &);
I(float) I(double)
#undef I
} // namespace anima
