// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "split_events.h"
#include <algorithm>
#include <anima/blending.h>
#include <anima/rigid.h>
#include <cmath>
namespace anima {
namespace {
template <class S> std::vector<S> normalized_weights(const std::vector<S> &w, size_t count) {
  if (count == 0 || w.size() != count)
    throw std::invalid_argument("Blend weight count mismatch");
  double total = 0;
  for (S v : w) {
    if (!std::isfinite(v) || v < 0)
      throw std::invalid_argument("Blend weights must be finite and nonnegative");
    total += double(v);
  }
  if (!std::isfinite(total) || total <= 0)
    throw std::invalid_argument("Blend weights have zero/invalid total");
  auto out = w;
  for (auto &v : out)
    v = S(double(v) / total);
  return out;
}
template <class S>
void masks_check(const std::vector<std::vector<S>> &masks, size_t inputs, size_t joints) {
  if (!masks.empty() && masks.size() != inputs)
    throw std::invalid_argument("Mask input count mismatch");
  for (const auto &m : masks) {
    if (!m.empty() && m.size() != joints)
      throw std::invalid_argument("Mask joint count mismatch");
    for (S w : m)
      if (!std::isfinite(w) || w < 0 || w > 1)
        throw std::invalid_argument("Mask must be in [0,1]");
  }
}
template <class S> void pose_layout(const PoseT<S> &a, const PoseT<S> &b) {
  validate(b);
  if (!compatible(*a.skeleton, *b.skeleton) || a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Blend pose layouts differ");
  for (const auto &p : a.morph_weights) {
    auto it = b.morph_weights.find(p.first);
    if (it == b.morph_weights.end() || it->second.size() != p.second.size())
      throw std::invalid_argument("Blend morph layouts differ");
  }
}
template <class S> void grid(const SampledMotionT<S> &a, const SampledMotionT<S> &b) {
  validate(b);
  if (!detail::aligned_sample_grids(a, b) || !compatible(*a.skeleton, *b.skeleton))
    throw std::invalid_argument("Blend requires aligned skeletons and grids");
  pose_layout(sample(a, a.start), sample(b, b.start));
}
void policy_check(TrackPolicy p, size_t n) {
  if (p.selection != TrackSelection::Drop && p.selection != TrackSelection::Source &&
      p.selection != TrackSelection::Merge)
    throw std::invalid_argument("Invalid track policy");
  if (p.selection == TrackSelection::Source && p.source >= n)
    throw std::out_of_range("Selected track index");
}
template <class S> PoseT<S> frame_pose(const SampledMotionT<S> &m, size_t f) {
  PoseT<S> p{m.skeleton, {m.frame(f).begin(), m.frame(f).end()}, {}};
  for (const auto &x : m.morph_weights)
    p.morph_weights[x.first] = {x.second.row(f).data(), x.second.row(f).data() + x.second.cols()};
  return p;
}
template <class S> void store_frame(SampledMotionT<S> &m, size_t f, const PoseT<S> &p) {
  std::copy(p.local.begin(), p.local.end(), m.frame(f).begin());
  for (const auto &x : p.morph_weights)
    for (size_t k = 0; k < x.second.size(); ++k)
      m.morph_weights[x.first](f, k) = x.second[k];
}
} // namespace
template <class S>
PoseT<S> weighted_blend(const std::vector<PoseT<S>> &poses, const std::vector<S> &weights,
                        const std::vector<std::vector<S>> &masks) {
  auto w = normalized_weights(weights, poses.size());
  validate(poses.front());
  for (const auto &p : poses)
    pose_layout(poses.front(), p);
  masks_check(masks, poses.size(), poses.front().local.size());
  auto out = poses.front();
  std::vector<S> joint_weights(poses.size());
  std::vector<Quat<S>> rotations(poses.size());
  for (size_t j = 0; j < out.local.size(); ++j) {
    S total = 0;
    for (size_t k = 0; k < poses.size(); ++k) {
      joint_weights[k] = w[k] * (masks.empty() || masks[k].empty() ? S(1) : masks[k][j]);
      total += joint_weights[k];
      rotations[k] = poses[k].local[j].rotation;
    }
    if (total <= 0)
      continue;
    auto &t = out.local[j];
    t.translation.setZero();
    t.scale.setZero();
    for (size_t k = 0; k < poses.size(); ++k) {
      const S f = joint_weights[k] / total;
      t.translation += f * poses[k].local[j].translation;
      t.scale += f * poses[k].local[j].scale;
    }
    t.rotation = average_rotations(rotations, joint_weights);
    auto it = out.morph_weights.find(int(j));
    if (it != out.morph_weights.end()) {
      std::fill(it->second.begin(), it->second.end(), S(0));
      for (size_t k = 0; k < poses.size(); ++k)
        for (size_t c = 0; c < it->second.size(); ++c)
          it->second[c] += joint_weights[k] / total * poses[k].morph_weights.at(int(j))[c];
    }
  }
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> weighted_blend(const std::vector<SampledMotionT<S>> &motions,
                                 const std::vector<S> &weights, TrackPolicy policy,
                                 const std::vector<std::vector<S>> &masks) {
  normalized_weights(weights, motions.size());
  validate(motions.front());
  policy_check(policy, motions.size());
  for (const auto &m : motions)
    grid(motions.front(), m);
  auto out = motions.front();
  std::vector<PoseT<S>> poses(motions.size());
  for (size_t f = 0; f < out.frames(); ++f) {
    for (size_t k = 0; k < motions.size(); ++k)
      poses[k] = frame_pose(motions[k], f);
    store_frame(out, f, weighted_blend(poses, weights, masks));
  }
  std::vector<detail::EventInput<S>> tracks;
  if (policy.selection == TrackSelection::Source)
    tracks.push_back({motions[policy.source]});
  else if (policy.selection == TrackSelection::Merge)
    for (const auto &m : motions)
      tracks.push_back({m});
  detail::set_event_tracks(out, tracks, true);
  validate(out);
  return out;
}
template <class S>
PoseT<S> additive_blend(const PoseT<S> &base, const PoseT<S> &source, const PoseT<S> &reference,
                        S strength, const std::vector<S> &mask) {
  validate(base);
  pose_layout(base, source);
  pose_layout(base, reference);
  masks_check(std::vector<std::vector<S>>{mask}, 1, base.local.size());
  if (!std::isfinite(strength))
    throw std::invalid_argument("Nonfinite additive strength");
  auto out = base;
  for (size_t j = 0; j < base.local.size(); ++j) {
    S w = strength * (mask.empty() ? S(1) : mask[j]);
    auto &t = out.local[j];
    t.translation += w * (source.local[j].translation - reference.local[j].translation);
    t.scale += w * (source.local[j].scale - reference.local[j].scale);
    Vec3<S> delta =
        w * rotation_log<S>(reference.local[j].rotation.conjugate() * source.local[j].rotation);
    t.rotation = normalized<S>(t.rotation * rotation_exp(delta));
  }
  for (auto &p : out.morph_weights) {
    S w = strength * (mask.empty() ? S(1) : mask[p.first]);
    for (size_t k = 0; k < p.second.size(); ++k)
      p.second[k] +=
          w * (source.morph_weights.at(p.first)[k] - reference.morph_weights.at(p.first)[k]);
  }
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> additive_blend(const SampledMotionT<S> &base, const SampledMotionT<S> &source,
                                 const PoseT<S> &reference, S strength, EventPolicy events,
                                 const std::vector<S> &mask) {
  validate(base);
  grid(base, source);
  auto out = blend(base, source, S(0), events);
  for (size_t f = 0; f < out.frames(); ++f)
    store_frame(
        out, f,
        additive_blend(frame_pose(base, f), frame_pose(source, f), reference, strength, mask));
  return out;
}
template <class S>
PoseT<S> layered_blend(const PoseT<S> &base, const std::vector<PoseLayerT<S>> &layers) {
  validate(base);
  auto out = base;
  for (const auto &layer : layers) {
    if (layer.mode == LayerMode::Override) {
      if (layer.reference)
        throw std::invalid_argument("Override layer does not use a reference pose");
      out = blend(out, layer.pose, layer.weight, layer.mask);
    } else if (layer.mode == LayerMode::Additive) {
      if (!layer.reference)
        throw std::invalid_argument("Additive layer requires a reference pose");
      out = additive_blend(out, layer.pose, *layer.reference, layer.weight, layer.mask);
    } else
      throw std::invalid_argument("Invalid layer mode");
  }
  return out;
}
double transition_weight(double time, double duration, TransitionCurve curve) {
  if (!std::isfinite(time) || !std::isfinite(duration) || duration <= 0)
    throw std::invalid_argument("Invalid transition time/duration");
  double u = std::clamp(time / duration, 0., 1.);
  switch (curve) {
  case TransitionCurve::Linear:
    return u;
  case TransitionCurve::Smoothstep:
    return u * u * (3 - 2 * u);
  case TransitionCurve::Smootherstep:
    return u * u * u * (10 + u * (-15 + 6 * u));
  default:
    throw std::invalid_argument("Invalid transition curve");
  }
}
template <class S>
SampledMotionT<S> crossfade(const SampledMotionT<S> &a, const SampledMotionT<S> &b,
                            EventPolicy policy, TransitionCurve curve) {
  validate(a);
  grid(a, b);
  (void)transition_weight(0, 1, curve);
  auto out = blend(a, b, S(0), policy);
  for (size_t f = 0; f < out.frames(); ++f) {
    S w = a.frames() == 1 ? S(1) : S(transition_weight(f * a.interval, a.duration(), curve));
    store_frame(out, f, blend(frame_pose(a, f), frame_pose(b, f), w));
  }
  return out;
}
template <class S>
RootMotionT<S> blend_root_motion(const std::vector<RootMotionT<S>> &tracks,
                                 const std::vector<S> &weights) {
  auto w = normalized_weights(weights, tracks.size());
  const auto &first = tracks.front();
  if (first.transforms.empty() || first.joint < 0 || !std::isfinite(first.start) ||
      !std::isfinite(first.interval) || first.interval <= 0)
    throw std::invalid_argument("Invalid root track");
  for (const auto &t : tracks) {
    if (t.joint != first.joint || t.all_roots != first.all_roots ||
        t.transforms.size() != first.transforms.size() || !std::isfinite(t.start) ||
        !std::isfinite(t.interval) || t.interval <= 0 || std::abs(t.start - first.start) > 1e-9 ||
        std::abs(t.interval - first.interval) > 1e-9)
      throw std::invalid_argument("Root tracks must share joint and grid");
    for (const auto &x : t.transforms)
      (void)inverse_rigid(x);
  }
  auto out = first;
  std::vector<Quat<S>> q(tracks.size());
  for (size_t f = 0; f < out.transforms.size(); ++f) {
    auto &x = out.transforms[f];
    x.translation.setZero();
    for (size_t k = 0; k < tracks.size(); ++k) {
      x.translation += w[k] * tracks[k].transforms[f].translation;
      q[k] = tracks[k].transforms[f].rotation;
    }
    x.rotation = average_rotations(q, w);
    (void)inverse_rigid(x);
  }
  return out;
}
template <class S>
ConstraintBlendT<S> combine_constraints(const std::vector<ConstraintSetT<S>> &inputs,
                                        TrackPolicy policy, double ptol, double atol) {
  if (inputs.empty() || !std::isfinite(ptol) || !std::isfinite(atol) || ptol < 0 || atol < 0)
    throw std::invalid_argument("Invalid constraint blend inputs");
  policy_check(policy, inputs.size());
  for (const auto &c : inputs) {
    validate(c);
    if (!compatible(*c.skeleton, *inputs.front().skeleton) ||
        std::abs(c.start - inputs.front().start) > 1e-9 ||
        std::abs(c.end - inputs.front().end) > 1e-9)
      throw std::invalid_argument("Constraint blend timelines/skeletons differ");
  }
  ConstraintBlendT<S> out;
  out.constraints = inputs.front();
  out.constraints.targets.clear();
  out.constraints.limits.clear();
  if (policy.selection == TrackSelection::Source) {
    out.constraints = inputs[policy.source];
    return out;
  }
  if (policy.selection == TrackSelection::Drop)
    return out;
  for (const auto &c : inputs) {
    out.constraints.targets.insert(out.constraints.targets.end(), c.targets.begin(),
                                   c.targets.end());
    for (const auto &l : c.limits) {
      auto it = std::find_if(out.constraints.limits.begin(), out.constraints.limits.end(),
                             [&](const JointLimit &a) { return a.joint == l.joint; });
      if (it == out.constraints.limits.end())
        out.constraints.limits.push_back(l);
      else {
        if (!it->axis.isApprox(l.axis, 1e-8))
          throw std::invalid_argument("Merged joint-limit axes differ");
        it->max_swing = std::min(it->max_swing, l.max_swing);
        it->min_twist = std::max(it->min_twist, l.min_twist);
        it->max_twist = std::min(it->max_twist, l.max_twist);
        if (it->min_twist > it->max_twist)
          throw std::invalid_argument("Merged joint limits have an empty intersection");
      }
    }
  }
  const auto &t = out.constraints.targets;
  for (size_t i = 0; i < t.size(); ++i)
    for (size_t j = i + 1; j < t.size(); ++j) {
      double a = std::max(t[i].begin, t[j].begin), b = std::min(t[i].end, t[j].end);
      if (a > b || t[i].target.joint != t[j].target.joint)
        continue;
      double p = 0, r = 0;
      if (t[i].target.position && t[j].target.position)
        p = (*t[i].target.position - *t[j].target.position).norm();
      if (t[i].target.orientation && t[j].target.orientation)
        r = angular_distance(*t[i].target.orientation, *t[j].target.orientation);
      if (p > ptol || r > atol)
        out.conflicts.push_back({i, j, t[i].target.joint, a, b, p, r});
    }
  validate(out.constraints);
  return out;
}
template <class S>
PhaseAlignmentT<S> synchronize_phase(const std::vector<SampledMotionT<S>> &clips, size_t reference,
                                     const std::vector<std::string> &markers, double fps) {
  if (clips.empty() || reference >= clips.size())
    throw std::invalid_argument("Invalid phase reference");
  for (const auto &m : clips)
    validate(m);
  const auto &r = clips[reference];
  PhaseAlignmentT<S> out;
  for (const auto &m : clips) {
    auto map = align_events(m.events, m.start, m.end(), r.events, r.start, r.end(), markers);
    out.motions.push_back(time_warp(m, map, fps));
    out.mappings.push_back(std::move(map));
  }
  return out;
}
#define I(S)                                                                                       \
  template PoseT<S> weighted_blend(const std::vector<PoseT<S>> &, const std::vector<S> &,          \
                                   const std::vector<std::vector<S>> &);                           \
  template SampledMotionT<S> weighted_blend(const std::vector<SampledMotionT<S>> &,                \
                                            const std::vector<S> &, TrackPolicy,                   \
                                            const std::vector<std::vector<S>> &);                  \
  template PoseT<S> additive_blend(const PoseT<S> &, const PoseT<S> &, const PoseT<S> &, S,        \
                                   const std::vector<S> &);                                        \
  template SampledMotionT<S> additive_blend(const SampledMotionT<S> &, const SampledMotionT<S> &,  \
                                            const PoseT<S> &, S, EventPolicy,                      \
                                            const std::vector<S> &);                               \
  template PoseT<S> layered_blend(const PoseT<S> &, const std::vector<PoseLayerT<S>> &);           \
  template SampledMotionT<S> crossfade(const SampledMotionT<S> &, const SampledMotionT<S> &,       \
                                       EventPolicy, TransitionCurve);                              \
  template RootMotionT<S> blend_root_motion(const std::vector<RootMotionT<S>> &,                   \
                                            const std::vector<S> &);                               \
  template ConstraintBlendT<S> combine_constraints(const std::vector<ConstraintSetT<S>> &,         \
                                                   TrackPolicy, double, double);                   \
  template PhaseAlignmentT<S> synchronize_phase(const std::vector<SampledMotionT<S>> &, size_t,    \
                                                const std::vector<std::string> &, double);
I(float) I(double)
#undef I
} // namespace anima
