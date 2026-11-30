// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "root_motion_detail.h"
#include "transition_root_delta.h"
#include <Eigen/QR>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/runtime.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
namespace anima {
namespace {
void step_valid(double dt) {
  if (!std::isfinite(dt) || dt < 0)
    throw std::invalid_argument("Runtime dt must be finite and nonnegative");
}
template <class S> TransformT<S> power(TransformT<S> t, std::int64_t n) {
  if (n < 0) {
    t = inverse_rigid(t);
    n = -n;
  }
  TransformT<S> out;
  while (n) {
    if (n & 1)
      out = compose_rigid(out, t);
    t = compose_rigid(t, t);
    n >>= 1;
  }
  return out;
}
std::int64_t cycle(double x) {
  if (!std::isfinite(x) || std::abs(x) > 9e15)
    throw std::overflow_error("Playback cycle range exceeded");
  return std::int64_t(std::floor(x));
}
template <class S, class Sampler>
TransformT<S> root_at(double start, double d, const Sampler &sample_pose, double clock,
                      const PlaybackOptions &o) {
  const auto initial = sample_pose(start, Boundary::Clamp);
  const auto reference =
      o.root_extraction.reference == RootReference::Absolute
          ? TransformT<S>{}
          : detail::root_component(o.root_extraction.reference == RootReference::Initial
                                       ? initial
                                       : rest_pose(initial.skeleton),
                                   o.root, o.root_extraction);
  auto placement = [&](double time) {
    auto pose = sample_pose(time, Boundary::Clamp);
    return compose_rigid(detail::root_component(pose, o.root, o.root_extraction),
                         inverse_rigid(reference));
  };
  if (!o.loop || d == 0)
    return placement(start + std::clamp(clock, 0., d));
  auto k = cycle(clock / d);
  double local = clock - double(k) * d;
  const auto a = placement(start), b = placement(start + d);
  return compose_rigid(power(compose_rigid(b, inverse_rigid(a)), k), placement(start + local));
}
std::vector<DispatchedEvent> dispatch(const std::vector<Event> &events, double old, double now,
                                      double start, double duration,
                                      const PlaybackOptions &options) {
  std::vector<DispatchedEvent> out;
  if (old == now)
    return out;
  for (std::size_t i = 0; i < events.size(); ++i)
    for (int end = 0; end < (events[i].begin == events[i].end ? 1 : 2); ++end) {
      const double phase = (end ? events[i].end : events[i].begin) - start;
      const double tolerance =
          4 * std::numeric_limits<double>::epsilon() *
          std::max({1., std::abs(old), std::abs(now), std::abs(start), std::abs(phase)});
      const auto lo = options.loop && duration > 0
                          ? cycle((std::min(old, now) - phase - tolerance) / duration)
                          : 0;
      const auto hi = options.loop && duration > 0
                          ? cycle((std::max(old, now) - phase + tolerance) / duration) + 1
                          : 0;
      if (double(hi - lo) > double(options.max_event_crossings) + 2)
        throw std::length_error("Playback event crossing budget exceeded");
      for (auto k = lo; k <= hi; ++k) {
        const double t = phase + k * duration;
        if ((now > old && t > old + tolerance && t <= now + tolerance) ||
            (now < old && t >= now - tolerance && t < old - tolerance)) {
          if (out.size() >= options.max_event_crossings)
            throw std::length_error("Playback event crossing budget exceeded");
          out.push_back({i,
                         events[i].name,
                         end ? EventBoundary::End : EventBoundary::Begin,
                         t,
                         k,
                         now < old,
                         (t - old) / options.speed,
                         {}});
        }
      }
    }
  std::stable_sort(out.begin(), out.end(), [now, old](const auto &a, const auto &b) {
    return now > old ? a.playback_time < b.playback_time : a.playback_time > b.playback_time;
  });
  return out;
}
template <class S>
void frame_compatible(const ControllerFrameT<S> &a, const ControllerFrameT<S> &b) {
  if (a.root_owner != b.root_owner || !compatible(*a.pose.skeleton, *b.pose.skeleton))
    throw std::invalid_argument("Controller frame ownership/skeleton mismatch");
}
template <class S>
std::vector<DispatchedEvent> select_events(const std::vector<ControllerFrameT<S>> &children,
                                           TrackPolicy policy) {
  if (policy.selection == TrackSelection::Drop)
    return {};
  if (policy.selection == TrackSelection::Source) {
    if (policy.source >= children.size())
      throw std::out_of_range("Event source");
    return children[policy.source].events;
  }
  if (policy.selection != TrackSelection::Merge)
    throw std::invalid_argument("Invalid event policy");
  std::vector<DispatchedEvent> out;
  for (const auto &c : children)
    out.insert(out.end(), c.events.begin(), c.events.end());
  std::stable_sort(out.begin(), out.end(),
                   [](const auto &a, const auto &b) { return a.step_time < b.step_time; });
  return out;
}
} // namespace
template <class S> PoseT<S> place_pose(const PoseT<S> &pose, const TransformT<S> &placement) {
  validate(pose);
  inverse_rigid(placement);
  PoseT<S> out = pose;
  for (std::size_t j = 0; j < out.local.size(); ++j)
    if (out.skeleton->joints()[j].parent < 0) {
      out.local[j].translation =
          placement.rotation * out.local[j].translation + placement.translation;
      out.local[j].rotation = normalized(placement.rotation * out.local[j].rotation);
    }
  return out;
}
template <class S, class Sampler>
ControllerFrameT<S> player_frame(double start, double duration, const std::vector<Event> &events,
                                 const Sampler &sample_pose, PlaybackStateT<S> &state, double dt,
                                 const PlaybackOptions &o) {
  step_valid(dt);
  if (!std::isfinite(o.speed) || !std::isfinite(state.clock) || o.max_event_crossings == 0)
    throw std::invalid_argument("Invalid playback options/state");
  const double old = state.initialized ? state.clock : 0;
  double next = old + dt * o.speed;
  if (!std::isfinite(next))
    throw std::overflow_error("Playback time overflow");
  if (!o.loop)
    next = std::clamp(next, 0., duration);
  ControllerFrameT<S> out;
  out.events = dispatch(events, old, next, start, duration, o);
  out.pose = sample_pose(start + next, o.loop ? Boundary::Loop : Boundary::Clamp);
  TransformT<S> root;
  if (o.extract_root) {
    const auto before = root_at<S>(start, duration, sample_pose, old, o);
    root = root_at<S>(start, duration, sample_pose, next, o);
    out.root_delta = compose_rigid(inverse_rigid(before), root);
    out.root_owner = RootOwnership::Separate;
    auto local_options = o;
    local_options.loop = false;
    double phase = next;
    if (o.loop && duration > 0) {
      phase = std::fmod(next, duration);
      if (phase < 0)
        phase += duration;
    }
    out.pose = place_pose(
        out.pose, inverse_rigid(root_at<S>(start, duration, sample_pose, phase, local_options)));
  }
  state.clock = next;
  state.initialized = true;
  state.accumulated_root = root;
  return out;
}
template <class S>
ControllerFrameT<S> update_player(const SampledMotionT<S> &m, PlaybackStateT<S> &state, double dt,
                                  const PlaybackOptions &o) {
  validate(m);
  return player_frame<S>(
      m.start, m.duration(), m.events, [&](double t, Boundary b) { return sample(m, t, b); }, state,
      dt, o);
}
template <class S>
ControllerFrameT<S> update_player(const CompressedMotionT<S> &m, PlaybackStateT<S> &state,
                                  double dt, const PlaybackOptions &o) {
  return player_frame<S>(
      m.start(), m.duration(), m.events(), [&](double t, Boundary b) { return sample(m, t, b); },
      state, dt, o);
}
template <class S>
ControllerFrameT<S> update_state_machine(const StateMachineT<S> &machine,
                                         StateMachineStateT<S> &state, const RuntimeInput &input,
                                         double dt) {
  step_valid(dt);
  if (machine.states.empty() || machine.initial >= machine.states.size())
    throw std::invalid_argument("Invalid state machine");
  const auto &base = machine.states.front();
  auto skeleton = [](const AnimationStateT<S> &s) {
    if (s.compressed_motion) {
      if (s.motion.skeleton || !s.motion.local.empty())
        throw std::invalid_argument("A state must select one motion representation");
      return s.compressed_motion->skeleton();
    }
    validate(s.motion);
    return s.motion.skeleton;
  };
  const auto base_skeleton = skeleton(base);
  std::set<std::string> names;
  for (const auto &s : machine.states) {
    const auto rig = skeleton(s);
    if (s.name.empty() || !names.insert(s.name).second || !compatible(*base_skeleton, *rig) ||
        base.playback.extract_root != s.playback.extract_root ||
        (base.playback.extract_root &&
         (base.playback.root != s.playback.root ||
          !detail::same_root_options(base.playback.root_extraction, s.playback.root_extraction))))
      throw std::invalid_argument("Incompatible animation states");
  }
  for (const auto &t : machine.transitions)
    if (t.from >= machine.states.size() || t.to >= machine.states.size() || !t.condition ||
        !std::isfinite(t.minimum_time) || t.minimum_time < 0 || !std::isfinite(t.blend_duration) ||
        t.blend_duration < 0 ||
        (t.events != EventPolicy::First && t.events != EventPolicy::Second &&
         t.events != EventPolicy::Merge && t.events != EventPolicy::Drop) ||
        (t.root != TransitionRoot::Source && t.root != TransitionRoot::Destination &&
         t.root != TransitionRoot::Blend))
      throw std::invalid_argument("Invalid state transition");
  auto next = state;
  if (!next.initialized) {
    next.active = machine.initial;
    next.initialized = true;
  }
  if (next.active >= machine.states.size())
    throw std::invalid_argument("Invalid active state");
  if (next.output)
    for (const auto &t : machine.transitions)
      if (t.from == next.active && next.age >= t.minimum_time && t.condition(input)) {
        const bool interrupted =
            bool(next.blend_source) && next.blend_elapsed < next.blend_duration;
        next.source_state = next.active;
        next.source_player = next.player;
        next.live_source_pose = t.advance_source && !interrupted;
        next.transition_events = t.events;
        next.transition_root = t.root;
        next.active = t.to;
        next.age = 0;
        next.player.reset();
        next.blend_source = next.output;
        next.blend_elapsed = 0;
        next.blend_duration = t.blend_duration;
        break;
      }
  auto advance = [&](std::size_t index, PlaybackStateT<S> &player, double seconds) {
    const auto &s = machine.states.at(index);
    auto frame = s.compressed_motion
                     ? update_player(*s.compressed_motion, player, seconds, s.playback)
                     : update_player(s.motion, player, seconds, s.playback);
    for (auto &e : frame.events)
      e.source_state = index;
    return frame;
  };
  const double span =
      next.blend_source ? std::min(dt, std::max(0., next.blend_duration - next.blend_elapsed)) : 0.;
  const bool outgoing =
      next.source_state && next.blend_source && next.blend_elapsed < next.blend_duration &&
      (next.live_source_pose || next.transition_root != TransitionRoot::Destination ||
       next.transition_events != EventPolicy::Second);
  auto out = advance(next.active, next.player, outgoing ? span : dt);
  if (outgoing) {
    const auto src = advance(*next.source_state, next.source_player, span);
    if (next.live_source_pose)
      next.blend_source = src.pose;
    if (next.transition_events == EventPolicy::First || next.transition_events == EventPolicy::Drop)
      out.events.clear();
    if (next.transition_events == EventPolicy::First ||
        next.transition_events == EventPolicy::Merge) {
      out.events.insert(out.events.end(), src.events.begin(), src.events.end());
      std::stable_sort(out.events.begin(), out.events.end(),
                       [](const auto &a, const auto &b) { return a.step_time < b.step_time; });
    }
    if (next.transition_root == TransitionRoot::Source)
      out.root_delta = src.root_delta;
    if (next.transition_root == TransitionRoot::Blend)
      out.root_delta = detail::transition_root_delta(src.root_delta, out.root_delta,
                                                     next.blend_elapsed, span, next.blend_duration);
    if (span < dt) {
      auto tail = advance(next.active, next.player, dt - span);
      out.root_delta = compose_rigid(out.root_delta, tail.root_delta);
      out.pose = std::move(tail.pose);
      for (auto &event : tail.events) {
        event.step_time += span;
        out.events.push_back(std::move(event));
      }
    }
  }
  next.age += dt;
  if (out.events.size() > machine.max_events_per_update)
    throw std::length_error("State machine event budget exceeded");
  next.blend_elapsed += dt;
  if (next.blend_source && next.blend_elapsed < next.blend_duration)
    out.pose = blend(*next.blend_source, out.pose,
                     S(transition_weight(next.blend_elapsed, next.blend_duration)));
  else {
    next.blend_source.reset();
    next.source_state.reset();
  }
  next.output = out.pose;
  state = std::move(next);
  return out;
}
template <class S>
ControllerFrameT<S> update_blend_tree(const BlendTreeT<S> &tree, BlendTreeStateT<S> &state,
                                      const RuntimeInput &input, double dt) {
  step_valid(dt);
  if (tree.nodes.empty() || tree.root >= tree.nodes.size())
    throw std::invalid_argument("Invalid blend tree");
  auto next = state;
  if (next.players.empty())
    next.players.resize(tree.nodes.size());
  if (next.players.size() != tree.nodes.size())
    throw std::invalid_argument("Blend state layout changed; reset required");
  std::vector<int> marks(tree.nodes.size(), 0);
  std::vector<ControllerFrameT<S>> result(tree.nodes.size());
  std::optional<PlaybackOptions> root_settings;
  std::function<void(std::size_t)> evaluate = [&](std::size_t index) {
    if (index >= tree.nodes.size())
      throw std::out_of_range("Blend child");
    if (marks[index] == 1)
      throw std::invalid_argument("Cyclic blend tree");
    if (marks[index] == 2)
      return;
    marks[index] = 1;
    const auto &n = tree.nodes[index];
    if (n.kind == BlendNodeKind::Clip || n.kind == BlendNodeKind::CompressedClip) {
      const bool packed = n.kind == BlendNodeKind::CompressedClip;
      if (n.clip >= (packed ? tree.compressed_clips.size() : tree.clips.size()) ||
          !n.children.empty())
        throw std::invalid_argument("Invalid clip node");
      if (n.playback.extract_root) {
        if (root_settings && (root_settings->root != n.playback.root ||
                              !detail::same_root_options(root_settings->root_extraction,
                                                         n.playback.root_extraction)))
          throw std::invalid_argument("Blend leaves must share root extraction settings");
        root_settings = n.playback;
      }
      result[index] =
          packed ? update_player(tree.compressed_clips[n.clip], next.players[index], dt, n.playback)
                 : update_player(tree.clips[n.clip], next.players[index], dt, n.playback);
    } else {
      if (n.children.empty())
        throw std::invalid_argument("Empty blend node");
      std::vector<ControllerFrameT<S>> children;
      for (auto child : n.children) {
        evaluate(child);
        children.push_back(result[child]);
      }
      for (const auto &c : children)
        frame_compatible(children[0], c);
      std::vector<S> weights =
          n.weights.empty() ? std::vector<S>(children.size(), S(1)) : n.weights;
      if (weights.size() != children.size() ||
          (!n.weight_parameters.empty() && n.weight_parameters.size() != weights.size()) ||
          (!n.masks.empty() && n.masks.size() != children.size()))
        throw std::invalid_argument("Blend node weight/mask count mismatch");
      for (std::size_t j = 0; j < weights.size(); ++j) {
        if (!n.weight_parameters.empty() && !n.weight_parameters[j].empty()) {
          auto p = input.parameters.find(n.weight_parameters[j]);
          if (p == input.parameters.end())
            throw std::invalid_argument("Missing blend parameter");
          weights[j] = S(p->second);
        }
        if (!std::isfinite(weights[j]) || weights[j] < 0)
          throw std::invalid_argument("Invalid blend weight");
      }
      auto &out = result[index];
      out = children[0];
      out.events = select_events(children, n.events);
      if (n.kind == BlendNodeKind::Weighted) {
        std::vector<PoseT<S>> poses;
        for (const auto &c : children)
          poses.push_back(c.pose);
        out.pose = weighted_blend(poses, weights, n.masks);
        S sum = std::accumulate(weights.begin(), weights.end(), S(0));
        if (sum <= 0)
          throw std::invalid_argument("Zero blend weight");
        std::vector<Quat<S>> rotations;
        out.root_delta.translation.setZero();
        for (std::size_t j = 0; j < children.size(); ++j) {
          out.root_delta.translation += weights[j] / sum * children[j].root_delta.translation;
          rotations.push_back(children[j].root_delta.rotation);
        }
        out.root_delta.rotation = average_rotations(rotations, weights);
      } else if (n.kind == BlendNodeKind::Additive) {
        if (children.size() != 2 || !n.reference)
          throw std::invalid_argument("Additive node needs two children and reference");
        out.pose = additive_blend(children[0].pose, children[1].pose, *n.reference, weights[1],
                                  n.masks.empty() ? std::vector<S>{} : n.masks[1]);
      } else if (n.kind == BlendNodeKind::Layers) {
        std::vector<PoseLayerT<S>> layers;
        for (std::size_t j = 1; j < children.size(); ++j)
          layers.push_back({children[j].pose,
                            LayerMode::Override,
                            weights[j],
                            n.masks.empty() ? std::vector<S>{} : n.masks[j],
                            {}});
        out.pose = layered_blend(children[0].pose, layers);
      } else
        throw std::invalid_argument("Unknown blend node kind");
    }
    marks[index] = 2;
  };
  evaluate(tree.root);
  state = std::move(next);
  return result[tree.root];
}
template <class S>
std::vector<ControllerFrameT<S>> replay(const StateMachineT<S> &machine,
                                        const std::vector<RecordedInput> &inputs,
                                        StateMachineStateT<S> &state) {
  state.reset();
  std::vector<ControllerFrameT<S>> out;
  out.reserve(inputs.size());
  for (const auto &i : inputs)
    out.push_back(update_state_machine(machine, state, i.input, i.dt));
  return out;
}
template <class S> void update_spring(SpringT<S> &state, const Vec3<S> &target, S w, double dt) {
  step_valid(dt);
  if (!std::isfinite(w) || w <= 0 || !state.position.allFinite() || !state.velocity.allFinite() ||
      !target.allFinite())
    throw std::invalid_argument("Invalid spring");
  const Vec3<S> error = state.position - target, j = state.velocity + w * error;
  const S decay = std::exp(-w * S(dt));
  state.position = target + (error + j * S(dt)) * decay;
  state.velocity = (state.velocity - w * j * S(dt)) * decay;
  if (!state.position.allFinite() || !state.velocity.allFinite())
    throw std::overflow_error("Spring overflow");
}
template <class S>
void update_spring(RotationSpringT<S> &state, const Quat<S> &target, S w, double dt) {
  const Quat<S> q = normalized(target), current = normalized(state.rotation);
  SpringT<S> tangent;
  tangent.position = rotation_log(current * q.conjugate());
  tangent.velocity = state.velocity;
  update_spring(tangent, Vec3<S>::Zero().eval(), w, dt);
  state.rotation = normalized(rotation_exp(tangent.position) * q);
  state.velocity = tangent.velocity;
}
template <class S>
PoseT<S> aim(const PoseT<S> &pose, int joint, const Vec3<S> &target, const Vec3<S> &axis, S weight,
             S max_angle) {
  validate(pose);
  if (joint < 0 || joint >= int(pose.local.size()) || !target.allFinite() || !axis.allFinite() ||
      axis.norm() < S(1e-8) || !std::isfinite(weight) || weight < 0 || weight > 1 ||
      !std::isfinite(max_angle) || max_angle < 0)
    throw std::invalid_argument("Invalid aim target/options");
  auto out = pose;
  const auto global = forward_kinematics(pose);
  const Vec3<S> direction = target - global[joint].template block<3, 1>(0, 3);
  if (direction.norm() < S(1e-8))
    return out;
  const int parent = pose.skeleton->joints()[joint].parent;
  Mat3<S> parent_linear = Mat3<S>::Identity();
  if (parent >= 0)
    parent_linear = global[parent].template block<3, 3>(0, 0);
  Vec3<S> desired_direction = parent_linear.completeOrthogonalDecomposition().solve(direction);
  if ((parent_linear * desired_direction - direction).norm() >
      S(1e-5) * std::max(S(1), direction.norm()))
    throw std::domain_error("Aim direction is outside the scaled parent transform range");
  const Quat<S> old = pose.local[joint].rotation;
  const Vec3<S> scaled_axis = pose.local[joint].scale.cwiseProduct(axis);
  if (scaled_axis.norm() < S(1e-8) || desired_direction.norm() < S(1e-8))
    throw std::domain_error("Aim axis collapsed by scale");
  const Quat<S> delta = Quat<S>::FromTwoVectors(old * scaled_axis, desired_direction);
  Vec3<S> log = rotation_log(delta);
  const S angle = log.norm();
  if (angle > max_angle && angle > 0)
    log *= max_angle / angle;
  out.local[joint].rotation = normalized(rotation_exp(Vec3<S>(weight * log)) * old);
  return out;
}
template <class S>
PoseT<S> look_at(const PoseT<S> &pose, int joint, const Vec3<S> &target, S weight) {
  return aim(pose, joint, target, Vec3<S>(Vec3<S>::UnitZ()), weight, S(3.141592653589793));
}
template <class S>
IKResultT<S> reach(const PoseT<S> &pose, const std::vector<IKTargetT<S>> &targets,
                   IKStateT<S> &state, const IKOptions &options) {
  return solve_ik(pose, targets, state, options);
}
template <class S>
PathSampleT<S> follow_path(const std::vector<Vec3<S>> &path, PathFollowerState &state, double speed,
                           double dt, bool loop) {
  step_valid(dt);
  if (path.size() < 2 || !std::isfinite(speed) || !std::isfinite(state.distance))
    throw std::invalid_argument("Invalid path follower");
  std::vector<double> lengths;
  double total = 0;
  const std::size_t segments = path.size() - 1 + (loop ? 1 : 0);
  for (std::size_t i = 0; i < path.size(); ++i)
    if (!path[i].allFinite())
      throw std::invalid_argument("Nonfinite path");
  for (std::size_t i = 0; i < segments; ++i) {
    const double l = (path[(i + 1) % path.size()] - path[i]).norm();
    lengths.push_back(l);
    total += l;
  }
  if (total < 1e-10 || !std::isfinite(total))
    throw std::invalid_argument("Collapsed/overflowed path");
  double distance = state.distance + speed * dt;
  if (!std::isfinite(distance))
    throw std::overflow_error("Path distance overflow");
  if (loop) {
    distance = std::fmod(distance, total);
    if (distance < 0)
      distance += total;
  } else
    distance = std::clamp(distance, 0., total);
  double along = 0;
  PathSampleT<S> out;
  out.distance = distance;
  out.length = total;
  for (std::size_t i = 0; i < segments; ++i) {
    const double l = lengths[i];
    if (l < 1e-10)
      continue;
    if (distance <= along + l || i + 1 == segments) {
      out.direction = (path[(i + 1) % path.size()] - path[i]) / S(l);
      out.position = path[i] + S(distance - along) * out.direction;
      state.distance = distance;
      return out;
    }
    along += l;
  }
  throw std::logic_error("Path sampling failed");
}
template ControllerFrameT<float> update_player(const CompressedMotionT<float> &,
                                               PlaybackStateT<float> &, double,
                                               const PlaybackOptions &);
template ControllerFrameT<double> update_player(const CompressedMotionT<double> &,
                                                PlaybackStateT<double> &, double,
                                                const PlaybackOptions &);
#define I(S)                                                                                       \
  template PoseT<S> place_pose(const PoseT<S> &, const TransformT<S> &);                           \
  template ControllerFrameT<S> update_player(const SampledMotionT<S> &, PlaybackStateT<S> &,       \
                                             double, const PlaybackOptions &);                     \
  template ControllerFrameT<S> update_state_machine(                                               \
      const StateMachineT<S> &, StateMachineStateT<S> &, const RuntimeInput &, double);            \
  template ControllerFrameT<S> update_blend_tree(const BlendTreeT<S> &, BlendTreeStateT<S> &,      \
                                                 const RuntimeInput &, double);                    \
  template std::vector<ControllerFrameT<S>> replay(                                                \
      const StateMachineT<S> &, const std::vector<RecordedInput> &, StateMachineStateT<S> &);      \
  template void update_spring(SpringT<S> &, const Vec3<S> &, S, double);                           \
  template void update_spring(RotationSpringT<S> &, const Quat<S> &, S, double);                   \
  template PoseT<S> aim(const PoseT<S> &, int, const Vec3<S> &, const Vec3<S> &, S, S);            \
  template PoseT<S> look_at(const PoseT<S> &, int, const Vec3<S> &, S);                            \
  template IKResultT<S> reach(const PoseT<S> &, const std::vector<IKTargetT<S>> &, IKStateT<S> &,  \
                              const IKOptions &);                                                  \
  template PathSampleT<S> follow_path(const std::vector<Vec3<S>> &, PathFollowerState &, double,   \
                                      double, bool);
I(float) I(double)
#undef I
} // namespace anima
