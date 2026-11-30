// SPDX-License-Identifier: MPL-2.0
#include "compression_internal.h"
#include "root_motion_detail.h"
#include "transition_root_delta.h"
#include <algorithm>
#include <anima/animation_parameters.h>
#include <anima/prepared_runtime.h>
#include <anima/rotations.h>
#include <cmath>
#include <numeric>
#include <set>
#include <variant>
namespace anima {
namespace detail {
template <class S> struct PreparedSampleLocation {
  std::size_t first = 0, second = 0;
  S weight = 0;
  bool operator==(const PreparedSampleLocation &other) const {
    return first == other.first && second == other.second && weight == other.weight;
  }
};
template <class S> struct PreparedClip {
  std::variant<SampledMotionT<S>, CompressedMotionT<S>> asset;
  double start = 0, duration = 0;
  const std::vector<Event> &events() const {
    if (const auto *m = std::get_if<SampledMotionT<S>>(&asset))
      return m->events;
    return std::get<CompressedMotionT<S>>(asset).events();
  }
  void sample_into(double time, PoseT<S> &out, Boundary boundary = Boundary::Clamp) const {
    std::visit([&](const auto &m) { sample(m, time, out, boundary); }, asset);
  }
  PreparedSampleLocation<S> location(double time, Boundary boundary) const {
    if (!std::isfinite(time) || !std::isfinite(time - start))
      throw std::invalid_argument("Nonfinite prepared sample time");
    double relative = time - start;
    if (boundary == Boundary::Loop && duration > 0) {
      relative = std::fmod(relative, duration);
      if (relative < 0)
        relative += duration;
    } else
      relative = std::clamp(relative, 0., duration);
    return std::visit(
        [&](const auto &m) {
          using C = std::decay_t<decltype(m)>;
          const double interval = [&] {
            if constexpr (std::is_same_v<C, SampledMotionT<S>>)
              return m.interval;
            else
              return m.interval();
          }();
          const double x = relative / interval;
          const auto a = std::min(std::size_t(std::floor(x)), m.frames() - 1);
          return PreparedSampleLocation<S>{a, std::min(a + 1, m.frames() - 1), S(x - a)};
        },
        asset);
  }
  TransformT<S> sample_joint(std::size_t joint, double time,
                            const PreparedSampleLocation<S> &where) const {
    return std::visit(
        [&](const auto &m) {
          using C = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<C, SampledMotionT<S>>) {
            // The immutable clip was validated at preparation. Preserve sample() arithmetic.
            const auto &a = m.frame(where.first)[joint], &b = m.frame(where.second)[joint];
            TransformT<S> result;
            result.translation = (1 - where.weight) * a.translation + where.weight * b.translation;
            result.scale = (1 - where.weight) * a.scale + where.weight * b.scale;
            result.rotation = slerp(a.rotation, b.rotation, where.weight);
            return result;
          } else
            return sample_compressed_joint(m, joint, time, Boundary::Clamp);
        },
        asset);
  }
};
template <class S> struct PreparedPlayer {
  std::size_t clip = 0;
  PlaybackOptions options;
  TransformT<S> reference_inverse, first, cycle_motion;
};
template <class S> struct PreparedNode {
  BlendNodeKind kind = BlendNodeKind::Clip;
  std::size_t player = 0;
  std::vector<std::size_t> children;
  std::vector<S> weights;
  std::vector<int> parameters;
  std::vector<std::vector<S>> masks;
  std::optional<PoseT<S>> reference;
  TrackPolicy events;
  bool has_events = false;
};
template <class S> struct PreparedRuntimeData {
  std::vector<PreparedClip<S>> clips;
  std::vector<PreparedPlayer<S>> players;
  std::vector<PreparedNode<S>> nodes; // Reachable DAG in child-before-parent order.
  std::vector<std::string> parameters;
  std::vector<StateTransition> transitions;
  bool machine = false;
  std::size_t initial = 0, root = 0, event_capacity = 256;
  std::size_t machine_event_limit = std::numeric_limits<std::size_t>::max();
  PoseT<S> prototype;
  RootOwnership owner = RootOwnership::Pose;
  RuntimeMemoryStatistics memory;
};
template <class S> struct RuntimeBank {
  std::vector<PlaybackStateT<S>> players;
  std::vector<PreparedFrameT<S>> frames;
  PoseT<S> scratch, blend_source;
  std::size_t active_state = 0;
  double age = 0, blend_elapsed = 0, blend_duration = 0;
  bool initialized = false, blending = false, live_source_pose = false;
  std::size_t source_state = 0, transition = 0;
  std::vector<RuntimeEventView> merged_events;
};
template <class S> struct RuntimeInstanceData {
  std::shared_ptr<const PreparedRuntimeData<S>> prepared;
  RuntimeBank<S> banks[2];
  int committed = 0;
  bool has_output = false;
  std::vector<S> weights, normalized_weights, joint_weights;
  std::vector<Quat<S>> rotations;
  std::vector<double> parameters;
  std::vector<std::function<bool(const RuntimeInput &)>> predicates, initial_predicates;
};
struct PreparedRuntimeAccess {
  template <class S> static PreparedRuntimeT<S> make(std::shared_ptr<PreparedRuntimeData<S>> data) {
    PreparedRuntimeT<S> out;
    out.data_ = std::move(data);
    return out;
  }
};
} // namespace detail
namespace {
template <class S> void copy_pose(const PoseT<S> &source, PoseT<S> &out) {
  out.skeleton = source.skeleton;
  std::copy(source.local.begin(), source.local.end(), out.local.begin());
  for (const auto &entry : source.morph_weights) {
    auto &values = out.morph_weights.at(entry.first);
    std::copy(entry.second.begin(), entry.second.end(), values.begin());
  }
}
template <class S> void same_layout(const PoseT<S> &a, const PoseT<S> &b) {
  validate(b);
  if (!compatible(*a.skeleton, *b.skeleton) || a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Prepared runtime skeleton/morph layouts differ");
  for (const auto &entry : a.morph_weights) {
    const auto found = b.morph_weights.find(entry.first);
    if (found == b.morph_weights.end() || found->second.size() != entry.second.size())
      throw std::invalid_argument("Prepared runtime morph channels differ");
  }
}
template <class S> std::size_t pose_payload(const PoseT<S> &p, bool capacity) {
  std::size_t bytes = (capacity ? p.local.capacity() : p.local.size()) * sizeof(TransformT<S>);
  for (const auto &m : p.morph_weights)
    bytes += sizeof(int) + (capacity ? m.second.capacity() : m.second.size()) * sizeof(S);
  return bytes;
}
template <class S> void prepare_finish(detail::PreparedRuntimeData<S> &d) {
  auto &stats = d.memory;
  stats.prepared_nodes = d.machine ? d.players.size() : d.nodes.size();
  std::set<const detail::CompressedData<S> *> counted_packed;
  for (const auto &clip : d.clips) {
    bool count_events = true;
    if (const auto *m = std::get_if<SampledMotionT<S>>(&clip.asset)) {
      stats.shared_bytes += m->local.size() * sizeof(TransformT<S>) + 2 * sizeof(double);
      for (const auto &morph : m->morph_weights)
        stats.shared_bytes += sizeof(int) + std::size_t(morph.second.size()) * sizeof(S);
      stats.shared_bytes += m->name.size();
    } else {
      const auto &packed = std::get<CompressedMotionT<S>>(clip.asset);
      const auto &encoded = detail::CompressionAccess::get(packed);
      count_events = counted_packed.insert(&encoded).second;
      if (count_events) {
        stats.shared_bytes += encoded.bytes.size() * sizeof(std::uint8_t) +
                              encoded.morph_nodes.size() * sizeof(int) + 2 * sizeof(double) +
                              sizeof(std::size_t) + sizeof(CompressionStats) + encoded.name.size();
        for (const auto &track : encoded.tracks)
          stats.shared_bytes += sizeof(track.mode) + sizeof(track.offset) + sizeof(track.width) +
                                (track.low.size() + track.range.size()) * sizeof(S);
      }
    }
    stats.shared_bytes +=
        2 * sizeof(double) + sizeof(bool); // Cached start/duration and representation.
    if (count_events)
      for (const auto &event : clip.events())
        stats.shared_bytes += 2 * sizeof(double) + event.name.size();
  }
  stats.shared_bytes += d.players.size() *
                        (sizeof(std::size_t) + sizeof(PlaybackOptions) + 3 * sizeof(TransformT<S>));
  for (const auto &node : d.nodes) {
    stats.shared_bytes += sizeof(node.kind) + sizeof(node.player) + sizeof(node.events) +
                          sizeof(node.has_events) + sizeof(bool); // Optional-reference presence.
    stats.shared_bytes += node.children.size() * sizeof(std::size_t) +
                          node.weights.size() * sizeof(S) + node.parameters.size() * sizeof(int);
    for (const auto &mask : node.masks)
      stats.shared_bytes += mask.size() * sizeof(S);
    if (node.reference)
      stats.shared_bytes += pose_payload(*node.reference, false);
  }
  stats.shared_bytes += pose_payload(d.prototype, false);
  for (const auto &name : d.parameters)
    stats.shared_bytes += name.size();
  stats.shared_bytes += d.transitions.size() * (2 * sizeof(std::size_t) + 2 * sizeof(double));
  stats.shared_bytes += sizeof(bool) + 3 * sizeof(std::size_t) + sizeof(RootOwnership) +
                        sizeof(RuntimeMemoryStatistics);
}
template <class S, class Clip>
std::size_t add_clip(detail::PreparedRuntimeData<S> &d, const Clip &motion) {
  detail::PreparedClip<S> clip;
  if constexpr (std::is_same_v<Clip, SampledMotionT<S>>) {
    validate(motion);
    clip.start = motion.start;
    clip.duration = motion.duration();
  } else {
    (void)motion.skeleton();
    clip.start = motion.start();
    clip.duration = motion.duration();
  }
  clip.asset = motion;
  PoseT<S> pose;
  clip.sample_into(clip.start, pose);
  if (!d.prototype.skeleton)
    d.prototype = pose;
  else
    same_layout(d.prototype, pose);
  d.clips.push_back(std::move(clip));
  return d.clips.size() - 1;
}
template <class S>
std::size_t add_player(detail::PreparedRuntimeData<S> &d, std::size_t clip_index,
                       const PlaybackOptions &options) {
  validate_settings(options);
  if (options.root >= int(d.prototype.local.size()))
    throw std::invalid_argument("Invalid prepared playback root");
  detail::PreparedPlayer<S> player;
  player.clip = clip_index;
  player.options = options;
  const auto &clip = d.clips[clip_index];
  const auto ownership = options.extract_root ? RootOwnership::Separate : RootOwnership::Pose;
  if (!d.players.empty() && d.owner != ownership)
    throw std::invalid_argument("Prepared runtime root ownership differs");
  if (!d.players.empty() && options.extract_root &&
      (d.players.front().options.root != options.root ||
       !detail::same_root_options(d.players.front().options.root_extraction,
                                  options.root_extraction)))
    throw std::invalid_argument("Prepared runtime root extraction settings differ");
  d.owner = ownership;
  if (options.extract_root) {
    PoseT<S> pose;
    clip.sample_into(clip.start, pose);
    TransformT<S> reference;
    if (options.root_extraction.reference != RootReference::Absolute)
      reference = detail::root_component(options.root_extraction.reference == RootReference::Initial
                                             ? pose
                                             : rest_pose(pose.skeleton),
                                         options.root, options.root_extraction);
    player.reference_inverse = inverse_rigid(reference);
    player.first =
        compose_rigid(detail::root_component(pose, options.root, options.root_extraction),
                      player.reference_inverse);
    clip.sample_into(clip.start + clip.duration, pose);
    const auto last =
        compose_rigid(detail::root_component(pose, options.root, options.root_extraction),
                      player.reference_inverse);
    player.cycle_motion = compose_rigid(last, inverse_rigid(player.first));
  }
  d.players.push_back(std::move(player));
  return d.players.size() - 1;
}
void preparation_options(const RuntimePreparationOptions &o) {
  if (o.event_capacity == 0)
    throw std::invalid_argument("Prepared event capacity must be positive");
}
std::int64_t cycle_number(double value) {
  if (!std::isfinite(value) || std::abs(value) > 9e15)
    throw std::overflow_error("Playback cycle range exceeded");
  return std::int64_t(std::floor(value));
}
template <class S> TransformT<S> rigid_power(TransformT<S> value, std::int64_t count) {
  if (count < 0) {
    value = inverse_rigid(value);
    count = -count;
  }
  TransformT<S> out;
  while (count) {
    if (count & 1)
      out = compose_rigid(out, value);
    value = compose_rigid(value, value);
    count >>= 1;
  }
  return out;
}
void append_event(std::vector<RuntimeEventView> &events, const RuntimeEventView &event,
                  std::size_t capacity) {
  if (events.size() >= capacity)
    throw std::length_error("Prepared runtime event capacity exceeded");
  events.push_back(event);
}
void merge_events(std::vector<RuntimeEventView> &events, const std::vector<RuntimeEventView> &extra,
                  std::vector<RuntimeEventView> &scratch, std::size_t capacity) {
  if (extra.empty())
    return;
  if (extra.size() > capacity - events.size())
    throw std::length_error("Prepared runtime event capacity exceeded");
  scratch.clear();
  std::merge(events.begin(), events.end(), extra.begin(), extra.end(), std::back_inserter(scratch),
             [](const auto &a, const auto &b) { return a.step_time < b.step_time; });
  events.swap(scratch);
}
void dispatch(const std::vector<Event> &source, double old, double now, double start,
              double duration, const PlaybackOptions &options, std::size_t capacity,
              std::vector<RuntimeEventView> &out) {
  out.clear();
  if (old == now)
    return;
  for (std::size_t i = 0; i < source.size(); ++i)
    for (int end = 0; end < (source[i].begin == source[i].end ? 1 : 2); ++end) {
      const double phase = (end ? source[i].end : source[i].begin) - start;
      const double tolerance =
          4 * std::numeric_limits<double>::epsilon() *
          std::max({1., std::abs(old), std::abs(now), std::abs(start), std::abs(phase)});
      const auto lo = options.loop && duration > 0
                          ? cycle_number((std::min(old, now) - phase - tolerance) / duration)
                          : 0;
      const auto hi = options.loop && duration > 0
                          ? cycle_number((std::max(old, now) - phase + tolerance) / duration) + 1
                          : 0;
      if (double(hi - lo) > double(options.max_event_crossings) + 2)
        throw std::length_error("Playback event crossing budget exceeded");
      for (auto k = lo; k <= hi; ++k) {
        const double t = phase + k * duration;
        if ((now > old && t > old + tolerance && t <= now + tolerance) ||
            (now < old && t >= now - tolerance && t < old - tolerance)) {
          if (out.size() >= options.max_event_crossings)
            throw std::length_error("Playback event crossing budget exceeded");
          append_event(out,
                       {i,
                        source[i].name,
                        end ? EventBoundary::End : EventBoundary::Begin,
                        t,
                        k,
                        now < old,
                        (t - old) / options.speed,
                        {}},
                       capacity);
        }
      }
    }
  // Explicit insertion-order ties reproduce native stable_sort without its temporary allocation.
  std::sort(out.begin(), out.end(), [now, old](const auto &a, const auto &b) {
    if (a.playback_time != b.playback_time)
      return now > old ? a.playback_time < b.playback_time : a.playback_time > b.playback_time;
    if (a.index != b.index)
      return a.index < b.index;
    if (a.boundary != b.boundary)
      return a.boundary == EventBoundary::Begin;
    return a.cycle < b.cycle;
  });
}
template <class S>
void player_update(const detail::PreparedRuntimeData<S> &d, const detail::PreparedPlayer<S> &player,
                   PlaybackStateT<S> &state, double dt, PreparedFrameT<S> &out, PoseT<S> &scratch) {
  const auto &clip = d.clips[player.clip];
  const auto &o = player.options;
  const double old = state.initialized ? state.clock : 0;
  double next = old + dt * o.speed;
  if (!std::isfinite(next))
    throw std::overflow_error("Playback time overflow");
  if (!o.loop)
    next = std::clamp(next, 0., clip.duration);
  dispatch(clip.events(), old, next, clip.start, clip.duration, o, d.event_capacity, out.events);
  const double sample_time = clip.start + next;
  const auto boundary = o.loop ? Boundary::Loop : Boundary::Clamp;
  clip.sample_into(sample_time, out.pose, boundary);
  out.root_delta = {};
  out.root_owner = RootOwnership::Pose;
  TransformT<S> root;
  if (o.extract_root) {
    const auto before = state.initialized ? state.accumulated_root : player.first;
    const auto sampled = clip.location(sample_time, boundary);
    auto placement = [&](double time, const detail::PreparedSampleLocation<S> &where) {
      // Loop sampling, cycle accumulation, and removal historically reduce time
      // differently. Reuse only identical interpolation locations, including the
      // scalar weight; near a boundary, sample just the selected root otherwise.
      const PoseT<S> *pose = &out.pose;
      if (!(where == sampled)) {
        scratch.local[o.root] = clip.sample_joint(std::size_t(o.root), time, where);
        pose = &scratch;
      }
      return compose_rigid(detail::root_component(*pose, o.root, o.root_extraction),
                           player.reference_inverse);
    };
    double root_phase = std::clamp(next, 0., clip.duration);
    std::int64_t cycles = 0;
    if (o.loop && clip.duration > 0) {
      cycles = cycle_number(next / clip.duration);
      root_phase = next - double(cycles) * clip.duration;
    }
    const double root_time = clip.start + root_phase;
    const auto root_location = clip.location(root_time, Boundary::Clamp);
    const auto local_root = placement(root_time, root_location);
    root = o.loop && clip.duration > 0
               ? compose_rigid(rigid_power(player.cycle_motion, cycles), local_root)
               : local_root;
    out.root_delta = compose_rigid(inverse_rigid(before), root);
    out.root_owner = RootOwnership::Separate;
    double phase = next;
    if (o.loop && clip.duration > 0) {
      phase = std::fmod(next, clip.duration);
      if (phase < 0)
        phase += clip.duration;
    }
    const double removal_time = clip.start + std::clamp(phase, 0., clip.duration);
    const auto removal_location = clip.location(removal_time, Boundary::Clamp);
    const auto removal = inverse_rigid(root_location == removal_location
                                          ? local_root
                                          : placement(removal_time, removal_location));
    for (std::size_t j = 0; j < out.pose.local.size(); ++j)
      if (out.pose.skeleton->joints()[j].parent < 0) {
        auto &t = out.pose.local[j];
        t.translation = removal.rotation * t.translation + removal.translation;
        t.rotation = normalized<S>(removal.rotation * t.rotation);
      }
  }
  validate(out.pose);
  state.clock = next;
  state.initialized = true;
  state.accumulated_root = root;
}
template <class S>
void pair_blend(const PoseT<S> &a, const PoseT<S> &b, S weight, const std::vector<S> &mask,
                PoseT<S> &out) {
  if (!std::isfinite(weight) || weight < 0 || weight > 1)
    throw std::invalid_argument("Override weight must be in [0,1]");
  out.skeleton = a.skeleton;
  for (std::size_t j = 0; j < a.local.size(); ++j) {
    const S w = weight * (mask.empty() ? S(1) : mask[j]);
    TransformT<S> value;
    value.translation = (1 - w) * a.local[j].translation + w * b.local[j].translation;
    value.scale = (1 - w) * a.local[j].scale + w * b.local[j].scale;
    value.rotation = slerp(a.local[j].rotation, b.local[j].rotation, w);
    out.local[j] = value;
  }
  for (const auto &entry : a.morph_weights) {
    const S w = weight * (mask.empty() ? S(1) : mask[entry.first]);
    const auto &other = b.morph_weights.at(entry.first);
    auto &values = out.morph_weights.at(entry.first);
    for (std::size_t k = 0; k < values.size(); ++k)
      values[k] = (1 - w) * entry.second[k] + w * other[k];
  }
}
template <class S>
void additive(const PoseT<S> &base, const PoseT<S> &source, const PoseT<S> &reference, S strength,
              const std::vector<S> &mask, PoseT<S> &out) {
  copy_pose(base, out);
  for (std::size_t j = 0; j < out.local.size(); ++j) {
    const S w = strength * (mask.empty() ? S(1) : mask[j]);
    auto &t = out.local[j];
    t.translation += w * (source.local[j].translation - reference.local[j].translation);
    t.scale += w * (source.local[j].scale - reference.local[j].scale);
    const Vec3<S> delta =
        w * rotation_log<S>(reference.local[j].rotation.conjugate() * source.local[j].rotation);
    t.rotation = normalized<S>(t.rotation * rotation_exp(delta));
  }
  for (auto &entry : out.morph_weights) {
    const S w = strength * (mask.empty() ? S(1) : mask[entry.first]);
    const auto &a = source.morph_weights.at(entry.first),
               &b = reference.morph_weights.at(entry.first);
    for (std::size_t k = 0; k < entry.second.size(); ++k)
      entry.second[k] += w * (a[k] - b[k]);
  }
}
template <class S>
void weighted(const detail::PreparedNode<S> &node, detail::RuntimeInstanceData<S> &instance,
              detail::RuntimeBank<S> &bank, PreparedFrameT<S> &out) {
  const auto &first = bank.frames[node.children.front()];
  copy_pose(first.pose, out.pose);
  const auto count = node.children.size();
  instance.normalized_weights.resize(count);
  instance.joint_weights.resize(count);
  instance.rotations.resize(count);
  double total = 0;
  for (S w : instance.weights)
    total += double(w);
  if (!std::isfinite(total) || total <= 0)
    throw std::invalid_argument("Zero/invalid blend weight total");
  for (std::size_t k = 0; k < count; ++k)
    instance.normalized_weights[k] = S(double(instance.weights[k]) / total);
  for (std::size_t j = 0; j < out.pose.local.size(); ++j) {
    S sum = 0;
    for (std::size_t k = 0; k < count; ++k) {
      instance.joint_weights[k] =
          instance.normalized_weights[k] *
          (node.masks.empty() || node.masks[k].empty() ? S(1) : node.masks[k][j]);
      sum += instance.joint_weights[k];
      instance.rotations[k] = bank.frames[node.children[k]].pose.local[j].rotation;
    }
    if (sum <= 0)
      continue;
    auto &t = out.pose.local[j];
    t.translation.setZero();
    t.scale.setZero();
    for (std::size_t k = 0; k < count; ++k) {
      const S fraction = instance.joint_weights[k] / sum;
      const auto &source = bank.frames[node.children[k]].pose.local[j];
      t.translation += fraction * source.translation;
      t.scale += fraction * source.scale;
    }
    t.rotation = average_rotations(instance.rotations, instance.joint_weights);
    auto morph = out.pose.morph_weights.find(int(j));
    if (morph != out.pose.morph_weights.end()) {
      std::fill(morph->second.begin(), morph->second.end(), S(0));
      for (std::size_t k = 0; k < count; ++k) {
        const auto &source = bank.frames[node.children[k]].pose.morph_weights.at(int(j));
        for (std::size_t c = 0; c < source.size(); ++c)
          morph->second[c] += instance.joint_weights[k] / sum * source[c];
      }
    }
  }
  const S sum = std::accumulate(instance.weights.begin(), instance.weights.end(), S(0));
  if (sum <= 0)
    throw std::invalid_argument("Zero blend weight");
  out.root_delta.translation.setZero();
  for (std::size_t k = 0; k < count; ++k) {
    const auto &root = bank.frames[node.children[k]].root_delta;
    out.root_delta.translation += instance.weights[k] / sum * root.translation;
    instance.rotations[k] = root.rotation;
  }
  out.root_delta.rotation = average_rotations(instance.rotations, instance.weights);
}
template <class S> const std::vector<S> &mask(const detail::PreparedNode<S> &node, std::size_t k) {
  static const std::vector<S> empty;
  return node.masks.empty() ? empty : node.masks[k];
}
template <class S>
void graph_update(detail::RuntimeInstanceData<S> &instance, detail::RuntimeBank<S> &bank,
                  double dt) {
  const auto &d = *instance.prepared;
  for (std::size_t i = 0; i < d.nodes.size(); ++i) {
    const auto &node = d.nodes[i];
    auto &out = bank.frames[i];
    if (node.kind == BlendNodeKind::Clip || node.kind == BlendNodeKind::CompressedClip) {
      player_update(d, d.players[node.player], bank.players[node.player], dt, out, bank.scratch);
      continue;
    }
    instance.weights.resize(node.children.size());
    for (std::size_t k = 0; k < node.children.size(); ++k) {
      const S value =
          node.parameters[k] < 0 ? node.weights[k] : S(instance.parameters[node.parameters[k]]);
      if (!std::isfinite(value) || value < 0)
        throw std::invalid_argument("Invalid prepared blend weight");
      instance.weights[k] = value;
    }
    const auto &base = bank.frames[node.children.front()];
    out.root_delta = base.root_delta;
    out.root_owner = base.root_owner;
    out.events.clear();
    if (node.events.selection == TrackSelection::Source)
      for (const auto &event : bank.frames[node.children[node.events.source]].events)
        append_event(out.events, event, d.event_capacity);
    else if (node.events.selection == TrackSelection::Merge)
      for (auto child : node.children)
        merge_events(out.events, bank.frames[child].events, bank.merged_events, d.event_capacity);
    if (node.kind == BlendNodeKind::Weighted)
      weighted(node, instance, bank, out);
    else if (node.kind == BlendNodeKind::Additive)
      additive(base.pose, bank.frames[node.children[1]].pose, *node.reference, instance.weights[1],
               mask(node, 1), out.pose);
    else {
      copy_pose(base.pose, out.pose);
      for (std::size_t k = 1; k < node.children.size(); ++k)
        pair_blend(out.pose, bank.frames[node.children[k]].pose, instance.weights[k], mask(node, k),
                   out.pose);
    }
    validate(out.pose);
  }
}
template <class S>
void machine_update(detail::RuntimeInstanceData<S> &instance, detail::RuntimeBank<S> &bank,
                    const RuntimeInput &input, double dt) {
  const auto &d = *instance.prepared;
  if (!bank.initialized) {
    bank.active_state = d.initial;
    bank.initialized = true;
  }
  if (instance.has_output)
    for (std::size_t k = 0; k < d.transitions.size(); ++k) {
      const auto &t = d.transitions[k];
      if (t.from == bank.active_state && bank.age >= t.minimum_time &&
          instance.predicates[k](input)) {
        bank.source_state = bank.active_state;
        bank.players[1] = bank.players[0];
        bank.transition = k;
        bank.live_source_pose = t.advance_source && !bank.blending;
        bank.active_state = t.to;
        bank.age = 0;
        bank.players[0].reset();
        copy_pose(instance.banks[instance.committed].frames[0].pose, bank.blend_source);
        bank.blending = true;
        bank.blend_elapsed = 0;
        bank.blend_duration = t.blend_duration;
        break;
      }
    }
  auto &out = bank.frames[0];
  auto advance = [&](std::size_t state, std::size_t player, double seconds,
                     PreparedFrameT<S> &frame) {
    player_update(d, d.players[state], bank.players[player], seconds, frame, bank.scratch);
    for (auto &e : frame.events)
      e.source_state = state;
  };
  const auto *transition = bank.blending && bank.blend_elapsed < bank.blend_duration
                               ? &d.transitions[bank.transition]
                               : nullptr;
  const bool outgoing =
      transition && (bank.live_source_pose || transition->events != EventPolicy::Second ||
                     transition->root != TransitionRoot::Destination);
  const double span = outgoing ? std::min(dt, bank.blend_duration - bank.blend_elapsed) : dt;
  advance(bank.active_state, 0, span, out);
  if (outgoing) {
    auto &source = bank.frames[1];
    advance(bank.source_state, 1, span, source);
    if (bank.live_source_pose)
      copy_pose(source.pose, bank.blend_source);
    if (transition->events == EventPolicy::First || transition->events == EventPolicy::Drop)
      out.events.clear();
    if (transition->events == EventPolicy::First || transition->events == EventPolicy::Merge)
      merge_events(out.events, source.events, bank.merged_events, d.event_capacity);
    if (transition->root == TransitionRoot::Source)
      out.root_delta = source.root_delta;
    if (transition->root == TransitionRoot::Blend)
      out.root_delta = detail::transition_root_delta(source.root_delta, out.root_delta,
                                                     bank.blend_elapsed, span, bank.blend_duration);
    if (span < dt) {
      advance(bank.active_state, 0, dt - span, source);
      out.root_delta = compose_rigid(out.root_delta, source.root_delta);
      copy_pose(source.pose, out.pose);
      for (auto event : source.events) {
        event.step_time += span;
        append_event(out.events, event, d.event_capacity);
      }
    }
  }
  if (out.events.size() > d.machine_event_limit)
    throw std::length_error("State machine event budget exceeded");
  bank.age += dt;
  bank.blend_elapsed += dt;
  if (!std::isfinite(bank.age) || !std::isfinite(bank.blend_elapsed))
    throw std::overflow_error("State-machine clock overflow");
  if (bank.blending && bank.blend_elapsed < bank.blend_duration) {
    static const std::vector<S> empty;
    pair_blend(bank.blend_source, out.pose,
               S(transition_weight(bank.blend_elapsed, bank.blend_duration)), empty, out.pose);
  } else
    bank.blending = false;
  validate(out.pose);
}
template <class S>
void clear_bank(detail::RuntimeBank<S> &bank, const detail::PreparedRuntimeData<S> &d) {
  for (auto &player : bank.players)
    player.reset();
  for (auto &frame : bank.frames) {
    copy_pose(d.prototype, frame.pose);
    frame.root_delta = {};
    frame.root_owner = d.owner;
    frame.events.clear();
  }
  copy_pose(d.prototype, bank.scratch);
  copy_pose(d.prototype, bank.blend_source);
  bank.active_state = d.initial;
  bank.age = bank.blend_elapsed = bank.blend_duration = 0;
  bank.initialized = bank.blending = false;
}
template <class S>
void setup_bank(detail::RuntimeBank<S> &bank, const detail::PreparedRuntimeData<S> &d) {
  bank.players.resize(d.machine ? 2 : d.players.size());
  bank.frames.resize(d.machine ? 2 : d.nodes.size());
  bool any_events = false;
  if (d.machine)
    for (const auto &clip : d.clips)
      any_events |= !clip.events().empty();
  for (std::size_t k = 0; k < bank.frames.size(); ++k) {
    bank.frames[k].pose = d.prototype;
    if (d.machine ? any_events : d.nodes[k].has_events)
      bank.frames[k].events.reserve(d.event_capacity);
  }
  if (any_events || std::any_of(d.nodes.begin(), d.nodes.end(), [](const auto &node) {
        return node.has_events && node.events.selection == TrackSelection::Merge;
      }))
    bank.merged_events.reserve(d.event_capacity);
  bank.scratch = d.prototype;
  bank.blend_source = d.prototype;
  clear_bank(bank, d);
}
template <class S>
RuntimeMemoryStatistics instance_memory(const detail::RuntimeInstanceData<S> &instance) {
  auto out = instance.prepared->memory;
  out.instance_bytes += sizeof(instance.committed) + sizeof(instance.has_output);
  for (const auto &bank : instance.banks) {
    out.instance_bytes += bank.players.capacity() * sizeof(PlaybackStateT<S>);
    for (const auto &frame : bank.frames) {
      out.instance_bytes += pose_payload(frame.pose, true) + sizeof(TransformT<S>) +
                            sizeof(RootOwnership) +
                            frame.events.capacity() * sizeof(RuntimeEventView);
      out.event_capacity += frame.events.capacity();
      ++out.pose_buffers;
    }
    out.instance_bytes += pose_payload(bank.scratch, true) + pose_payload(bank.blend_source, true);
    out.pose_buffers += 2;
    out.instance_bytes += 3 * sizeof(std::size_t) + 3 * sizeof(double) + 3 * sizeof(bool) +
                          bank.merged_events.capacity() * sizeof(RuntimeEventView);
    out.event_capacity += bank.merged_events.capacity();
  }
  out.instance_bytes += (instance.weights.capacity() + instance.normalized_weights.capacity() +
                         instance.joint_weights.capacity()) *
                        sizeof(S);
  out.instance_bytes += instance.rotations.capacity() * sizeof(Quat<S>) +
                        instance.parameters.capacity() * sizeof(double);
  return out;
}
} // namespace
template <class S>
PreparedRuntimeT<S> prepare_player(const SampledMotionT<S> &motion, const PlaybackOptions &playback,
                                   const RuntimePreparationOptions &options) {
  preparation_options(options);
  auto d = std::make_shared<detail::PreparedRuntimeData<S>>();
  d->event_capacity = options.event_capacity;
  auto clip = add_clip(*d, motion);
  auto player = add_player(*d, clip, playback);
  detail::PreparedNode<S> node;
  node.player = player;
  node.has_events = !d->clips[clip].events().empty();
  d->nodes.push_back(std::move(node));
  prepare_finish(*d);
  return detail::PreparedRuntimeAccess::make(std::move(d));
}
template <class S>
PreparedRuntimeT<S> prepare_player(const CompressedMotionT<S> &motion,
                                   const PlaybackOptions &playback,
                                   const RuntimePreparationOptions &options) {
  preparation_options(options);
  auto d = std::make_shared<detail::PreparedRuntimeData<S>>();
  d->event_capacity = options.event_capacity;
  auto clip = add_clip(*d, motion);
  auto player = add_player(*d, clip, playback);
  detail::PreparedNode<S> node;
  node.kind = BlendNodeKind::CompressedClip;
  node.player = player;
  node.has_events = !d->clips[clip].events().empty();
  d->nodes.push_back(std::move(node));
  prepare_finish(*d);
  return detail::PreparedRuntimeAccess::make(std::move(d));
}
template <class S>
PreparedRuntimeT<S> prepare_blend_tree(const BlendTreeT<S> &tree,
                                       const RuntimePreparationOptions &options) {
  preparation_options(options);
  if (tree.nodes.empty() || tree.root >= tree.nodes.size())
    throw std::invalid_argument("Invalid prepared blend tree");
  auto d = std::make_shared<detail::PreparedRuntimeData<S>>();
  d->event_capacity = options.event_capacity;
  std::vector<int> marks(tree.nodes.size(), 0);
  std::vector<std::size_t> remap(tree.nodes.size());
  std::map<std::pair<bool, std::size_t>, std::size_t> assets;
  std::map<std::string, int> parameters;
  std::function<std::size_t(std::size_t)> visit = [&](std::size_t index) {
    if (index >= tree.nodes.size())
      throw std::out_of_range("Prepared blend child");
    if (marks[index] == 1)
      throw std::invalid_argument("Cyclic prepared blend tree");
    if (marks[index] == 2)
      return remap[index];
    marks[index] = 1;
    const auto &n = tree.nodes[index];
    detail::PreparedNode<S> node;
    node.kind = n.kind;
    node.events = n.events;
    if (n.kind == BlendNodeKind::Clip || n.kind == BlendNodeKind::CompressedClip) {
      const bool packed = n.kind == BlendNodeKind::CompressedClip;
      if (n.clip >= (packed ? tree.compressed_clips.size() : tree.clips.size()) ||
          !n.children.empty())
        throw std::invalid_argument("Invalid prepared clip node");
      const auto key = std::make_pair(packed, n.clip);
      auto found = assets.find(key);
      std::size_t clip;
      if (found == assets.end()) {
        clip =
            packed ? add_clip(*d, tree.compressed_clips[n.clip]) : add_clip(*d, tree.clips[n.clip]);
        assets[key] = clip;
      } else
        clip = found->second;
      node.player = add_player(*d, clip, n.playback);
      node.has_events = !d->clips[clip].events().empty();
    } else {
      if (n.kind != BlendNodeKind::Weighted && n.kind != BlendNodeKind::Additive &&
          n.kind != BlendNodeKind::Layers)
        throw std::invalid_argument("Unknown prepared blend node kind");
      if (n.children.empty())
        throw std::invalid_argument("Empty prepared blend node");
      for (auto child : n.children)
        node.children.push_back(visit(child));
      node.weights = n.weights.empty() ? std::vector<S>(n.children.size(), S(1)) : n.weights;
      if (node.weights.size() != n.children.size() ||
          (!n.weight_parameters.empty() && n.weight_parameters.size() != n.children.size()) ||
          (!n.masks.empty() && n.masks.size() != n.children.size()))
        throw std::invalid_argument("Prepared node weight/mask layout differs");
      node.parameters.assign(n.children.size(), -1);
      for (std::size_t k = 0; k < n.children.size(); ++k) {
        if (!n.weight_parameters.empty() && !n.weight_parameters[k].empty()) {
          const auto &name = n.weight_parameters[k];
          auto found = parameters.find(name);
          if (found == parameters.end()) {
            const int slot = int(d->parameters.size());
            d->parameters.push_back(name);
            parameters[name] = slot;
            node.parameters[k] = slot;
          } else
            node.parameters[k] = found->second;
        } else if (!std::isfinite(node.weights[k]) || node.weights[k] < 0 ||
                   (n.kind == BlendNodeKind::Layers && k > 0 && node.weights[k] > 1))
          throw std::invalid_argument("Invalid prepared constant blend weight");
      }
      if (n.kind == BlendNodeKind::Weighted &&
          std::all_of(node.parameters.begin(), node.parameters.end(),
                      [](int p) { return p < 0; })) {
        double sum = 0;
        for (S w : node.weights)
          sum += double(w);
        if (!std::isfinite(sum) || sum <= 0)
          throw std::invalid_argument("Invalid prepared constant weight total");
      }
      node.masks = n.masks;
      for (const auto &values : node.masks) {
        if (!values.empty() && values.size() != d->prototype.local.size())
          throw std::invalid_argument("Prepared mask joint count mismatch");
        for (S w : values)
          if (!std::isfinite(w) || w < 0 || w > 1)
            throw std::invalid_argument("Prepared masks must be in [0,1]");
      }
      if (n.kind == BlendNodeKind::Additive) {
        if (n.children.size() != 2 || !n.reference)
          throw std::invalid_argument("Additive node requires two children and reference");
        same_layout(d->prototype, *n.reference);
        node.reference = n.reference;
      }
      if (n.events.selection == TrackSelection::Source) {
        if (n.events.source >= node.children.size())
          throw std::invalid_argument("Invalid prepared event source");
        node.has_events = d->nodes[node.children[n.events.source]].has_events;
      } else if (n.events.selection == TrackSelection::Merge) {
        for (auto child : node.children)
          node.has_events |= d->nodes[child].has_events;
      } else if (n.events.selection != TrackSelection::Drop)
        throw std::invalid_argument("Invalid prepared event policy");
    }
    remap[index] = d->nodes.size();
    d->nodes.push_back(std::move(node));
    marks[index] = 2;
    return remap[index];
  };
  d->root = visit(tree.root);
  prepare_finish(*d);
  return detail::PreparedRuntimeAccess::make(std::move(d));
}
template <class S>
PreparedRuntimeT<S> prepare_state_machine(const StateMachineT<S> &machine,
                                          const RuntimePreparationOptions &options) {
  preparation_options(options);
  if (machine.states.empty() || machine.initial >= machine.states.size())
    throw std::invalid_argument("Invalid prepared state machine");
  auto d = std::make_shared<detail::PreparedRuntimeData<S>>();
  d->event_capacity = options.event_capacity;
  d->machine = true;
  d->machine_event_limit = machine.max_events_per_update;
  d->initial = machine.initial;
  std::set<std::string> names;
  for (const auto &s : machine.states) {
    if (s.name.empty() || !names.insert(s.name).second)
      throw std::invalid_argument("Invalid/duplicate state name");
    std::size_t clip;
    if (s.compressed_motion) {
      if (s.motion.skeleton || !s.motion.local.empty())
        throw std::invalid_argument("State must select one motion representation");
      clip = add_clip(*d, *s.compressed_motion);
    } else
      clip = add_clip(*d, s.motion);
    add_player(*d, clip, s.playback);
  }
  for (const auto &t : machine.transitions)
    if (t.from >= machine.states.size() || t.to >= machine.states.size() || !t.condition ||
        !std::isfinite(t.minimum_time) || t.minimum_time < 0 || !std::isfinite(t.blend_duration) ||
        t.blend_duration < 0 ||
        (t.events != EventPolicy::First && t.events != EventPolicy::Second &&
         t.events != EventPolicy::Merge && t.events != EventPolicy::Drop) ||
        (t.root != TransitionRoot::Source && t.root != TransitionRoot::Destination &&
         t.root != TransitionRoot::Blend))
      throw std::invalid_argument("Invalid prepared state transition");
  d->transitions = machine.transitions;
  prepare_finish(*d);
  return detail::PreparedRuntimeAccess::make(std::move(d));
}
template <class S>
const std::shared_ptr<const SkeletonT<S>> &PreparedRuntimeT<S>::skeleton() const {
  if (!data_)
    throw std::logic_error("Empty prepared runtime");
  return data_->prototype.skeleton;
}
template <class S> RootOwnership PreparedRuntimeT<S>::root_owner() const {
  if (!data_)
    throw std::logic_error("Empty prepared runtime");
  return data_->owner;
}
template <class S> RuntimeMemoryStatistics PreparedRuntimeT<S>::memory_statistics() const {
  if (!data_)
    throw std::logic_error("Empty prepared runtime");
  return data_->memory;
}
template <class S> RuntimeInstanceT<S>::RuntimeInstanceT(const PreparedRuntimeT<S> &prepared) {
  if (!prepared.data_)
    throw std::invalid_argument("Empty prepared runtime");
  data_ = std::make_unique<detail::RuntimeInstanceData<S>>();
  data_->prepared = prepared.data_;
  const auto &d = *data_->prepared;
  for (auto &bank : data_->banks)
    setup_bank(bank, d);
  std::size_t fanout = 0;
  for (const auto &node : d.nodes)
    fanout = std::max(fanout, node.children.size());
  data_->weights.reserve(fanout);
  data_->normalized_weights.reserve(fanout);
  data_->joint_weights.reserve(fanout);
  data_->rotations.reserve(fanout);
  data_->parameters.resize(d.parameters.size());
  for (const auto &transition : d.transitions)
    data_->initial_predicates.push_back(transition.condition);
  data_->predicates = data_->initial_predicates;
}
template <class S> RuntimeInstanceT<S>::~RuntimeInstanceT() = default;
template <class S> RuntimeInstanceT<S>::RuntimeInstanceT(RuntimeInstanceT &&) noexcept = default;
template <class S>
RuntimeInstanceT<S> &RuntimeInstanceT<S>::operator=(RuntimeInstanceT &&) noexcept = default;
template <class S> RuntimeInstanceT<S>::RuntimeInstanceT(const RuntimeInstanceT &other) {
  if (!other.data_)
    throw std::logic_error("Moved-from runtime instance");
  data_ = std::make_unique<detail::RuntimeInstanceData<S>>(*other.data_);
  for (int side = 0; side < 2; ++side)
    for (std::size_t k = 0; k < data_->banks[side].frames.size(); ++k)
      data_->banks[side].frames[k].events.reserve(
          other.data_->banks[side].frames[k].events.capacity());
  data_->weights.reserve(other.data_->weights.capacity());
  data_->normalized_weights.reserve(other.data_->normalized_weights.capacity());
  data_->joint_weights.reserve(other.data_->joint_weights.capacity());
  data_->rotations.reserve(other.data_->rotations.capacity());
}
template <class S>
RuntimeInstanceT<S> &RuntimeInstanceT<S>::operator=(const RuntimeInstanceT &other) {
  if (this != &other) {
    RuntimeInstanceT copy(other);
    *this = std::move(copy);
  }
  return *this;
}
template <class S>
const PreparedFrameT<S> &RuntimeInstanceT<S>::update(const RuntimeInput &input, double dt) {
  if (!data_)
    throw std::logic_error("Moved-from runtime instance");
  if (!std::isfinite(dt) || dt < 0)
    throw std::invalid_argument("Runtime dt must be finite and nonnegative");
  for (const auto &entry : input.parameters)
    if (entry.first.empty() || !std::isfinite(entry.second))
      throw std::invalid_argument("Invalid runtime input parameter");
  const auto &d = *data_->prepared;
  if (!d.machine) {
    if (input.parameters.size() != d.parameters.size())
      throw std::invalid_argument("Missing/unknown prepared runtime parameter");
    for (std::size_t k = 0; k < d.parameters.size(); ++k) {
      auto found = input.parameters.find(d.parameters[k]);
      if (found == input.parameters.end())
        throw std::invalid_argument("Missing prepared runtime parameter");
      data_->parameters[k] = found->second;
    }
  }
  const auto &current = data_->banks[data_->committed];
  auto &next = data_->banks[1 - data_->committed];
  std::copy(current.players.begin(), current.players.end(), next.players.begin());
  next.active_state = current.active_state;
  next.age = current.age;
  next.blend_elapsed = current.blend_elapsed;
  next.blend_duration = current.blend_duration;
  next.initialized = current.initialized;
  next.blending = current.blending;
  next.source_state = current.source_state;
  next.live_source_pose = current.live_source_pose;
  next.transition = current.transition;
  if (next.blending)
    copy_pose(current.blend_source, next.blend_source);
  if (d.machine)
    machine_update(*data_, next, input, dt);
  else
    graph_update(*data_, next, dt);
  data_->committed = 1 - data_->committed;
  data_->has_output = true;
  return data_->banks[data_->committed].frames[d.root];
}
template <class S> const PreparedFrameT<S> &RuntimeInstanceT<S>::output() const {
  if (!data_ || !data_->has_output)
    throw std::logic_error("Runtime instance has no successful output");
  return data_->banks[data_->committed].frames[data_->prepared->root];
}
template <class S> void RuntimeInstanceT<S>::reset() {
  if (!data_)
    throw std::logic_error("Moved-from runtime instance");
  for (auto &bank : data_->banks)
    clear_bank(bank, *data_->prepared);
  data_->predicates = data_->initial_predicates;
  data_->committed = 0;
  data_->has_output = false;
}
template <class S> RuntimeMemoryStatistics RuntimeInstanceT<S>::memory_statistics() const {
  if (!data_)
    throw std::logic_error("Moved-from runtime instance");
  return instance_memory(*data_);
}
#define INSTANTIATE(S)                                                                             \
  template class PreparedRuntimeT<S>;                                                              \
  template class RuntimeInstanceT<S>;                                                              \
  template PreparedRuntimeT<S> prepare_player(const SampledMotionT<S> &, const PlaybackOptions &,  \
                                              const RuntimePreparationOptions &);                  \
  template PreparedRuntimeT<S> prepare_player(                                                     \
      const CompressedMotionT<S> &, const PlaybackOptions &, const RuntimePreparationOptions &);   \
  template PreparedRuntimeT<S> prepare_blend_tree(const BlendTreeT<S> &,                           \
                                                  const RuntimePreparationOptions &);              \
  template PreparedRuntimeT<S> prepare_state_machine(const StateMachineT<S> &,                     \
                                                     const RuntimePreparationOptions &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
