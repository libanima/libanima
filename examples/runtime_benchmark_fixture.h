// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/prepared_runtime.h>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace runtime_benchmark {
/// Synthetic transform workload, not a visually authored character animation.
/// Both paths receive exactly these clips, controls, and playback settings.
template <class S> struct Fixture {
  std::vector<anima::SampledMotionT<S>> clips;
  std::vector<anima::CompressedMotionT<S>> packed;
  std::vector<anima::RuntimeInput> inputs;
  double dt = 1. / 60.;
};
template <class S> Fixture<S> fixture(std::size_t steps = 360, std::size_t joints = 48) {
  using namespace anima;
  if (joints < 4)
    throw std::invalid_argument("Benchmark needs four joints");
  std::vector<JointT<S>> js(joints);
  for (std::size_t j = 0; j < joints; ++j) {
    js[j].name = "joint_" + std::to_string(j);
    js[j].parent = j ? int((j - 1) / 3) : -1;
    if (j)
      js[j].rest.translation = Vec3<S>(S(.02 * int(j % 3)), S(.06), S(.01));
  }
  auto rig = std::make_shared<const SkeletonT<S>>(std::move(js));
  Fixture<S> out;
  constexpr std::size_t frames = 91;
  for (int c = 0; c < 2; ++c) {
    SampledMotionT<S> clip;
    clip.name = c ? "second" : "first";
    clip.skeleton = rig;
    clip.start = 1.5;
    clip.interval = 1. / 30.;
    clip.local.reserve(joints * frames);
    Matrix<S> morph(frames, 4);
    for (std::size_t f = 0; f < frames; ++f) {
      const double t = f * clip.interval;
      auto pose = rest_pose(rig);
      pose.local[0].translation = Vec3<S>(S((.3 + .1 * c) * t), S(.8), S(.05 * std::sin(t)));
      pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.12 * t), Vec3<S>::UnitY()));
      for (std::size_t j = 1; j < joints; ++j) {
        const auto axis = j % 3 == 0   ? Vec3<S>::UnitX().eval()
                          : j % 3 == 1 ? Vec3<S>::UnitY().eval()
                                       : Vec3<S>::UnitZ().eval();
        pose.local[j].rotation =
            Quat<S>(Eigen::AngleAxis<S>(S(.3 * std::sin(2. * t + .17 * j + c)), axis));
      }
      for (int m = 0; m < 4; ++m)
        morph(Eigen::Index(f), m) = S(.5 + .4 * std::sin(t + .2 * m + c));
      clip.local.insert(clip.local.end(), pose.local.begin(), pose.local.end());
    }
    clip.morph_weights.emplace(1, std::move(morph));
    clip.events = {{"long_event_name_that_exceeds_small_string_storage_contact", 1.7, 1.95},
                   {"long_event_name_that_exceeds_small_string_storage_action", 2.2, 2.2},
                   {"long_event_name_that_exceeds_small_string_storage_release", 4.3, 4.5}};
    validate(clip);
    out.packed.push_back(compress_motion(clip));
    out.clips.push_back(std::move(clip));
  }
  out.inputs.resize(steps);
  for (std::size_t i = 0; i < steps; ++i) {
    const double a = .25 + .2 * std::sin(i * .013);
    out.inputs[i].parameters = {{"base", 1 - a}, {"action", a}, {"switch", (i / 36) % 2 ? 1. : 0.}};
  }
  return out;
}
template <class S> anima::BlendTreeT<S> graph(const Fixture<S> &f, bool compressed) {
  using namespace anima;
  BlendTreeT<S> tree;
  if (compressed)
    tree.compressed_clips = f.packed;
  else
    tree.clips = f.clips;
  tree.nodes.resize(5);
  for (int i = 0; i < 2; ++i) {
    tree.nodes[i].kind = compressed ? BlendNodeKind::CompressedClip : BlendNodeKind::Clip;
    tree.nodes[i].clip = std::size_t(i);
    tree.nodes[i].playback.extract_root = true;
    tree.nodes[i].playback.max_event_crossings = 64;
  }
  auto &weighted = tree.nodes[2];
  weighted.kind = BlendNodeKind::Weighted;
  weighted.children = {0, 1};
  weighted.weights = {S(.5), S(.5)};
  weighted.weight_parameters = {"base", "action"};
  weighted.masks = {std::vector<S>(f.clips[0].skeleton->size(), S(1)),
                    std::vector<S>(f.clips[0].skeleton->size(), S(.75))};
  weighted.events = {TrackSelection::Merge, 0};
  auto &additive = tree.nodes[3];
  additive.kind = BlendNodeKind::Additive;
  additive.children = {2, 1};
  additive.weights = {S(1), S(.1)};
  additive.reference = sample(f.clips[0], f.clips[0].start);
  auto &layer = tree.nodes[4];
  layer.kind = BlendNodeKind::Layers;
  layer.children = {3, 0};
  layer.weights = {S(1), S(.1)};
  layer.masks = {std::vector<S>{}, std::vector<S>(f.clips[0].skeleton->size(), S(.4))};
  tree.root = 4;
  return tree;
}
template <class S> anima::StateMachineT<S> machine(const Fixture<S> &f, bool compressed) {
  using namespace anima;
  StateMachineT<S> out;
  out.states.resize(2);
  for (std::size_t i = 0; i < 2; ++i) {
    out.states[i].name = "state_" + std::to_string(i);
    if (compressed)
      out.states[i].compressed_motion = f.packed[i];
    else
      out.states[i].motion = f.clips[i];
    out.states[i].playback.extract_root = true;
    out.states[i].playback.max_event_crossings = 64;
  }
  StateTransition to_action;
  to_action.to = 1;
  to_action.minimum_time = .2;
  to_action.blend_duration = .2;
  to_action.condition = [](const RuntimeInput &input) {
    return input.parameters.at("switch") > .5;
  };
  StateTransition to_base = to_action;
  to_base.from = 1;
  to_base.to = 0;
  to_base.condition = [](const RuntimeInput &input) { return input.parameters.at("switch") <= .5; };
  out.transitions = {to_action, to_base};
  return out;
}
template <class S, class Frame>
void same_frame(const anima::ControllerFrameT<S> &a, const Frame &b) {
  using namespace anima;
  const S tolerance = std::is_same<S, float>::value ? S(3e-4) : S(2e-9);
  if (!a.pose.skeleton || !b.pose.skeleton || !compatible(*a.pose.skeleton, *b.pose.skeleton) ||
      a.root_owner != b.root_owner || a.pose.local.size() != b.pose.local.size() ||
      a.pose.morph_weights.size() != b.pose.morph_weights.size() ||
      a.events.size() != b.events.size() ||
      !a.root_delta.matrix().isApprox(b.root_delta.matrix(), tolerance))
    throw std::runtime_error("Direct/prepared runtime frame contract differs");
  for (std::size_t j = 0; j < a.pose.local.size(); ++j)
    if (!a.pose.local[j].matrix().isApprox(b.pose.local[j].matrix(), tolerance))
      throw std::runtime_error("Direct/prepared runtime pose differs");
  for (const auto &m : a.pose.morph_weights) {
    auto found = b.pose.morph_weights.find(m.first);
    if (found == b.pose.morph_weights.end() || found->second.size() != m.second.size())
      throw std::runtime_error("Direct/prepared morph layout differs");
    for (std::size_t k = 0; k < m.second.size(); ++k)
      if (std::abs(m.second[k] - found->second[k]) > tolerance)
        throw std::runtime_error("Direct/prepared morph values differ");
  }
  for (std::size_t i = 0; i < a.events.size(); ++i) {
    const auto &x = a.events[i];
    const auto &y = b.events[i];
    if (x.index != y.index || x.name != y.name || x.boundary != y.boundary || x.cycle != y.cycle ||
        x.reverse != y.reverse || std::abs(x.playback_time - y.playback_time) > 1e-10)
      throw std::runtime_error("Direct/prepared runtime events differ");
  }
}
enum class Family { Player, Graph, Machine };
inline const char *family_name(Family family) {
  return family == Family::Player ? "player" : family == Family::Graph ? "graph" : "state_machine";
}
template <class S> struct DirectState {
  anima::PlaybackStateT<S> player;
  anima::BlendTreeStateT<S> graph;
  anima::StateMachineStateT<S> machine;
};
template <class S> struct RuntimeCase {
  Family family;
  bool compressed;
  const Fixture<S> *source;
  anima::PlaybackOptions playback;
  anima::BlendTreeT<S> tree;
  anima::StateMachineT<S> states;
  std::vector<anima::RuntimeInput> inputs;
  RuntimeCase(const Fixture<S> &f, Family kind, bool packed)
      : family(kind), compressed(packed), source(&f) {
    playback.extract_root = true;
    playback.max_event_crossings = 64;
    if (family == Family::Graph)
      tree = graph(f, compressed);
    if (family == Family::Machine)
      states = machine(f, compressed);
    inputs.resize(f.inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (family == Family::Graph)
        inputs[i].parameters = {{"base", f.inputs[i].parameters.at("base")},
                                {"action", f.inputs[i].parameters.at("action")}};
      if (family == Family::Machine)
        inputs[i].parameters = {{"switch", f.inputs[i].parameters.at("switch")}};
    }
  }
  anima::PreparedRuntimeT<S> prepare() const {
    anima::RuntimePreparationOptions options;
    options.event_capacity = 64;
    if (family == Family::Graph)
      return anima::prepare_blend_tree(tree, options);
    if (family == Family::Machine)
      return anima::prepare_state_machine(states, options);
    if (compressed)
      return anima::prepare_player(source->packed[0], playback, options);
    return anima::prepare_player(source->clips[0], playback, options);
  }
  anima::ControllerFrameT<S> update(DirectState<S> &state, std::size_t step) const {
    const double dt = step ? source->dt : 0;
    if (family == Family::Graph)
      return anima::update_blend_tree(tree, state.graph, inputs.at(step), dt);
    if (family == Family::Machine)
      return anima::update_state_machine(states, state.machine, inputs.at(step), dt);
    if (compressed)
      return anima::update_player(source->packed[0], state.player, dt, playback);
    return anima::update_player(source->clips[0], state.player, dt, playback);
  }
};
} // namespace runtime_benchmark
