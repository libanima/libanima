// SPDX-License-Identifier: MPL-2.0
#include <anima/prepared_runtime.h>
#include <anima/rigid.h>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace anima;
int checks = 0;
std::string context;
void check(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F operation, const char *message) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, message);
}
template <class S> S tolerance() {
  return std::is_same_v<S, float> ? S(4e-4) : S(2e-9);
}
template <class S> SampledMotionT<S> clip(S speed = S(1)) {
  std::vector<JointT<S>> joints(4);
  joints[0].name = "root";
  joints[0].rest.translation = Vec3<S>(S(.25), S(1), 0);
  joints[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitY()));
  joints[1].name = "arm";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(0, 1, 0);
  joints[2].name = "tip";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(S(.5), 0, 0);
  joints[3].name = "prop_root";
  joints[3].rest.translation = Vec3<S>(3, 0, 0);
  SampledMotionT<S> motion;
  motion.name = "Prepared runtime fixture with motion and morph animation";
  motion.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  motion.start = 2;
  motion.interval = .125;
  for (int f = 0; f < 9; ++f) {
    auto pose = rest_pose(motion.skeleton);
    pose.local[0].translation += Vec3<S>(speed * S(.12 * f), S(.03 * std::sin(.3 * f)), S(.04 * f));
    pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2 + .07 * f), Vec3<S>::UnitY())) *
                             Quat<S>(Eigen::AngleAxis<S>(S(.02 * f), Vec3<S>::UnitX()));
    pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(speed * S(.08 * f), Vec3<S>::UnitZ()));
    pose.local[3].translation.z() = S(.02 * f);
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  }
  motion.morph_weights[1].resize(9, 2);
  motion.morph_weights[3].resize(9, 1);
  for (int f = 0; f < 9; ++f) {
    motion.morph_weights[1](f, 0) = speed * S(.07 * f);
    motion.morph_weights[1](f, 1) = S(.8 - .03 * f);
    motion.morph_weights[3](f, 0) = S(.25 + .02 * f);
  }
  motion.events = {{"an event at the start with a name longer than small string storage", 2, 2},
                   {"an extended support interval with a deliberately long name", 2.25, 2.625},
                   {"the first simultaneous event with a long name", 2.5, 2.5},
                   {"the second simultaneous event with a long name", 2.5, 2.5},
                   {"an event at the end with a deliberately long name", 3, 3}};
  return motion;
}
template <class S> void same_pose(const PoseT<S> &a, const PoseT<S> &b) {
  check(a.skeleton && b.skeleton && compatible(*a.skeleton, *b.skeleton),
        "Prepared pose preserves skeleton compatibility");
  check(a.local.size() == b.local.size(), "Prepared pose preserves transform count");
  for (std::size_t j = 0; j < a.local.size(); ++j)
    check(a.local[j].matrix().isApprox(b.local[j].matrix(), tolerance<S>()),
          "Prepared pose matches native transforms");
  check(a.morph_weights.size() == b.morph_weights.size(), "Prepared pose preserves morph nodes");
  for (const auto &entry : a.morph_weights) {
    const auto &expected = b.morph_weights.at(entry.first);
    check(entry.second.size() == expected.size(), "Prepared pose preserves morph channel counts");
    for (std::size_t i = 0; i < expected.size(); ++i)
      check(std::abs(entry.second[i] - expected[i]) < tolerance<S>(),
            "Prepared pose matches native morph values");
  }
}
template <class A, class B> void same_frame(const A &a, const B &b) {
  using S = typename std::decay_t<decltype(a.pose.local[0].translation)>::Scalar;
  same_pose(a.pose, b.pose);
  check(a.root_owner == b.root_owner &&
            a.root_delta.matrix().isApprox(b.root_delta.matrix(), tolerance<S>()),
        "Prepared frame preserves root ownership and displacement");
  check(a.events.size() == b.events.size(), "Prepared frame preserves event count");
  for (std::size_t i = 0; i < a.events.size(); ++i) {
    const auto &x = a.events[i];
    const auto &y = b.events[i];
    check(x.index == y.index && std::string_view(x.name) == std::string_view(y.name) &&
              x.boundary == y.boundary && x.playback_time == y.playback_time &&
              x.cycle == y.cycle && x.reverse == y.reverse && x.source_state == y.source_state &&
              std::abs(x.step_time - y.step_time) < 1e-12,
          "Prepared frame preserves complete ordered event records");
  }
}
template <class S> BlendTreeT<S> graph(const PlaybackOptions &playback = {}) {
  BlendTreeT<S> tree;
  tree.clips = {clip<S>()};
  tree.compressed_clips = {compress_motion(clip<S>(S(1.4)))};
  tree.nodes.resize(5);
  tree.nodes[0].playback = playback;
  tree.nodes[1].kind = BlendNodeKind::CompressedClip;
  tree.nodes[1].playback = playback;
  auto &weighted = tree.nodes[2];
  weighted.kind = BlendNodeKind::Weighted;
  weighted.children = {0, 1, 0};
  weighted.weights = {S(.4), S(.6), S(.2)};
  weighted.weight_parameters = {"walk", "reach", "duplicate"};
  weighted.masks = {{1, 1, S(.4), 1}, {1, S(.5), 1, 1}, {1, 1, 1, 1}};
  weighted.events.selection = TrackSelection::Merge;
  auto &additive = tree.nodes[3];
  additive.kind = BlendNodeKind::Additive;
  additive.children = {2, 1};
  additive.weights = {1, S(.3)};
  additive.masks = {{}, {0, 1, S(.5), 0}};
  additive.reference = sample(tree.clips[0], tree.clips[0].start);
  auto &layers = tree.nodes[4];
  layers.kind = BlendNodeKind::Layers;
  layers.children = {3, 2};
  layers.weights = {1, S(.25)};
  layers.masks = {{}, {0, S(.7), 1, S(.3)}};
  layers.events.selection = TrackSelection::Merge;
  tree.root = 4;
  return tree;
}
template <class S> StateMachineT<S> machine(const PlaybackOptions &playback = {}) {
  StateMachineT<S> result;
  AnimationStateT<S> walk;
  walk.name = "walk";
  walk.motion = clip<S>();
  walk.playback = playback;
  AnimationStateT<S> reach;
  reach.name = "reach";
  reach.compressed_motion = compress_motion(clip<S>(S(1.4)));
  reach.playback = playback;
  AnimationStateT<S> stop;
  stop.name = "stop";
  stop.motion = clip<S>(S(0));
  stop.playback = playback;
  result.states = {walk, reach, stop};
  const auto commanded = [](const char *name) {
    return [key = std::string(name)](const RuntimeInput &input) {
      const auto found = input.parameters.find(key);
      return found != input.parameters.end() && found->second > .5;
    };
  };
  // Two simultaneously eligible outgoing transitions test first-match priority.
  result.transitions = {{0, 1, .1, .4, commanded("reach")},
                        {0, 2, .1, .2, commanded("reach")},
                        {1, 2, 0, .3, commanded("stop")},
                        {2, 0, 0, 0, commanded("restart")}};
  return result;
}
template <class S, class Clip>
void player_equivalence(const Clip &motion, const PlaybackOptions &o) {
  context = std::string(std::is_same_v<S, float> ? "float " : "double ") +
            (std::is_same_v<Clip, SampledMotionT<S>> ? "sampled player" : "packed player") +
            ", rotation=" + std::to_string(int(o.root_extraction.rotation)) +
            ", reference=" + std::to_string(int(o.root_extraction.reference)) +
            ", speed=" + std::to_string(o.speed) + ", loop=" + std::to_string(o.loop);
  const auto prepared = prepare_player(motion, o);
  RuntimeInstanceT<S> instance(prepared);
  PlaybackStateT<S> state;
  rejects([&] { instance.output(); }, "Uninitialized prepared output is unavailable");
  for (double dt : {0., .125, .125, .25, .125, 1.375, 0., .375})
    same_frame(instance.update({}, dt), update_player(motion, state, dt, o));
  auto checkpoint = instance;
  same_frame(instance.update({}, .21), checkpoint.update({}, .21));
  instance.reset();
  rejects([&] { instance.output(); }, "Reset invalidates the previous published output");
  state.reset();
  same_frame(instance.update({}, .31), update_player(motion, state, .31, o));
}
template <class S> void players_test() {
  const auto motion = clip<S>();
  const auto packed = compress_motion(motion);
  for (auto rotation : {RootRotation::None, RootRotation::Heading, RootRotation::Full})
    for (auto reference : {RootReference::Absolute, RootReference::Initial, RootReference::Rest})
      for (double speed : {1., -1.})
        for (bool loop : {false, true}) {
          PlaybackOptions options;
          options.extract_root = true;
          options.speed = speed;
          options.loop = loop;
          options.root_extraction.rotation = rotation;
          options.root_extraction.reference = reference;
          options.root_extraction.translation_axes = rotation == RootRotation::Full
                                                         ? std::array<bool, 3>{true, true, true}
                                                         : std::array<bool, 3>{true, false, true};
          player_equivalence<S>(motion, options);
          player_equivalence<S>(packed, options);
        }
  PlaybackOptions options;
  player_equivalence<S>(motion, options);
  options.speed = 0;
  player_equivalence<S>(packed, options);
  options.speed = 1;
  options.extract_root = true;
  options.root_extraction.up = Eigen::Vector3d::UnitZ();
  options.root_extraction.forward = Eigen::Vector3d::UnitX();
  options.root_extraction.translation_axes = {false, true, true};
  player_equivalence<S>(motion, options);
  options.root = 3;
  player_equivalence<S>(packed, options);

  // Event boundary comparisons retain the native scaled tolerance and tie order.
  for (double boundary : {std::nextafter(.5, 0.), .5, std::nextafter(.5, 1.)}) {
    auto prepared = prepare_player(motion);
    RuntimeInstanceT<S> instance(prepared);
    PlaybackStateT<S> state;
    same_frame(instance.update({}, boundary), update_player(motion, state, boundary));
    same_frame(instance.update({}, .125), update_player(motion, state, .125));
  }
  auto single = motion;
  single.local.resize(single.skeleton->size());
  for (auto &entry : single.morph_weights)
    entry.second = entry.second.topRows(1).eval();
  single.events = {{"single frame point event", single.start, single.start}};
  player_equivalence<S>(single, {});
  player_equivalence<S>(compress_motion(single), {});
}
template <class S> void graph_test() {
  for (bool extracted : {false, true})
    for (double speed : {1., -1.}) {
      PlaybackOptions options;
      options.extract_root = extracted;
      options.speed = speed;
      auto tree = graph<S>(options);
      const auto prepared = prepare_blend_tree(tree);
      RuntimeInstanceT<S> instance(prepared);
      BlendTreeStateT<S> state;
      RuntimeInput input;
      input.parameters = {{"walk", .4}, {"reach", .6}, {"duplicate", .2}};
      for (double dt : {0., .125, .375, .2, .75}) {
        same_frame(instance.update(input, dt), update_blend_tree(tree, state, input, dt));
        check(std::abs(state.players[0].clock - state.players[1].clock) < 1e-12,
              "Shared leaves advance once despite duplicate graph paths");
      }
      input.parameters["walk"] = 0;
      input.parameters["duplicate"] = 0;
      same_frame(instance.update(input, .25), update_blend_tree(tree, state, input, .25));
      input.parameters["walk"] = 1;
      input.parameters["reach"] = 0;
      same_frame(instance.update(input, .25), update_blend_tree(tree, state, input, .25));
      auto checkpoint = instance;
      same_frame(instance.update(input, .125), checkpoint.update(input, .125));
      instance.reset();
      state.reset();
      same_frame(instance.update(input, .37), update_blend_tree(tree, state, input, .37));
      // Native merge duplicates events along repeated paths. Preparing the DAG
      // must reuse computation without deduplicating those observable records.
      if (speed > 0)
        check(instance.output().events.size() == 6,
              "Shared-leaf event multiplicity survives graph preparation");
    }

  auto source = graph<S>();
  auto expected = source;
  auto prepared = prepare_blend_tree(source);
  RuntimeInput input{{{"walk", .4}, {"reach", .6}, {"duplicate", .2}}};
  source.clips[0].local[0].translation.x() = 123;
  source.clips[0].events[0].name = "edited source";
  source.nodes[2].weights = {100, 0, 0};
  source.nodes.clear();
  source.clips.clear();
  RuntimeInstanceT<S> a(prepared), b(prepared);
  BlendTreeStateT<S> state_a, state_b;
  for (int i = 0; i < 6; ++i) {
    same_frame(a.update(input, .1), update_blend_tree(expected, state_a, input, .1));
    same_frame(b.update(input, .23), update_blend_tree(expected, state_b, input, .23));
  }
  check((a.output().pose.local[0].translation - b.output().pose.local[0].translation).norm() >
            tolerance<S>(),
        "Instances sharing one graph retain independent playback clocks");
  auto copied = a;
  prepared = {};
  a = b;
  same_frame(copied.update(input, .11), update_blend_tree(expected, state_a, input, .11));
  same_frame(a.update(input, .17), b.update(input, .17));
}
template <class S> void authored_transition_test() {
  auto slow = clip<S>(), fast = clip<S>();
  for (std::size_t f = 0; f < slow.frames(); ++f) {
    const auto offset = f * slow.skeleton->size();
    for (auto *motion : {&slow, &fast}) {
      auto &root = motion->local[offset];
      root.rotation.setIdentity();
      root.translation = Vec3<S>(S((motion == &slow ? 1 : 3) * f * slow.interval), 0, 0);
    }
  }
  slow.events = {{"outgoing", slow.start + .2, slow.start + .2}};
  fast.events = {{"incoming", fast.start + .15, fast.start + .15},
                 {"past fade", fast.start + .6, fast.start + .6}};
  for (auto policy :
       {EventPolicy::First, EventPolicy::Second, EventPolicy::Merge, EventPolicy::Drop})
    for (auto root : {TransitionRoot::Source, TransitionRoot::Destination, TransitionRoot::Blend}) {
      StateMachineT<S> sm;
      for (const auto *motion : {&slow, &fast}) {
        AnimationStateT<S> s;
        s.name = motion == &slow ? "first" : "second";
        s.motion = *motion;
        s.playback.extract_root = true;
        s.playback.loop = false;
        sm.states.push_back(std::move(s));
      }
      auto go = [](const RuntimeInput &in) { return in.parameters.count("go") != 0; };
      sm.transitions = {{0, 1, 0, .5, go, true, policy, root}};
      StateMachineStateT<S> state;
      RuntimeInstanceT<S> prepared(prepare_state_machine(sm));
      same_frame(prepared.update({}, .1), update_state_machine(sm, state, {}, .1));
      RuntimeInput input{{{"go", 1}}};
      const auto &a = prepared.update(input, .25);
      same_frame(a, update_state_machine(sm, state, input, .25));
      if (policy == EventPolicy::First)
        check(a.events.size() == 1 && a.events[0].name == "outgoing" &&
                  a.events[0].source_state == 0,
              "Outgoing state event survived a transition");
      if (root == TransitionRoot::Source)
        check(std::abs(a.root_delta.translation.x() - .25) < tolerance<S>(),
              "Source-owned root displacement");
      same_frame(prepared.update({}, .5), update_state_machine(sm, state, {}, .5));
      if (policy == EventPolicy::Second && root == TransitionRoot::Destination) {
        sm.max_events_per_update = 0;
        RuntimeInstanceT<S> limited(prepare_state_machine(sm));
        limited.update({}, .1);
        auto checkpoint = limited;
        rejects([&] { limited.update(input, .25); }, "State-machine event budget");
        same_frame(limited.update({}, .02), checkpoint.update({}, .02));
      }
    }
  slow.events = {{"late", slow.start + .8, slow.start + .8}};
  fast.events = {{"early", fast.start + .2, fast.start + .2}};
  BlendTreeT<S> tree;
  tree.clips = {slow, fast};
  tree.nodes.resize(3);
  tree.nodes[1].clip = 1;
  auto &mix = tree.nodes[2];
  mix.kind = BlendNodeKind::Weighted;
  mix.children = {0, 1};
  mix.weights = {S(.5), S(.5)};
  mix.events.selection = TrackSelection::Merge;
  tree.root = 2;
  RuntimeInstanceT<S> prepared(prepare_blend_tree(tree));
  BlendTreeStateT<S> state;
  const auto &frame = prepared.update({}, 1);
  same_frame(frame, update_blend_tree(tree, state, {}, 1));
  check(frame.events.size() == 2 && frame.events[0].name == "early" &&
            frame.events[1].name == "late",
        "Child event timestamps determine the merged order");
  state.reset();
  const auto first = update_blend_tree(tree, state, {}, .5);
  const auto second = update_blend_tree(tree, state, {}, .5);
  check(first.events.size() == 1 && second.events.size() == 1 &&
            first.events[0].name == frame.events[0].name &&
            second.events[0].name == frame.events[1].name,
        "Splitting a playback step preserves dispatched order");
}
template <class S> void state_machine_test() {
  authored_transition_test<S>();
  for (bool extracted : {false, true}) {
    PlaybackOptions options;
    options.extract_root = extracted;
    auto source = machine<S>(options);
    auto prepared = prepare_state_machine(source);
    RuntimeInstanceT<S> instance(prepared);
    StateMachineStateT<S> state;
    const std::vector<RecordedInput> sequence{{0, {}},
                                              {.1, {}},
                                              {.05, {{{"reach", 1}}}},
                                              {.05, {}},
                                              {.1, {{{"stop", 1}}}},
                                              {0, {{{"restart", 1}}}},
                                              {.3, {}},
                                              {.4, {{{"reach", 1}}}}};
    for (std::size_t i = 0; i < sequence.size(); ++i) {
      const auto &step = sequence[i];
      same_frame(instance.update(step.input, step.dt),
                 update_state_machine(source, state, step.input, step.dt));
      if (i == 2)
        check(state.active == 1, "First eligible transition takes priority");
      if (i == 4)
        check(state.active == 2 && state.blend_source.has_value(),
              "Second transition interrupts the preceding blend");
      if (i == 5)
        check(state.active == 0 && !state.blend_source,
              "Zero-duration transition selects the destination immediately");
    }
    auto checkpoint = instance;
    same_frame(instance.update({}, .13), checkpoint.update({}, .13));
    instance.reset();
    state.reset();
    same_frame(instance.update({}, .27), update_state_machine(source, state, {}, .27));
    auto snapshot = source;
    source.states.clear();
    source.transitions.clear();
    same_frame(instance.update({}, .1), update_state_machine(snapshot, state, {}, .1));
  }
  auto with_capture = machine<S>();
  with_capture.transitions.resize(1);
  with_capture.transitions[0].minimum_time = 0;
  with_capture.transitions[0].blend_duration = 0;
  with_capture.transitions[0].condition = [calls = 0](const RuntimeInput &) mutable {
    return ++calls >= 2;
  };
  const auto prepared = prepare_state_machine(with_capture);
  RuntimeInstanceT<S> first(prepared), second(prepared);
  auto native_machine = with_capture;
  StateMachineStateT<S> native_state;
  for (int step = 0; step < 3; ++step) {
    const auto native = update_state_machine(native_machine, native_state, {}, .125);
    same_frame(first.update({}, .125), native);
    same_frame(second.update({}, .125), native);
  }
  check(native_state.active == 1, "Mutable predicate fixture eventually transitions");
  first.reset();
  RuntimeInstanceT<S> fresh(prepared);
  for (int step = 0; step < 3; ++step)
    same_frame(first.update({}, .125), fresh.update({}, .125));
}
template <class S> void failures_test() {
  const auto tree = graph<S>();
  const RuntimeInput input{{{"walk", .4}, {"reach", .6}, {"duplicate", .2}}};
  RuntimeInstanceT<S> instance(prepare_blend_tree(tree));
  instance.update(input, .1);
  const auto checkpoint = instance;
  const auto published = instance.output();
  const auto *address = &instance.output();
  const auto failure = [&](const RuntimeInput &bad_input, double dt) {
    rejects([&] { instance.update(bad_input, dt); }, "Invalid prepared update rejected");
    check(&instance.output() == address, "Failed update preserves the published buffer");
    same_frame(instance.output(), published);
  };
  failure(input, -1);
  failure(input, std::numeric_limits<double>::quiet_NaN());
  auto invalid = input;
  invalid.parameters.erase("reach");
  failure(invalid, .2);
  invalid = input;
  invalid.parameters["reach"] = -1;
  failure(invalid, .2);
  invalid.parameters["reach"] = std::numeric_limits<double>::infinity();
  failure(invalid, .2);
  invalid = input;
  invalid.parameters["raech"] = 1;
  failure(invalid, .2);
  invalid = input;
  for (auto &entry : invalid.parameters)
    entry.second = 0;
  failure(invalid, .2);
  auto clean = checkpoint;
  same_frame(instance.update(input, .27), clean.update(input, .27));

  RuntimePreparationOptions capacity;
  capacity.event_capacity = 1;
  RuntimeInstanceT<S> bounded(prepare_blend_tree(tree, capacity));
  bounded.update(input, 0);
  auto bounded_checkpoint = bounded;
  const auto before_overflow = bounded.output();
  const auto *bounded_address = &bounded.output();
  rejects([&] { bounded.update(input, .37); },
          "Graph event capacity overflow rejects instead of truncating");
  check(&bounded.output() == bounded_address, "Event overflow preserves the published output view");
  same_frame(bounded.output(), before_overflow);
  same_frame(bounded.update(input, .1), bounded_checkpoint.update(input, .1));
  PlaybackOptions playback;
  playback.max_event_crossings = 1;
  RuntimeInstanceT<S> player(prepare_player(clip<S>(), playback));
  player.update({}, .1);
  auto player_checkpoint = player;
  rejects([&] { player.update({}, 1.5); },
          "Native event crossing budget also applies to prepared player");
  same_frame(player.update({}, .1), player_checkpoint.update({}, .1));

  auto transitions = machine<S>();
  transitions.states[1].playback.max_event_crossings = 1;
  RuntimeInstanceT<S> stateful(prepare_state_machine(transitions));
  stateful.update({}, .1);
  auto state_checkpoint = stateful;
  const auto before_transition = stateful.output();
  const RuntimeInput command{{{"reach", 1}}};
  rejects([&] { stateful.update(command, .7); },
          "Failed destination update rejects transition atomically");
  same_frame(stateful.output(), before_transition);
  same_frame(stateful.update(command, .1), state_checkpoint.update(command, .1));
}
template <class S> void preparation_test() {
  auto invalid = graph<S>();
  invalid.nodes[2].children[0] = 4;
  rejects([&] { prepare_blend_tree(invalid); },
          "Reachable graph cycle rejected during preparation");
  invalid = graph<S>();
  invalid.nodes[2].children[0] = 999;
  rejects([&] { prepare_blend_tree(invalid); }, "Invalid graph edge rejected during preparation");
  invalid = graph<S>();
  invalid.nodes[2].masks[0].pop_back();
  rejects([&] { prepare_blend_tree(invalid); }, "Invalid joint mask rejected during preparation");
  invalid = graph<S>();
  invalid.nodes[3].reference.reset();
  rejects([&] { prepare_blend_tree(invalid); },
          "Missing additive reference rejected during preparation");
  invalid = graph<S>();
  auto different_morphs = clip<S>();
  different_morphs.morph_weights[1].conservativeResize(9, 1);
  invalid.compressed_clips[0] = compress_motion(different_morphs);
  rejects([&] { prepare_blend_tree(invalid); },
          "Mismatched graph morph layout rejected during preparation");
  invalid = graph<S>();
  auto different_rig = clip<S>();
  auto joints = different_rig.skeleton->joints();
  joints[2].rest.translation.x() += S(.2);
  different_rig.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  invalid.compressed_clips[0] = compress_motion(different_rig);
  rejects([&] { prepare_blend_tree(invalid); },
          "Mismatched rest skeleton rejected during preparation");
  PlaybackOptions extracted;
  extracted.extract_root = true;
  invalid = graph<S>(extracted);
  invalid.nodes[1].playback.root_extraction.reference = RootReference::Initial;
  rejects([&] { prepare_blend_tree(invalid); },
          "Incompatible extraction references rejected during preparation");
  invalid = graph<S>(extracted);
  invalid.nodes[1].playback.extract_root = false;
  rejects([&] { prepare_blend_tree(invalid); },
          "Incompatible root ownership rejected during preparation");
  extracted.root = 1;
  rejects([&] { prepare_player(clip<S>(), extracted); },
          "Nontoplevel extraction root rejected during preparation");
  auto states = machine<S>();
  states.states[2].motion.morph_weights.erase(3);
  rejects([&] { prepare_state_machine(states); },
          "Inactive state morph mismatch rejected before playback");
  states = machine<S>();
  states.transitions[0].to = 999;
  rejects([&] { prepare_state_machine(states); },
          "Invalid transition destination rejected during preparation");
  states = machine<S>();
  states.transitions[0].condition = {};
  rejects([&] { prepare_state_machine(states); },
          "Empty transition predicate rejected during preparation");
  PreparedRuntimeT<S> empty;
  rejects([&] { RuntimeInstanceT<S> instance(empty); },
          "Empty prepared program cannot create an instance");
}
template <class S> void sampler_reuse_test() {
  const auto original = clip<S>();
  auto changed = original;
  changed.morph_weights.erase(1);
  changed.morph_weights[2] = Matrix<S>::Constant(9, 3, S(.7));
  changed.morph_weights[3] = Matrix<S>::Constant(9, 2, S(.2));
  auto plain = original;
  plain.morph_weights.clear();
  PoseT<S> reused;
  for (const auto *motion : std::vector<const SampledMotionT<S> *>{&original, &original, &changed,
                                                                   &original, &plain, &changed}) {
    sample(*motion, 2.37, reused);
    check(reused.morph_weights.size() == motion->morph_weights.size(),
          "Reused sampling output contains exactly the source morph nodes");
    for (const auto &entry : motion->morph_weights)
      check(reused.morph_weights.at(entry.first).size() == std::size_t(entry.second.cols()),
            "Reused sampling output resizes changed morph widths");
    same_pose(reused, sample(*motion, 2.37));
  }
  const auto packed_original = compress_motion(original);
  const auto packed_changed = compress_motion(changed);
  const auto packed_plain = compress_motion(plain);
  for (const auto *motion : {&packed_original, &packed_original, &packed_changed, &packed_original,
                             &packed_plain, &packed_changed}) {
    sample(*motion, 2.37, reused);
    same_pose(reused, sample(*motion, 2.37));
  }
}
template <class S> void shared_packed_memory_test() {
  const auto source = clip<S>();
  const auto packed = compress_motion(source);
  BlendTreeT<S> tree;
  tree.compressed_clips = {packed};
  tree.nodes.resize(3);
  tree.nodes[0].kind = tree.nodes[1].kind = BlendNodeKind::CompressedClip;
  tree.nodes[2].kind = BlendNodeKind::Weighted;
  tree.nodes[2].children = {0, 1};
  tree.nodes[2].weights = {S(.5), S(.5)};
  tree.root = 2;
  const auto one_entry = prepare_blend_tree(tree);
  tree.compressed_clips.push_back(packed);
  tree.nodes[1].clip = 1;
  const auto alias_entries = prepare_blend_tree(tree);
  tree.compressed_clips[1] = compress_motion(source);
  const auto independent_entries = prepare_blend_tree(tree);
  const auto one = one_entry.memory_statistics();
  const auto alias = alias_entries.memory_statistics();
  const auto independent = independent_entries.memory_statistics();
  check(alias.shared_bytes > one.shared_bytes,
        "Aliased clip entries retain their separate wrapper metadata");
  check(independent.shared_bytes > alias.shared_bytes,
        "Independent packed storage counts more shared payload than aliased handles");
  check(alias.shared_bytes - one.shared_bytes < independent.shared_bytes - alias.shared_bytes,
        "An extra alias counts wrapper metadata without recounting its packed backing");
  check(independent.shared_bytes - alias.shared_bytes >= packed.statistics().encoded_value_bytes,
        "Independent packed storage includes its additional encoded value payload");
  RuntimeInstanceT<S> one_instance(one_entry), alias_instance(alias_entries),
      independent_instance(independent_entries);
  const auto first = one_instance.memory_statistics();
  const auto second = alias_instance.memory_statistics();
  const auto third = independent_instance.memory_statistics();
  check(first.instance_bytes == second.instance_bytes &&
            second.instance_bytes == third.instance_bytes &&
            first.prepared_nodes == second.prepared_nodes &&
            second.prepared_nodes == third.prepared_nodes &&
            first.pose_buffers == second.pose_buffers && second.pose_buffers == third.pose_buffers,
        "Packed backing aliasing does not change equal graph instance buffer requirements");
}
template <class S> void run() {
  players_test<S>();
  context = std::is_same_v<S, float> ? "float graph" : "double graph";
  graph_test<S>();
  context = std::is_same_v<S, float> ? "float state machine" : "double state machine";
  state_machine_test<S>();
  context = std::is_same_v<S, float> ? "float failure atomicity" : "double failure atomicity";
  failures_test<S>();
  context = std::is_same_v<S, float> ? "float preparation" : "double preparation";
  preparation_test<S>();
  context = std::is_same_v<S, float> ? "float sampler reuse" : "double sampler reuse";
  sampler_reuse_test<S>();
  context = std::is_same_v<S, float> ? "float shared packed memory" : "double shared packed memory";
  shared_packed_memory_test<S>();
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Prepared runtime behavior: " << checks << " checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << context << ": " << error.what() << '\n';
    return 1;
  }
}
