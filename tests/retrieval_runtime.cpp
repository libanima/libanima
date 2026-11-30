// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <iostream>
#include <random>
using namespace anima;
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const char *message) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  check(caught, message);
}
template <class S> MotionAssetT<S> asset(std::string id = "walk", S speed = S(1)) {
  std::vector<JointT<S>> j(3);
  j[0].name = "root";
  j[1].name = "arm";
  j[1].parent = 0;
  j[1].rest.translation = Vec3<S>(0, 1, 0);
  j[2].name = "tip";
  j[2].parent = 1;
  j[2].rest.translation = Vec3<S>(1, 0, 0);
  MotionAssetT<S> a;
  a.id = id;
  a.motion.skeleton = std::make_shared<const SkeletonT<S>>(j);
  a.motion.start = 2;
  a.motion.interval = .1;
  for (int f = 0; f < 11; ++f) {
    auto p = rest_pose(a.motion.skeleton);
    p.local[0].translation = Vec3<S>(speed * S(f) * S(.1), S(1), 0);
    a.motion.local.insert(a.motion.local.end(), p.local.begin(), p.local.end());
  }
  a.motion.events = {{"plant", 2.2, 2.4}, {"step", 2.5, 2.5}};
  a.metadata["kind"] = id;
  ContactTrackT<S> c;
  c.skeleton = a.motion.skeleton;
  c.start = 2;
  c.end = 3;
  c.contacts = {{2, 2.1, 2.6, Vec3<S>(1, 2, 0), {}}};
  a.contacts = c;
  return a;
}
template <class S> void features_test() {
  const S eps = std::is_same<S, float>::value ? S(2e-4) : S(1e-9);
  auto a = asset<S>();
  FeatureOptions o;
  o.joints = {2};
  o.orientations = true;
  o.contacts = true;
  o.trajectory_times = {.2};
  const auto f = motion_features(a, 2.3, o);
  check(f.size() == 24, "feature layout dimension");
  check(std::abs(f[0] - 1) < eps && std::abs(f[1] - 1) < eps && std::abs(f[3] - 1) < eps,
        "root-relative position and world velocity");
  check(f[12] == 1 && std::abs(f[18] - S(.2)) < eps, "contacts and future root positions");
  auto moved = a;
  TransformT<S> t;
  t.rotation = rotation_exp<S>(Vec3<S>(0, S(.7), 0));
  t.translation = Vec3<S>(3, 0, 5);
  for (std::size_t k = 0; k < a.motion.frames(); ++k) {
    auto p = place_pose(sample(a.motion, 2 + k * .1), t);
    std::copy(p.local.begin(), p.local.end(), moved.motion.local.begin() + k * 3);
  }
  check(motion_features(moved, 2.3, o).isApprox(f, eps), "feature invariance to planar placement");
  Matrix<S> values(3, 2);
  values << 0, 5, 2, 5, 100, 99;
  FeatureVectorT<S> w(2);
  w << 4, 1;
  auto n = fit_normalization(values, {0, 1}, w);
  check(std::abs(n.mean[0] - 1) < eps && std::abs(n.scale[0] - 1) < eps && n.scale[1] == 1,
        "fit rows and constant dimensions");
  FeatureVectorT<S> v(2);
  v << 2, 5;
  auto normalized = normalize_features(v, n);
  check(std::abs(normalized[0] - 2) < eps, "weighted normalized distance");
  check(denormalize_features(normalized, n).isApprox(v, eps), "normalization inverse");
  rejects([&] { fit_normalization(values, {0, 0}); }, "duplicate fit row rejected");
  n.weights[0] = 0;
  rejects([&] { denormalize_features(v, n); }, "zero weight cannot invert");
  auto db = build_database<S>({a, asset<S>("run", S(2))}, o);
  IndexedMotionLibraryT<S> library(db);
  typename IndexedMotionLibraryT<S>::Playback playback;
  auto old = library.snapshot();
  FeatureVectorT<S> first = db.raw.row(0).transpose();
  check(library.update(playback, first, 0).frame.has_value(),
        "Indexed motion library starts playback");
  auto next = build_database<S>({asset<S>("replacement", S(3))}, o);
  library.replace(next);
  check(old->database.sources.size() == 2 && library.snapshot()->database.sources.size() == 1,
        "Independent indexed generations");
  SearchFilter absent;
  absent.sources.insert("missing");
  check(!library.update(playback, first, 0, {}, absent).frame && playback.source == old,
        "Failed replacement match preserves player");
  first = next.raw.row(0).transpose();
  check(library.update(playback, first, 0).frame.has_value() && playback.source != old,
        "Replacement playback uses the corresponding index");
  FeatureIndexT<S> index(db);
  std::mt19937 rng(44);
  std::uniform_real_distribution<double> dist(-2, 2);
  for (int trial = 0; trial < 75; ++trial) {
    FeatureVectorT<S> q = db.raw.row(trial % db.raw.rows()).transpose();
    for (int k = 0; k < q.size(); ++k)
      q[k] += S(dist(rng));
    SearchFilter filter;
    if (trial % 3 == 0)
      filter.sources = {"run"};
    if (trial % 4 == 0)
      filter.required_contacts = {2};
    if (trial % 5 == 0)
      filter.required_events = {"plant"};
    auto exact = search(db, q, 5, filter), tree = index.search(q, 5, filter);
    check(tree.exact && exact.neighbors.size() == tree.neighbors.size(), "indexed candidate count");
    for (std::size_t k = 0; k < exact.neighbors.size(); ++k)
      check(exact.neighbors[k].row == tree.neighbors[k].row &&
                std::abs(exact.neighbors[k].distance - tree.neighbors[k].distance) < eps,
            "indexed exact parity with filters and ties");
  }
  FeatureVectorT<S> q = db.raw.row(0).transpose();
  check(!index.search(q, 5, {}, 1).exact, "bounded search exposes approximation");
  SearchFilter none;
  none.sources = {"absent"};
  check(search(db, q, 1, none).neighbors.empty(), "no candidate is valid empty result");
  rejects([&] { search<S>(db, q, 1, {}, [](const auto &, const auto &) { return S(-1); }); },
          "invalid custom distance rejected");
  a.contacts->detection_valid = false;
  rejects([&] { build_database<S>({a}, o); }, "stale contacts rejected");
}
template <class S> void runtime_test() {
  const S eps = std::is_same<S, float>::value ? S(3e-4) : S(1e-8);
  const auto a = asset<S>();
  PlaybackStateT<S> state;
  PlaybackOptions p;
  p.extract_root = true;
  auto first = update_player(a.motion, state, .3, p);
  check(first.events.size() == 1 && first.events[0].boundary == EventBoundary::Begin,
        "event interval begins");
  check(first.root_owner == RootOwnership::Separate &&
            std::abs(first.root_delta.translation.x() - S(.3)) < eps &&
            std::abs(first.pose.local[0].translation.x()) < eps,
        "explicit root extraction");
  auto second = update_player(a.motion, state, .8, p);
  check(second.events.size() == 2 &&
            std::abs(state.accumulated_root.translation.x() - S(1.1)) < eps,
        "loop root continuity and event dispatch");
  auto checkpoint = state;
  auto aa = update_player(a.motion, state, .4, p);
  auto bb = update_player(a.motion, checkpoint, .4, p);
  check(aa.pose.local[0].matrix().isApprox(bb.pose.local[0].matrix(), eps) &&
            aa.events.size() == bb.events.size(),
        "playback checkpoint replay");
  state.reset();
  p.speed = -1;
  auto reverse = update_player(a.motion, state, .6, p);
  check(std::abs(state.accumulated_root.translation.x() + S(.6)) < eps &&
            reverse.events.size() == 2 && reverse.events[0].reverse,
        "reverse loop root and events");
  state.reset();
  p.speed = 1;
  p.loop = false;
  auto stop = update_player(a.motion, state, 5, p);
  check(std::abs(state.clock - 1) < eps && std::abs(stop.root_delta.translation.x() - 1) < eps,
        "nonloop clamp");
  check(update_player(a.motion, state, 1, p).events.empty(), "no repeated clamped events");
  auto saved = state;
  p.loop = true;
  p.max_event_crossings = 2;
  rejects([&] { update_player(a.motion, state, 20, p); }, "event dispatch bounded");
  check(state.clock == saved.clock, "failed update preserves state");
  StateMachineT<S> m;
  m.states = {{"walk", a.motion, {}}, {"run", asset<S>("run", 2).motion, {}}};
  m.transitions = {{0, 1, 0, .2, [](const RuntimeInput &i) {
                      auto p = i.parameters.find("run");
                      return p != i.parameters.end() && p->second > 0;
                    }}};
  std::vector<RecordedInput> input = {{.1, {}}, {.1, {{{"run", 1}}}}, {.1, {}}, {.3, {}}};
  StateMachineStateT<S> ms;
  {
    auto live = m;
    live.states[0].motion.events = {{"out", 2.15, 2.15}, {"too late", 2.34, 2.34}};
    live.states[1].motion.events = {{"in", 2.1, 2.1}, {"tail", 2.35, 2.35}};
    live.transitions[0].advance_source = true;
    live.transitions[0].events = EventPolicy::Merge;
    StateMachineStateT<S> player;
    update_state_machine(live, player, {}, .1);
    live.max_events_per_update = 2;
    const auto original_player = player;
    rejects([&] { update_state_machine(live, player, {{{"run", 1}}}, .4); },
            "Merged playback events exceed update budget");
    check(player.active == original_player.active &&
              player.player.clock == original_player.player.clock,
          "Rejected event delivery preserves state");
    live.max_events_per_update = 3;
    auto change = update_state_machine(live, player, {{{"run", 1}}}, .4);
    check(change.events.size() == 3 && change.events[0].name == "out" &&
              change.events[1].name == "in" && change.events[2].name == "tail" &&
              change.events[0].source_state == 0 && change.events[2].source_state == 1 &&
              std::abs(change.events[2].step_time - .35) < 1e-8,
          "Outgoing events or destination remainder lost during crossfade");
  }
  auto replay1 = replay(m, input, ms);
  check(ms.active == 1, "state transition");
  auto replay2 = replay(m, input, ms);
  for (std::size_t k = 0; k < input.size(); ++k)
    check(replay1[k].pose.local[0].matrix().isApprox(replay2[k].pose.local[0].matrix(), eps),
          "state machine deterministic replay");
  BlendTreeT<S> tree;
  tree.clips = {a.motion, asset<S>("run", 2).motion};
  tree.nodes.resize(3);
  tree.nodes[1].clip = 1;
  tree.nodes[2].kind = BlendNodeKind::Weighted;
  tree.nodes[2].children = {0, 1, 0};
  tree.nodes[2].weights = {1, 2, 1};
  tree.root = 2;
  BlendTreeStateT<S> ts;
  auto blended = update_blend_tree(tree, ts, {}, .2);
  check(std::abs(blended.pose.local[0].translation.x() - S(.3)) < eps &&
            std::abs(ts.players[0].clock - .2) < eps,
        "shared blend leaf updated once");
  tree.nodes[2].children = {2};
  tree.nodes[2].weights = {1};
  rejects([&] { update_blend_tree(tree, ts, {}, .1); }, "cycle rejected");
  check(std::abs(ts.players[0].clock - .2) < eps, "failed tree preserves state");
  SpringT<S> spring;
  const Vec3<S> target(1, 0, 0);
  update_spring(spring, target, S(2), .5);
  check(std::abs(spring.position.x() - S(1 - 2 / std::exp(1.))) < eps,
        "analytic critically damped spring");
  SpringT<S> split;
  update_spring(split, target, S(2), .2);
  update_spring(split, target, S(2), .3);
  check(spring.position.isApprox(split.position, eps),
        "constant target spring subdivision invariance");
  RotationSpringT<S> rotation;
  update_spring(rotation, rotation_exp<S>(Vec3<S>(0, 1, 0)), S(2), .5);
  check(std::abs(rotation_log(rotation.rotation).y() - spring.position.x()) < eps,
        "rotation spring tangent result");
  auto aimed = look_at(rest_pose(a.motion.skeleton), 1, Vec3<S>(2, 1, 0));
  check((aimed.local[1].rotation * Vec3<S>::UnitZ() - Vec3<S>::UnitX()).norm() < eps,
        "look-at local/world direction");
  PathFollowerState path;
  auto sample = follow_path<S>({{0, 0, 0}, {0, 0, 0}, {2, 0, 0}, {2, 0, 2}}, path, 1, 3);
  check((sample.position - Vec3<S>(2, 0, 1)).norm() < eps, "path arc length and duplicate points");
}
template <class S> void matching_dataset_test() {
  const S eps = std::is_same<S, float>::value ? S(5e-4) : S(1e-8);
  auto walk = asset<S>(), run = asset<S>("run", 2);
  FeatureOptions o;
  o.joints = {2};
  auto db = build_database<S>({walk, run}, o);
  FeatureIndexT<S> idx(db);
  MotionMatchingStateT<S> state;
  MotionMatchingOptions opt;
  opt.search_interval = 0;
  opt.switch_cost = 0;
  opt.transition_duration = .2;
  auto q = motion_features(walk, 2.3, o);
  auto first = update_motion_matching(db, q, state, 0, opt, {}, &idx);
  check(first.status == MatchingStatus::Matched && first.selected.source.source_id == "walk",
        "matcher initial selection");
  auto next = update_motion_matching(db, q, state, .1, opt, {}, &idx);
  check(next.status == MatchingStatus::Continued, "matching continuation");
  auto old = next.frame->pose;
  q = motion_features(run, 2.3, o);
  auto switched = update_motion_matching(db, q, state, .1, opt, {}, &idx);
  check(switched.status == MatchingStatus::Matched && switched.selected.source.source_id == "run",
        "matching switches for changed velocity");
  check(std::abs(switched.frame->pose.local[0].translation.x() - old.local[0].translation.x() -
                 S(.1)) < eps,
        "switch aligns continuing world root");
  SearchFilter impossible;
  impossible.sources = {"missing"};
  auto before = state;
  auto empty = update_motion_matching(db, q, state, .1, opt, impossible);
  check(empty.status == MatchingStatus::NoCandidate && !empty.frame && state.time == before.time,
        "no match preserves state");
  auto checkpoint = state;
  auto f = update_motion_matching(db, q, state, .1, opt),
       g = update_motion_matching(db, q, checkpoint, .1, opt);
  check(f.frame->pose.local[0].matrix().isApprox(g.frame->pose.local[0].matrix(), eps),
        "matching checkpoint replay");
  DatasetManifest manifest;
  manifest.name = "test";
  manifest.entries = {{"walk", "train", "walk.bvh", {}, {}, {}, {}},
                      {"run", "test", "run.bvh", {}, {}, {}, {}},
                      {"bad", "train", "bad.bvh", {}, {}, {}, {}}};
  auto stats = fit_partition_normalization(db, manifest, {"train"});
  check(std::abs(stats.mean[3] - 1) < eps, "partition fit excludes test velocity");
  rejects([&] { fit_partition_normalization(db, manifest, {"none"}); },
          "empty fit partition rejected");
  AssetLoaderT<S> loader = [&](const DatasetEntry &e) {
    if (e.id == "bad")
      throw std::runtime_error("intentional fixture load failure");
    return e.id == "run" ? run : walk;
  };
  ProcessingStageT<S> stage;
  stage.name = "retime";
  stage.operation = [](auto &a) { a.motion = retime(a.motion, 2); };
  auto batch = process_dataset<S>(manifest, loader, {stage});
  check(batch.outputs.size() == 2 && batch.failures.size() == 1 &&
            batch.failures[0].stage == "load" && batch.warnings.size() == 2,
        "batch failures and stale observation warnings");
  auto windows = motion_windows(walk, 4, 3, true);
  check(windows.size() == 4 && windows.back().motion.frames() == 2 &&
            std::abs(windows[1].motion.start - 2.3) < eps,
        "window source time and partial window");
  auto pairs = batch_indices(9, 4, true, 77);
  check(pairs == batch_indices(9, 4, true, 77) && pairs.size() == 3 && pairs.back().size() == 1,
        "seeded batches reproducible");
  check(batch_indices(9, 4, false, 0, true).size() == 2, "drop incomplete batch");
  auto grouped = manifest;
  for (std::size_t i = 0; i < grouped.entries.size(); ++i)
    grouped.entries[i].metadata["subject"] = i < 2 ? "one" : "two";
  auto subjects = partition_dataset(grouped, {{"train", .5}, {"test", .5}}, 42, "subject");
  check(subjects.entries[0].partition == subjects.entries[1].partition &&
            subjects.entries[0].partition != subjects.entries[2].partition,
        "Subject leaked across partitions");
  auto split = partition_dataset(manifest, {{"a", 1. / 3}, {"b", 2. / 3}}, 77);
  int count = 0;
  for (const auto &e : split.entries)
    count += e.partition == "a";
  check(count == 1, "partition sizes");
  auto augmented = augmentation_stage<S>({});
  auto x = walk, y = walk;
  augmented.operation(x);
  augmented.operation(y);
  check(x.motion.local[0].matrix().isApprox(y.motion.local[0].matrix(), eps),
        "seeded augmentation per source");
}
int main() {
  try {
    features_test<float>();
    features_test<double>();
    runtime_test<float>();
    runtime_test<double>();
    matching_dataset_test<float>();
    matching_dataset_test<double>();
    std::cout << checks << " retrieval/runtime/dataset checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
