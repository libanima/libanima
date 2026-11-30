// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/matching.h>
#include <cmath>
#include <iostream>
#include <limits>

using namespace anima;
namespace {
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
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
template <class S> FeatureDatabaseT<S> database() {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "hand";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(0, 1, 0);
  auto skeleton = std::make_shared<const SkeletonT<S>>(joints);
  std::vector<MotionAssetT<S>> assets(2);
  for (std::size_t c = 0; c < assets.size(); ++c) {
    auto &a = assets[c];
    a.id = c ? "carry" : "walk";
    a.motion.skeleton = skeleton;
    a.motion.start = c ? 100 : 10;
    a.motion.interval = .125;
    for (int f = 0; f <= 16; ++f) {
      auto pose = rest_pose(skeleton);
      pose.local[0].translation.x() = S(f * .125 * (c + 1));
      a.motion.local.insert(a.motion.local.end(), pose.local.begin(), pose.local.end());
    }
  }
  assets[0].motion.events = {{"origin", 10, 10},         {"hold", 10, 10.5},
                             {"step", 10.25, 10.25},     {"first tie", 10.5, 10.5},
                             {"second tie", 10.5, 10.5}, {"carry", 10.75, 11.25},
                             {"skipped", 11.5, 11.5},    {"last", 12, 12}};
  assets[1].motion.events = {{"past", 100.125, 100.125},
                             {"landing marker", 100.5, 100.5},
                             {"held", 100.25, 101},
                             {"destination step", 100.75, 100.75},
                             {"destination last", 102, 102}};
  FeatureExtractorT<S> extractor = [](const MotionAssetT<S> &a, double time) {
    FeatureVectorT<S> value(2);
    value << S(time - a.motion.start), S(a.id == "walk" ? 0 : 1);
    return value;
  };
  return build_database<S>(assets, {}, 1, {}, {}, extractor);
}
template <class S>
void unchanged(const MotionMatchingStateT<S> &a, const MotionMatchingStateT<S> &b) {
  check(a.initialized == b.initialized && a.clip == b.clip && a.time == b.time &&
            a.elapsed == b.elapsed && a.since_search == b.since_search &&
            a.transition_elapsed == b.transition_elapsed &&
            a.time_compensation == b.time_compensation &&
            bool(a.transition) == bool(b.transition) && bool(a.output) == bool(b.output),
        "Rejected matching update preserves clocks, source, and transition");
  check(a.placement.matrix().isApprox(b.placement.matrix(), S(0)),
        "Rejected matching update preserves placement");
  if (a.output)
    for (std::size_t j = 0; j < a.output->local.size(); ++j)
      check(a.output->local[j].matrix().isApprox(b.output->local[j].matrix(), S(0)),
            "Rejected matching update preserves pose");
}
void same_event(const DispatchedEvent &a, const DispatchedEvent &b) {
  check(a.index == b.index && a.name == b.name && a.boundary == b.boundary &&
            std::abs(a.playback_time - b.playback_time) < 1e-11 && a.cycle == b.cycle &&
            a.reverse == b.reverse,
        "Event identities, boundaries, order, and timestamps agree");
}
template <class S> void test() {
  const auto db = database<S>();
  {
    auto sources = db.sources;
    ContactTrackT<S> track;
    track.skeleton = sources[0].motion.skeleton;
    track.start = 10;
    track.end = 12;
    track.detection_valid = false;
    track.contacts = {{0, 10, 12, Vec3<S>::Zero(), {}}};
    sources[0].contacts = track;
    auto pose_db = build_database<S>(sources, {}, 1, {}, {}, db.extractor);
    MotionMatchingStateT<S> state;
    auto q = pose_db.extractor(sources[0], 10);
    update_motion_matching(pose_db, q, state, 0);
    auto continued = update_motion_matching(pose_db, q, state, .01);
    check(state.initialized && continued.frame && !continued.selected.source.contacts_observed &&
              continued.selected.source.contacts.empty(),
          "Pose-only matching omits stale labels on continuation");
  }
  const FeatureIndexT<S> index(db);
  MotionMatchingOptions options;
  options.search_interval = 0;
  options.switch_cost = 0;
  options.min_remaining = 0;
  options.transition_duration = .5;
  MotionMatchingStateT<S> state;
  auto query = [&](std::size_t clip, double phase) {
    return db.extractor(db.sources[clip], db.sources[clip].motion.start + phase);
  };
  auto step = [&](std::size_t clip, double phase, double dt) {
    auto result = update_motion_matching(db, query(clip, phase), state, dt, options, {}, &index);
    check(result.frame.has_value(), "Matching returned a frame");
    check(result.frame->events.size() == result.source_events.size(),
          "Controller events have aligned source provenance");
    for (std::size_t i = 0; i < result.source_events.size(); ++i)
      same_event(result.frame->events[i], result.source_events[i].event);
    return result;
  };
  auto first = step(0, 0, 0);
  check(first.status == MatchingStatus::Matched && first.frame->events.empty(),
        "Initial selection does not invent crossing events");
  check(first.active_events.size() == 1 && first.active_events[0].name == "hold" &&
            first.active_events[0].begin == 10 && first.active_events[0].end == 10.5,
        "Initial held interval is visible without a fabricated Begin");
  auto a = step(0, .25, .25);
  check(a.status == MatchingStatus::Continued && a.source_events.size() == 1 &&
            a.source_events[0].event.name == "step" && a.source_events[0].clip == 0 &&
            a.source_events[0].source_id == "walk" && a.source_events[0].source_time == 10.25 &&
            a.source_events[0].event.playback_time == .25,
        "Source event has independent source and controller timestamps");
  check(a.source_events[0].event.boundary == EventBoundary::Begin &&
            a.source_events[0].event.cycle == 0 && !a.source_events[0].event.reverse,
        "Point event has the forward nonloop player encoding");
  auto b = step(0, .5, .25);
  check(b.source_events.size() == 3 && b.source_events[0].event.name == "hold" &&
            b.source_events[0].event.boundary == EventBoundary::End &&
            b.source_events[1].event.name == "first tie" &&
            b.source_events[2].event.name == "second tie" && b.active_events.empty(),
        "Endpoint is included once and tied markers retain source order");
  auto switching = step(1, .5, .25);
  check(switching.status == MatchingStatus::Matched && state.clip == 1 &&
            switching.source_events.size() == 1 && switching.source_events[0].source_id == "walk" &&
            switching.source_events[0].event.name == "carry" &&
            switching.source_events[0].event.boundary == EventBoundary::Begin &&
            switching.source_events[0].event.playback_time == .75,
        "Switch preserves the outgoing interval actually traversed");
  check(switching.active_events.size() == 1 && switching.active_events[0].source_id == "carry" &&
            switching.active_events[0].clip == 1 && switching.active_events[0].name == "held",
        "Switch exposes destination held intervals independently of outgoing events");
  auto destination = step(1, .75, .25);
  check(destination.source_events.size() == 1 &&
            destination.source_events[0].event.name == "destination step" &&
            destination.source_events[0].source_time == 100.75 &&
            destination.source_events[0].event.playback_time == 1,
        "Transition dispatches selected source only, without replaying its entry marker");
  auto end = step(1, 1, .25);
  check(end.source_events.size() == 1 && end.source_events[0].event.name == "held" &&
            end.source_events[0].event.boundary == EventBoundary::End &&
            end.active_events.empty() && !state.transition,
        "Destination interval ends once when inertial transition completes");
  auto jump = step(0, .875, 0);
  check(jump.source_events.empty() && jump.active_events.size() == 1 &&
            jump.active_events[0].name == "carry",
        "Zero-time backward source jump exposes held interval without fabricated crossings");
  check(step(0, 1, .125).source_events.empty(), "Continuation after jump does not duplicate Begin");
  check(step(0, 1.25, .25).source_events[0].event.boundary == EventBoundary::End,
        "Entered interval still emits its actual ending");
  auto skip = step(0, 1.875, .125);
  check(skip.status == MatchingStatus::Matched && skip.source_events.empty(),
        "Same-clip forward jump does not emit skipped markers");
  check(step(0, 2, .125).source_events[0].event.name == "last",
        "Clip endpoint marker is dispatched");
  check(step(0, 2, 100).source_events.empty(), "Clamped source does not repeat endpoint events");

  state.reset();
  step(0, 0, 2);
  check(step(0, .25, .25).source_events[0].event.playback_time == 2.25,
        "Controller event clock includes elapsed initialization time");
  state.reset();
  step(0, 0, 0);
  auto saved = state;
  SearchFilter impossible;
  impossible.sources = {"missing"};
  auto empty = update_motion_matching(db, query(0, 1), state, 1, options, impossible);
  check(empty.status == MatchingStatus::NoCandidate && !empty.frame &&
            empty.source_events.empty() && empty.active_events.empty(),
        "NoCandidate returns no events or held-interval snapshot");
  unchanged(state, saved);
  options.max_event_crossings = 2;
  rejects([&] { step(0, 1.5, 1.5); }, "Crossing overflow rejects without truncating output");
  unchanged(state, saved);
  options.max_event_crossings = 100;
  auto full = step(0, 1.5, 1.5);
  check(full.source_events.size() == 7, "Successful retry includes every uncommitted event");
  saved = state;
  options.max_event_crossings = 0;
  rejects([&] { step(0, 1.75, .25); }, "Zero event budget rejected");
  unchanged(state, saved);
  options.max_event_crossings = 100;
  rejects([&] { step(0, 1.75, -1); }, "Negative dt rejected");
  rejects([&] { step(0, 1.75, std::numeric_limits<double>::infinity()); }, "Nonfinite dt rejected");
  unchanged(state, saved);
  ContactScheduleT<S> invalid;
  rejects(
      [&] {
        update_motion_matching(db, query(0, 2), state, .5, options, {},
                               static_cast<const FeatureIndexT<S> *>(nullptr),
                               FeatureDistanceT<S>{}, &invalid);
      },
      "Failure after event collection preserves state");
  unchanged(state, saved);
  auto duplicate = state;
  const auto replay_a = step(0, 2, .5);
  const auto replay_b = update_motion_matching(db, query(0, 2), duplicate, .5, options);
  check(replay_a.source_events.size() == replay_b.source_events.size(),
        "Indexed and exact checkpoint replay have equal event count");
  for (std::size_t i = 0; i < replay_a.source_events.size(); ++i) {
    same_event(replay_a.source_events[i].event, replay_b.source_events[i].event);
    check(replay_a.source_events[i].source_time == replay_b.source_events[i].source_time,
          "Checkpoint replay preserves source timestamp");
  }
  state.reset();
  step(0, 0, 0);
  state.elapsed = std::numeric_limits<double>::max();
  saved = state;
  rejects([&] { step(0, 2, std::numeric_limits<double>::max()); }, "Clock overflow rejected");
  unchanged(state, saved);

  // Independently compare arbitrary time subdivision with the existing player's
  // externally observable contract, including floating-point boundary tolerance.
  state.reset();
  step(0, 0, 0);
  PlaybackStateT<S> playback;
  PlaybackOptions player_options;
  player_options.loop = false;
  update_player(db.sources[0].motion, playback, 0, player_options);
  std::size_t count = 0;
  for (int i = 0; i < 80; ++i) {
    const double dt = .03;
    const auto observed = step(0, std::min(2., state.time - 10 + dt), dt);
    const auto expected = update_player(db.sources[0].motion, playback, dt, player_options);
    check(observed.source_events.size() == expected.events.size(),
          "Arbitrary update subdivision matches nonloop player event count");
    for (std::size_t j = 0; j < expected.events.size(); ++j)
      same_event(observed.frame->events[j], expected.events[j]);
    count += expected.events.size();
  }
  check(count == 8, "Each authored boundary after the initial time was traversed exactly once");
}
} // namespace
int main() {
  try {
    test<float>();
    test<double>();
    std::cout << checks << " motion-matching event checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << "After " << checks << " checks: " << error.what() << '\n';
    return 1;
  }
}
