// SPDX-License-Identifier: MPL-2.0
#include <anima/prepared_runtime.h>
#include <anima/rigid.h>
#include <anima/rotations.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace anima;
int checks = 0;
std::string context;
void check(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(context + ": " + message);
}
template <class F> void rejects(F operation, const char *message) {
  bool threw = false;
  try {
    operation();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, message);
}
template <class S> S tolerance() {
  return std::is_same_v<S, float> ? S(8e-5) : S(2e-10);
}
template <class S> SampledMotionT<S> fixture(double start, double interval, int frames = 4) {
  std::vector<JointT<S>> joints(5);
  joints[0].name = "actor_root";
  joints[0].rest.translation = Vec3<S>(S(.3), S(.8), S(-.2));
  joints[0].rest.rotation = rotation_exp<S>(Vec3<S>(S(.1), S(.2), S(-.05)));
  joints[1].name = "body";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(0, S(.7), 0);
  joints[2].name = "hand";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(S(.6), S(.2), 0);
  joints[3].name = "prop_root";
  joints[3].rest.translation = Vec3<S>(S(2), S(.4), S(-.7));
  joints[3].rest.rotation = rotation_exp<S>(Vec3<S>(S(.1), S(-.15), S(.2)));
  joints[4].name = "prop_tip";
  joints[4].parent = 3;
  joints[4].rest.translation = Vec3<S>(0, 0, S(.5));
  SampledMotionT<S> motion;
  motion.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  motion.start = start;
  motion.interval = interval;
  motion.name = "Nonperiodic two-root boundary fixture";
  motion.morph_weights[1].resize(frames, 2);
  motion.morph_weights[3].resize(frames, 1);
  for (int f = 0; f < frames; ++f) {
    auto p = rest_pose(motion.skeleton);
    p.local[0].translation += Vec3<S>(S(.2 * f), S(.04 * f), S(-.12 * f));
    p.local[0].rotation = p.local[0].rotation *
                          rotation_exp<S>(Vec3<S>(S(.04 * f), S(.17 * f), S(.03 * f)));
    p.local[1].rotation = rotation_exp<S>(Vec3<S>(S(.07 * f), S(-.03 * f), S(.1 * f)));
    p.local[2].translation.z() += S(.02 * f);
    p.local[3].translation += Vec3<S>(S(-.11 * f), S(.03 * f), S(.09 * f));
    p.local[3].rotation = p.local[3].rotation *
                          rotation_exp<S>(Vec3<S>(S(.05 * f), S(-.08 * f), S(.13 * f)));
    p.local[4].rotation = rotation_exp<S>(Vec3<S>(0, S(.06 * f), 0));
    motion.local.insert(motion.local.end(), p.local.begin(), p.local.end());
    motion.morph_weights[1](f, 0) = S(.12 * f);
    motion.morph_weights[1](f, 1) = S(.7 - .08 * f);
    motion.morph_weights[3](f, 0) = S(.2 + .05 * f);
  }
  motion.events = {{"start", start, start},
                   {"support", start + interval, start + 2 * interval},
                   {"end", motion.end(), motion.end()}};
  if (frames == 1)
    motion.events = {{"single", start, start}};
  validate(motion);
  return motion;
}
template <class A, class B> void same_frame(const A &actual, const B &expected) {
  using S = typename std::decay_t<decltype(actual.pose.local[0].translation)>::Scalar;
  check(actual.root_owner == expected.root_owner, "root ownership differs");
  check((actual.root_delta.matrix() - expected.root_delta.matrix()).cwiseAbs().maxCoeff() <
            tolerance<S>(),
        "root delta differs from ordinary playback");
  check(actual.pose.local.size() == expected.pose.local.size(), "pose size differs");
  for (std::size_t j = 0; j < actual.pose.local.size(); ++j)
    check((actual.pose.local[j].matrix() - expected.pose.local[j].matrix()).cwiseAbs().maxCoeff() <
              tolerance<S>(),
          "root removal or a nonroot transform differs");
  check(actual.pose.morph_weights.size() == expected.pose.morph_weights.size(),
        "morph node count differs");
  for (const auto &entry : actual.pose.morph_weights) {
    const auto &values = expected.pose.morph_weights.at(entry.first);
    check(values.size() == entry.second.size(), "morph width differs");
    for (std::size_t i = 0; i < values.size(); ++i)
      check(std::abs(values[i] - entry.second[i]) < tolerance<S>(), "morph sample differs");
  }
  check(actual.events.size() == expected.events.size(), "event count differs");
  for (std::size_t i = 0; i < actual.events.size(); ++i) {
    const auto &a = actual.events[i];
    const auto &b = expected.events[i];
    check(a.index == b.index && std::string_view(a.name) == std::string_view(b.name) &&
              a.boundary == b.boundary && a.playback_time == b.playback_time &&
              a.cycle == b.cycle && a.reverse == b.reverse,
          "event ordering or metadata differs");
  }
}
template <class S, class Clip>
void boundary_cases(const Clip &clip, double duration, const PlaybackOptions &options) {
  const auto prepared = prepare_player(clip, options);
  const std::vector<double> clocks = {
      0., std::nextafter(duration, 0.), duration,
      std::nextafter(duration, std::numeric_limits<double>::infinity()),
      std::nextafter(2 * duration, 0.), 2 * duration,
      std::nextafter(2 * duration, std::numeric_limits<double>::infinity()),
      .37 * duration, 7.25 * duration};
  for (double clock : clocks) {
    RuntimeInstanceT<S> instance(prepared);
    PlaybackStateT<S> ordinary;
    const double dt = options.speed == 0 ? clock : clock / std::abs(options.speed);
    same_frame(instance.update({}, dt), update_player(clip, ordinary, dt, options));
    same_frame(instance.update({}, 0), update_player(clip, ordinary, 0, options));
    const double after = duration > 0 ? .31 * duration : .1;
    same_frame(instance.update({}, after), update_player(clip, ordinary, after, options));
  }
  // Repeated advancement exercises the cached accumulated placement, not only reset playback.
  RuntimeInstanceT<S> instance(prepared);
  PlaybackStateT<S> ordinary;
  for (double dt : {0., .013, .087, .2, .1, .4, .017, .683, 0.})
    same_frame(instance.update({}, dt), update_player(clip, ordinary, dt, options));
  auto checkpoint = instance;
  same_frame(instance.update({}, .123), checkpoint.update({}, .123));
  same_frame(instance.output(), update_player(clip, ordinary, .123, options));
  instance.reset();
  ordinary.reset();
  rejects([&] { instance.output(); }, "reset retained a published output");
  same_frame(instance.update({}, .037), update_player(clip, ordinary, .037, options));
}
template <class S> void options_and_boundaries() {
  for (double start : {0., 2., -2.25, 1048576.}) {
    const auto motion = fixture<S>(start, .1);
    const auto packed = compress_motion(motion);
    for (auto rotation : {RootRotation::None, RootRotation::Heading, RootRotation::Full})
      for (auto reference : {RootReference::Absolute, RootReference::Initial, RootReference::Rest})
        for (double speed : {1., -1., 1.7, -1.7})
          for (bool loop : {false, true}) {
            PlaybackOptions o;
            o.extract_root = true;
            o.loop = loop;
            o.speed = speed;
            o.root_extraction.rotation = rotation;
            o.root_extraction.reference = reference;
            o.root_extraction.translation_axes = rotation == RootRotation::Full
                                                   ? std::array<bool, 3>{true, true, true}
                                                   : std::array<bool, 3>{true, false, true};
            context = std::string(std::is_same_v<S, float> ? "float" : "double") +
                      " start=" + std::to_string(start) + " rotation=" +
                      std::to_string(int(rotation)) + " reference=" +
                      std::to_string(int(reference)) + " speed=" + std::to_string(speed) +
                      " loop=" + std::to_string(loop);
            boundary_cases<S>(motion, motion.duration(), o);
            context += " packed";
            boundary_cases<S>(packed, motion.duration(), o);
          }
  }
  const auto motion = fixture<S>(-3.7, .07, 11);
  const auto packed = compress_motion(motion);
  context = "alternate root, axes, and extraction frame";
  for (bool extracted : {false, true})
    for (double speed : {0., 1., -1.})
      for (auto axes : {std::array<bool, 3>{false, false, false},
                        std::array<bool, 3>{false, true, false},
                        std::array<bool, 3>{true, true, false}}) {
        PlaybackOptions o;
        o.extract_root = extracted;
        o.speed = speed;
        o.root = 3;
        o.root_extraction.translation_axes = axes;
        o.root_extraction.up = Eigen::Vector3d::UnitZ();
        o.root_extraction.forward = Eigen::Vector3d::UnitX();
        o.root_extraction.reference = RootReference::Rest;
        boundary_cases<S>(motion, motion.duration(), o);
        boundary_cases<S>(packed, motion.duration(), o);
      }
  context = "single-sample root extraction";
  const auto single = fixture<S>(7.1, .1, 1);
  PlaybackOptions o;
  o.extract_root = true;
  for (bool loop : {false, true}) {
    o.loop = loop;
    boundary_cases<S>(single, 0, o);
    boundary_cases<S>(compress_motion(single), 0, o);
  }
}
template <class S> void failure_atomicity() {
  context = "heading failure preserves published pose and playback state";
  auto motion = fixture<S>(0, .1, 3);
  motion.events.clear();
  for (int f : {0, 2})
    motion.frame(f)[0].rotation = Quat<S>::Identity();
  motion.frame(1)[0].rotation =
      Quat<S>(Eigen::AngleAxis<S>(S(std::acos(-1.) / 2), Vec3<S>::UnitX()));
  PlaybackOptions options;
  options.extract_root = true;
  RuntimeInstanceT<S> instance(prepare_player(motion, options));
  instance.update({}, 0);
  const auto retained = instance.output();
  auto checkpoint = instance;
  rejects([&] { instance.update({}, .1); }, "undefined heading did not throw");
  same_frame(instance.output(), retained);
  same_frame(instance.update({}, .05), checkpoint.update({}, .05));
  const auto after = instance.output();
  rejects([&] { instance.update({}, 1e16); }, "cycle range did not throw");
  same_frame(instance.output(), after);
  rejects([&] { instance.update({}, std::numeric_limits<double>::infinity()); },
          "nonfinite step did not throw");
  same_frame(instance.output(), after);
  same_frame(instance.update({}, .01), checkpoint.update({}, .01));

  context = "event overflow preserves extracted output and playback state";
  motion = fixture<S>(2, .1);
  motion.events = {{"one", 2.1, 2.1}, {"two", 2.1, 2.1}};
  RuntimePreparationOptions capacity;
  capacity.event_capacity = 1;
  RuntimeInstanceT<S> limited(prepare_player(motion, options, capacity));
  limited.update({}, .025);
  const auto published = limited.output();
  auto saved = limited;
  rejects([&] { limited.update({}, .15); }, "event capacity did not throw");
  same_frame(limited.output(), published);
  same_frame(limited.update({}, .025), saved.update({}, .025));
}
} // namespace

int main() {
  try {
    options_and_boundaries<float>();
    options_and_boundaries<double>();
    failure_atomicity<float>();
    failure_atomicity<double>();
    std::cout << checks << " prepared root sampling checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
