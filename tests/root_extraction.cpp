// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "Expected rejection");
}
template <class S> void run() {
  std::vector<JointT<S>> j(3);
  j[0].name = "root";
  j[1].name = "child";
  j[1].parent = 0;
  j[1].rest.translation = {0, 1, 0};
  j[2].name = "prop";
  j[2].rest.translation = {1, 0, 0};
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(j);
  m.start = 2;
  m.interval = .1;
  for (int f = 0; f <= 10; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation = {S(2 + .1 * f), S(1 + .03 * f), S(-1 + .05 * f)};
    p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2 + .02 * f), Vec3<S>::UnitY())) *
                          Quat<S>(Eigen::AngleAxis<S>(S(.1 + .01 * f), Vec3<S>::UnitX()));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  for (auto reference : {RootReference::Absolute, RootReference::Initial, RootReference::Rest})
    for (auto rotation : {RootRotation::None, RootRotation::Heading, RootRotation::Full})
      for (bool all : {false, true}) {
        RootExtractionOptions o;
        o.reference = reference;
        o.rotation = rotation;
        o.translation_axes = {true, true, false};
        auto split = extract_root_motion(m, 0, o, all);
        auto restored = apply_root_motion(split.in_place, split.root);
        for (std::size_t f = 0; f < m.frames(); ++f)
          for (int k = 0; k < 3; ++k)
            check((restored.frame(f)[k].matrix() - m.frame(f)[k].matrix()).norm() < S(2e-5),
                  "Root extraction reconstructs all local transforms");
        if (reference == RootReference::Initial)
          check((split.root.transforms.front().matrix() - Mat4<S>::Identity()).norm() < S(1e-5),
                "Initial reference starts at identity");
        if (rotation == RootRotation::None)
          check(split.root.transforms.back().rotation.angularDistance(Quat<S>::Identity()) <
                    S(1e-6),
                "No rotation extraction");
      }
  RootExtractionOptions o;
  o.rotation = RootRotation::Full;
  o.reference = RootReference::Initial;
  o.translation_axes = {true, true, true};
  auto split = extract_root_motion(m, 0, o, true);
  check((split.in_place.frame(10)[0].matrix() - m.frame(0)[0].matrix()).norm() < S(1e-5),
        "Full initial-relative extraction keeps initial placement");
  auto packed = compress_motion(m);
  for (double speed : {1., -1.}) {
    PlaybackOptions playback;
    playback.extract_root = true;
    playback.root_extraction = o;
    playback.speed = speed;
    PlaybackStateT<S> state, packed_state;
    for (int f = 0; f < 15; ++f) {
      auto result = update_player(m, state, .17, playback);
      auto compressed = update_player(packed, packed_state, .17, playback);
      double phase = std::fmod(state.clock, m.duration());
      if (phase < 0)
        phase += m.duration();
      check((result.pose.local[0].matrix() - m.frame(0)[0].matrix()).norm() < S(2e-5),
            "Runtime relative full extraction keeps root stationary across loops");
      check((state.accumulated_root.matrix() - packed_state.accumulated_root.matrix()).norm() <
                S(.001),
            "Packed configurable root agrees");
      check(compressed.root_owner == RootOwnership::Separate, "Packed root ownership");
    }
  }
  o.reference = RootReference::Absolute;
  o.rotation = RootRotation::Heading;
  o.up = {0, 0, 1};
  o.forward = {0, 1, 0};
  auto zup = m;
  for (std::size_t f = 0; f < zup.frames(); ++f)
    zup.frame(f)[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ()));
  auto zsplit = extract_root_motion(zup, 0, o);
  check(zsplit.root.transforms[0].rotation.angularDistance(zup.frame(0)[0].rotation) < S(1e-5),
        "Z-up heading");
  o.up = {0, 2, 0};
  rejects([&] { extract_root_motion(m, 0, o); });
  rejects([&] { extract_root_motion(m, 1); });
  StateMachineT<S> machine;
  machine.states = {{"a", m, {}}, {"b", m, {}}};
  for (auto &state : machine.states)
    state.playback.extract_root = true;
  machine.states[1].playback.root_extraction.rotation = RootRotation::Full;
  StateMachineStateT<S> state;
  rejects([&] { update_state_machine(machine, state, {}, .1); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " root extraction checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
