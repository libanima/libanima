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
  CurveT<S> c;
  c.times = {0, 2};
  c.values.resize(2, 1);
  c.values << -1, 1;
  auto hits = threshold_crossings(c, S(0));
  check(hits.size() == 1 && hits[0].time == 1 && hits[0].rising,
        "Linear threshold time between keys");
  c.interpolation = Interpolation::Step;
  hits = threshold_crossings(c, S(0));
  check(hits.size() == 1 && hits[0].time == 2, "Step threshold at key");
  c.interpolation = Interpolation::CubicSpline;
  c.times = {0, 1};
  c.values << S(-.08), S(.08);
  c.in_tangents = c.out_tangents = Matrix<S>::Constant(2, 1, S(.66));
  hits = threshold_crossings(c, S(0));
  check(hits.size() == 3, "Three cubic crossings between two keys");
  for (int i = 0; i < 3; ++i)
    check(std::abs(hits[i].time - (.2 + .3 * i)) < 1e-6 && hits[i].rising == (i != 1),
          "Cubic crossing time/direction");
  c.values << S(-.25), S(-.25);
  c.out_tangents(0, 0) = 1;
  c.in_tangents(1, 0) = -1;
  hits = threshold_crossings(c, S(0));
  check(hits.empty(), "Isolated tangent touch is not a crossing");
  auto touches = threshold_crossings(c, S(0), 0, {true, true});
  check(touches.size() == 1 && touches[0].touch && touches[0].time == .5 &&
            crossing_events(touches, "up", "down", "touch")[0].name == "touch",
        "Tangency dispatch");
  c.interpolation = Interpolation::Linear;
  c.times = {0, 1, 2, 3};
  c.values.resize(4, 1);
  c.values << -1, 0, 0, -1;
  c.in_tangents.resize(0, 0);
  c.out_tangents.resize(0, 0);
  hits = threshold_crossings(c, S(0));
  check(hits.size() == 2 && hits[0].time == 1 && hits[0].rising && hits[1].time == 2 &&
            !hits[1].rising,
        "Plateau entry and exit");
  auto events = crossing_events(hits, "on", "off");
  check(events.size() == 2 && events[0].name == "on" && events[1].name == "off",
        "Named point events");
  check(crossing_events(hits, "", "off").size() == 1, "One direction can be omitted");
  PropertyTracksT<S> p;
  p.start = 0;
  p.end = 3;
  p.tracks["grip"] = c;
  CurveT<S> color;
  color.times = {0, 3};
  color.values.resize(2, 3);
  color.values << 0, 0, 0, 1, S(.5), S(.25);
  p.tracks["color"] = color;
  auto values = sample_properties(p, 1.5);
  check(values.size() == 2 && values["grip"][0] == 0 &&
            std::abs(values["color"][0] - S(.5)) < S(1e-6),
        "Named scalar/vector sampling");
  auto wrapped = sample_properties(p, -1.5, Boundary::Loop);
  check(wrapped == values, "Negative time wraps shared property timeline");
  std::vector<JointT<S>> j(1);
  j[0].name = "root";
  SampledMotionT<S> motion;
  motion.skeleton = std::make_shared<const SkeletonT<S>>(j);
  motion.interval = 3;
  motion.local = {j[0].rest, j[0].rest};
  motion.events = events;
  PlaybackStateT<S> state;
  auto frame = update_player(motion, state, 2.5);
  check(frame.events.size() == 2 && frame.events[0].playback_time == 1 &&
            frame.events[1].playback_time == 2,
        "Player dispatches subframe property events");
  PlaybackOptions reverse;
  reverse.speed = -1;
  frame = update_player(motion, state, 2, reverse);
  check(frame.events.size() == 2 && frame.events[0].name == "off" && frame.events[0].reverse,
        "Reverse property event order");
  auto pose = rest_pose(motion.skeleton);
  TransformT<S> object;
  object.translation = {S(.3), S(.2), S(-.1)};
  object.scale = {S(2), S(1), S(.5)};
  auto binding = capture_prop_attachment(pose, 0, object);
  check((prop_placement(pose, binding).matrix() - object.matrix()).norm() < S(1e-6),
        "Prop capture retains world placement and scale");
  pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), Vec3<S>::UnitY()));
  pose.local[0].translation = {S(.4), 0, 0};
  auto moved = prop_placement(pose, binding);
  check((moved.translation -
         (pose.local[0].translation + pose.local[0].rotation * object.translation))
                .norm() < S(1e-6),
        "Prop follows joint rigid frame");
  auto rebound = rebind_prop_attachment(pose, binding, 0);
  check((prop_placement(pose, rebound).matrix() - moved.matrix()).norm() < S(1e-6),
        "Prop rebind preserves current placement");
  binding.local.scale.x() = 0;
  rejects([&] { prop_placement(pose, binding); });
  rejects([&] { threshold_crossings(c, S(0), 1); });
  p.tracks[""] = c;
  rejects([&] { sample_properties(p, 0); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " property checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
