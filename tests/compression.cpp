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
  for (int i = 0; i < 3; ++i) {
    j[i].name = "node" + std::to_string(i);
    j[i].parent = i - 1;
    j[i].rest.translation = Vec3<S>(i ? S(.4) : 0, 0, 0);
  }
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(j);
  m.start = 2;
  m.interval = .01;
  m.name = "Packed test";
  for (int f = 0; f <= 200; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation.x() = S(.01 * f);
    p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.003 * f), Vec3<S>::UnitY()));
    p.local[1].rotation =
        Quat<S>(Eigen::AngleAxis<S>(S(.7 * std::sin(.05 * f)), Vec3<S>(1, 2, 3).normalized()));
    if (f % 2)
      p.local[1].rotation.coeffs() *= S(-1);
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"start", 2, 2}, {"stance", 2.2, 2.7}, {"end", 4, 4}};
  m.morph_weights[2].resize(201, 2);
  for (int f = 0; f <= 200; ++f) {
    m.morph_weights[2](f, 0) = S(.5 + .3 * std::sin(.07 * f));
    m.morph_weights[2](f, 1) = S(.25);
  }
  auto c = compress_motion(m);
  const auto &s = c.statistics();
  check(c.frames() == m.frames() && c.start() == m.start && c.end() == m.end() &&
            c.name() == m.name && c.events().size() == m.events.size(),
        "Metadata retained");
  check(s.constant_tracks > 0 && s.quantized_tracks > 0, "Constant and packed tracks used");
  check(s.encoded_value_bytes + s.descriptor_bytes < s.source_value_bytes,
        "Clip storage including descriptors reduced");
  check(s.max_position_error < 1e-4 && s.max_angular_error < 1e-3 && s.max_morph_error < 1e-4,
        "Recorded local error bounds");
  PoseT<S> out;
  for (int f = 460; f >= -50; --f) {
    double time = m.start + f * .005;
    auto a = sample(m, time, Boundary::Loop);
    sample(c, time, out, Boundary::Loop);
    auto pa = joint_positions(a), pb = joint_positions(out);
    for (int k = 0; k < 3; ++k)
      check((pa[k] - pb[k]).norm() < S(2e-4),
            "Intermediate reverse seeks retain hierarchy positions");
    check(std::abs(a.morph_weights.at(2)[0] - out.morph_weights.at(2)[0]) < S(1e-4),
          "Morph interpolation");
  }
  check(sample(c, m.start - 10).local[0].translation.isApprox(m.frame(0)[0].translation, S(1e-5)),
        "Clamp first frame");
  check(sample(c, m.end() + 10).local[0].translation.isApprox(m.frame(200)[0].translation, S(1e-5)),
        "Clamp last frame");
  for (double speed : {1., -1.}) {
    PlaybackOptions options;
    options.speed = speed;
    options.extract_root = true;
    PlaybackStateT<S> a, b;
    for (int step = 0; step < 12; ++step) {
      auto x = update_player(m, a, .37, options), y = update_player(c, b, .37, options);
      check(x.events.size() == y.events.size(), "Loop/reverse event count");
      for (std::size_t i = 0; i < x.events.size(); ++i)
        check(x.events[i].name == y.events[i].name &&
                  x.events[i].playback_time == y.events[i].playback_time &&
                  x.events[i].reverse == y.events[i].reverse,
              "Exact compressed event identity/time");
      check((x.root_delta.translation - y.root_delta.translation).norm() < S(2e-4),
            "Compressed loop root delta");
      check(x.root_delta.rotation.angularDistance(y.root_delta.rotation) < S(2e-4),
            "Compressed loop heading");
    }
  }
  CompressionOptions strict;
  strict.position_tolerance = 0;
  strict.angular_tolerance = 0;
  strict.morph_tolerance = 0;
  auto raw = compress_motion(m, strict);
  check(raw.statistics().raw_tracks >= 3, "Insufficient precision falls back to raw tracks");
  auto single = crop(m, 0, 1);
  auto one = compress_motion(single);
  check(one.frames() == 1 && sample(one, -100, Boundary::Loop).local.size() == 3,
        "Single-frame loop");
  rejects([&] { sample(CompressedMotionT<S>{}, 0); });
  rejects([&] { sample(c, std::numeric_limits<double>::infinity()); });
  strict.angular_tolerance = -1;
  rejects([&] { compress_motion(m, strict); });
  m.morph_weights.clear();
  auto no_morph = compress_motion(m);
  sample(no_morph, 2, out);
  check(out.morph_weights.empty(), "Output reuse clears previous morphs");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " compression checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
