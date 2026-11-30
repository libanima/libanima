// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <anima/io.h>
#include <fstream>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
  bool bad = false;
  try {
    fn();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "Expected rejection");
}
template <class S> void same(const ControllerFrameT<S> &a, const ControllerFrameT<S> &b) {
  check(a.root_owner == b.root_owner && a.events.size() == b.events.size(),
        "Controller ownership/events");
  for (std::size_t i = 0; i < a.events.size(); ++i)
    check(a.events[i].name == b.events[i].name &&
              a.events[i].playback_time == b.events[i].playback_time &&
              a.events[i].reverse == b.events[i].reverse,
          "Event identity");
  for (std::size_t i = 0; i < a.pose.local.size(); ++i)
    check(a.pose.local[i].matrix().isApprox(b.pose.local[i].matrix(), S(2e-5)),
          "Pose equality after packed reload");
  check(a.root_delta.matrix().isApprox(b.root_delta.matrix(), S(2e-5)), "Root delta equality");
  check(a.pose.morph_weights.size() == b.pose.morph_weights.size(), "Morph layout");
  for (const auto &kv : a.pose.morph_weights) {
    const auto &other = b.pose.morph_weights.at(kv.first);
    check(kv.second.size() == other.size(), "Morph width");
    for (std::size_t k = 0; k < other.size(); ++k)
      check(std::abs(kv.second[k] - other[k]) < S(2e-5), "Morph equality");
  }
}
template <class S> void run(const std::filesystem::path &dir) {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[0].labels = {"role.root"};
  joints[1].name = "hand";
  joints[1].parent = 0;
  joints[1].rest.translation = {0, 1, 0};
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  m.start = 2;
  m.interval = .02;
  m.name = "archive";
  for (int f = 0; f <= 50; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation.x() = S(f * .01);
    p.local[1].rotation = rotation_exp<S>(Vec3<S>(S(.3 * std::sin(f * .1)), 0, 0));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"grip", 2.15, 2.6}};
  m.morph_weights[1] = Matrix<S>::Constant(51, 2, S(.3));
  m.morph_weights[1].col(0).setLinSpaced(S(0), S(1));
  for (bool raw : {false, true}) {
    CompressionOptions o;
    if (raw)
      o.position_tolerance = o.angular_tolerance = o.morph_tolerance = 0;
    auto packed = compress_motion(m, o);
    auto path = dir / (std::to_string(sizeof(S)) + (raw ? "-raw.anima" : "-packed.anima"));
    save_compressed_motion(path, packed);
    auto restored = load_compressed_motion<S>(path);
    check(compressed_motion_bundle(packed).metadata == compressed_motion_bundle(restored).metadata,
          "Metadata exact roundtrip");
    check(compressed_motion_bundle(packed).arrays.at("packed").bytes ==
              compressed_motion_bundle(restored).arrays.at("packed").bytes,
          "Encoded bytes exact roundtrip");
    check(restored.statistics().source_value_bytes == packed.statistics().source_value_bytes &&
              restored.statistics().descriptor_bytes == packed.statistics().descriptor_bytes,
          "Statistics restored");
    for (double speed : {1., -1.}) {
      PlaybackOptions po;
      po.speed = speed;
      po.extract_root = true;
      auto decoded = m;
      for (std::size_t f = 0; f < m.frames(); ++f) {
        auto p = sample(restored, m.start + f * m.interval);
        std::copy(p.local.begin(), p.local.end(), decoded.frame(f).begin());
        for (const auto &kv : p.morph_weights)
          for (std::size_t k = 0; k < kv.second.size(); ++k)
            decoded.morph_weights.at(kv.first)(f, k) = kv.second[k];
      }
      StateMachineT<S> a, b, reference;
      a.states = {{"one", {}, po, packed}, {"two", m, po}};
      b.states = {{"one", {}, po, restored}, {"two", m, po}};
      auto condition = [](const RuntimeInput &i) { return i.parameters.at("switch") > 0; };
      a.transitions = {{0, 1, 0, .15, condition}};
      b.transitions = a.transitions;
      reference = b;
      reference.states[0].compressed_motion.reset();
      reference.states[0].motion = decoded;
      StateMachineStateT<S> sa, sb, sr;
      for (int i = 0; i < 8; ++i) {
        RuntimeInput input{{{"switch", i > 4 ? 1. : 0.}}};
        auto actual = update_state_machine(b, sb, input, .27);
        same(update_state_machine(a, sa, input, .27), actual);
        same(update_state_machine(reference, sr, input, .27), actual);
      }
      BlendTreeT<S> ta, tb;
      ta.clips = {m};
      ta.compressed_clips = {packed};
      tb = ta;
      tb.compressed_clips = {restored};
      BlendNodeT<S> x, y, z;
      x.playback = y.playback = po;
      y.kind = BlendNodeKind::CompressedClip;
      z.children = {0, 1};
      z.weights = {S(.25), S(.75)};
      z.events = {TrackSelection::Merge, 0};
      z.reference = sample(m, m.start);
      for (auto kind : {BlendNodeKind::Weighted, BlendNodeKind::Additive, BlendNodeKind::Layers}) {
        z.kind = kind;
        ta.nodes = tb.nodes = {x, y, z};
        ta.root = tb.root = 2;
        auto tr = tb;
        tr.clips.push_back(decoded);
        tr.nodes[1].kind = BlendNodeKind::Clip;
        tr.nodes[1].clip = 1;
        BlendTreeStateT<S> sta, stb, str;
        for (int i = 0; i < 8; ++i) {
          auto actual = update_blend_tree(tb, stb, {}, .27);
          same(update_blend_tree(ta, sta, {}, .27), actual);
          same(update_blend_tree(tr, str, {}, .27), actual);
        }
      }
      a.states[0].motion = m;
      rejects([&] { update_state_machine(a, sa, {}, .1); });
    }
    auto bundle = compressed_motion_bundle(packed);
    for (auto key : {"version", "frames"}) {
      auto bad = bundle;
      bad.metadata[key] = -1;
      rejects([&] { bundle_compressed_motion<S>(bad); });
    }
    auto bad = bundle;
    bad.metadata["tracks"][0]["offset"] = 123;
    rejects([&] { bundle_compressed_motion<S>(bad); });
    bad = bundle;
    bad.metadata["tracks"][0]["width"] = 0;
    rejects([&] { bundle_compressed_motion<S>(bad); });
    bad = bundle;
    bad.metadata["interval"] = 0;
    rejects([&] { bundle_compressed_motion<S>(bad); });
    bad = bundle;
    bad.metadata["morph_nodes"] = {-1};
    rejects([&] { bundle_compressed_motion<S>(bad); });
    if (!bundle.arrays.at("packed").bytes.empty()) {
      bad = bundle;
      bad.arrays["packed"].bytes.pop_back();
      --bad.arrays["packed"].shape[0];
      rejects([&] { bundle_compressed_motion<S>(bad); });
    }
    rejects([&] { load_compressed_motion<S>(path, {32, 10}); });
    if constexpr (std::is_same<S, float>::value)
      rejects([&] { load_compressed_motion<double>(path); });
    else
      rejects([&] { load_compressed_motion<float>(path); });
    auto truncated = dir / "truncated.anima";
    std::ifstream input(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), {});
    bytes.resize(bytes.size() / 2);
    std::ofstream output(truncated, std::ios::binary);
    output.write(bytes.data(), bytes.size());
    output.close();
    rejects([&] { load_compressed_motion<S>(truncated); });
  }
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    std::filesystem::path dir = argv[1];
    std::filesystem::create_directories(dir);
    run<float>(dir);
    run<double>(dir);
    std::cout << checks << " compressed storage/controller checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
