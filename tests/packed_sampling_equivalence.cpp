// SPDX-License-Identifier: MPL-2.0
#include "../src/compression_internal.h"
#include <anima/compression.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

using namespace anima;
namespace {
using detail::PackedMode;
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, "Invalid sampling request must fail");
}

// Independent scalar decoder and normalized SLERP from the pre-optimization
// sampler. Do not call sample(), its helpers, or anima::slerp in this oracle.
template <class S> S baseline_scalar(const detail::CompressedData<S> &d,
                                     const detail::PackedTrack<S> &track, std::size_t frame,
                                     std::size_t component) {
  if (track.mode == PackedMode::Constant)
    return track.low[component];
  if (track.mode == PackedMode::Raw) {
    S value;
    std::memcpy(&value,
                d.bytes.data() + track.offset + (frame * track.width + component) * sizeof(S),
                sizeof(S));
    return value;
  }
  const auto offset = track.offset + 2 * (frame * track.width + component);
  const auto code = std::uint16_t(d.bytes[offset]) | (std::uint16_t(d.bytes[offset + 1]) << 8);
  return S(double(track.low[component]) + double(track.range[component]) * double(code) / 65535.);
}
template <class S> Quat<S> baseline_normalized(Quat<S> q) {
  const S norm = q.coeffs().stableNorm();
  if (!q.coeffs().allFinite() || !std::isfinite(norm) || norm <= std::numeric_limits<S>::min())
    throw std::invalid_argument("Invalid oracle quaternion");
  q.coeffs() /= norm;
  return q;
}
template <class S>
Quat<S> baseline_rotation(const detail::CompressedData<S> &d,
                           const detail::PackedTrack<S> &track, std::size_t frame) {
  Quat<S> q;
  if (track.mode != PackedMode::Quaternion) {
    for (int k = 0; k < 4; ++k)
      q.coeffs()[k] = baseline_scalar(d, track, frame, k);
    return q;
  }
  const auto offset = track.offset + 7 * frame;
  const int largest = d.bytes[offset];
  double sum = 0;
  int stored = 0;
  for (int k = 0; k < 4; ++k)
    if (k != largest) {
      const auto at = offset + 1 + 2 * stored++;
      const auto code = std::uint16_t(d.bytes[at]) | (std::uint16_t(d.bytes[at + 1]) << 8);
      const double v = (double(code) / 65535. * 2 - 1) / std::sqrt(2.);
      q.coeffs()[k] = S(v);
      sum += v * v;
    }
  q.coeffs()[largest] = S(std::sqrt(std::max(0., 1 - sum)));
  return baseline_normalized(q);
}
template <class S>
PoseT<S> baseline_sample(const CompressedMotionT<S> &clip, double time, Boundary boundary) {
  const auto &d = detail::CompressionAccess::get(clip);
  double t = time - d.start, duration = (d.frames - 1) * d.interval;
  if (boundary == Boundary::Loop && duration > 0) {
    t = std::fmod(t, duration);
    if (t < 0)
      t += duration;
  } else
    t = std::clamp(t, 0., duration);
  const double x = t / d.interval;
  const auto a = std::min(std::size_t(std::floor(x)), d.frames - 1),
             b = std::min(a + 1, d.frames - 1);
  const S w = S(x - a);
  PoseT<S> out;
  out.skeleton = d.skeleton;
  out.local.resize(d.skeleton->size());
  for (std::size_t j = 0; j < out.local.size(); ++j) {
    for (int k = 0; k < 3; ++k) {
      out.local[j].translation[k] = (1 - w) * baseline_scalar(d, d.tracks[3 * j], a, k) +
                                    w * baseline_scalar(d, d.tracks[3 * j], b, k);
      out.local[j].scale[k] = (1 - w) * baseline_scalar(d, d.tracks[3 * j + 2], a, k) +
                              w * baseline_scalar(d, d.tracks[3 * j + 2], b, k);
    }
    const auto qa = baseline_normalized(baseline_rotation(d, d.tracks[3 * j + 1], a));
    const auto qb = baseline_normalized(baseline_rotation(d, d.tracks[3 * j + 1], b));
    out.local[j].rotation = baseline_normalized(qa.slerp(w, qb));
  }
  for (std::size_t i = 0; i < d.morph_nodes.size(); ++i) {
    const auto &track = d.tracks[3 * out.local.size() + i];
    auto &values = out.morph_weights[d.morph_nodes[i]];
    values.resize(track.width);
    for (std::size_t k = 0; k < values.size(); ++k)
      values[k] = (1 - w) * baseline_scalar(d, track, a, k) +
                  w * baseline_scalar(d, track, b, k);
  }
  return out;
}

void append16(std::vector<std::uint8_t> &bytes, std::uint16_t value) {
  bytes.push_back(std::uint8_t(value));
  bytes.push_back(std::uint8_t(value >> 8));
}
template <class S> void append_raw(std::vector<std::uint8_t> &bytes, S value) {
  const auto at = bytes.size();
  bytes.resize(at + sizeof(S));
  std::memcpy(bytes.data() + at, &value, sizeof(S));
}
template <class S>
void constant(detail::CompressedData<S> &d, const std::vector<S> &values) {
  detail::PackedTrack<S> track;
  track.offset = d.bytes.size();
  track.width = values.size();
  track.low = values;
  d.tracks.push_back(track);
}
template <class S, class F>
void raw(detail::CompressedData<S> &d, std::size_t width, F value) {
  detail::PackedTrack<S> track;
  track.mode = PackedMode::Raw;
  track.offset = d.bytes.size();
  track.width = width;
  for (std::size_t frame = 0; frame < d.frames; ++frame)
    for (std::size_t k = 0; k < width; ++k)
      append_raw(d.bytes, S(value(frame, k)));
  d.tracks.push_back(track);
}
template <class S>
void quantized(detail::CompressedData<S> &d, const std::vector<S> &low,
                const std::vector<S> &range) {
  detail::PackedTrack<S> track;
  track.mode = PackedMode::Quantized;
  track.offset = d.bytes.size();
  track.width = low.size();
  track.low = low;
  track.range = range;
  for (std::size_t frame = 0; frame < d.frames; ++frame)
    for (std::size_t k = 0; k < low.size(); ++k) {
      const auto code = frame == 0 ? 0 : frame + 1 == d.frames ? 65535 :
                        (10429 * frame + 7919 * k) % 65536;
      append16(d.bytes, std::uint16_t(code));
    }
  d.tracks.push_back(track);
}
template <class S> CompressedMotionT<S> fixture(std::size_t frames = 9) {
  auto d = std::make_shared<detail::CompressedData<S>>();
  std::vector<JointT<S>> joints(4);
  for (int j = 0; j < 4; ++j) {
    joints[j].name = "joint" + std::to_string(j);
    joints[j].parent = j - 1;
  }
  d->skeleton = std::make_shared<const SkeletonT<S>>(joints);
  d->start = -2.375;
  d->interval = .2;
  d->frames = frames;
  d->name = "Packed modes and signed scales";
  d->events = {{"sample", d->start, d->start}};
  constant(*d, {S(.17), S(-2.31), S(5.79)});
  auto q = baseline_normalized(Quat<S>(S(.67), S(.2), S(-.3), S(.5)));
  q.coeffs() *= S(1.00002); // A valid restored, nearly unit constant must still normalize.
  constant(*d, {q.x(), q.y(), q.z(), q.w()});
  constant(*d, {S(-.23), S(1.7), S(-3.2)});
  raw(*d, 3, [](std::size_t f, std::size_t k) { return .137 * f - .413 * k; });
  const auto rotation_value = [](std::size_t f, std::size_t k) {
    const std::array<double, 9> angles = {0, 1e-8, .2, 3.141582653589793,
                                         -3.141582653589793, -.5, .6, 1.5, -1.6};
    Quat<S> value(Eigen::AngleAxis<S>(S(angles[f % angles.size()]),
                                      Vec3<S>(S(1), S(2), S(-3)).normalized()));
    value.coeffs() *= S(f % 2 ? -1.00001 : 1.00001);
    return value.coeffs()[k];
  };
  raw(*d, 4, rotation_value);
  raw(*d, 3, [](std::size_t f, std::size_t k) {
    return k == 0 ? .37 + .11 * f : k == 1 ? -.78 - .03 * f : 2.1 + std::sin(.7 * f);
  });
  quantized(*d, {S(-42), S(.03), S(7)}, {S(128), S(0), S(.71)});
  detail::PackedTrack<S> rotation_track;
  rotation_track.mode = PackedMode::Quaternion;
  rotation_track.offset = d->bytes.size();
  rotation_track.width = 4;
  for (std::size_t f = 0; f < frames; ++f) {
    d->bytes.push_back(std::uint8_t(f % 4)); // Exercise each reconstructed component.
    append16(d->bytes, std::uint16_t(32768 + 113 * f));
    append16(d->bytes, std::uint16_t(45000 - 97 * f));
    append16(d->bytes, std::uint16_t(19000 + 251 * f));
  }
  d->tracks.push_back(rotation_track);
  quantized(*d, {S(-5), S(-2), S(.2)}, {S(1), S(.5), S(1.7)});
  raw(*d, 3, [](std::size_t f, std::size_t k) { return std::sin(.37 * f + .61 * k); });
  raw(*d, 4, [](std::size_t f, std::size_t k) {
    Quat<S> value(Eigen::AngleAxis<S>(S(3.141592653589793 + (double(f) - 4) * 1e-5),
                                      Vec3<S>::UnitZ()));
    if (f % 2)
      value.coeffs() *= S(-1);
    return value.coeffs()[k];
  });
  constant(*d, {S(3.1), S(-.7), S(.91)});
  d->morph_nodes = {0, 1, 2, 3};
  constant(*d, {S(.135), S(-.72), S(1.36), S(0)});
  raw(*d, 5, [](std::size_t f, std::size_t k) { return .31 * std::sin(.41 * f + k); });
  quantized(*d, {S(-.5), S(0), S(1), S(2), S(-2), S(.7)},
                  {S(1.2), S(0), S(.7), S(.3), S(3), S(.2)});
  constant(*d, {S(-.135)});
  return detail::restore_compressed_data(std::move(d));
}

template <class S> void scalar_equal(S actual, S expected, bool constant_track) {
  const S allowance = S(2) * std::numeric_limits<S>::epsilon() *
                      std::max(S(1), std::abs(expected));
  // Constant copies avoid the old self-interpolation's rounding. Dynamic
  // values retain the original arithmetic; tolerate only floating roundoff.
  check(std::abs(actual - expected) <= allowance,
        constant_track ? "Constant value differs from baseline self-interpolation" :
                         "Dynamic decoding/interpolation differs from baseline");
}
template <class S> void compare(const CompressedMotionT<S> &clip) {
  const auto &d = detail::CompressionAccess::get(clip);
  const auto original_bytes = d.bytes;
  const auto original_tracks = d.tracks;
  std::vector<double> times = {clip.start() - 10, clip.start(), clip.end(), clip.end() + 10,
                               -1000000.137, 1000000.137};
  for (std::size_t f = 0; f < clip.frames(); ++f) {
    const double at = clip.start() + f * clip.interval();
    times.push_back(std::nextafter(at, -std::numeric_limits<double>::infinity()));
    times.push_back(at);
    times.push_back(std::nextafter(at, std::numeric_limits<double>::infinity()));
    for (double fraction : {.125, .333333333333, .5, .75001})
      times.push_back(at + fraction * clip.interval());
  }
  for (int i = -100; i <= 150; ++i)
    times.push_back(clip.start() + .11371 * i * clip.interval());
  PoseT<S> out;
  out.morph_weights[999] = {S(123)}; // Reused output must discard stale morph channels.
  for (Boundary boundary : {Boundary::Clamp, Boundary::Loop}) {
    for (int direction = 0; direction < 2; ++direction) {
      for (double time : times) {
        const auto expected = baseline_sample(clip, time, boundary);
        sample(clip, time, out, boundary);
        check(out.skeleton == expected.skeleton && out.local.size() == expected.local.size(),
              "Output skeleton and shape match baseline");
        check(out.morph_weights.size() == expected.morph_weights.size(),
              "Morph channel identities match baseline");
        for (std::size_t j = 0; j < out.local.size(); ++j) {
          const auto &actual = out.local[j], &reference = expected.local[j];
          for (int k = 0; k < 3; ++k) {
            scalar_equal(actual.translation[k], reference.translation[k],
                         d.tracks[3 * j].mode == PackedMode::Constant);
            scalar_equal(actual.scale[k], reference.scale[k],
                         d.tracks[3 * j + 2].mode == PackedMode::Constant);
          }
          const S rotation_allowance = S(8) * std::numeric_limits<S>::epsilon();
          check((actual.rotation.coeffs() - reference.rotation.coeffs()).cwiseAbs().maxCoeff() <=
                    rotation_allowance,
                "Quaternion result differs from original normalized SLERP");
          check(std::abs(actual.rotation.norm() - S(1)) <= rotation_allowance,
                "Constant and dynamic rotations remain unit quaternions");
          const auto single = detail::sample_compressed_joint(clip, j, time, boundary);
          check((single.translation.array() == actual.translation.array()).all() &&
                    (single.scale.array() == actual.scale.array()).all() &&
                    (single.rotation.coeffs().array() == actual.rotation.coeffs().array()).all(),
                "Single-joint query must exactly match the full sampler");
        }
        for (std::size_t i = 0; i < d.morph_nodes.size(); ++i) {
          const auto node = d.morph_nodes[i];
          const auto &actual = out.morph_weights.at(node), &reference = expected.morph_weights.at(node);
          check(actual.size() == reference.size(), "Morph width matches baseline");
          for (std::size_t k = 0; k < actual.size(); ++k)
            scalar_equal(actual[k], reference[k],
                         d.tracks[3 * out.local.size() + i].mode == PackedMode::Constant);
        }
      }
      std::reverse(times.begin(), times.end());
    }
  }
  check(d.bytes == original_bytes, "Sampling must not modify packed bytes");
  for (std::size_t i = 0; i < d.tracks.size(); ++i)
    check(d.tracks[i].mode == original_tracks[i].mode &&
              d.tracks[i].offset == original_tracks[i].offset &&
              d.tracks[i].width == original_tracks[i].width &&
              d.tracks[i].low == original_tracks[i].low && d.tracks[i].range == original_tracks[i].range,
          "Sampling must not modify track descriptors");
}
template <class S> void run() {
  const auto packed = fixture<S>();
  check(packed.statistics().constant_tracks == 6 && packed.statistics().raw_tracks == 6 &&
            packed.statistics().quantized_tracks == 4,
        "Fixture exercises every packed mode, including all numeric/morph modes");
  compare(packed);
  compare(fixture<S>(1));
  const auto &d = detail::CompressionAccess::get(packed);
  SampledMotionT<S> source;
  source.skeleton = d.skeleton;
  source.start = d.start;
  source.interval = d.interval;
  source.events = d.events;
  source.name = d.name;
  for (std::size_t f = 0; f < d.frames; ++f) {
    for (std::size_t j = 0; j < d.skeleton->size(); ++j) {
      TransformT<S> transform;
      for (int k = 0; k < 3; ++k) {
        transform.translation[k] = baseline_scalar(d, d.tracks[3 * j], f, k);
        transform.scale[k] = baseline_scalar(d, d.tracks[3 * j + 2], f, k);
      }
      transform.rotation = baseline_normalized(baseline_rotation(d, d.tracks[3 * j + 1], f));
      source.local.push_back(transform);
    }
    for (std::size_t i = 0; i < d.morph_nodes.size(); ++i) {
      const auto &track = d.tracks[3 * d.skeleton->size() + i];
      auto &values = source.morph_weights[d.morph_nodes[i]];
      if (f == 0)
        values.resize(d.frames, track.width);
      for (std::size_t k = 0; k < track.width; ++k)
        values(f, k) = baseline_scalar(d, track, f, k);
    }
  }
  compare(compress_motion(source));
  CompressionOptions strict;
  strict.position_tolerance = strict.angular_tolerance = strict.scale_tolerance =
      strict.morph_tolerance = 0;
  const auto raw_clip = compress_motion(source, strict);
  check(raw_clip.statistics().raw_tracks > 0, "Zero tolerances exercise encoded raw fallback");
  compare(raw_clip);
  source.morph_weights.clear();
  compare(compress_motion(source));
  rejects([&] { detail::sample_compressed_joint(packed, d.skeleton->size(), d.start, Boundary::Clamp); });
  rejects([&] { detail::sample_compressed_joint(packed, 0, std::numeric_limits<double>::infinity(),
                                                 Boundary::Clamp); });
  rejects([&] { detail::sample_compressed_joint(packed, 0, d.start, static_cast<Boundary>(7)); });
  rejects([&] { detail::sample_compressed_joint(CompressedMotionT<S>{}, 0, 0, Boundary::Clamp); });
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " packed sampling equivalence checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
