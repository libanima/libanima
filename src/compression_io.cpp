// SPDX-License-Identifier: MPL-2.0
#include "compression_internal.h"
#include "mapped_payload.h"
#include <algorithm>
#include <anima/io.h>
#include <array>
#include <cstring>
namespace anima {
namespace {
bool little_endian() {
  const std::uint16_t one = 1;
  return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
}
// Only raw scalar tracks use host byte order internally; quantized words are LE.
template <class S> void swap_raw(detail::CompressedData<S> &d) {
  if (little_endian())
    return;
  for (const auto &t : d.tracks)
    if (t.mode == detail::PackedMode::Raw) {
      if (!t.width || t.offset > d.bytes.size() ||
          d.frames > (d.bytes.size() - t.offset) / sizeof(S) / t.width)
        throw std::invalid_argument("Packed raw track exceeds byte buffer");
      for (std::size_t i = 0; i < d.frames * t.width; ++i)
        std::reverse(d.bytes.begin() + t.offset + i * sizeof(S),
                     d.bytes.begin() + t.offset + (i + 1) * sizeof(S));
    }
}
std::size_t count(const Json &j) {
  if ((!j.is_number_unsigned() && !j.is_number_integer()) ||
      (j.is_number_integer() && !j.is_number_unsigned() && j.get<std::int64_t>() < 0))
    throw std::invalid_argument("Expected nonnegative packed count");
  auto n = j.get<std::uint64_t>();
  if (n > std::numeric_limits<std::size_t>::max())
    throw std::length_error("Packed count overflow");
  return std::size_t(n);
}
} // namespace
template <class S> NativeBundle compressed_motion_bundle(const CompressedMotionT<S> &motion) {
  auto d = detail::CompressionAccess::get(motion);
  if (d.mapped) {
    d.bytes.assign(d.values(), d.values() + d.byte_size());
    d.mapped.reset();
  }
  swap_raw(d);
  NativeBundle b;
  auto &j = b.metadata;
  j = {{"kind", "compressed_motion"},
       {"version", 1},
       {"scalar", sizeof(S) == 4 ? "float32" : "float64"},
       {"byte_order", "little"},
       {"skeleton", encode(*d.skeleton)},
       {"name", d.name},
       {"start", d.start},
       {"interval", d.interval},
       {"frames", d.frames},
       {"morph_nodes", d.morph_nodes},
       {"source_errors",
        {d.stats.max_position_error, d.stats.max_angular_error, d.stats.max_scale_error,
         d.stats.max_morph_error}},
       {"events", Json::array()},
       {"tracks", Json::array()}};
  for (const auto &e : d.events)
    j["events"].push_back({{"name", e.name}, {"begin", e.begin}, {"end", e.end}});
  for (const auto &t : d.tracks)
    j["tracks"].push_back({{"mode", int(t.mode)},
                           {"offset", t.offset},
                           {"width", t.width},
                           {"low", t.low},
                           {"range", t.range}});
  b.arrays["packed"] = numeric_array(d.bytes, {d.bytes.size()});
  return b;
}
template <class S> CompressedMotionT<S> bundle_compressed_motion(const NativeBundle &b) {
  if (b.arrays.size() != 1 || b.arrays.at("packed").shape.size() != 1)
    throw std::invalid_argument("Expected one packed byte array");
  return detail::decode_packed_payload<S>(b.metadata,
                                          array_values<std::uint8_t>(b.arrays.at("packed")), {}, 0);
}
template <class S>
CompressedMotionT<S> detail::decode_packed_payload(const Json &j, std::vector<std::uint8_t> bytes,
                                                   std::shared_ptr<const std::uint8_t> mapped,
                                                   std::size_t mapped_size) {
  if (j.at("kind") != "compressed_motion" || j.at("version") != 1 ||
      j.at("scalar") != (sizeof(S) == 4 ? "float32" : "float64") || j.at("byte_order") != "little")
    throw std::invalid_argument("Unsupported packed motion format/version/precision");
  auto d = std::make_shared<detail::CompressedData<S>>();
  d->bytes = std::move(bytes);
  if (mapped && !little_endian())
    d->bytes.assign(mapped.get(), mapped.get() + mapped_size);
  else {
    d->mapped = std::move(mapped);
    d->mapped_size = mapped_size;
  }
  d->skeleton = decode_skeleton<S>(j.at("skeleton"));
  d->name = j.at("name").get<std::string>();
  d->start = j.at("start").get<double>();
  d->interval = j.at("interval").get<double>();
  d->frames = count(j.at("frames"));
  d->morph_nodes = j.at("morph_nodes").get<std::vector<int>>();
  for (const auto &e : j.at("events"))
    d->events.push_back(
        {e.at("name").get<std::string>(), e.at("begin").get<double>(), e.at("end").get<double>()});
  for (const auto &t : j.at("tracks")) {
    int mode = t.at("mode").get<int>();
    if (mode < 0 || mode > 3)
      throw std::invalid_argument("Invalid packed track mode");
    d->tracks.push_back({detail::PackedMode(mode), count(t.at("offset")), count(t.at("width")),
                         t.at("low").get<std::vector<S>>(), t.at("range").get<std::vector<S>>()});
  }
  const auto errors = j.at("source_errors").get<std::array<double, 4>>();
  d->stats.max_position_error = errors[0];
  d->stats.max_angular_error = errors[1];
  d->stats.max_scale_error = errors[2];
  d->stats.max_morph_error = errors[3];
  swap_raw(*d);
  return detail::restore_compressed_data(std::move(d));
}
template CompressedMotionT<float> detail::decode_packed_payload(const Json &,
                                                                std::vector<std::uint8_t>,
                                                                std::shared_ptr<const std::uint8_t>,
                                                                std::size_t);
template CompressedMotionT<double>
detail::decode_packed_payload(const Json &, std::vector<std::uint8_t>,
                              std::shared_ptr<const std::uint8_t>, std::size_t);
template NativeBundle compressed_motion_bundle(const CompressedMotionT<float> &);
template NativeBundle compressed_motion_bundle(const CompressedMotionT<double> &);
template CompressedMotionT<float> bundle_compressed_motion(const NativeBundle &);
template CompressedMotionT<double> bundle_compressed_motion(const NativeBundle &);
} // namespace anima
