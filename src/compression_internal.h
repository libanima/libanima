// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/compression.h>
#include <cstdint>
namespace anima {
namespace detail {
enum class PackedMode { Constant, Quantized, Raw, Quaternion };
template <class S> struct PackedTrack {
  PackedMode mode = PackedMode::Constant;
  std::size_t offset = 0, width = 0;
  std::vector<S> low, range; // Constant uses low only.
};
template <class S> struct CompressedData {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<Event> events;
  std::string name;
  double start = 0, interval = 0;
  std::size_t frames = 0;
  std::vector<PackedTrack<S>> tracks; // T, R, S per joint, then morph tracks.
  std::vector<int> morph_nodes;
  std::vector<std::uint8_t> bytes;
  std::shared_ptr<const std::uint8_t> mapped;
  std::size_t mapped_size = 0;
  const std::uint8_t *values() const { return mapped ? mapped.get() : bytes.data(); }
  std::size_t byte_size() const { return mapped ? mapped_size : bytes.size(); }
  CompressionStats stats;
};
struct CompressionAccess {
  template <class S> static const CompressedData<S> &get(const CompressedMotionT<S> &clip) {
    if (!clip.data_)
      throw std::invalid_argument("Empty compressed motion");
    return *clip.data_;
  }
  template <class S> static CompressedMotionT<S> make(std::shared_ptr<CompressedData<S>> data) {
    CompressedMotionT<S> out;
    out.data_ = std::move(data);
    return out;
  }
};
} // namespace detail
namespace detail {
template <class S>
CompressedMotionT<S> restore_compressed_data(std::shared_ptr<CompressedData<S>> data);
// Decode one local transform with the same timing and interpolation as sample().
// Used internally when a runtime query needs a joint but not a full pose/morph map.
template <class S>
TransformT<S> sample_compressed_joint(const CompressedMotionT<S> &clip, std::size_t joint,
                                     double time, Boundary boundary);
}
} // namespace anima
