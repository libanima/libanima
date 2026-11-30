// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/io.h>
namespace anima::detail {
// An open file generation stays alive for as long as any pose player owns it.
struct MappedPayload {
  std::shared_ptr<const std::uint8_t> data;
  std::size_t size = 0;
  Json metadata;
};
MappedPayload open_mapped_payload(const std::filesystem::path &, std::size_t header_limit);
template <class S>
CompressedMotionT<S> decode_packed_payload(const Json &, std::vector<std::uint8_t>,
                                           std::shared_ptr<const std::uint8_t>, std::size_t);
template <class S>
MotionAssetT<S> expand_packed_asset(const CompressedMotionT<S> &, const Json &, std::size_t,
                                    const std::string &);
} // namespace anima::detail
