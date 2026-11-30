// SPDX-License-Identifier: MPL-2.0
#include "mapped_payload.h"
#include "staged_output.h"
#include <cstring>
#include <zlib.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace anima {
namespace {
constexpr char magic[] = "ANIMAP01";
constexpr std::size_t header_size = 20;
std::uint64_t integer(const std::uint8_t *p, int count) {
  std::uint64_t v = 0;
  for (int i = 0; i < count; ++i)
    v |= std::uint64_t(p[i]) << (8 * i);
  return v;
}
void integer(std::ostream &s, std::uint64_t v, int count) {
  for (int i = 0; i < count; ++i)
    s.put(char((v >> (8 * i)) & 255));
}
uLong checksum(const std::uint8_t *bytes, std::size_t size, uLong initial = 0) {
  while (size) {
    auto length = static_cast<uInt>(std::min<std::size_t>(size, std::numeric_limits<uInt>::max()));
    initial = crc32(initial, bytes, length);
    bytes += length;
    size -= length;
  }
  return initial;
}
std::pair<std::shared_ptr<const std::uint8_t>, std::size_t>
map_file(const std::filesystem::path &p) {
#ifdef _WIN32
  HANDLE f = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE)
    throw std::runtime_error("Cannot open mapped motion");
  LARGE_INTEGER length{};
  bool valid =
      GetFileSizeEx(f, &length) && length.QuadPart >= header_size &&
      static_cast<std::uint64_t>(length.QuadPart) <= std::numeric_limits<std::size_t>::max();
  HANDLE mapping = valid ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
  CloseHandle(f);
  if (!mapping)
    throw std::runtime_error("Invalid mapped motion file");
  const auto *bytes =
      static_cast<const std::uint8_t *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
  CloseHandle(mapping);
  if (!bytes)
    throw std::runtime_error("Cannot map motion file");
  return {{bytes, [](const std::uint8_t *a) { UnmapViewOfFile(a); }}, std::size_t(length.QuadPart)};
#else
  int fd = ::open(p.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::runtime_error("Cannot open mapped motion: " + p.string());
  struct stat info{};
  bool valid = ::fstat(fd, &info) == 0 && S_ISREG(info.st_mode) &&
               info.st_size >= static_cast<off_t>(header_size) &&
               static_cast<std::uintmax_t>(info.st_size) <= std::numeric_limits<std::size_t>::max();
  void *memory = valid ? ::mmap(nullptr, std::size_t(info.st_size), PROT_READ, MAP_PRIVATE, fd, 0)
                       : MAP_FAILED;
  ::close(fd);
  if (memory == MAP_FAILED)
    throw std::runtime_error("Invalid mapped motion or insufficient address space");
  const auto size = std::size_t(info.st_size);
  return {{static_cast<const std::uint8_t *>(memory),
           [size](const std::uint8_t *a) { ::munmap(const_cast<std::uint8_t *>(a), size); }},
          size};
#endif
}
} // namespace
namespace detail {
MappedPayload open_mapped_payload(const std::filesystem::path &path, std::size_t header_limit) {
  const auto file = map_file(path);
  const auto *start = file.first.get();
  if (std::memcmp(start, magic, 8) != 0)
    throw std::invalid_argument("Invalid mapped motion signature");
  const auto length = integer(start + 8, 8);
  if (length > header_limit || length > file.second - header_size)
    throw std::length_error("Invalid mapped motion metadata length");
  const auto *header = start + header_size, *payload = header + length;
  if (checksum(header, file.second - header_size) != integer(start + 16, 4))
    throw std::runtime_error("Mapped motion checksum mismatch");
  return {std::shared_ptr<const std::uint8_t>(file.first, payload),
          file.second - header_size - std::size_t(length), Json::parse(header, payload)};
}
} // namespace detail
template <class S>
void save_mapped_motion(const std::filesystem::path &path, const MotionAssetT<S> &asset,
                        const CompressionOptions &options) {
  auto bundle = compressed_asset_bundle(asset, options);
  const auto header = bundle.metadata.dump();
  const auto &payload = bundle.arrays.at("packed").bytes;
  const auto crc =
      checksum(payload.data(), payload.size(),
               checksum(reinterpret_cast<const std::uint8_t *>(header.data()), header.size()));
  detail::StagedOutput staged(path);
  std::ofstream out(staged.path(), std::ios::binary);
  out.write(magic, 8);
  integer(out, header.size(), 8);
  integer(out, crc, 4);
  out << header;
  if (!payload.empty())
    out.write(reinterpret_cast<const char *>(payload.data()), payload.size());
  out.close();
  if (!out)
    throw std::runtime_error("Cannot write mapped motion");
  staged.commit();
}
template <class S>
CompressedMotionT<S> map_motion(const std::filesystem::path &path, std::size_t header_limit) {
  auto m = detail::open_mapped_payload(path, header_limit);
  return detail::decode_packed_payload<S>(m.metadata, {}, std::move(m.data), m.size);
}
template <class S>
MotionAssetT<S> read_mapped_asset(const std::filesystem::path &path, std::size_t limit,
                                  std::size_t header_limit) {
  auto m = detail::open_mapped_payload(path, header_limit);
  auto packed = detail::decode_packed_payload<S>(m.metadata, {}, std::move(m.data), m.size);
  return detail::expand_packed_asset(packed, m.metadata, limit, path.stem().string());
}
#define MAPPED(S)                                                                                  \
  template void save_mapped_motion(const std::filesystem::path &, const MotionAssetT<S> &,         \
                                   const CompressionOptions &);                                    \
  template CompressedMotionT<S> map_motion(const std::filesystem::path &, std::size_t);            \
  template MotionAssetT<S> read_mapped_asset(const std::filesystem::path &, std::size_t,           \
                                             std::size_t);
MAPPED(float)
MAPPED(double)
} // namespace anima
