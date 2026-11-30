// SPDX-License-Identifier: MPL-2.0
#include "staged_output.h"
#include <anima/io.h>
#include <array>
#include <cstring>
#include <numeric>
#include <zlib.h>
namespace anima {
namespace {
using Bytes = std::vector<std::uint8_t>;
void word(Bytes &out, std::uint32_t value, int width = 4) {
  for (int i = width - 1; i >= 0; --i)
    out.push_back(std::uint8_t(value >> (8 * i)));
}
void chunk(std::ostream &out, const char *type, const Bytes &bytes) {
  if (bytes.size() > 0x7fffffffu)
    throw std::length_error("PNG chunk exceeds format limit");
  Bytes header;
  word(header, std::uint32_t(bytes.size()));
  out.write(reinterpret_cast<const char *>(header.data()), 4);
  out.write(type, 4);
  auto crc = crc32(0, reinterpret_cast<const Bytef *>(type), 4);
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    crc = crc32(crc, bytes.data(), uInt(bytes.size()));
  }
  header.clear();
  word(header, std::uint32_t(crc));
  out.write(reinterpret_cast<const char *>(header.data()), 4);
}
void write_images(const std::filesystem::path &path, std::size_t count, std::uint16_t numerator,
                  std::uint16_t denominator, const std::function<Image(std::size_t)> &produce,
                  bool animated) {
  if (!count || count > 0x7fffffffu || !produce || !numerator || !denominator)
    throw std::invalid_argument("Invalid PNG frame count or timing");
  detail::StagedOutput file(path);
  std::ofstream out(file.path(), std::ios::binary);
  out.write("\211PNG\r\n\032\n", 8);
  int width = 0, height = 0;
  std::uint32_t sequence = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto image = produce(i);
    if (image.width <= 0 || image.height <= 0 ||
        std::uint64_t(image.width) * image.height > 67108864 ||
        image.rgba.size() != std::size_t(image.width) * image.height * 4)
      throw std::invalid_argument("Invalid RGBA image");
    if (!i) {
      width = image.width;
      height = image.height;
      Bytes h;
      word(h, width);
      word(h, height);
      h.insert(h.end(), {8, 6, 0, 0, 0});
      chunk(out, "IHDR", h);
      if (animated) {
        Bytes controls;
        word(controls, std::uint32_t(count));
        word(controls, 0);
        chunk(out, "acTL", controls);
      }
    } else if (width != image.width || height != image.height)
      throw std::invalid_argument("APNG frames differ in size");
    if (animated) {
      Bytes f;
      word(f, sequence++);
      word(f, width);
      word(f, height);
      word(f, 0);
      word(f, 0);
      word(f, numerator, 2);
      word(f, denominator, 2);
      f.insert(f.end(), {0, 0});
      chunk(out, "fcTL", f);
    }
    const auto stride = std::size_t(width) * 4;
    Bytes rows((stride + 1) * height);
    for (int y = 0; y < height; ++y) {
      const auto *line = image.rgba.data() + y * stride;
      auto *dst = rows.data() + y * (stride + 1);
      *dst++ = 1;
      for (std::size_t x = 0; x < stride; ++x)
        dst[x] = std::uint8_t(line[x] - (x < 4 ? 0 : line[x - 4]));
    }
    uLongf n = compressBound(uLong(rows.size()));
    Bytes data(i ? 4 : 0);
    if (i) {
      data.clear();
      word(data, sequence++);
    }
    const auto prefix = data.size();
    data.resize(prefix + n);
    if (compress2(data.data() + prefix, &n, rows.data(), uLong(rows.size()), Z_BEST_SPEED) != Z_OK)
      throw std::runtime_error("PNG deflate failure");
    data.resize(prefix + n);
    chunk(out, i ? "fdAT" : "IDAT", data);
  }
  chunk(out, "IEND", {});
  out.close();
  if (!out)
    throw std::runtime_error("Cannot write PNG");
  file.commit();
}
} // namespace
void save_png(const std::filesystem::path &p, const Image &im) {
  write_images(p, 1, 1, 1, [&](std::size_t) { return im; }, false);
}
void save_apng(const std::filesystem::path &p, std::size_t frames, std::uint16_t seconds,
               std::uint16_t denominator, const std::function<Image(std::size_t)> &frame) {
  write_images(p, frames, seconds, denominator, frame, true);
}
} // namespace anima
