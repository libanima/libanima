// SPDX-License-Identifier: MPL-2.0
#pragma once
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_TGA
#define STBI_ONLY_BMP
#include <anima/character.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stb_image.h>
namespace anima::detail {
inline std::shared_ptr<Image> decode_image(const void *data, std::size_t bytes,
                                           std::size_t max_pixels) {
  if (!data || bytes > std::size_t(std::numeric_limits<int>::max()))
    throw std::runtime_error("Invalid encoded image size");
  auto p = static_cast<const stbi_uc *>(data);
  int w = 0, h = 0, n = 0;
  if (!stbi_info_from_memory(p, int(bytes), &w, &h, &n) || w <= 0 || h <= 0 ||
      std::size_t(w) > max_pixels / std::size_t(h))
    throw std::runtime_error("Invalid or excessive texture dimensions");
  auto pixels = stbi_load_from_memory(p, int(bytes), &w, &h, &n, 4);
  if (!pixels)
    throw std::runtime_error("Texture must be a decodable PNG, JPEG, TGA, or BMP");
  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> owner(pixels, &stbi_image_free);
  auto out = std::make_shared<Image>();
  out->width = w;
  out->height = h;
  out->rgba.assign(pixels, pixels + std::size_t(w) * std::size_t(h) * 4);
  return out;
}
inline std::shared_ptr<Image> read_image(const std::filesystem::path &path, std::size_t max_bytes,
                                         std::size_t max_pixels) {
  auto count = std::filesystem::file_size(path);
  if (count > max_bytes)
    throw std::runtime_error("Texture exceeds byte budget");
  std::vector<unsigned char> bytes(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size())))
    throw std::runtime_error("Cannot read texture: " + path.string());
  return decode_image(bytes.data(), bytes.size(), max_pixels);
}
} // namespace anima::detail
