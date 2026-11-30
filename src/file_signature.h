// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace anima::detail {
inline std::pair<std::uintmax_t, std::uint64_t> file_signature(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot read file: " + path.string());
  std::array<char, 65536> bytes;
  std::uintmax_t size = 0;
  std::uint64_t hash = 14695981039346656037ull;
  while (in) {
    in.read(bytes.data(), bytes.size());
    size += in.gcount();
    for (std::streamsize i = 0; i < in.gcount(); ++i)
      hash = (hash ^ static_cast<unsigned char>(bytes[i])) * 1099511628211ull;
  }
  if (!in.eof() || in.bad())
    throw std::runtime_error("Cannot read file: " + path.string());
  return {size, hash};
}
inline bool same_file_bytes(const std::filesystem::path &a, const std::filesystem::path &b) {
  std::ifstream x(a, std::ios::binary), y(b, std::ios::binary);
  std::array<char, 65536> left, right;
  while (x && y) {
    x.read(left.data(), left.size());
    y.read(right.data(), right.size());
    if (x.gcount() != y.gcount() ||
        !std::equal(left.begin(), left.begin() + x.gcount(), right.begin()))
      return false;
  }
  return x.eof() && y.eof() && !x.bad() && !y.bad();
}
} // namespace anima::detail
