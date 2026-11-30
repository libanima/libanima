// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <filesystem>
#include <string>
namespace anima::detail {
inline std::string file_extension(const std::filesystem::path &path) {
  auto extension = path.extension().string();
  for (char &c : extension)
    if (c >= 'A' && c <= 'Z')
      c = char(c - 'A' + 'a');
  return extension;
}
} // namespace anima::detail
