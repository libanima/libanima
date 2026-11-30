// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/io.h>
namespace anima::detail {
inline void protect_feature_sidecar(const std::filesystem::path &path) {
  const auto status = std::filesystem::symlink_status(path);
  if (!std::filesystem::exists(status))
    return;
  if (!std::filesystem::is_regular_file(status))
    throw std::invalid_argument("Feature metadata path is occupied");
  const auto doc = read_json(path);
  const bool legacy =
      doc.is_object() && doc.size() == 2 && doc.contains("configuration") &&
      doc.contains("normalization") && doc["normalization"].is_object() &&
      doc["normalization"].value("format", std::string{}) == "libanima.normalization";
  if (!legacy &&
      !(doc.is_object() && doc.value("format", std::string{}) == "libanima.features" &&
        doc.value("version", 0) == 1 && doc.contains("frames") && doc.contains("normalization")))
    throw std::invalid_argument("An unrelated file occupies the feature metadata path");
}
} // namespace anima::detail
