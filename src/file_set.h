// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "staged_output.h"
#include <functional>
#include <memory>

namespace anima::detail {
void publish_files(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>> &files,
    const std::filesystem::path &lock, const std::filesystem::path &allowed_in_empty_directory = {},
    const std::function<void(std::size_t)> &after_publish = {},
    const std::function<void()> &before_publish = {});
inline void protect_inputs(const std::set<std::filesystem::path> &inputs,
                           const std::filesystem::path &destination) {
  const auto target = std::filesystem::weakly_canonical(std::filesystem::absolute(destination));
  if (inputs.count(target))
    throw std::invalid_argument("Output would overwrite an input: " + destination.string());
  if (std::filesystem::exists(target))
    for (const auto &input : inputs) {
      std::error_code error;
      if (std::filesystem::equivalent(target, input, error))
        throw std::invalid_argument("Output aliases an input: " + destination.string());
    }
}
class OutputSet {
public:
  std::filesystem::path add(const std::filesystem::path &destination) {
    auto staged = std::make_unique<StagedOutput>(destination);
    auto path = staged->path();
    files_.emplace_back(path, destination);
    stages_.push_back(std::move(staged));
    return path;
  }
  void retire(const std::filesystem::path &destination) {
    files_.emplace_back(std::filesystem::path{}, destination);
  }
  void commit(const std::filesystem::path &lock, const std::function<void()> &check = {}) const {
    if (!files_.empty())
      publish_files(files_, lock, {}, {}, check);
  }

private:
  std::vector<std::unique_ptr<StagedOutput>> stages_;
  std::vector<std::pair<std::filesystem::path, std::filesystem::path>> files_;
};
} // namespace anima::detail
