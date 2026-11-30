// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <filesystem>
#include <functional>

namespace anima::detail {
/// Read, change, and publish under the same directory lock as grouped exports.
void edit_existing_file(const std::filesystem::path &, const std::function<void()> &);
} // namespace anima::detail
