// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/io.h>
#include <cstdint>
#include <limits>

namespace anima::detail {
inline std::size_t size_value(const Json &j, const char *field = "Settings index") {
  if (!j.is_number_integer() || (!j.is_number_unsigned() && j.get<std::int64_t>() < 0))
    throw std::invalid_argument(std::string(field) + " must be a nonnegative integer");
  const auto value = j.get<std::uint64_t>();
  if (value > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument(std::string(field) + " overflow");
  return static_cast<std::size_t>(value);
}
} // namespace anima::detail
