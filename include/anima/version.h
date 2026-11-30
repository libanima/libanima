// SPDX-License-Identifier: MPL-2.0
#pragma once
#define ANIMA_VERSION_MAJOR 0
#define ANIMA_VERSION_MINOR 1
#define ANIMA_VERSION_PATCH 0
#define ANIMA_VERSION_STRING "0.1.0"

// No APIs are deprecated by this header. Future replacements use a diagnostic
// naming the replacement and the first version in which removal is permitted.
#ifndef ANIMA_DEPRECATED
#define ANIMA_DEPRECATED(message) [[deprecated(message)]]
#endif

namespace anima {
struct Version {
  int major, minor, patch;
};
/// C++ source version. Relink the C++ client after upgrading. Native motion plug-ins use their own
/// ABI version.
constexpr Version version() noexcept {
  return {ANIMA_VERSION_MAJOR, ANIMA_VERSION_MINOR, ANIMA_VERSION_PATCH};
}
constexpr const char *version_string() noexcept {
  return ANIMA_VERSION_STRING;
}
} // namespace anima
