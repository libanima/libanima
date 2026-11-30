// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "types.h"
#include <filesystem>
namespace anima {
/// Load one explicitly chosen native module implementing motion_plugin_abi.h.
/// Copies share library lifetime. Sample times, annotations, and skeleton remain owned by the host.
class MotionPlugin {
public:
  explicit MotionPlugin(const std::filesystem::path &module);
  const std::string &name() const;
  template <class S>
  SampledMotionT<S> apply(const SampledMotionT<S> &, const std::string &parameters = "{}") const;

private:
  struct Module;
  std::shared_ptr<const Module> module_;
};
} // namespace anima
