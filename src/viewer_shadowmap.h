// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/viewer.h>
#include <functional>
namespace anima {
class ViewerShadowMap {
public:
  ViewerShadowMap();
  ~ViewerShadowMap();
  void apply(const std::vector<Eigen::Vector3d> &bounds, const ViewerEnvironment &environment,
             const std::function<void()> &draw);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace anima
