// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/obj.h>
namespace anima::detail {
std::vector<std::filesystem::path> scene_resources(const std::filesystem::path &,
                                                   const FbxOptions &, const ObjOptions *);
std::vector<std::filesystem::path> usd_resources(const std::filesystem::path &);
} // namespace anima::detail
