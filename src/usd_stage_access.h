// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/usd.h>
#include <pxr/usd/usd/stage.h>
#include <set>
namespace anima::detail {
Character read_composed_usd(const std::filesystem::path &, const UsdOptions &,
                            const PXR_NS::UsdStageRefPtr &, const std::set<double> &);
}
