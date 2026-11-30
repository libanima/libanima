// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "rigid.h"
#include "time_map.h"
#include <filesystem>
namespace anima {
/// Versioned CSV with double-precision time knots. Errors throw; parent directories
/// are not created. Existing files are replaced only at the supplied destination.
void save_time_map(const std::filesystem::path &path, const TimeMap &map);
TimeMap load_time_map(const std::filesystem::path &path);
/// Versioned CSV containing the 4x4 local-to-world rigid matrix, in row order.
template <class S>
void save_rigid_transform(const std::filesystem::path &path, const TransformT<S> &transform);
template <class S = double> TransformT<S> load_rigid_transform(const std::filesystem::path &path);
} // namespace anima
