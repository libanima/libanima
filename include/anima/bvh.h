// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
#include <filesystem>
#include <istream>
#include <ostream>
namespace anima {
struct BvhOptions {
  double unit_scale = 1; // Source length unit expressed in metres; never guessed.
  Eigen::Matrix3d basis = Eigen::Matrix3d::Identity(); // Source axes -> library axes.
  std::size_t max_joints = 4096, max_frames = 1000000, max_transforms = 10000000;
};
/// Right-handed rotation mapping a signed source axis (x, y, z, -x, -y, -z)
/// to library +Y. This selects up, not the character's facing direction.
Eigen::Matrix3d up_axis_basis(const std::string &axis);
/// Conservative humanoid heuristic using named hips/head/feet, the rest hierarchy,
/// and sampled poses. Returns no estimate for missing, conflicting, or tilted evidence.
/// BVH does not declare up or physical units; this does not infer units or forward.
template <class S> std::optional<std::string> detect_bvh_up_axis(const SampledMotionT<S> &motion);
template <class S = double>
SampledMotionT<S> read_bvh(std::istream &input, const BvhOptions &options = {});
template <class S = double>
SampledMotionT<S> load_bvh(const std::filesystem::path &path, const BvhOptions &options = {});
/// Writes metres, degrees, XYZ translation followed by ZXY rotation channels.
/// End Sites are fixed. Scale, nonzero start, and events cannot be represented
/// and are rejected. Use retiming/cropping deliberately before interchange.
template <class S> void write_bvh(std::ostream &output, const SampledMotionT<S> &motion);
template <class S>
void save_bvh(const std::filesystem::path &path, const SampledMotionT<S> &motion);
} // namespace anima
