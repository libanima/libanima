// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "blending.h"
#include <array>
namespace anima {
/// Strictly increasing knots. Outside values clamp to the nearest endpoint.
std::vector<double> blend_weights_1d(const std::vector<double> &knots, double parameter);
struct BlendWeights2D {
  std::vector<double> weights;
  Eigen::Vector2d projected = Eigen::Vector2d::Zero();
  bool outside = false;
  std::size_t triangle = 0;
};
/// Caller supplies triangle topology. Barycentric interpolation inside; closest
/// point on supplied triangles outside. Degenerate triangles, duplicate points,
/// and ambiguous overlaps at the query are rejected.
BlendWeights2D blend_weights_2d(const std::vector<Eigen::Vector2d> &points,
                                const std::vector<std::array<int, 3>> &triangles,
                                const Eigen::Vector2d &parameter);
/// Construct a deterministic nonoverlapping triangulation of distinct 2D samples.
std::vector<std::array<int, 3>> triangulate_blend_space(const std::vector<Eigen::Vector2d> &points);
/// Automatically triangulate. A collinear layout interpolates on its line.
BlendWeights2D blend_weights_2d(const std::vector<Eigen::Vector2d> &points,
                                const Eigen::Vector2d &parameter);
template <class S>
PoseT<S> blend_space_1d(const std::vector<PoseT<S>> &poses, const std::vector<double> &knots,
                        double parameter);
template <class S>
PoseT<S>
blend_space_2d(const std::vector<PoseT<S>> &poses, const std::vector<Eigen::Vector2d> &points,
               const std::vector<std::array<int, 3>> &triangles, const Eigen::Vector2d &parameter);
template <class S>
PoseT<S> blend_space_2d(const std::vector<PoseT<S>> &poses,
                        const std::vector<Eigen::Vector2d> &points,
                        const Eigen::Vector2d &parameter) {
  const auto w = blend_weights_2d(points, parameter).weights;
  return weighted_blend(poses, std::vector<S>(w.begin(), w.end()));
}
} // namespace anima
