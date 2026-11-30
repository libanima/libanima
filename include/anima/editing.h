// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "curves.h"
#include "processing.h"
namespace anima {
template <class S> struct RigidFitT {
  TransformT<S> transform;
  S rmse = 0;
};
/// Weighted proper rigid fit from source rows to target rows. Requires >=3 points
/// and rank >=2; collinear or collapsed inputs are rejected as underdetermined.
template <class S>
RigidFitT<S> fit_rigid(const Matrix<S> &source, const Matrix<S> &target,
                       const std::vector<S> &weights = {});
template <class S> struct SpatialEditT {
  SampledMotionT<S> motion;
  TransformT<S> placement;
  S rmse = 0;
};
template <class S>
SpatialEditT<S> align_joints(const SampledMotionT<S> &source, double source_time,
                             const PoseT<S> &target, const std::vector<int> &source_joints,
                             const std::vector<int> &target_joints,
                             const std::vector<S> &weights = {});
/// Match selected root position and projected +Z heading around world Y. All
/// top-level joints receive the same world transform. Rejects vertical headings.
template <class S>
SpatialEditT<S> align_root(const SampledMotionT<S> &source, double source_time, int root,
                           const PoseT<S> &target, int target_root);
std::vector<double> temporal_influence(double start, double interval, std::size_t frames,
                                       double center, double radius);
/// Parent-frame translation and scale differences, and postlocal rotation delta
/// from reference to edited. Frame influence and optional joint mask are in [0,1].
template <class S>
SampledMotionT<S> correct_pose(const SampledMotionT<S> &motion, const PoseT<S> &reference,
                               const PoseT<S> &edited, const std::vector<double> &influence,
                               const std::vector<S> &mask = {});
/// Apply a world rigid offset to the root of a subtree; descendants follow through
/// FK. Converts through the parent transform; unrepresentable shear is rejected.
template <class S>
SampledMotionT<S> offset_subtree(const SampledMotionT<S> &motion, int root,
                                 const TransformT<S> &world_offset,
                                 const std::vector<double> &influence);
/// Add a world-space translation curve to a top-level root. Curve clamps outside
/// its range. This changes motion only; contact observations must be recomputed.
template <class S>
SampledMotionT<S> offset_root_trajectory(const SampledMotionT<S> &motion, int root,
                                         const CurveT<S> &offsets);
template <class S> struct TransitionWindowT {
  SampledMotionT<S> first, second;
  double second_output_start = 0;
};
/// Tail and head on one absolute timeline. Requires matching rates/layouts.
template <class S>
TransitionWindowT<S> transition_window(const SampledMotionT<S> &first,
                                       const SampledMotionT<S> &second, std::size_t overlap);
/// Smoothstep crossfade of overlap >=2 samples; result has A+B-overlap frames.
/// EventPolicy selects complete source event tracks, rebased to output time.
/// Contact schedules remain a separate explicit caller decision.
template <class S>
SampledMotionT<S> stitch(const SampledMotionT<S> &first, const SampledMotionT<S> &second,
                         std::size_t overlap, EventPolicy events);
/// Smoothstep pose correction over the last window; closes local/morph endpoint
/// values including root displacement. Does not guarantee matching derivatives or
/// a locomotion cycle. Input endpoint is retained as the duplicate loop sample.
template <class S> SampledMotionT<S> make_loop(const SampledMotionT<S> &motion, std::size_t window);
struct LoopSeamOptions {
  std::size_t window = 8;
  /// A top-level joint whose net rigid displacement is retained on each cycle.
  /// An empty selection closes the pose in place.
  std::optional<int> travel_root;
};
/// Match local translation, rotation, scale, and morph velocities across the seam
/// using the first and last sample intervals. At least four samples are required.
template <class S>
SampledMotionT<S> make_loop(const SampledMotionT<S> &motion, const LoopSeamOptions &options);
} // namespace anima
