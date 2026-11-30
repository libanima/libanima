// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "rigid.h"
#include "time_map.h"
#include <cstdint>
namespace anima {
/// Split before sample index. Each piece exposes events within its own sample times.
template <class S>
std::pair<SampledMotionT<S>, SampledMotionT<S>> split(const SampledMotionT<S> &motion,
                                                      std::size_t index);
/// Same skeleton, interval, and morph layout; rebases and concatenates all samples
/// and events. Rejoining adjacent pieces of a split also restores markers
/// between samples and reconnects intervals crossing the cut. Independent clips keep
/// their own annotations, including matching names. Native sampled .anima files
/// retain this information across saves. Blending, splicing, stitching, uniform
/// retiming, and reversal carry it forward for the selected event tracks.
template <class S> SampledMotionT<S> concatenate(const std::vector<SampledMotionT<S>> &motions);
/// Resample ordered pieces on one clock. Cut-spanning annotations are reconstructed before
/// choosing samples. Includes a non-grid-aligned ending when requested.
template <class S>
SampledMotionT<S> resample(const std::vector<SampledMotionT<S>> &pieces, double fps,
                           SamplingEndpoint endpoint = SamplingEndpoint::KeepRate) {
  return resample(concatenate(pieces), fps, endpoint);
}

enum class RepeatRoot { Reset, Accumulate };
/// count * frames samples. Accumulate applies end*inverse(start) to each repeat,
/// including all top-level joints. Root must be top-level; cycle placement uses translation and
/// rotation, retaining scale channels. A duplicate endpoint occupies a sample interval; use stitch
/// for overlapping transitions.
template <class S>
SampledMotionT<S> repeat(const SampledMotionT<S> &motion, std::size_t count,
                         RepeatRoot policy = RepeatRoot::Reset, int root = 0);
/// Repeat a cycle with a shared endpoint, retaining one pose at each seam and
/// preserving subframe annotations. The endpoints must agree after root placement.
template <class S>
SampledMotionT<S> repeat_cycle(const SampledMotionT<S> &motion, std::size_t count,
                               RepeatRoot policy = RepeatRoot::Reset, int root = 0);
/// A world rigid placement; only top-level locals change, rest data is retained.
template <class S>
SampledMotionT<S> transform_motion(const SampledMotionT<S> &motion, const TransformT<S> &placement);
struct MirrorMap {
  int axis = 0;
  std::vector<int> target_to_source;
  std::map<std::string, std::string> event_names;
  std::map<int, std::vector<int>> morph_target_to_source;
};
/// Infer a hierarchy-preserving mirror permutation from reflected rest joint positions.
/// Returns -1 for a missing or ambiguous partner. Inspect these entries before
/// calling mirror, or supply a manual permutation for asymmetric rigs.
template <class S>
MirrorMap suggest_mirror_map(std::shared_ptr<const SkeletonT<S>> skeleton, int axis = 0,
                             double tolerance = 1e-4);
/// Explicit involutive joint permutation must preserve parents. Reflects rest and
/// motion through the selected coordinate plane, returning a compatible original
/// skeleton when possible. Unlisted event names and morph component order stay.
template <class S> SampledMotionT<S> mirror(const SampledMotionT<S> &motion, const MirrorMap &map);
template <class S> ContactTrackT<S> mirror(const ContactTrackT<S> &contacts, const MirrorMap &map);
template <class S>
ConstraintSetT<S> mirror(const ConstraintSetT<S> &constraints, const MirrorMap &map);
/// Orthogonal basis (reflection allowed), positive unit scale. Transforms both
/// rest and animated TRS. Rejects conversions that would require storing shear.
template <class S>
SampledMotionT<S> convert_coordinates(const SampledMotionT<S> &motion, const Mat3<S> &basis,
                                      S units = S(1));
/// Polynomial finite differences with a shifted contiguous stencil at boundaries.
/// Stencil 3..9, capped by sample count; requires count > derivative (1..3).
template <class S>
Matrix<S> differentiate(const Matrix<S> &samples, double interval, int derivative, int stencil = 5);
template <class S>
std::vector<Vec3<S>> joint_accelerations(const SampledMotionT<S> &motion, int joint,
                                         int stencil = 5);
template <class S>
std::vector<Vec3<S>> joint_jerks(const SampledMotionT<S> &motion, int joint, int stencil = 5);
/// World angular velocity from shortest interframe rotations, averaged at interior
/// samples and one-sided at endpoints. Uses rotation-channel orientations and requires >=2 samples.
/// Rotations exceeding pi between samples cannot be recovered uniquely.
template <class S>
std::vector<Vec3<S>> angular_velocities(const SampledMotionT<S> &motion, int joint);
struct AugmentationOptions {
  std::uint32_t seed = 0;
  double translation_radius = 0, min_yaw = 0, max_yaw = 0, min_speed = 1, max_speed = 1,
         mirror_probability = 0;
  MirrorMap mirror_map;
};
template <class S> struct AugmentationT {
  SampledMotionT<S> motion;
  TransformT<S> placement;
  TimeMap timing;
  bool mirrored = false;
  double speed = 1;
};
/// Seeded box translation, Y-axis yaw, speed, and optional mirror. Returned maps
/// describe the applied choices. Requires a positive-duration input motion.
template <class S>
AugmentationT<S> augment(const SampledMotionT<S> &motion, const AugmentationOptions &options);
} // namespace anima
