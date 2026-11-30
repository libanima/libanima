// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "root_motion.h"
#include "time_map.h"
namespace anima {
enum class TrackSelection { Drop, Source, Merge };
struct TrackPolicy {
  TrackSelection selection = TrackSelection::Drop;
  std::size_t source = 0;
};
/// Nonnegative normalized weights. Per-joint weights are input weight * mask.
/// A joint with zero total weight keeps the first pose. Rotations use the existing
/// chordal eigenvector average, not pairwise SLERP; ambiguous half-turn mixtures
/// have no unique mean. Morph layouts must match, including zero-weight inputs.
template <class S>
PoseT<S> weighted_blend(const std::vector<PoseT<S>> &poses, const std::vector<S> &weights,
                        const std::vector<std::vector<S>> &masks = {});
/// Requires common skeleton, grid, and morph layout. Event selection is explicit;
/// contact constraints are combined separately with combine_constraints().
template <class S>
SampledMotionT<S> weighted_blend(const std::vector<SampledMotionT<S>> &motions,
                                 const std::vector<S> &weights, TrackPolicy events,
                                 const std::vector<std::vector<S>> &masks = {});
/// Parent-frame translation/scale differences; postlocal reference-relative
/// rotation. Finite strength may be negative or exceed one. Mask values in [0,1].
template <class S>
PoseT<S> additive_blend(const PoseT<S> &base, const PoseT<S> &source, const PoseT<S> &reference,
                        S strength, const std::vector<S> &mask = {});
template <class S>
SampledMotionT<S> additive_blend(const SampledMotionT<S> &base, const SampledMotionT<S> &source,
                                 const PoseT<S> &reference, S strength, EventPolicy events,
                                 const std::vector<S> &mask = {});
enum class LayerMode { Override, Additive };
template <class S> struct PoseLayerT {
  PoseT<S> pose;
  LayerMode mode = LayerMode::Override;
  S weight = 1;
  std::vector<S> mask;
  std::optional<PoseT<S>> reference;
};
/// Ordered layers: later layers operate on the preceding result.
template <class S>
PoseT<S> layered_blend(const PoseT<S> &base, const std::vector<PoseLayerT<S>> &layers);
enum class TransitionCurve { Linear, Smoothstep, Smootherstep };
double transition_weight(double time, double duration,
                         TransitionCurve curve = TransitionCurve::Smoothstep);
template <class S>
SampledMotionT<S> crossfade(const SampledMotionT<S> &first, const SampledMotionT<S> &second,
                            EventPolicy events,
                            TransitionCurve curve = TransitionCurve::Smoothstep);
/// Same joint, grid, and world reference frame; all input transforms rigid.
template <class S>
RootMotionT<S> blend_root_motion(const std::vector<RootMotionT<S>> &tracks,
                                 const std::vector<S> &weights);
struct ConstraintConflict {
  // Indices into the merged ConstraintSet::targets array.
  std::size_t first = 0, second = 0;
  int joint = -1;
  double begin = 0, end = 0, position_error = 0, orientation_error = 0;
};
template <class S> struct ConstraintBlendT {
  ConstraintSetT<S> constraints;
  std::vector<ConstraintConflict> conflicts;
};
/// Source/Drop/Merge are explicit. Merge retains simultaneous targets and reports
/// disagreeing anchors; it does not average them or claim feasibility. Equal-axis
/// limits are intersected; incompatible axes or empty intersections throw.
template <class S>
ConstraintBlendT<S> combine_constraints(const std::vector<ConstraintSetT<S>> &inputs,
                                        TrackPolicy policy, double position_tolerance = 1e-4,
                                        double angle_tolerance = 1e-4);
template <class S> struct PhaseAlignmentT {
  std::vector<SampledMotionT<S>> motions;
  std::vector<TimeMap> mappings;
};
/// Aligns unique named event beginnings and endpoints to one reference clip,
/// then samples a common output rate. Caller can remap constraints with mappings.
template <class S>
PhaseAlignmentT<S> synchronize_phase(const std::vector<SampledMotionT<S>> &motions,
                                     std::size_t reference, const std::vector<std::string> &markers,
                                     double fps);
using PoseLayer = PoseLayerT<double>;
} // namespace anima
