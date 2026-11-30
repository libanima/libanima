// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "clip.h"

namespace anima {
template <class S> struct RootWarpT {
  int root = 0;
  double begin = 0, end = 1;
  TransformT<S> target; // Desired world root transform at end; unit scale.
  bool translation = true, rotation = true;
};
/// Quintic rigid correction over [begin,end], about the original endpoint.
/// All top-level joints receive the same placement. Before begin the source is
/// unchanged; after end the final placement is held. Descendant local transforms,
/// morph weights, and sample times are preserved. Foot contacts are not enforced.
/// The selected root must be top-level. All source scale channels are retained.
template <class S>
PoseT<S> sample_root_warp(const SampledMotionT<S> &motion, double time, const RootWarpT<S> &warp);
/// Bake at the original sample times. An off-grid end is exact through
/// sample_root_warp(); interpolation of the baked clip is an approximation.
template <class S>
SampledMotionT<S> warp_root(const SampledMotionT<S> &motion, const RootWarpT<S> &warp);

template <class S> struct MotionDeformationKeyT {
  double time = 0;
  PoseT<S> pose; // Edited pose, e.g., from IK or direct joint manipulation.
};
/// Interpolate correction curves between strictly ordered edited poses. Local
/// translation/scale deltas are additive; rotation deltas postmultiply the source.
/// Quintic easing gives zero correction velocity and acceleration at each key.
/// Unedited motion endpoints receive identity corrections automatically. A key at
/// an endpoint overrides that anchor. Empty keys return the original motion.
/// Optional joint weights in [0,1] also weight morph deltas on the same node.
/// Key skeletons and morph layouts must match. Changed child translations/scales
/// intentionally change bone geometry; leave them unchanged for fixed-length rigs.
/// Source detail remains between keys; constraints hold only where supplied and
/// are not automatically preserved between keys. This is not a spacetime solver.
template <class S>
PoseT<S> sample_deformed(const SampledMotionT<S> &motion,
                         const std::vector<MotionDeformationKeyT<S>> &keys, double time,
                         const std::vector<S> &mask = {});
/// Bake at the original sample times, preserving events. Off-grid keys are exact
/// through sample_deformed(); baked interpolation is an approximation.
template <class S>
SampledMotionT<S> deform_motion(const SampledMotionT<S> &motion,
                                const std::vector<MotionDeformationKeyT<S>> &keys,
                                const std::vector<S> &mask = {});
/// Keyed bakes include every source sample and authored edit time. Subdivision
/// adds linear keys between these anchors. Events retain their original times.
template <class S>
MotionClipT<S> warp_root_clip(const SampledMotionT<S> &, const RootWarpT<S> &,
                              std::size_t subdivisions = 1, std::size_t max_transforms = 10000000);
template <class S>
MotionClipT<S> deform_motion_clip(const SampledMotionT<S> &,
                                  const std::vector<MotionDeformationKeyT<S>> &keys,
                                  const std::vector<S> &mask = {}, std::size_t subdivisions = 1,
                                  std::size_t max_transforms = 10000000);
/// Evaluate edits against the original independent channel clocks.
template <class S> PoseT<S> sample_root_warp(const MotionClipT<S> &, double, const RootWarpT<S> &);
template <class S>
PoseT<S> sample_deformed(const MotionClipT<S> &, const std::vector<MotionDeformationKeyT<S>> &,
                         double, const std::vector<S> &mask = {});
/// Unaffected channels keep their original interpolation and tangent data. Edited channels
/// retain source and edit instants, with extra keys where the sampled interpolation error exceeds
/// tolerance.
template <class S>
MotionClipT<S> warp_root_clip(const MotionClipT<S> &, const RootWarpT<S> &, double tolerance = 1e-4,
                              std::size_t max_transforms = 10000000);
template <class S>
MotionClipT<S> deform_motion_clip(const MotionClipT<S> &,
                                  const std::vector<MotionDeformationKeyT<S>> &,
                                  const std::vector<S> &mask = {}, double tolerance = 1e-4,
                                  std::size_t max_transforms = 10000000);
using RootWarp = RootWarpT<double>;
using MotionDeformationKey = MotionDeformationKeyT<double>;
} // namespace anima
