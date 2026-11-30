// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "deformation_geometry.h"
#include "mesh_collision.h"
#include "motion_assembly.h"
#include "whole_body.h"
namespace anima {
struct MotionGeometryPair {
  std::vector<std::size_t> first, second;
  bool self = false; // Self queries use first only; second must be empty.
};
struct MotionCollisionOptions {
  MeshCollisionOptions collision;
  int max_depth = 12;
  std::size_t max_queries = 10000;
  double minimum_interval = 1e-6;
};
enum class IntervalState { Clear, Collision, Unresolved };
template <class S> struct MotionCollisionIntervalT {
  std::size_t pair = 0;
  double begin = 0, end = 0;
  IntervalState state = IntervalState::Unresolved;
  std::optional<double> witness_time;
  MeshCollisionReportT<S> witness;
};
template <class S> struct MotionCollisionReportT {
  std::vector<MotionCollisionIntervalT<S>> intervals;
  std::size_t queries = 0;
  /// True only when every interval was certified clear. Unresolved is not clear.
  bool clear() const;
  bool has_collision() const;
};
/// Conservative adaptive interval checks for the interpolation used by sample():
/// local shortest-path slerp, linear translations/scales, and linear morph channels,
/// with LBS. Signed and animated scales are supported. Tests endpoints and subdivisions; uses a
/// bound on all selected vertex displacements to certify intervening separation.
/// Clear applies to the selected triangle pairs and requested clearance, including
/// containment when closed oriented surfaces permit it. Self queries retain the
/// existing adjacency/exclusion policy and do not classify self volumes.
/// A witness establishes a violation at that time, not throughout its interval.
/// Interval query/depth exhaustion and degenerate geometry return Unresolved.
/// Individual mesh-query budgets throw rather than truncating witnesses. Numerical
/// tolerances apply; this is not an exact-arithmetic predicate or physical response.
template <class S>
MotionCollisionReportT<S> motion_collisions(const CharacterT<S> &, const SampledMotionT<S> &,
                                            const std::vector<MotionGeometryPair> &,
                                            const MotionCollisionOptions & = {});
/// Same interval semantics with explicit per-mesh deformation. Near DQS sign
/// changes or nonunique DDM rotations, subdivision may remain Unresolved.
template <class S>
MotionCollisionReportT<S>
motion_collisions(const DeformationGeometryT<S> &, const SampledMotionT<S> &,
                  const std::vector<MotionGeometryPair> &, const MotionCollisionOptions & = {});
using MotionCollisionReport = MotionCollisionReportT<double>;
template <class S>
using MotionConstraintScheduleT = std::function<std::vector<IKPriorityT<S>>(double)>;
struct GeometryMotionOptions {
  MotionCollisionOptions collision;
  WholeBodyTemporalOptions temporal;
  int max_iterations = 12, max_refinements = 3;
  std::size_t max_frames = 4097, max_constraints_per_frame = 128;
  double safety_margin = .002;
};
template <class S> struct GeometryMotionResultT {
  SampledMotionT<S> motion;
  MotionCollisionReportT<S> before, after;
  SolverStatus status = SolverStatus::Stalled;
  bool constraints_satisfied = false, collision_free = false;
  int iterations = 0, refinements = 0;
  bool derivative_limits_satisfied = true;
  std::vector<TemporalDerivativeReport> derivative_reports;
};
/// Joint root/body sequence correction using LBS material witnesses. Both sides
/// of a contact can move; use an assembly to couple actors and objects, and select
/// only the variables that may change. Time-dependent preservation constraints
/// precede clearance. The deterministic schedule is evaluated on the current grid.
/// Local separating planes are rebuilt from the current geometry each iteration.
/// Interframe witnesses trigger uniform midpoint insertion, up to explicit budgets;
/// fixed-frame indices are remapped, and morphs/events remain on the same timeline.
/// The returned motion may therefore have a finer grid. Requires >=3 samples.
/// Final collision_free requires every selected interval to be certified clear;
/// constraints_satisfied includes preservation targets and sampled derivative limits.
/// Derivative reports are measured again on the returned grid after subdivision.
/// This is a local kinematic solver:
/// conflicting constraints or an inadequate initial path may remain unresolved.
template <class S>
GeometryMotionResultT<S> refine_geometry_motion(const CharacterT<S> &, const SampledMotionT<S> &,
                                                const std::vector<MotionGeometryPair> &,
                                                const MotionConstraintScheduleT<S> & = {},
                                                const GeometryMotionOptions & = {});
/// Uses the selected deformer for collision witnesses, actual contact residuals,
/// and numerical whole-body derivatives. DDM morph changes are reprepared.
/// Existing preservation priorities remain first. As with the LBS overload,
/// local correction may stall; the complete interval report determines clearance.
template <class S>
GeometryMotionResultT<S> refine_geometry_motion(const DeformationGeometryT<S> &,
                                                const SampledMotionT<S> &,
                                                const std::vector<MotionGeometryPair> &,
                                                const MotionConstraintScheduleT<S> & = {},
                                                const GeometryMotionOptions & = {});
using GeometryMotionResult = GeometryMotionResultT<double>;
} // namespace anima
