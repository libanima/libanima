// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion.h"
#include "priority_ik.h"

namespace anima {
enum class ClearanceState { Clear, Violation, Unresolved };
struct MotionClearanceOptions {
  double tolerance = 1e-5;
  int max_depth = 12;
  std::size_t max_queries = 100000;
  double minimum_interval = 1e-7;
};
template <class S> struct MotionClearanceIntervalT {
  std::size_t constraint = 0;
  double begin = 0, end = 0;
  ClearanceState state = ClearanceState::Unresolved;
  std::optional<double> witness_time;
  S witness_gap = 0; // signed distance minus requested clearance
};
template <class S> struct MotionClearanceReportT {
  std::vector<MotionClearanceIntervalT<S>> intervals;
  std::size_t queries = 0;
  bool clear() const;
  bool has_violation() const;
};
/// Check fixed material points against static planes, spheres, and capsules over
/// every sample interval, using sample()'s local slerp and affine scale/translation
/// interpolation. The motion must contain at least two samples.
/// Positive-weight constraints participate; zero weight disables
/// a constraint. The report is vacuously clear if none participates.
/// Adaptive bounds include the curved path between samples. A violation has an
/// evaluated witness; a clear interval has a conservative distance bound within
/// the requested numerical tolerance. Exhausted budgets return Unresolved.
/// This checks the supplied points, not the character's entire surface. Rebind
/// material points when morph geometry changes. No physical response is implied.
template <class S>
MotionClearanceReportT<S> motion_clearance(const SampledMotionT<S> &motion,
                                           const std::vector<PointSeparationT<S>> &constraints,
                                           const MotionClearanceOptions &options = {});
using MotionClearanceReport = MotionClearanceReportT<double>;
} // namespace anima
