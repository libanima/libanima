// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "contacts.h"
#include "whole_body.h"
#include <array>
namespace anima {
template <class S> struct FootLimbT {
  std::array<int, 3> chain; // Consecutive hip, knee, ankle. Limbs must be disjoint.
  Vec3<S> heel = Vec3<S>::Zero(), toe = Vec3<S>(0, 0, S(.15)); // Ankle-local points.
};
template <class S> struct FootPlantT {
  std::size_t limb = 0;
  double begin = 0, end = 0;          // Closed interval, seconds; at least one sampled frame.
  std::optional<Vec3<S>> heel, toe;   // Requested stationary world anchors.
  std::optional<Quat<S>> orientation; // Optional world ankle orientation, e.g. terrain normal.
};
enum class FootskateMethod { Automatic, Analytic, WholeBody };
struct FootskateOptions {
  int root = 0, root_projection_iterations = 40, root_filter_radius = 3;
  double blend_duration = .15, max_root_shift = .2, max_stretch = 1.03;
  double position_tolerance = 1e-4;
  // 1 keeps fixed bone lengths. Stretch scales only knee/ankle local offsets.
  // Optional ground clearance applies to the two specified sole points.
  std::optional<double> ground_height;
  std::vector<JointLimit> limits;
  // Automatic retains analytic behavior on unit-scale motion and selects the
  // affine whole-body solver otherwise. Explicit Analytic rejects nonunit scales.
  FootskateMethod method = FootskateMethod::Automatic;
  WholeBodyTemporalOptions temporal = [] {
    WholeBodyTemporalOptions o;
    o.pin_endpoints = false;
    return o;
  }();
};
template <class S> struct FootskateFrameReportT {
  std::size_t frame = 0;
  Vec3<S> root_shift = Vec3<S>::Zero();
  std::vector<S> stretch, heel_error, toe_error, penetration;
  std::vector<bool> planted;
  bool satisfied = true;
};
template <class S> struct FootskateResultT {
  SampledMotionT<S> motion;
  std::vector<FootskateFrameReportT<S>> reports;
  bool satisfied = true;
  FootskateMethod method = FootskateMethod::Analytic;
};
/// Observe mean sole-point positions over explicitly supplied ankle contact
/// intervals. Optionally project both points to a horizontal plane, preserving
/// their separation along the mean foot direction. Does not infer foot plants.
template <class S>
std::vector<FootPlantT<S>>
footplants(const SampledMotionT<S> &motion, const std::vector<FootLimbT<S>> &limbs,
           const ContactTrackT<S> &contacts, std::optional<double> ground_height = {});
/// Offline footskate cleanup inspired by Kovar, Schreiner, and Gleicher (2002).
/// Solves heel/toe ankle goals, bounded root reachability projection, temporal
/// root filtering, analytic two-bone IK, optional bounded stretching, and blends
/// corrections outside plant intervals. Preserves upper-body local transforms,
/// metadata, and unmodified frames outside the blend support (unless ground
/// clearance or joint-limit projection is requested). One top-level root and
/// disjoint limbs. The analytic method requires unit scales.
///
/// This native variant uses finite alternating sphere projections and existing
/// two-bone IK, not the original solver's exact sphere intersection or softened
/// knee formula. Limits/stretch/root bounds can leave residuals; reports contain
/// the final heel/toe errors. Consecutive plant samples transport the preceding
/// solved knee pole; swing-floor lifts also use the preceding pose to retain bend
/// continuity near extension. The first solve uses the input knee direction.
/// No balance or whole-body collision guarantee.
///
/// Automatic uses WholeBody for nonunit, signed, or animated scales. That method
/// constrains the actual affine heel/toe points, couples root translation and
/// limb rotations over time, and retains every local scale and bone offset.
/// It uses temporal for smoothing; root_projection_iterations, root_filter_radius,
/// and optional stretching belong to the analytic method. max_root_shift remains
/// a per-frame bound. blend_duration defines the surrounding adjustable interval;
/// other samples stay fixed unless ground or joint-limit correction is requested.
/// An explicit WholeBody request also works on unit-scale rigs. No method is
/// silently substituted for an explicit choice; inspect result.method and residuals.
template <class S>
FootskateResultT<S>
cleanup_footskate(const SampledMotionT<S> &motion, const std::vector<FootLimbT<S>> &limbs,
                  const std::vector<FootPlantT<S>> &plants, const FootskateOptions &options = {});
using FootLimb = FootLimbT<double>;
using FootPlant = FootPlantT<double>;
using FootskateResult = FootskateResultT<double>;
} // namespace anima
