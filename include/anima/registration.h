// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion_graph.h"
#include "time_map.h"
namespace anima {
struct RegistrationOptions {
  int max_run = 2, window_radius = 2; // DTW horizontal/vertical run limit; frame window.
  std::size_t max_cells = 1000000;
  std::vector<int> joints; // Empty uses all non-end joints of compatible skeletons.
  // Group-only option. At least three controls enable a coupled, monotone
  // quadratic B-spline fit to all correspondences on a shared knot vector.
  std::size_t group_spline_controls = 0, group_spline_iterations = 150;
  double group_spline_coupling = .04;
  RegistrationSpace space = RegistrationSpace::GroundPlane;
};
/// Exact dynamic programming over diagonal and run-length states. Rows are
/// source frames, columns are reference frames. Nonnegative finite costs only.
/// Path includes both corners; an impossible slope-limited path is unreachable.
DTWResult bounded_time_warp(const Eigen::MatrixXd &costs, int max_run = 2,
                            std::size_t max_states = 10000000);
template <class S> struct RegistrationCurveT {
  TimeMap time; // Strict output/reference-to-source knots.
  std::vector<double> alignment_times;
  Matrix<S> alignment; // Planar mode: yaw, X, Z. Rigid 3D mode: X, Y, Z translation.
  std::vector<S> rms;
  std::vector<bool> yaw_determined;
  DTWResult correspondence;
  std::vector<double> spline_controls; // Normalized source times on an open uniform knot vector.
  std::vector<Quat<S>> spatial_rotations; // In 3D mode, alignment stores XYZ translation.
  std::vector<bool> rotation_determined;
};
/// Pairwise registration using windowed registered joint-cloud distances and
/// slope-limited DTW. Compatible Y-up skeletons, at least two samples each.
/// The time map uses monotone cubic Hermite interpolation and alignment uses
/// cubic Hermite interpolation. These replace the quadratic B-spline fitting in
/// Kovar and Gleicher (2003).
template <class S>
RegistrationCurveT<S> register_motion(const SampledMotionT<S> &source,
                                      const SampledMotionT<S> &reference,
                                      const RegistrationOptions &options = {});
template <class S> struct GroupRegistrationT {
  SampledMotionT<S> reference;
  std::vector<RegistrationCurveT<S>> curves;
  std::vector<SampledMotionT<S>> aligned;
};
/// Fit a shared reference by alternating pairwise DTW and a weighted pose mean
/// on the selected seed clock. Each returned curve maps an original motion to
/// the final reference, retaining the corresponding aligned events and poses.
/// This is an iterative template estimate with a fixed clock and the selected spatial alignment.
template <class S>
GroupRegistrationT<S> register_motions(const std::vector<SampledMotionT<S>> &motions,
                                       const std::vector<S> &weights, std::size_t clock = 0,
                                       std::size_t updates = 3,
                                       const RegistrationOptions &options = {});
/// Sample the fitted group spline or pairwise Hermite clock, in seconds.
template <class S>
double registration_source_time(const RegistrationCurveT<S> &, double output_time);
template <class S>
double registration_output_time(const RegistrationCurveT<S> &, double source_time);
/// C1 monotone interpolation through time_map knots; no time reversal or holds.
double smooth_source_time(const TimeMap &map, double output);
double smooth_output_time(const TimeMap &map, double source);
template <class S>
TransformT<S> registration_transform(const RegistrationCurveT<S> &curve, double time);
template <class S>
PoseT<S> sample_registered(const SampledMotionT<S> &source, const RegistrationCurveT<S> &curve,
                           double time);
/// Uniform reference-time samples; events use the inverse smooth map, clipped
/// to the realized grid. Local channels and morphs retain their normal sampling.
template <class S>
SampledMotionT<S> apply_registration(const SampledMotionT<S> &source,
                                     const RegistrationCurveT<S> &curve, double fps);
/// Build fixed planting requests over intersections of matched same-joint
/// intervals. Source anchors are spatially aligned at each overlap's midpoint,
/// then blended with reference anchors. Unmatched intervals are omitted.
/// This conservative policy differs from the paper's constraint splitting.
/// Apply correct_contacts explicitly and inspect residuals after blending.
template <class S>
ConstraintSetT<S> registration_contacts(const ContactTrackT<S> &source,
                                        const ContactTrackT<S> &reference,
                                        const RegistrationCurveT<S> &curve, S source_weight);
template <class S> struct RegisteredBlendT {
  RegistrationCurveT<S> alignment;
  ConstraintSetT<S> constraints;
  ContactCorrectionT<S> corrected;
};
/// Align two performances on the reference clock, blend their poses, and enforce
/// their overlapping contacts. The correspondence and per-frame IK residuals
/// remain accessible. The source weight controls both the pose and anchor blend.
template <class S>
RegisteredBlendT<S>
blend_registered_contacts(const SampledMotionT<S> &source, const ContactTrackT<S> &source_contacts,
                          const SampledMotionT<S> &reference,
                          const ContactTrackT<S> &reference_contacts, S source_weight,
                          const RegistrationOptions &registration = {}, const IKOptions &ik = {},
                          EventPolicy events = EventPolicy::Merge);
using RegistrationCurve = RegistrationCurveT<double>;
} // namespace anima
