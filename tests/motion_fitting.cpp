// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/motion_fitting.h>
#include <anima/skeleton_calibration.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace anima;
int checks = 0;
const char *scalar_name = "";
void check(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(std::string(scalar_name) + ": " + message);
}
template <class F> void rejects(F f, const char *message) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, message);
}
template <class S> std::shared_ptr<const SkeletonT<S>> single_joint() {
  std::vector<JointT<S>> joints(1);
  joints[0].name = "root";
  return std::make_shared<const SkeletonT<S>>(joints);
}
template <class S>
SampledMotionT<S> recording(std::shared_ptr<const SkeletonT<S>> rig, std::size_t count = 1) {
  SampledMotionT<S> motion;
  motion.skeleton = rig;
  motion.interval = .1;
  const auto rest = rest_pose(rig);
  for (std::size_t f = 0; f < count; ++f)
    motion.local.insert(motion.local.end(), rest.local.begin(), rest.local.end());
  return motion;
}
MotionFitOptions unregularized(PoseVariables variables) {
  MotionFitOptions options;
  options.solver.variables = std::move(variables);
  options.solver.max_rotation_step = .3;
  options.solver.max_translation_step = .5;
  options.max_iterations = 120;
  options.loss = FittingLoss::Squared;
  options.pose_weight = options.translation_weight = 0;
  options.velocity_weight = options.acceleration_weight = 0;
  options.linear_velocity_weight = options.linear_acceleration_weight = 0;
  options.damping = 1e-6;
  options.relative_tolerance = 1e-10;
  options.gradient_tolerance = 1e-8;
  return options;
}
template <class S>
void add_position(MotionObservationsT<S> &data, std::size_t frame, int joint, const Vec3<S> &target,
                  double confidence = 1, const Vec3<S> &offset = Vec3<S>::Zero()) {
  data.positions.push_back({frame, joint_point<S>(joint, offset), target, confidence, "position"});
}
template <class S> bool exact_transform(const TransformT<S> &a, const TransformT<S> &b) {
  return a.translation == b.translation && a.rotation.coeffs() == b.rotation.coeffs() &&
         a.scale == b.scale;
}
template <class S> void history_check(const MotionFitResultT<S> &fit) {
  check(!fit.objective_history.empty(), "Objective history is available");
  const double eps = std::is_same_v<S, float> ? 2e-5 : 1e-10;
  check(std::abs(fit.objective_history.front() - fit.before.objective) <=
            eps * (1 + std::abs(fit.before.objective)),
        "History starts at the reported objective");
  check(std::abs(fit.objective_history.back() - fit.after.objective) <=
            eps * (1 + std::abs(fit.after.objective)),
        "History ends at the reported objective");
  for (std::size_t i = 0; i < fit.objective_history.size(); ++i) {
    check(std::isfinite(fit.objective_history[i]), "Finite objective history");
    if (i)
      check(fit.objective_history[i] <=
                fit.objective_history[i - 1] + eps * (1 + std::abs(fit.objective_history[i - 1])),
            "Accepted steps do not increase the actual robust objective");
  }
}

template <class S> void analytical_costs() {
  const auto rig = single_joint<S>();
  const auto motion = recording(rig);
  auto options = unregularized({{}, {0}});
  MotionObservationsT<S> data;
  add_position<S>(data, 0, 0, Vec3<S>(3, 4, 0), .5);
  options.position_scale = 2;
  options.position_weight = 3;
  const double eps = std::is_same_v<S, float> ? 1e-5 : 1e-10;
  auto e = evaluate_motion_fit(motion, motion, data, options);
  check(std::abs(e.measures.objective - 37.5) < eps,
        "Squared cost confidence and scale convention");
  check(std::abs(e.measures.position_rms - 5) < eps, "RMS uses physical residual units");
  options.loss = FittingLoss::Huber;
  e = evaluate_motion_fit(motion, motion, data, options);
  check(std::abs(e.measures.objective - 24) < eps, "Exact Huber cost, not the IRLS surrogate");
  options.loss = FittingLoss::Cauchy;
  e = evaluate_motion_fit(motion, motion, data, options);
  check(std::abs(e.measures.objective - 6 * std::log(7.25)) < eps,
        "Exact Cauchy cost, not the IRLS surrogate");
  check(e.observations.size() == 1 && e.observations[0].used &&
            std::abs(e.observations[0].objective - e.measures.objective) < eps,
        "Observation cost agrees with the total");

  data.positions.clear();
  const auto q = rotation_exp<S>(Vec3<S>(0, 0, S(.6)));
  data.orientations.push_back({0, 0, q, .25, "orientation"});
  options.loss = FittingLoss::Squared;
  options.orientation_scale = .2;
  options.orientation_weight = 2;
  e = evaluate_motion_fit(motion, motion, data, options);
  check(std::abs(e.measures.objective - .18) < eps,
        "Angular observations use radians and confidence");
  data.orientations[0].orientation.coeffs() *= S(-1);
  const auto antipodal = evaluate_motion_fit(motion, motion, data, options);
  check(std::abs(e.measures.objective - antipodal.measures.objective) < eps,
        "Quaternion sign does not change orientation cost");
}

template <class S> void weighted_fit_and_derivative() {
  const auto rig = single_joint<S>();
  auto initial = recording(rig);
  initial.local[0].rotation = rotation_exp<S>(Vec3<S>(S(.2), S(-.1), S(.3)));
  const auto saved = initial;
  MotionObservationsT<S> data;
  const Vec3<S> a(S(.2), S(.1), S(-.3)), b(S(.6), S(-.1), S(.1));
  add_position<S>(data, 0, 0, a, .25);
  add_position<S>(data, 0, 0, b, .75);
  auto options = unregularized({{}, {0}});
  const auto fit = fit_motion(initial, data, options);
  const Vec3<S> expected = S(.25) * a + S(.75) * b;
  const S eps = std::is_same_v<S, float> ? S(2e-4) : S(2e-7);
  check((fit.motion.local[0].translation - expected).norm() < eps,
        "Translations recover the analytical confidence-weighted mean");
  const double residual_cost =
      .25 * (expected - a).squaredNorm() + .75 * (expected - b).squaredNorm();
  check(std::abs(fit.after.objective - residual_cost) < eps,
        "Inconsistent measurements retain their nonzero minimum residual");
  check(fit.after.position_rms > .1, "Convergence is not reported as zero measurement error");
  check(fit.motion.local[0].rotation.coeffs() == initial.local[0].rotation.coeffs(),
        "Unselected rotation is preserved exactly");
  check(exact_transform(initial.local[0], saved.local[0]), "Input motion is not mutated");
  history_check(fit);

  // Independent numerical gradient of the public cost against the quadratic's
  // closed-form derivative, including the dt-weighted reference prior.
  auto point = initial;
  point.local[0].translation = Vec3<S>(S(.17), S(-.11), S(.08));
  options.translation_weight = 2;
  const S h = std::is_same_v<S, float> ? S(.002) : S(1e-5);
  for (int axis = 0; axis < 3; ++axis) {
    auto plus = point, minus = point;
    plus.local[0].translation[axis] += h;
    minus.local[0].translation[axis] -= h;
    const double numerical =
        (evaluate_motion_fit(plus, initial, data, options).measures.objective -
         evaluate_motion_fit(minus, initial, data, options).measures.objective) /
        (2 * double(h));
    const auto p = point.local[0].translation;
    const double exact = 2 * (.25 * (p[axis] - a[axis]) + .75 * (p[axis] - b[axis])) +
                         2 * initial.interval * options.translation_weight * p[axis];
    check(std::abs(numerical - exact) < (std::is_same_v<S, float> ? 2e-5 : 1e-8),
          "Public cost finite difference matches the analytical derivative");
  }
}

template <class S> void marker_rotation_and_orientation() {
  const auto rig = single_joint<S>();
  const auto initial = recording(rig);
  const auto q = rotation_exp<S>(Vec3<S>(S(.2), S(.3), S(-.15)));
  const Vec3<S> t(S(.25), S(-.15), S(.1));
  MotionObservationsT<S> data;
  const std::vector<Vec3<S>> offsets = {Vec3<S>::Zero(), Vec3<S>::UnitX(), Vec3<S>::UnitY(),
                                        Vec3<S>::UnitZ()};
  for (const auto &offset : offsets)
    add_position<S>(data, 0, 0, Vec3<S>(q * offset + t), 1, offset);
  auto options = unregularized({{0}, {0}});
  const auto fit = fit_motion(initial, data, options);
  const S eps = std::is_same_v<S, float> ? S(6e-4) : S(2e-6);
  check((fit.motion.local[0].translation - t).norm() < eps,
        "Noncollinear markers recover rigid translation");
  check(angular_distance(fit.motion.local[0].rotation, q) < eps,
        "Marker local offsets make the joint rotation observable");
  check(fit.after.position_rms < eps, "Recovered markers match world observations");
  history_check(fit);

  MotionObservationsT<S> orientations;
  orientations.orientations.push_back({0, 0, q, 1, "joint frame"});
  options = unregularized({{0}, {}});
  const auto rotation_fit = fit_motion(initial, orientations, options);
  check(angular_distance(rotation_fit.motion.local[0].rotation, q) < eps,
        "Orientation observations recover a local rotation");
  check(rotation_fit.after.orientation_count == 1 && rotation_fit.after.position_count == 0,
        "Orientation-only evidence is counted separately");
}

template <class S> void missing_and_robust_measurements() {
  const auto rig = single_joint<S>();
  const auto initial = recording(rig);
  auto options = unregularized({{}, {0}});
  MotionObservationsT<S> data;
  add_position<S>(data, 0, 0, Vec3<S>(S(.2), 0, 0));
  const auto complete = fit_motion(initial, data, options);
  add_position<S>(data, 0, 0, Vec3<S>::Constant(std::numeric_limits<S>::quiet_NaN()), 0);
  Quat<S> unavailable;
  unavailable.coeffs().setConstant(std::numeric_limits<S>::quiet_NaN());
  data.orientations.push_back({0, 0, unavailable, 0, "missing orientation"});
  const auto missing = fit_motion(initial, data, options);
  check((missing.motion.local[0].translation - complete.motion.local[0].translation).norm() == S(0),
        "Zero-confidence unavailable targets are equivalent to omitted measurements");
  check(missing.after.position_count == 1 && missing.after.orientation_count == 0 &&
            missing.after.skipped_count == 2,
        "Missing measurements are counted explicitly");
  check(!missing.observations[1].used && !missing.observations[2].used,
        "Unavailable measurements are not reported as used");
  MotionObservationsT<S> empty;
  const auto unsupported = fit_motion(initial, empty, options);
  check(unsupported.after.position_count == 0 && unsupported.after.orientation_count == 0 &&
            unsupported.frames[0].position_count == 0 &&
            unsupported.frames[0].orientation_count == 0,
        "No observations are reported as absent evidence, not recovered data");
  check(exact_transform(unsupported.motion.local[0], initial.local[0]),
        "An unsupported, unregularized pose remains unchanged");

  data = {};
  for (int i = 0; i < 6; ++i)
    add_position<S>(data, 0, 0, Vec3<S>::Zero());
  add_position<S>(data, 0, 0, Vec3<S>(3, 0, 0));
  const auto squared = fit_motion(initial, data, options);
  const S eps = std::is_same_v<S, float> ? S(3e-4) : S(2e-6);
  check(std::abs(squared.motion.local[0].translation.x() - S(3.0 / 7)) < eps,
        "Squared loss recovers the outlier-contaminated analytical mean");
  options.position_scale = .02;
  options.loss = FittingLoss::Huber;
  const auto huber = fit_motion(initial, data, options);
  check(std::abs(huber.motion.local[0].translation.x() - S(.02 / 6)) < eps,
        "Huber loss recovers the analytical robust minimum");
  check(huber.motion.local[0].translation.norm() <
            squared.motion.local[0].translation.norm() * S(.1),
        "Huber rejects the same gross outlier more effectively than squared loss");
  options.loss = FittingLoss::Cauchy;
  const auto cauchy = fit_motion(initial, data, options);
  check(cauchy.motion.local[0].translation.norm() < S(.003),
        "Cauchy downweights the same gross outlier near the inlier solution");
  check(huber.observations.back().robust_weight < huber.observations.front().robust_weight &&
            cauchy.observations.back().robust_weight < cauchy.observations.front().robust_weight,
        "Observation diagnostics expose robust outlier downweighting");
  history_check(huber);
  history_check(cauchy);
}

template <class S> void temporal_gaps_and_preservation() {
  const auto rig = single_joint<S>();
  auto initial = recording(rig, 9);
  initial.start = 1.25;
  initial.name = "sparse observations";
  initial.events.push_back({"interval", 1.25, 1.65});
  initial.morph_weights[0] = Matrix<S>::Constant(9, 2, S(.3));
  initial.frame(8)[0].translation.x() = S(.8);
  for (std::size_t f = 1; f < 8; ++f)
    initial.frame(f)[0].translation = Vec3<S>(S(.07), S(.03), S(-.02));
  const auto saved = initial;
  MotionObservationsT<S> observations;
  add_position<S>(observations, 0, 0, Vec3<S>::Zero());
  add_position<S>(observations, 8, 0, Vec3<S>(S(.8), 0, 0));
  auto options = unregularized({{}, {0}});
  options.linear_acceleration_weight = 1;
  options.pin_endpoints = true;
  const auto fit = fit_motion(initial, observations, options);
  const S eps = std::is_same_v<S, float> ? S(5e-4) : S(2e-6);
  for (std::size_t f = 0; f < 9; ++f)
    check((fit.motion.frame(f)[0].translation - Vec3<S>(S(.1 * f), 0, 0)).norm() < eps,
          "Acceleration prior fills a gap with the unique line between fixed endpoints");
  check(exact_transform(fit.motion.frame(0)[0], initial.frame(0)[0]) &&
            exact_transform(fit.motion.frame(8)[0], initial.frame(8)[0]),
        "Fixed endpoints remain bitwise identical");
  check(fit.frames.size() == 9 && fit.frames[4].position_count == 0,
        "Interpolated samples remain identified as unobserved");
  check(fit.motion.skeleton == initial.skeleton && fit.motion.start == initial.start &&
            fit.motion.interval == initial.interval && fit.motion.name == initial.name &&
            fit.motion.events.size() == 1 && fit.motion.events[0].name == "interval" &&
            fit.motion.events[0].begin == 1.25 && fit.motion.events[0].end == 1.65 &&
            fit.motion.morph_weights.at(0) == initial.morph_weights.at(0),
        "Fitting retains the rig, time grid, name, events, and morphology tracks");
  for (std::size_t i = 0; i < initial.local.size(); ++i)
    check(exact_transform(initial.local[i], saved.local[i]), "Sequence input remains unchanged");
  history_check(fit);

  auto angular = recording(rig, 7);
  angular.frame(6)[0].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.6)));
  options = unregularized({{0}, {}});
  options.acceleration_weight = 1;
  options.fixed_frames = {0, 6};
  const auto smooth = fit_motion(angular, MotionObservationsT<S>{}, options);
  for (std::size_t f = 0; f < 7; ++f)
    check(angular_distance(smooth.motion.frame(f)[0].rotation,
                           rotation_exp<S>(Vec3<S>(0, 0, S(.1 * f)))) < eps,
          "Angular prior fills a same-axis gap with constant angular velocity");
  check(exact_transform(smooth.motion.frame(0)[0], angular.frame(0)[0]) &&
            exact_transform(smooth.motion.frame(6)[0], angular.frame(6)[0]),
        "Explicit fixed angular samples remain exact");
}

template <class S> void constraints_and_status() {
  const auto rig = single_joint<S>();
  const auto initial = recording(rig);
  MotionObservationsT<S> data;
  add_position<S>(data, 0, 0, Vec3<S>(1, 0, 0));
  auto options = unregularized({{}, {0}});
  options.solver.translation_bounds.push_back(
      {0, Eigen::Vector3d(-.2, -.2, -.2), Eigen::Vector3d(.2, .2, .2)});
  const auto bounded = fit_motion(initial, data, options);
  const S eps = std::is_same_v<S, float> ? S(3e-4) : S(2e-6);
  check(std::abs(bounded.motion.local[0].translation.x() - S(.2)) < eps,
        "Constrained translation reaches the known bound optimum");
  check(std::abs(bounded.after.position_rms - .8) < eps && bounded.observations[0].residual > .79,
        "Unreachable observations retain their measured residual");
  auto inward_data = data;
  inward_data.positions[0].position.x() = S(.1);
  const auto released = fit_motion(bounded.motion, inward_data, options);
  check(std::abs(released.motion.local[0].translation.x() - S(.1)) < eps,
        "An active upper bound permits movement back into the interior");
  history_check(bounded);
  auto infeasible = initial;
  infeasible.local[0].translation.x() = S(.4);
  auto fixed_options = options;
  fixed_options.fixed_frames = {0};
  rejects([&] { fit_motion(infeasible, data, fixed_options); },
          "An infeasible fixed frame is rejected rather than silently moved");
  auto initialization_options = options;
  initialization_options.max_iterations = 0;
  const auto projected = fit_motion(infeasible, data, initialization_options);
  check(std::abs(projected.motion.local[0].translation.x() - S(.2)) < eps &&
            std::abs(projected.before.objective - .64) < eps,
        "Free initial frames and the reported initial objective use feasible bound projection");

  options = unregularized({{0}, {}});
  options.solver.limits.push_back({0, Eigen::Vector3d::UnitZ(), 0, 0, .3});
  data = {};
  add_position<S>(data, 0, 0, Vec3<S>::UnitY(), 1, Vec3<S>::UnitX());
  const auto hinge = fit_motion(initial, data, options);
  check(angular_distance(hinge.motion.local[0].rotation, rotation_exp<S>(Vec3<S>(0, 0, S(.3)))) <
            eps,
        "The constrained marker optimum obeys the hinge twist limit");
  check(hinge.after.position_rms > 1, "Hinge-limited target is not described as attained");

  options = unregularized({{}, {}});
  const auto locked = fit_motion(initial, data, options);
  check(exact_transform(locked.motion.local[0], initial.local[0]) && locked.after.position_rms > 1,
        "Empty variable lists lock the pose without hiding residuals");
  options = unregularized({{}, {0}});
  options.max_iterations = 0;
  const auto stopped = fit_motion(initial, data, options);
  check(exact_transform(stopped.motion.local[0], initial.local[0]) && stopped.iterations == 0,
        "Zero iteration budget performs no fit");
  check(stopped.status == SolverStatus::IterationLimit,
        "Exhausted budget does not claim optimization convergence");
}

template <class S> void arbitrary_hierarchy_and_reference() {
  std::vector<JointT<S>> joints(4);
  joints[0].name = "tip";
  joints[0].parent = 2;
  joints[0].end_site = true;
  joints[0].rest.translation = Vec3<S>(1, 0, 0);
  joints[1].name = "other root";
  joints[1].rest.translation = Vec3<S>(0, 3, 0);
  joints[2].name = "elbow";
  joints[2].parent = 3;
  joints[2].rest.translation = Vec3<S>(1, 0, 0);
  joints[3].name = "root";
  auto rig = std::make_shared<const SkeletonT<S>>(joints);
  const auto initial = recording(rig, 3);
  MotionObservationsT<S> data;
  for (std::size_t f = 0; f < 3; ++f) {
    add_position<S>(data, f, 0, Vec3<S>(S(2.2 + .1 * f), S(-.1), S(.3)));
    add_position<S>(data, f, 1, Vec3<S>(S(-.2), S(3.1), S(.05 * f)));
  }
  auto options = unregularized({{}, {3, 1}});
  const auto fit = fit_motion(initial, data, options);
  const S eps = std::is_same_v<S, float> ? S(3e-4) : S(2e-6);
  check(fit.after.position_rms < eps, "Multiple roots and out-of-order joints fit independently");
  for (std::size_t f = 0; f < 3; ++f) {
    check(exact_transform(fit.motion.frame(f)[0], initial.frame(f)[0]) &&
              exact_transform(fit.motion.frame(f)[2], initial.frame(f)[2]),
          "Unselected child transforms preserve bone lengths and offsets");
    check((fit.motion.frame(f)[3].translation - Vec3<S>(S(.2 + .1 * f), S(-.1), S(.3))).norm() <
              eps,
          "Descendant observation moves the correct root");
  }
  const auto from_rig = fit_motion(rig, 3, .1, data, options, 2.0);
  check(from_rig.after.position_rms < eps && from_rig.motion.start == 2,
        "Direct reconstruction supports an arbitrary forest and explicit time origin");

  auto oriented = recording(rig);
  const auto parent_rotation = rotation_exp<S>(Vec3<S>(S(.3), S(-.1), S(.2)));
  const auto local_rotation = rotation_exp<S>(Vec3<S>(S(.15), S(.3), S(-.2)));
  oriented.frame(0)[3].rotation = parent_rotation;
  MotionObservationsT<S> world_orientation;
  world_orientation.orientations.push_back(
      {0, 2, parent_rotation * local_rotation, 1, "world frame"});
  options = unregularized({{2}, {}});
  const auto local_fit = fit_motion(oriented, world_orientation, options);
  check(angular_distance(local_fit.motion.frame(0)[2].rotation, local_rotation) < S(3) * eps,
        "Child orientation observations are interpreted in world coordinates");
  check(exact_transform(local_fit.motion.frame(0)[3], oriented.frame(0)[3]),
        "Recovering a child rotation preserves its locked parent");
  data = {};
  const Vec3<S> local_offset(S(1.2), S(.15), S(-.1));
  add_position<S>(data, 0, 2, Vec3<S>(parent_rotation * local_offset));
  options = unregularized({{}, {2}});
  const auto translated_child = fit_motion(oriented, data, options);
  check((translated_child.motion.frame(0)[2].translation - local_offset).norm() < eps,
        "Explicit nonroot translation fitting uses the rotated parent frame");

  const auto one = single_joint<S>();
  const auto reference = recording(one);
  auto continuation = reference;
  continuation.local[0].translation.x() = S(.8);
  data = {};
  add_position<S>(data, 0, 0, Vec3<S>(1, 0, 0));
  options = unregularized({{}, {0}});
  options.translation_weight = 10;
  const auto prior_fit = fit_motion(continuation, reference, data, options);
  check(std::abs(prior_fit.motion.local[0].translation.x() - S(.5)) < eps,
        "Explicit reference prior remains anchored while continuing a fit");
}

template <class S> void malformed_inputs() {
  const auto rig = single_joint<S>();
  const auto initial = recording(rig);
  MotionObservationsT<S> data;
  add_position<S>(data, 0, 0, Vec3<S>(1, 0, 0));
  const auto options = unregularized({{}, {0}});
  auto bad = data;
  bad.positions[0].frame = 1;
  rejects([&] { fit_motion(initial, bad, options); }, "Out-of-range observation frame rejected");
  bad.positions[0].confidence = 0;
  rejects([&] { fit_motion(initial, bad, options); },
          "Missing targets still require valid frame addresses");
  bad = data;
  bad.positions[0].point = joint_point<S>(7);
  rejects([&] { fit_motion(initial, bad, options); }, "Invalid observed joint rejected");
  for (double confidence : {-1., 1.1, std::numeric_limits<double>::quiet_NaN()}) {
    bad = data;
    bad.positions[0].confidence = confidence;
    rejects([&] { fit_motion(initial, bad, options); }, "Invalid confidence rejected");
  }
  bad = data;
  bad.positions[0].position.x() = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { fit_motion(initial, bad, options); }, "Nonfinite available position rejected");
  MotionObservationsT<S> angular;
  Quat<S> invalid;
  invalid.coeffs().setZero();
  angular.orientations.push_back({0, 0, invalid, 1, "invalid"});
  rejects([&] { fit_motion(initial, angular, options); }, "Zero quaternion observation rejected");
  auto invalid_options = options;
  invalid_options.position_scale = 0;
  rejects([&] { fit_motion(initial, data, invalid_options); }, "Zero robust scale rejected");
  invalid_options = options;
  invalid_options.translation_weight = -1;
  rejects([&] { fit_motion(initial, data, invalid_options); }, "Negative prior rejected");
  invalid_options = options;
  invalid_options.fixed_frames = {1};
  rejects([&] { fit_motion(initial, data, invalid_options); }, "Invalid fixed frame rejected");
  invalid_options = options;
  invalid_options.solver.variables = PoseVariables{{}, {9}};
  rejects([&] { fit_motion(initial, data, invalid_options); },
          "Invalid selected variable rejected");
  auto scaled = initial;
  scaled.local[0].scale.x() = S(2);
  rejects([&] { fit_motion(scaled, initial, data, options); },
          "Reference changing a fixed local scale rejected");
  auto reference = initial;
  reference.interval *= 2;
  rejects([&] { fit_motion(initial, reference, data, options); },
          "Mismatched reference time grid rejected");
}

template <class S> void calibration_geometry() {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "child";
  joints[0].parent = 1;
  joints[0].rest.translation = Vec3<S>(S(.5), 0, 0);
  joints[1].name = "root";
  const auto rig = std::make_shared<const SkeletonT<S>>(joints);
  auto initial = recording(rig, 6);
  MotionObservationsT<S> data;
  const Vec3<S> expected(S(.7), S(.1), S(-.1));
  std::vector<Vec3<S>> animated;
  for (std::size_t f = 0; f < initial.frames(); ++f) {
    const auto q = rotation_exp<S>(Vec3<S>(0, S(.2 * f), S(.1 * f)));
    const Vec3<S> root(S(.03 * f), 0, S(-.02 * f));
    const Vec3<S> residual(0, S(.01 * std::sin(double(f))), 0);
    animated.push_back(residual);
    initial.frame(f)[1].translation = root;
    initial.frame(f)[1].rotation = q;
    initial.frame(f)[0].translation += residual;
    add_position<S>(data, f, 0, Vec3<S>(root + q * (expected + residual)));
  }
  const auto saved = initial;
  SkeletonCalibrationOptions options;
  options.offset_weight = 0;
  options.max_offset_step = .2;
  options.max_iterations = 100;
  const auto fitting = unregularized({{}, {1}});
  const auto fit = calibrate_skeleton(initial, data, options, fitting);
  const S eps = std::is_same_v<S, float> ? S(4e-4) : S(2e-6);
  check((fit.skeleton->joints()[0].rest.translation - expected).norm() < eps,
        "Shared bone offset is recovered across changing world orientations");
  check(fit.report.degrees_of_freedom == 3 && fit.report.data_rank == 3 &&
            !fit.report.rank_deficient && fit.report.position_count == 6,
        "Calibration reports the observable three-dimensional offset design");
  for (std::size_t f = 0; f < initial.frames(); ++f) {
    check((fit.motion.frame(f)[0].translation - expected - animated[f]).norm() < eps,
          "Calibration preserves animated nonroot translations as residual offsets");
    check(exact_transform(fit.motion.frame(f)[1], initial.frame(f)[1]),
          "Calibration leaves root translations and orientations untouched");
  }
  check(initial.skeleton == rig &&
            initial.skeleton->joints()[0].rest.translation == Vec3<S>(S(.5), 0, 0),
        "Calibration does not mutate the original skeleton");
  for (std::size_t i = 0; i < initial.local.size(); ++i)
    check(exact_transform(initial.local[i], saved.local[i]),
          "Calibration does not mutate input samples");

  data = {};
  for (std::size_t f = 0; f < initial.frames(); ++f)
    add_position<S>(data, f, 0,
                    Vec3<S>(initial.frame(f)[1].translation +
                            initial.frame(f)[1].rotation * (Vec3<S>(S(.8), 0, 0) + animated[f])));
  SkeletonCalibrationJoint bone;
  bone.joint = 0;
  bone.mode = SkeletonCalibrationMode::Length;
  bone.minimum_length = .3;
  bone.maximum_length = .9;
  options.joints = std::vector<SkeletonCalibrationJoint>{bone};
  const auto length = calibrate_skeleton(initial, data, options, fitting);
  check((length.skeleton->joints()[0].rest.translation - Vec3<S>(S(.8), 0, 0)).norm() < eps,
        "Length calibration recovers a scalar without rotating the bone direction");
  check(length.report.degrees_of_freedom == 1 && length.report.data_rank == 1,
        "Length calibration exposes one observable scalar");
  options.joints->front().maximum_length = .65;
  const auto bounded = calibrate_skeleton(initial, data, options, fitting);
  check(std::abs(bounded.skeleton->joints()[0].rest.translation.norm() - S(.65)) < eps,
        "Bone length respects the constrained optimum");
  const auto error = evaluate_motion_fit(bounded.motion, bounded.motion, data, fitting);
  check(std::abs(error.measures.position_rms - .15) < eps,
        "Length bound retains the unavoidable observation residual");

  // Six observations at .8, with a fixed .5 reference and bone weight six,
  // have the scalar quadratic optimum (.8 + .5) / 2 = .65.
  options.joints->front().maximum_length = .9;
  options.offset_weight = 6;
  const auto anchored = calibrate_skeleton(length.motion, rig, data, options, fitting);
  check(std::abs(anchored.skeleton->joints()[0].rest.translation.norm() - S(.65)) < eps,
        "Continued calibration keeps the explicit original bone prior");
  options.joints = std::vector<SkeletonCalibrationJoint>{};
  const auto locked = calibrate_skeleton(initial, data, options, fitting);
  check(locked.skeleton->joints()[0].rest.translation ==
                initial.skeleton->joints()[0].rest.translation &&
            locked.report.degrees_of_freedom == 0,
        "An explicit empty calibration selection locks geometry");
}

template <class S> void calibration_ambiguity_and_robustness() {
  std::vector<JointT<S>> joints(4);
  joints[0].name = "tip";
  joints[0].parent = 2;
  joints[0].rest.translation = Vec3<S>(S(.5), 0, 0);
  joints[1].name = "root";
  joints[2].name = "elbow";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(S(.5), 0, 0);
  joints[3].name = "unobserved branch";
  joints[3].parent = 1;
  joints[3].rest.translation = Vec3<S>(0, 1, 0);
  const auto rig = std::make_shared<const SkeletonT<S>>(joints);
  const auto initial = recording(rig, 3);
  MotionObservationsT<S> data;
  for (std::size_t f = 0; f < initial.frames(); ++f)
    add_position<S>(data, f, 0, Vec3<S>(S(1.3), 0, 0));
  SkeletonCalibrationOptions options;
  options.offset_weight = 0;
  options.max_offset_step = .3;
  auto fitting = unregularized({{}, {1}});
  const auto ambiguous = calibrate_skeleton(initial, data, options, fitting);
  check(ambiguous.report.rank_deficient && ambiguous.report.degrees_of_freedom == 9 &&
            ambiguous.report.data_rank == 3,
        "A measured chain endpoint does not identify individual offsets");
  check(std::find(ambiguous.report.unobserved_joints.begin(),
                  ambiguous.report.unobserved_joints.end(),
                  3) != ambiguous.report.unobserved_joints.end(),
        "Unobserved skeletal branches are diagnosed");
  check(ambiguous.skeleton->joints()[3].rest.translation == joints[3].rest.translation,
        "Unobserved geometry remains unchanged without a prior");
  const S eps = std::is_same_v<S, float> ? S(4e-4) : S(2e-6);
  check(
      evaluate_motion_fit(ambiguous.motion, ambiguous.motion, data, fitting).measures.position_rms <
          eps,
      "A small calibration residual can coexist with reported rank deficiency");

  joints.resize(2);
  joints[0].parent = 1;
  const auto one_bone = std::make_shared<const SkeletonT<S>>(joints);
  const auto noisy = recording(one_bone, 7);
  data = {};
  for (std::size_t f = 0; f < noisy.frames(); ++f)
    add_position<S>(data, f, 0, Vec3<S>(f == 6 ? S(3.8) : S(.8), 0, 0));
  const auto squared = calibrate_skeleton(noisy, data, options, fitting);
  check(std::abs(squared.skeleton->joints()[0].rest.translation.x() - S(.8 + 3.0 / 7)) < eps,
        "Calibration squared loss matches the analytical contaminated mean");
  fitting.loss = FittingLoss::Huber;
  fitting.position_scale = .02;
  const auto robust = calibrate_skeleton(noisy, data, options, fitting);
  check(std::abs(robust.skeleton->joints()[0].rest.translation.x() - S(.8 + .02 / 6)) < eps,
        "Calibration Huber loss matches the analytical robust minimum");
  for (std::size_t i = 1; i < robust.objective_history.size(); ++i)
    check(robust.objective_history[i] <= robust.objective_history[i - 1] + 1e-6,
          "Calibration accepts only nonincreasing true robust cost");
}

template <class S> void combined_calibration() {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "child";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(S(.5), 0, 0);
  const auto rig = std::make_shared<const SkeletonT<S>>(joints);
  auto initial = recording(rig, 5);
  MotionObservationsT<S> data;
  for (std::size_t f = 0; f < initial.frames(); ++f) {
    const Vec3<S> root(S(.04 * f), 0, 0);
    const Vec3<S> residual(0, S(.01 * f), 0);
    initial.frame(f)[1].translation += residual;
    add_position<S>(data, f, 0, root);
    add_position<S>(data, f, 1, Vec3<S>(root + Vec3<S>(S(.8), 0, 0) + residual));
  }
  const auto saved = initial;
  CalibratedMotionFitOptions options;
  options.fitting = unregularized({{}, {0}});
  options.fitting.fixed_frames = {0};
  options.calibration.offset_weight = 0;
  options.calibration.max_offset_step = .2;
  options.max_iterations = 16;
  options.relative_tolerance = 1e-10;
  const auto fit = fit_motion_with_calibration(initial, data, options);
  check(fit.after.measures.position_rms < .002,
        "Joint fitting and calibration recover moving roots with a shared bone offset");
  check(std::abs(fit.skeleton->joints()[1].rest.translation.x() - S(.8)) < .002,
        "Combined fitting estimates one consistent skeleton for the sequence");
  check(fit.objective_history.size() >= 2 &&
            fit.after.measures.objective < fit.before.measures.objective,
        "Alternating fitting improves the common objective");
  for (std::size_t i = 1; i < fit.objective_history.size(); ++i)
    check(fit.objective_history[i] <= fit.objective_history[i - 1] + 1e-6,
          "Alternating pose and geometry steps share a nonincreasing objective");
  check(std::abs(fit.objective_history.back() - fit.after.measures.objective -
                 fit.bone_prior_objective) < 1e-6,
        "Combined objective includes the stable bone prior");
  check(exact_transform(fit.motion.frame(0)[0], initial.frame(0)[0]),
        "Combined fitting preserves the fixed root sample");
  for (std::size_t f = 0; f < initial.frames(); ++f) {
    check((fit.motion.frame(f)[1].translation - fit.skeleton->joints()[1].rest.translation -
           Vec3<S>(0, S(.01 * f), 0))
                  .norm() < S(1e-5),
          "Combined fitting retains animated residual offsets");
    for (std::size_t j = 0; j < 2; ++j)
      check(exact_transform(initial.frame(f)[j], saved.frame(f)[j]),
            "Combined fitting preserves its input");
  }
  options.fitting.solver.variables = PoseVariables{{}, {0, 1}};
  rejects([&] { fit_motion_with_calibration(initial, data, options); },
          "Calibration rejects confounded per-frame nonroot translation fitting");
  SkeletonCalibrationOptions invalid;
  invalid.joints = std::vector<SkeletonCalibrationJoint>{{0}};
  rejects([&] { calibrate_skeleton(initial, data, invalid); },
          "Root translation cannot be a bone calibration variable");

  // Independently solvable alternating problem. With dt=1 its common cost is
  // (x-1)^2 + (x+l-2)^2 + 2*x^2 + 3*(l-.5)^2. The unique solution is
  // x=17/30, l=11/15. Refreshing either prior after a round changes this answer.
  auto prior_initial = recording(rig);
  prior_initial.interval = 1;
  MotionObservationsT<S> prior_data;
  add_position<S>(prior_data, 0, 0, Vec3<S>(1, 0, 0));
  add_position<S>(prior_data, 0, 1, Vec3<S>(2, 0, 0));
  CalibratedMotionFitOptions anchored;
  anchored.fitting = unregularized({{}, {0}});
  anchored.fitting.translation_weight = 2;
  anchored.calibration.offset_weight = 3;
  anchored.calibration.max_offset_step = .3;
  anchored.max_iterations = 16;
  anchored.relative_tolerance = 1e-12;
  const auto stable = fit_motion_with_calibration(prior_initial, prior_data, anchored);
  const S eps = std::is_same_v<S, float> ? S(4e-4) : S(2e-6);
  check(std::abs(stable.motion.frame(0)[0].translation.x() - S(17.0 / 30)) < eps &&
            std::abs(stable.skeleton->joints()[1].rest.translation.x() - S(11.0 / 15)) < eps,
        "Alternating fitting keeps both original priors at the analytical common minimum");
  check(std::abs(stable.after.measures.objective + stable.bone_prior_objective - 89.0 / 60) < eps,
        "Common calibrated objective agrees with the independently computed minimum");
}

template <class S> void run() {
  scalar_name = std::is_same_v<S, float> ? "float" : "double";
  analytical_costs<S>();
  weighted_fit_and_derivative<S>();
  marker_rotation_and_orientation<S>();
  missing_and_robust_measurements<S>();
  temporal_gaps_and_preservation<S>();
  constraints_and_status<S>();
  arbitrary_hierarchy_and_reference<S>();
  malformed_inputs<S>();
  calibration_geometry<S>();
  calibration_ambiguity_and_robustness<S>();
  combined_calibration<S>();
}
} // namespace

int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " motion-fitting checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
