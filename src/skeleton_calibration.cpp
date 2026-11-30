// SPDX-License-Identifier: MPL-2.0
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/skeleton_calibration.h>
#include <cmath>
#include <map>
#include <set>

namespace anima {
namespace {
using DVector = Eigen::VectorXd;
using DMatrix = Eigen::MatrixXd;
struct Parameter {
  int joint;
  Eigen::Vector3d direction;
  double lower, upper;
};
struct CalibrationVariables {
  std::vector<Parameter> parameters;
  std::vector<int> joints;
  DVector initial;
  double constant_prior = 0;
};
bool finite_nonnegative(double x) {
  return std::isfinite(x) && x >= 0;
}
template <class S> void check_reference(const SkeletonT<S> &s, const SkeletonT<S> &r) {
  if (s.size() != r.size())
    throw std::invalid_argument("Calibration reference has different topology");
  for (std::size_t j = 0; j < s.size(); ++j) {
    const auto &a = s.joints()[j];
    const auto &b = r.joints()[j];
    if (a.name != b.name || a.parent != b.parent || a.end_site != b.end_site ||
        !a.rest.rotation.toRotationMatrix().isApprox(b.rest.rotation.toRotationMatrix(), S(1e-6)) ||
        !a.rest.scale.isApprox(b.rest.scale, S(1e-6)) ||
        (a.parent < 0 && !a.rest.translation.isApprox(b.rest.translation, S(1e-6))))
      throw std::invalid_argument("Calibration reference must differ only in nonroot rest offsets");
  }
}
template <class S> double bone_prior(const SkeletonT<S> &s, const SkeletonT<S> &r, double weight) {
  double total = 0;
  for (std::size_t j = 0; j < s.size(); ++j)
    if (s.joints()[j].parent >= 0)
      total += (s.joints()[j].rest.translation.template cast<double>() -
                r.joints()[j].rest.translation.template cast<double>())
                   .squaredNorm();
  return weight * total;
}
template <class S>
CalibrationVariables variables(const SkeletonT<S> &s, const SkeletonT<S> &r,
                               const SkeletonCalibrationOptions &o) {
  if (o.max_iterations < 0 || !finite_nonnegative(o.offset_weight) ||
      !finite_nonnegative(o.damping) || !finite_nonnegative(o.relative_tolerance) ||
      !finite_nonnegative(o.gradient_tolerance) || !std::isfinite(o.rank_tolerance) ||
      o.rank_tolerance <= 0 || !std::isfinite(o.max_offset_step) || o.max_offset_step <= 0)
    throw std::invalid_argument("Invalid skeleton calibration options");
  check_reference(s, r);
  std::vector<SkeletonCalibrationJoint> selected;
  if (o.joints)
    selected = *o.joints;
  else
    for (int j : s.traversal())
      if (s.joints()[j].parent >= 0) {
        SkeletonCalibrationJoint v;
        v.joint = j;
        selected.push_back(v);
      }
  CalibrationVariables result;
  result.constant_prior = bone_prior(s, r, 1);
  std::vector<double> values;
  std::set<int> unique;
  for (const auto &v : selected) {
    if (v.joint < 0 || v.joint >= int(s.size()) || s.joints()[v.joint].parent < 0 ||
        !unique.insert(v.joint).second)
      throw std::invalid_argument("Calibration variables require distinct nonroot joints");
    result.joints.push_back(v.joint);
    const Eigen::Vector3d current = s.joints()[v.joint].rest.translation.template cast<double>();
    const Eigen::Vector3d reference = r.joints()[v.joint].rest.translation.template cast<double>();
    auto add = [&](const Eigen::Vector3d &direction, double value, double lo, double hi) {
      if (std::isnan(lo) || std::isnan(hi) || lo > hi || lo == INFINITY || hi == -INFINITY)
        throw std::invalid_argument("Invalid calibration bounds");
      const double tolerance =
          16 * std::numeric_limits<S>::epsilon() * std::max(1., std::abs(value));
      if (value < lo - tolerance || value > hi + tolerance)
        throw std::invalid_argument("Initial calibration offsets must satisfy bounds");
      if (lo == hi)
        return;
      result.parameters.push_back({v.joint, direction, lo, hi});
      values.push_back(value);
      result.constant_prior -= value * value;
    };
    if (v.mode == SkeletonCalibrationMode::Length) {
      const double length = reference.norm();
      if (length <= 1e-12 || !finite_nonnegative(v.minimum_length) ||
          std::isnan(v.maximum_length) || v.maximum_length < v.minimum_length)
        throw std::invalid_argument(
            "Length calibration needs a nonzero reference and valid length bounds");
      const Eigen::Vector3d direction = reference / length;
      const double current_length = current.dot(direction);
      if (current_length < 0 ||
          (current - direction * current_length).norm() >
              32 * std::numeric_limits<S>::epsilon() * std::max(1., current.norm()))
        throw std::invalid_argument(
            "Length calibration must retain the reference offset direction");
      add(direction, current_length - length, v.minimum_length - length, v.maximum_length - length);
    } else if (v.mode == SkeletonCalibrationMode::Offset) {
      for (int axis = 0; axis < 3; ++axis)
        add(Eigen::Vector3d::Unit(axis), current[axis] - reference[axis],
            v.minimum[axis] - reference[axis], v.maximum[axis] - reference[axis]);
    } else
      throw std::invalid_argument("Unknown calibration mode");
  }
  result.initial = Eigen::Map<DVector>(values.data(), values.size());
  result.constant_prior = std::max(0., result.constant_prior);
  return result;
}
// The robust loss is evaluated on each vector's norm, matching motion fitting.
std::pair<double, double> loss(double norm, double scale, FittingLoss kind) {
  const double z = norm / scale;
  if (kind == FittingLoss::Squared)
    return {norm * norm, 1};
  if (kind == FittingLoss::Huber)
    return z <= 1 ? std::make_pair(norm * norm, 1.)
                  : std::make_pair(scale * scale * (2 * z - 1), 1 / z);
  return {scale * scale * std::log1p(z * z), 1 / (1 + z * z)};
}
template <class S> struct LinearObservation {
  const PositionObservationT<S> *observation;
  Eigen::Vector3d initial_error;
};
template <class S> struct CalibrationProblem {
  const SampledMotionT<S> &motion;
  const CalibrationVariables &vars;
  const SkeletonCalibrationOptions &options;
  const MotionFitOptions &fitting;
  std::map<std::size_t, std::vector<Mat4<S>>> globals;
  std::vector<LinearObservation<S>> observations;

  CalibrationProblem(const SampledMotionT<S> &m, const MotionObservationsT<S> &data,
                     const CalibrationVariables &v, const SkeletonCalibrationOptions &o,
                     const MotionFitOptions &f)
      : motion(m), vars(v), options(o), fitting(f) {
    for (const auto &observation : data.positions) {
      if (observation.confidence == 0 || fitting.position_weight == 0)
        continue;
      auto found = globals.find(observation.frame);
      if (found == globals.end()) {
        std::vector<Mat4<S>> g;
        forward_kinematics(*motion.skeleton, motion.frame(observation.frame), g);
        found = globals.emplace(observation.frame, std::move(g)).first;
      }
      Eigen::Vector3d position = Eigen::Vector3d::Zero();
      for (const auto &influence : observation.point.influences) {
        const auto &g = found->second[influence.joint];
        position += double(influence.weight) *
                    (g.template block<3, 3>(0, 0) * influence.local + g.template block<3, 1>(0, 3))
                        .template cast<double>();
      }
      observations.push_back(
          {&observation, position - observation.position.template cast<double>()});
    }
  }
  void jacobian(const LinearObservation<S> &observation, std::vector<int> &indices,
                DMatrix &jacobian) const {
    DVector weights = DVector::Zero(motion.skeleton->size());
    for (const auto &i : observation.observation->point.influences)
      weights[i.joint] += double(i.weight);
    const auto &joints = motion.skeleton->joints();
    const auto &traversal = motion.skeleton->traversal();
    for (auto it = traversal.rbegin(); it != traversal.rend(); ++it)
      if (joints[*it].parent >= 0)
        weights[joints[*it].parent] += weights[*it];
    indices.clear();
    for (std::size_t c = 0; c < vars.parameters.size(); ++c)
      if (weights[vars.parameters[c].joint] != 0)
        indices.push_back(int(c));
    jacobian.resize(3, indices.size());
    const auto &g = globals.at(observation.observation->frame);
    for (std::size_t k = 0; k < indices.size(); ++k) {
      const auto &p = vars.parameters[indices[k]];
      jacobian.col(k) =
          weights[p.joint] *
          g[joints[p.joint].parent].template block<3, 3>(0, 0).template cast<double>() *
          p.direction;
    }
  }
  double evaluate(const DVector &x, DMatrix *normal = nullptr, DVector *gradient = nullptr,
                  bool data_only = false) const {
    if (normal)
      normal->setZero(x.size(), x.size());
    if (gradient)
      gradient->setZero(x.size());
    double objective = options.offset_weight * (vars.constant_prior + x.squaredNorm());
    if (!data_only) {
      if (normal)
        normal->diagonal().array() += options.offset_weight;
      if (gradient)
        *gradient += options.offset_weight * x;
    }
    std::vector<int> indices;
    DMatrix j;
    for (const auto &observation : observations) {
      jacobian(observation, indices, j);
      Eigen::Vector3d error = observation.initial_error;
      for (std::size_t k = 0; k < indices.size(); ++k)
        error += j.col(k) * (x[indices[k]] - vars.initial[indices[k]]);
      const auto rho = loss(error.norm(), fitting.position_scale, fitting.loss);
      const double confidence = observation.observation->confidence * fitting.position_weight;
      objective += confidence * rho.first;
      const double w = confidence * (data_only ? 1. : rho.second);
      for (std::size_t k = 0; k < indices.size(); ++k) {
        if (gradient)
          (*gradient)[indices[k]] += w * j.col(k).dot(error);
        if (normal)
          for (std::size_t l = 0; l <= k; ++l) {
            const double value = w * j.col(k).dot(j.col(l));
            (*normal)(indices[k], indices[l]) += value;
            if (k != l)
              (*normal)(indices[l], indices[k]) += value;
          }
      }
    }
    return objective;
  }
};
DVector bounded(const DVector &x, const CalibrationVariables &v) {
  DVector projected = x;
  for (int c = 0; c < x.size(); ++c)
    projected[c] = std::max(v.parameters[c].lower, std::min(v.parameters[c].upper, x[c]));
  return projected;
}
template <class S>
SampledMotionT<S> apply_geometry(const SampledMotionT<S> &input, const CalibrationVariables &v,
                                 const DVector &x) {
  auto joints = input.skeleton->joints();
  for (std::size_t c = 0; c < v.parameters.size(); ++c)
    joints[v.parameters[c].joint].rest.translation +=
        ((x[c] - v.initial[c]) * v.parameters[c].direction).template cast<S>();
  auto result = input;
  result.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  for (std::size_t f = 0; f < input.frames(); ++f)
    for (int j : v.joints)
      result.frame(f)[j].translation += result.skeleton->joints()[j].rest.translation -
                                        input.skeleton->joints()[j].rest.translation;
  validate(result);
  return result;
}
template <class S>
SampledMotionT<S> rebase_reference(const SampledMotionT<S> &reference,
                                   std::shared_ptr<const SkeletonT<S>> skeleton) {
  auto result = reference;
  result.skeleton = std::move(skeleton);
  for (std::size_t f = 0; f < result.frames(); ++f)
    for (std::size_t j = 0; j < result.skeleton->size(); ++j)
      if (result.skeleton->joints()[j].parent >= 0)
        result.frame(f)[j].translation += result.skeleton->joints()[j].rest.translation -
                                          reference.skeleton->joints()[j].rest.translation;
  return result;
}
template <class S>
SkeletonCalibrationReport diagnose(const CalibrationProblem<S> &p, const DVector &x) {
  SkeletonCalibrationReport report;
  report.degrees_of_freedom = x.size();
  report.position_count = p.observations.size();
  DMatrix normal;
  p.evaluate(x, &normal, nullptr, true);
  if (normal.rows()) {
    Eigen::SelfAdjointEigenSolver<DMatrix> eigen(normal);
    if (eigen.info() != Eigen::Success)
      throw std::runtime_error("Calibration observability decomposition failed");
    for (int k = int(x.size()) - 1; k >= 0; --k)
      report.singular_values.push_back(std::sqrt(std::max(0., eigen.eigenvalues()[k])));
    const double threshold =
        std::max(p.options.rank_tolerance, 16. * std::numeric_limits<S>::epsilon()) *
        std::max(1., report.singular_values.front());
    for (double s : report.singular_values)
      report.data_rank += s > threshold;
    for (int joint : p.vars.joints) {
      double energy = 0;
      bool free = false;
      for (std::size_t c = 0; c < p.vars.parameters.size(); ++c)
        if (p.vars.parameters[c].joint == joint) {
          energy += normal(c, c);
          free = true;
        }
      if (free && energy <= threshold * threshold)
        report.unobserved_joints.push_back(joint);
    }
  }
  report.rank_deficient = report.data_rank < report.degrees_of_freedom;
  return report;
}
} // namespace

template <class S>
SkeletonCalibrationResultT<S>
calibrate_skeleton(const SampledMotionT<S> &initial, std::shared_ptr<const SkeletonT<S>> reference,
                   const MotionObservationsT<S> &observations,
                   const SkeletonCalibrationOptions &options, const MotionFitOptions &fitting) {
  validate(initial);
  if (!reference)
    throw std::invalid_argument("Calibration requires a reference skeleton");
  // Reuse observation validation, including missing measurements and fixed scale channels.
  evaluate_motion_fit(initial, initial, observations, fitting);
  const auto vars = variables(*initial.skeleton, *reference, options);
  CalibrationProblem<S> problem(initial, observations, vars, options, fitting);
  DVector x = vars.initial;
  SkeletonCalibrationResultT<S> result;
  double current = problem.evaluate(x);
  result.objective_history.push_back(current);
  result.status = SolverStatus::IterationLimit;
  for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
    DMatrix h;
    DVector g;
    problem.evaluate(x, &h, &g);
    const DVector projected_gradient = x - bounded(x - g, vars);
    if (x.size() == 0 || projected_gradient.norm() <= options.gradient_tolerance) {
      result.status = SolverStatus::Converged;
      break;
    }
    std::vector<int> free;
    for (int c = 0; c < x.size(); ++c)
      if (!((x[c] <= vars.parameters[c].lower && g[c] > 0) ||
            (x[c] >= vars.parameters[c].upper && g[c] < 0)))
        free.push_back(c);
    DMatrix reduced(free.size(), free.size());
    DVector rhs(free.size());
    for (std::size_t k = 0; k < free.size(); ++k) {
      rhs[k] = -g[free[k]];
      for (std::size_t l = 0; l < free.size(); ++l)
        reduced(k, l) = h(free[k], free[l]);
    }
    reduced.diagonal().array() += options.damping + 1e-14;
    Eigen::LDLT<DMatrix> factor(reduced);
    DVector step = DVector::Zero(x.size());
    const DVector solution = factor.solve(rhs);
    if (factor.info() != Eigen::Success || !solution.allFinite()) {
      result.status = SolverStatus::Stalled;
      break;
    }
    for (std::size_t k = 0; k < free.size(); ++k)
      step[free[k]] = solution[k];
    if (g.dot(step) >= 0)
      step = -projected_gradient;
    bool accepted = false;
    const double previous = current;
    // Projection can remove a Newton direction's useful components at a box
    // boundary. A projected-gradient fallback retains a descent direction.
    for (int method = 0; method < 2 && !accepted; ++method) {
      if (method)
        step = -projected_gradient;
      double maximum = 0;
      for (int j : vars.joints) {
        Eigen::Vector3d offset = Eigen::Vector3d::Zero();
        for (std::size_t c = 0; c < vars.parameters.size(); ++c)
          if (vars.parameters[c].joint == j)
            offset += vars.parameters[c].direction * step[c];
        maximum = std::max(maximum, offset.norm());
      }
      if (maximum > options.max_offset_step)
        step *= options.max_offset_step / maximum;
      for (int trial = 0; trial < 24; ++trial) {
        const DVector candidate = bounded(x + std::ldexp(1., -trial) * step, vars);
        const double next = problem.evaluate(candidate);
        if (std::isfinite(next) && next < current) {
          x = candidate;
          current = next;
          result.objective_history.push_back(current);
          ++result.iterations;
          accepted = true;
          break;
        }
      }
    }
    if (!accepted) {
      result.status = SolverStatus::Stalled;
      break;
    }
    if (previous - current <= options.relative_tolerance * std::max(1., previous)) {
      result.status = SolverStatus::Converged;
      break;
    }
  }
  if (x.size() == 0)
    result.status = SolverStatus::Converged;
  result.motion = apply_geometry(initial, vars, x);
  result.skeleton = result.motion.skeleton;
  result.report = diagnose(problem, x);
  result.report.initial_objective = result.objective_history.front();
  result.report.final_objective = current;
  result.report.bone_prior_objective =
      bone_prior(*result.skeleton, *reference, options.offset_weight);
  return result;
}
template <class S>
SkeletonCalibrationResultT<S>
calibrate_skeleton(const SampledMotionT<S> &initial, const MotionObservationsT<S> &observations,
                   const SkeletonCalibrationOptions &options, const MotionFitOptions &fitting) {
  return calibrate_skeleton(initial, initial.skeleton, observations, options, fitting);
}
template <class S>
CalibratedMotionFitResultT<S>
fit_motion_with_calibration(const SampledMotionT<S> &initial,
                            const MotionObservationsT<S> &observations,
                            const CalibratedMotionFitOptions &options) {
  validate(initial);
  if (options.max_iterations < 0 || !finite_nonnegative(options.relative_tolerance))
    throw std::invalid_argument("Invalid alternating calibration options");
  const auto pose_variables =
      options.fitting.solver.variables.value_or(whole_body_variables(*initial.skeleton));
  for (int j : pose_variables.translations)
    if (j >= 0 && j < int(initial.skeleton->size()) && initial.skeleton->joints()[j].parent >= 0)
      throw std::invalid_argument(
          "Calibrated fitting permits only root per-frame translation variables");
  const auto initial_variables =
      variables(*initial.skeleton, *initial.skeleton, options.calibration);
  CalibratedMotionFitResultT<S> result;
  auto projection_options = options.fitting;
  projection_options.max_iterations = 0;
  result.motion = fit_motion(initial, initial, observations, projection_options).motion;
  result.before = evaluate_motion_fit(result.motion, initial, observations, options.fitting);
  const double initial_calibration_objective =
      CalibrationProblem<S>(result.motion, observations, initial_variables, options.calibration,
                            options.fitting)
          .evaluate(initial_variables.initial);
  result.objective_history.push_back(result.before.measures.objective);
  auto objective = [&](const SampledMotionT<S> &motion) {
    const auto reference = rebase_reference(initial, motion.skeleton);
    return evaluate_motion_fit(motion, reference, observations, options.fitting)
               .measures.objective +
           bone_prior(*motion.skeleton, *initial.skeleton, options.calibration.offset_weight);
  };
  result.status = SolverStatus::IterationLimit;
  for (int round = 0; round < options.max_iterations; ++round) {
    const double previous = result.objective_history.back();
    auto reference = rebase_reference(initial, result.motion.skeleton);
    const auto fitted = fit_motion(result.motion, reference, observations, options.fitting);
    double current = objective(fitted.motion);
    if (std::isfinite(current) && current <= result.objective_history.back()) {
      result.motion = fitted.motion;
      result.objective_history.push_back(current);
    }
    const auto calibrated = calibrate_skeleton(result.motion, initial.skeleton, observations,
                                               options.calibration, options.fitting);
    current = objective(calibrated.motion);
    if (std::isfinite(current) && current <= result.objective_history.back()) {
      result.motion = calibrated.motion;
      result.objective_history.push_back(current);
    }
    ++result.iterations;
    const double improvement = previous - result.objective_history.back();
    if (improvement <= options.relative_tolerance * std::max(1., previous)) {
      result.status =
          (fitted.status == SolverStatus::Stalled || calibrated.status == SolverStatus::Stalled)
              ? SolverStatus::Stalled
          : (fitted.status == SolverStatus::IterationLimit ||
             calibrated.status == SolverStatus::IterationLimit)
              ? SolverStatus::IterationLimit
              : SolverStatus::Converged;
      break;
    }
  }
  result.skeleton = result.motion.skeleton;
  const auto vars = variables(*result.skeleton, *initial.skeleton, options.calibration);
  CalibrationProblem<S> problem(result.motion, observations, vars, options.calibration,
                                options.fitting);
  result.calibration = diagnose(problem, vars.initial);
  result.bone_prior_objective =
      bone_prior(*result.skeleton, *initial.skeleton, options.calibration.offset_weight);
  result.calibration.bone_prior_objective = result.bone_prior_objective;
  result.calibration.initial_objective = initial_calibration_objective;
  result.calibration.final_objective = problem.evaluate(vars.initial);
  result.after = evaluate_motion_fit(result.motion, rebase_reference(initial, result.skeleton),
                                     observations, options.fitting);
  return result;
}
#define I(S)                                                                                       \
  template SkeletonCalibrationResultT<S> calibrate_skeleton(                                       \
      const SampledMotionT<S> &, const MotionObservationsT<S> &,                                   \
      const SkeletonCalibrationOptions &, const MotionFitOptions &);                               \
  template SkeletonCalibrationResultT<S> calibrate_skeleton(                                       \
      const SampledMotionT<S> &, std::shared_ptr<const SkeletonT<S>>,                              \
      const MotionObservationsT<S> &, const SkeletonCalibrationOptions &,                          \
      const MotionFitOptions &);                                                                   \
  template CalibratedMotionFitResultT<S> fit_motion_with_calibration(                              \
      const SampledMotionT<S> &, const MotionObservationsT<S> &,                                   \
      const CalibratedMotionFitOptions &);
I(float) I(double)
#undef I
} // namespace anima
