// SPDX-License-Identifier: MPL-2.0
#include "whole_body_detail.h"
#include <Eigen/SparseCholesky>
#include <anima/motion_fitting.h>
#include <climits>
#include <limits>

namespace anima {
namespace {
using Sparse = Eigen::SparseMatrix<double>;
using MatrixD = Eigen::MatrixXd;
using VectorD = Eigen::VectorXd;
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;

template <class S> PoseT<S> fitting_pose(const SampledMotionT<S> &m, std::size_t f) {
  PoseT<S> p;
  p.skeleton = m.skeleton;
  p.local.assign(m.frame(f).begin(), m.frame(f).end());
  for (const auto &entry : m.morph_weights) {
    auto &weights = p.morph_weights[entry.first];
    for (int k = 0; k < entry.second.cols(); ++k)
      weights.push_back(entry.second(f, k));
  }
  return p;
}
// These standard loss definitions act on one vector's squared norm. The
// positive IRLS derivative gives a Gauss-Newton model; acceptance uses rho itself.
std::pair<double, double> robust(double square, double scale, FittingLoss loss) {
  const double s = square / (scale * scale);
  double rho = s, derivative = 1;
  if (loss == FittingLoss::Huber && s > 1) {
    const double z = std::sqrt(s);
    rho = 2 * z - 1;
    derivative = 1 / z;
  } else if (loss == FittingLoss::Cauchy) {
    rho = std::log1p(s);
    derivative = 1 / (1 + s);
  }
  return {scale * scale * rho, derivative};
}

template <class S>
PoseVariables check_fit(const SampledMotionT<S> &m, const SampledMotionT<S> &reference,
                        const MotionObservationsT<S> &observations, const MotionFitOptions &o) {
  validate(m);
  validate(reference);
  if (!m.frames() || m.frames() != reference.frames() || m.start != reference.start ||
      m.interval != reference.interval || !compatible(*m.skeleton, *reference.skeleton))
    throw std::invalid_argument("Motion fitting needs matching nonempty recordings");
  if (o.max_iterations < 0 || !std::isfinite(o.position_scale) || o.position_scale <= 0 ||
      !std::isfinite(o.orientation_scale) || o.orientation_scale <= 0 ||
      !std::isfinite(o.damping) || o.damping <= 0 || !std::isfinite(o.relative_tolerance) ||
      o.relative_tolerance <= 0 || !std::isfinite(o.gradient_tolerance) ||
      o.gradient_tolerance <= 0 ||
      (o.loss != FittingLoss::Squared && o.loss != FittingLoss::Huber &&
       o.loss != FittingLoss::Cauchy))
    throw std::invalid_argument("Invalid motion fitting solver options");
  for (double w : {o.position_weight, o.orientation_weight, o.pose_weight, o.translation_weight,
                   o.velocity_weight, o.acceleration_weight, o.linear_velocity_weight,
                   o.linear_acceleration_weight})
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("Motion fitting weights must be finite and nonnegative");
  const auto v =
      detail::check_whole_body(fitting_pose(m, 0), std::vector<IKPriorityT<S>>{}, o.solver);
  const S tolerance = S(32) * std::numeric_limits<S>::epsilon();
  for (std::size_t f = 0; f < m.frames(); ++f)
    for (std::size_t j = 0; j < m.skeleton->size(); ++j) {
      if ((m.frame(f)[j].scale - reference.frame(f)[j].scale).norm() > tolerance)
        throw std::invalid_argument("Motion fitting reference changes a fixed local scale");
      if (std::find(v.translations.begin(), v.translations.end(), int(j)) == v.translations.end() &&
          (m.frame(f)[j].translation - reference.frame(f)[j].translation).norm() > tolerance)
        throw std::invalid_argument("Motion fitting reference changes a fixed local translation");
    }
  auto check_confidence = [](double c) {
    if (!std::isfinite(c) || c < 0 || c > 1)
      throw std::invalid_argument("Observation confidence must be in [0,1]");
  };
  for (const auto &obs : observations.positions) {
    if (obs.frame >= m.frames())
      throw std::invalid_argument("Position observation frame is outside the recording");
    validate(obs.point, *m.skeleton);
    check_confidence(obs.confidence);
    if (obs.confidence > 0 && !obs.position.allFinite())
      throw std::invalid_argument("Observed position must be finite");
  }
  for (const auto &obs : observations.orientations) {
    if (obs.frame >= m.frames() || obs.joint < 0 || obs.joint >= int(m.skeleton->size()))
      throw std::invalid_argument("Orientation observation frame/joint is invalid");
    check_confidence(obs.confidence);
    if (obs.confidence > 0 && (!obs.orientation.coeffs().allFinite() ||
                               std::abs(double(obs.orientation.norm()) - 1) > 1e-4))
      throw std::invalid_argument("Observed orientation must be a unit quaternion");
  }
  std::set<std::size_t> fixed;
  for (auto f : o.fixed_frames)
    if (f >= m.frames() || !fixed.insert(f).second)
      throw std::invalid_argument("Invalid/duplicate fixed fitting frame");
  const std::size_t blocks = v.rotations.size() + v.translations.size();
  const long double max_rows =
      3.L * (observations.positions.size() + observations.orientations.size()) +
      9.L * m.frames() * blocks;
  if (max_rows > INT_MAX || 3.L * m.frames() * blocks > INT_MAX)
    throw std::length_error("Motion fitting problem exceeds sparse index capacity");
  return v;
}
struct LinearFit {
  MotionFitEvaluation evaluation;
  Sparse jacobian;
  VectorD residual;
};

template <class S>
LinearFit fitting_objective(const SampledMotionT<S> &m, const SampledMotionT<S> &reference,
                            const MotionObservationsT<S> &observations, const PoseVariables &v,
                            const MotionFitOptions &o, const std::vector<MatrixD> &basis = {},
                            const std::vector<int> &offset = {}) {
  const int frames = int(m.frames()), rotations = int(v.rotations.size());
  const double dt = m.interval;
  LinearFit result;
  auto &evaluation = result.evaluation;
  auto &measures = evaluation.measures;
  evaluation.frames.resize(frames);
  std::vector<PoseT<S>> poses;
  poses.reserve(frames);
  for (int f = 0; f < frames; ++f)
    poses.push_back(fitting_pose(m, f));
  const bool linearize = !basis.empty();
  std::vector<double> residual;
  std::vector<Eigen::Triplet<double>> triplets;
  auto add_dense = [&](int f, int row, const MatrixD &j, double weight) {
    if (!linearize || !basis[f].cols() || weight == 0)
      return;
    const MatrixD block = weight * j * basis[f];
    for (int r = 0; r < block.rows(); ++r)
      for (int c = 0; c < block.cols(); ++c)
        if (block(r, c) != 0)
          triplets.emplace_back(row + r, offset[f] + c, block(r, c));
  };
  auto add_small = [&](int f, int row, int j, const M3 &derivative, double weight) {
    if (!linearize || !basis[f].cols() || weight == 0)
      return;
    const MatrixD block = weight * derivative * basis[f].middleRows(3 * j, 3);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < block.cols(); ++c)
        if (block(r, c) != 0)
          triplets.emplace_back(row + r, offset[f] + c, block(r, c));
  };
  auto add_residual = [&](const V3 &r, double weight) {
    const int row = int(residual.size());
    for (int k = 0; k < 3; ++k)
      residual.push_back(weight * r[k]);
    return row;
  };
  auto observe = [&](std::size_t f, const std::string &name, bool orientation, double confidence,
                     const V3 &r, double weight, double scale) {
    MotionObservationReport report;
    report.frame = f;
    report.name = name;
    report.orientation = orientation;
    report.confidence = confidence;
    report.used = confidence > 0 && weight > 0;
    if (report.used) {
      report.residual = r.norm();
      auto loss = robust(r.squaredNorm(), scale, o.loss);
      report.robust_weight = loss.second;
      report.objective = confidence * weight * loss.first;
      measures.observation_objective += report.objective;
      auto &frame = evaluation.frames[f];
      if (orientation) {
        ++measures.orientation_count;
        ++frame.orientation_count;
        measures.orientation_rms += r.squaredNorm();
        frame.orientation_rms += r.squaredNorm();
      } else {
        ++measures.position_count;
        ++frame.position_count;
        measures.position_rms += r.squaredNorm();
        frame.position_rms += r.squaredNorm();
      }
    } else
      ++measures.skipped_count;
    evaluation.observations.push_back(report);
    return report.used ? std::sqrt(confidence * weight * report.robust_weight) : 0.;
  };
  for (const auto &obs : observations.positions) {
    V3 r = V3::Zero();
    if (obs.confidence > 0 && o.position_weight > 0)
      r = (skin_point(poses[obs.frame], obs.point) - obs.position).template cast<double>();
    const double weight =
        observe(obs.frame, obs.name, false, obs.confidence, r, o.position_weight, o.position_scale);
    if (weight > 0) {
      const int row = add_residual(r, weight);
      if (linearize)
        add_dense(int(obs.frame), row,
                  whole_body_point_jacobian(poses[obs.frame], obs.point, v).template cast<double>(),
                  weight);
    }
  }
  for (const auto &obs : observations.orientations) {
    V3 r = V3::Zero();
    if (obs.confidence > 0 && o.orientation_weight > 0) {
      const auto q = forward_rotations(poses[obs.frame])[obs.joint];
      r = -rotation_log(normalized<S>(obs.orientation * q.conjugate())).template cast<double>();
    }
    const double weight = observe(obs.frame, obs.name, true, obs.confidence, r,
                                  o.orientation_weight, o.orientation_scale);
    if (weight > 0) {
      const int row = add_residual(r, weight);
      if (linearize) {
        MatrixD j = whole_body_jacobian(poses[obs.frame], obs.joint, v).template cast<double>();
        add_dense(int(obs.frame), row, detail::left_jacobian_inverse(r) * j.bottomRows(3), weight);
      }
    }
  }
  auto prior = [&](const V3 &r, double w) {
    measures.regularization_objective += w * dt * r.squaredNorm();
    return add_residual(r, std::sqrt(w * dt));
  };
  for (int j = 0; j < rotations; ++j) {
    std::vector<V3> velocity;
    std::vector<M3> derivative;
    for (int f = 0; f < frames; ++f) {
      const Eigen::Quaterniond q = m.frame(f)[v.rotations[j]].rotation.template cast<double>();
      if (o.pose_weight > 0) {
        const Eigen::Quaterniond target =
            reference.frame(f)[v.rotations[j]].rotation.template cast<double>();
        const V3 r = rotation_log(normalized<double>(target.conjugate() * q));
        const int row = prior(r, o.pose_weight);
        add_small(f, row, j, detail::left_jacobian_inverse<double>(V3(-r)),
                  std::sqrt(o.pose_weight * dt));
      }
      if (f && (o.velocity_weight > 0 || o.acceleration_weight > 0)) {
        const Eigen::Quaterniond previous =
            m.frame(f - 1)[v.rotations[j]].rotation.template cast<double>();
        const V3 angle = rotation_log(normalized<double>(q * previous.conjugate()));
        velocity.push_back(angle / dt);
        derivative.push_back(detail::left_jacobian_inverse(angle) * q.toRotationMatrix() / dt);
      }
    }
    if (o.velocity_weight > 0)
      for (int f = 1; f < frames; ++f) {
        const int row = prior(velocity[f - 1], o.velocity_weight);
        const double weight = std::sqrt(o.velocity_weight * dt);
        add_small(f, row, j, derivative[f - 1], weight);
        add_small(f - 1, row, j, -derivative[f - 1], weight);
      }
    if (o.acceleration_weight > 0)
      for (int f = 1; f + 1 < frames; ++f) {
        const int row = prior((velocity[f] - velocity[f - 1]) / dt, o.acceleration_weight);
        const double weight = std::sqrt(o.acceleration_weight * dt);
        add_small(f + 1, row, j, derivative[f] / dt, weight);
        add_small(f, row, j, -(derivative[f] + derivative[f - 1]) / dt, weight);
        add_small(f - 1, row, j, derivative[f - 1] / dt, weight);
      }
  }
  for (int j = 0; j < int(v.translations.size()); ++j) {
    const int joint = v.translations[j], block = rotations + j;
    if (o.translation_weight > 0)
      for (int f = 0; f < frames; ++f) {
        const V3 r = (m.frame(f)[joint].translation - reference.frame(f)[joint].translation)
                         .template cast<double>();
        const int row = prior(r, o.translation_weight);
        add_small(f, row, block, M3::Identity(), std::sqrt(o.translation_weight * dt));
      }
    if (o.linear_velocity_weight > 0)
      for (int f = 1; f < frames; ++f) {
        const V3 r = (m.frame(f)[joint].translation - m.frame(f - 1)[joint].translation)
                         .template cast<double>() /
                     dt;
        const int row = prior(r, o.linear_velocity_weight);
        const double weight = std::sqrt(o.linear_velocity_weight * dt);
        add_small(f, row, block, M3::Identity() / dt, weight);
        add_small(f - 1, row, block, -M3::Identity() / dt, weight);
      }
    if (o.linear_acceleration_weight > 0)
      for (int f = 1; f + 1 < frames; ++f) {
        const V3 r = (m.frame(f + 1)[joint].translation - S(2) * m.frame(f)[joint].translation +
                      m.frame(f - 1)[joint].translation)
                         .template cast<double>() /
                     (dt * dt);
        const int row = prior(r, o.linear_acceleration_weight);
        const double weight = std::sqrt(o.linear_acceleration_weight * dt);
        add_small(f + 1, row, block, M3::Identity() / (dt * dt), weight);
        add_small(f, row, block, -2 * M3::Identity() / (dt * dt), weight);
        add_small(f - 1, row, block, M3::Identity() / (dt * dt), weight);
      }
  }
  if (measures.position_count)
    measures.position_rms = std::sqrt(measures.position_rms / measures.position_count);
  if (measures.orientation_count)
    measures.orientation_rms = std::sqrt(measures.orientation_rms / measures.orientation_count);
  for (auto &frame : evaluation.frames) {
    if (frame.position_count)
      frame.position_rms = std::sqrt(frame.position_rms / frame.position_count);
    if (frame.orientation_count)
      frame.orientation_rms = std::sqrt(frame.orientation_rms / frame.orientation_count);
  }
  measures.objective = measures.observation_objective + measures.regularization_objective;
  result.residual = Eigen::Map<VectorD>(residual.data(), residual.size());
  if (!result.residual.allFinite() || !std::isfinite(measures.objective))
    throw std::overflow_error("Motion fitting objective overflow");
  if (linearize) {
    result.jacobian.resize(residual.size(), offset.back());
    result.jacobian.setFromTriplets(triplets.begin(), triplets.end());
    for (int k = 0; k < result.jacobian.nonZeros(); ++k)
      if (!std::isfinite(result.jacobian.valuePtr()[k]))
        throw std::overflow_error("Motion fitting Jacobian overflow");
  }
  return result;
}
std::vector<int> basis_offsets(const std::vector<MatrixD> &basis) {
  std::vector<int> offsets(basis.size() + 1, 0);
  for (std::size_t f = 0; f < basis.size(); ++f)
    offsets[f + 1] = offsets[f] + int(basis[f].cols());
  return offsets;
}
} // namespace

template <class S>
std::vector<MotionObservability> motion_observability(const SampledMotionT<S> &motion,
                                                      const MotionObservationsT<S> &observations,
                                                      const MotionFitOptions &o) {
  const auto variables = check_fit(motion, motion, observations, o);
  const auto basis = detail::whole_body_basis(variables, o.solver);
  std::vector<MotionObservability> reports;
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const auto pose = fitting_pose(motion, f);
    std::vector<MatrixD> blocks;
    for (const auto &obs : observations.positions)
      if (obs.frame == f && obs.confidence > 0 && o.position_weight > 0)
        blocks.push_back(
            std::sqrt(obs.confidence * o.position_weight) / o.position_scale *
            whole_body_point_jacobian(pose, obs.point, variables).template cast<double>() * basis);
    for (const auto &obs : observations.orientations)
      if (obs.frame == f && obs.confidence > 0 && o.orientation_weight > 0)
        blocks.push_back(
            std::sqrt(obs.confidence * o.orientation_weight) / o.orientation_scale *
            whole_body_jacobian(pose, obs.joint, variables).bottomRows(3).template cast<double>() *
            basis);
    MotionObservability r;
    r.frame = f;
    r.observations = blocks.size();
    r.movable_dofs = int(basis.cols());
    r.prescribed_frame =
        (o.pin_endpoints && (f == 0 || f + 1 == motion.frames())) ||
        std::find(o.fixed_frames.begin(), o.fixed_frames.end(), f) != o.fixed_frames.end();
    MatrixD nullspace = basis;
    if (!blocks.empty() && basis.cols()) {
      MatrixD j(3 * blocks.size(), basis.cols());
      for (std::size_t k = 0; k < blocks.size(); ++k)
        j.middleRows(3 * k, 3) = blocks[k];
      Eigen::JacobiSVD<MatrixD> svd(j, Eigen::ComputeFullV);
      const double threshold =
          std::max(o.solver.rank_tolerance, 8. * std::numeric_limits<S>::epsilon()) *
          std::max(1., j.norm());
      while (r.rank < svd.singularValues().size() && svd.singularValues()[r.rank] > threshold)
        ++r.rank;
      nullspace = basis * svd.matrixV().rightCols(basis.cols() - r.rank);
    }
    r.nullity = r.movable_dofs - r.rank;
    std::map<int, MotionVariableObservability> entries;
    for (std::size_t k = 0; k < variables.rotations.size(); ++k) {
      auto &v = entries[variables.rotations[k]];
      v.joint = variables.rotations[k];
      const double permitted = basis.middleRows(3 * k, 3).squaredNorm();
      v.rotation_unobserved =
          permitted > 0 ? nullspace.middleRows(3 * k, 3).squaredNorm() / permitted : 0;
    }
    for (std::size_t k = 0; k < variables.translations.size(); ++k) {
      auto &v = entries[variables.translations[k]];
      v.joint = variables.translations[k];
      const auto row = 3 * (variables.rotations.size() + k);
      const double permitted = basis.middleRows(row, 3).squaredNorm();
      v.translation_unobserved =
          permitted > 0 ? nullspace.middleRows(row, 3).squaredNorm() / permitted : 0;
    }
    for (const auto &entry : entries)
      r.variables.push_back(entry.second);
    reports.push_back(std::move(r));
  }
  return reports;
}
template std::vector<MotionObservability> motion_observability(const SampledMotionT<float> &,
                                                               const MotionObservationsT<float> &,
                                                               const MotionFitOptions &);
template std::vector<MotionObservability> motion_observability(const SampledMotionT<double> &,
                                                               const MotionObservationsT<double> &,
                                                               const MotionFitOptions &);

template <class S>
MotionFitEvaluation
evaluate_motion_fit(const SampledMotionT<S> &motion, const SampledMotionT<S> &reference,
                    const MotionObservationsT<S> &observations, const MotionFitOptions &options) {
  auto variables = check_fit(motion, reference, observations, options);
  return fitting_objective(motion, reference, observations, variables, options).evaluation;
}

template <class S>
MotionFitResultT<S> fit_motion(const SampledMotionT<S> &initial, const SampledMotionT<S> &reference,
                               const MotionObservationsT<S> &observations,
                               const MotionFitOptions &o) {
  const auto variables = check_fit(initial, reference, observations, o);
  const int frames = int(initial.frames());
  const int dofs = 3 * int(variables.rotations.size() + variables.translations.size());
  const auto allowed = detail::whole_body_basis(variables, o.solver);
  std::vector<bool> pinned(frames, false);
  if (o.pin_endpoints)
    pinned.front() = pinned.back() = true;
  for (auto f : o.fixed_frames)
    pinned[f] = true;
  MotionFitResultT<S> result;
  result.motion = initial;
  for (int f = 0; f < frames; ++f) {
    const auto pose = fitting_pose(initial, f);
    const auto projected = detail::project_whole_body(pose, o.solver);
    if (pinned[f]) {
      for (int j : variables.rotations)
        if (angular_distance(pose.local[j].rotation, projected.local[j].rotation) > S(1e-5))
          throw std::invalid_argument("Fixed fitting frame violates a joint limit");
      for (int j : variables.translations)
        if ((pose.local[j].translation - projected.local[j].translation).norm() > S(1e-6))
          throw std::invalid_argument("Fixed fitting frame violates a translation bound");
    } else
      std::copy(projected.local.begin(), projected.local.end(), result.motion.frame(f).begin());
  }
  auto cost = fitting_objective(result.motion, reference, observations, variables, o);
  result.before = cost.evaluation.measures;
  result.objective_history.push_back(result.before.objective);
  result.status = SolverStatus::IterationLimit;
  double damping = o.damping;
  for (int iteration = 0; iteration < o.max_iterations; ++iteration) {
    std::vector<MatrixD> basis(frames, allowed);
    for (int f = 0; f < frames; ++f)
      if (pinned[f])
        basis[f] = MatrixD(dofs, 0);
    auto offsets = basis_offsets(basis);
    if (offsets.back() == 0) {
      result.status = SolverStatus::Converged;
      break;
    }
    auto linear =
        fitting_objective(result.motion, reference, observations, variables, o, basis, offsets);
    bool accepted = false, stationary = false;
    for (int attempt = 0; attempt < 8 && !accepted && !stationary; ++attempt) {
      VectorD delta;
      for (int active_pass = 0; active_pass <= dofs; ++active_pass) {
        const VectorD gradient = linear.jacobian.transpose() * linear.residual;
        if (!gradient.size() || gradient.lpNorm<Eigen::Infinity>() <= o.gradient_tolerance) {
          stationary = true;
          break;
        }
        Sparse hessian = linear.jacobian.transpose() * linear.jacobian;
        for (int j = 0; j < hessian.rows(); ++j)
          hessian.coeffRef(j, j) += damping;
        Eigen::SimplicialLDLT<Sparse> factor(hessian);
        if (factor.info() != Eigen::Success)
          throw std::runtime_error("Motion fitting factorization failed");
        delta = factor.solve(-gradient);
        if (factor.info() != Eigen::Success || !delta.allFinite())
          throw std::runtime_error("Motion fitting sparse solve failed");
        bool restricted = false;
        for (int f = 0; f < frames; ++f) {
          VectorD full = basis[f] * delta.segment(offsets[f], basis[f].cols());
          auto active = detail::active_whole_body_basis(fitting_pose(result.motion, f), variables,
                                                        o.solver, basis[f], full);
          if (active.cols() != basis[f].cols()) {
            restricted = true;
            basis[f] = std::move(active);
          }
        }
        if (!restricted)
          break;
        offsets = basis_offsets(basis);
        linear =
            fitting_objective(result.motion, reference, observations, variables, o, basis, offsets);
      }
      if (stationary)
        break;
      std::vector<VectorD> full(frames);
      double scale = 1;
      for (int f = 0; f < frames; ++f) {
        full[f] = basis[f] * delta.segment(offsets[f], basis[f].cols());
        scale = std::min(scale, detail::whole_body_step_scale(full[f], variables, o.solver));
      }
      for (int trial = 0; trial < 18; ++trial) {
        auto candidate = result.motion;
        const double alpha = std::ldexp(scale, -trial);
        for (int f = 0; f < frames; ++f) {
          if (pinned[f] || !basis[f].cols())
            continue;
          Eigen::Matrix<S, Eigen::Dynamic, 1> increment = (alpha * full[f]).template cast<S>();
          auto pose = detail::project_whole_body(
              apply_pose_increment(fitting_pose(result.motion, f), variables, increment), o.solver);
          std::copy(pose.local.begin(), pose.local.end(), candidate.frame(f).begin());
        }
        auto next = fitting_objective(candidate, reference, observations, variables, o);
        const double old = cost.evaluation.measures.objective;
        const double value = next.evaluation.measures.objective;
        if (value < old) {
          result.motion = std::move(candidate);
          cost = std::move(next);
          result.objective_history.push_back(value);
          ++result.iterations;
          accepted = true;
          damping = std::max(1e-12, .5 * damping);
          if (old - value <= o.relative_tolerance * std::max(1., old))
            stationary = true;
          break;
        }
      }
      if (!accepted)
        damping *= 10;
    }
    if (stationary) {
      result.status = SolverStatus::Converged;
      break;
    }
    if (!accepted) {
      result.status = SolverStatus::Stalled;
      break;
    }
  }
  result.after = cost.evaluation.measures;
  result.observations = std::move(cost.evaluation.observations);
  result.frames = std::move(cost.evaluation.frames);
  return result;
}

template <class S>
MotionFitResultT<S> fit_motion(const SampledMotionT<S> &initial,
                               const MotionObservationsT<S> &observations,
                               const MotionFitOptions &options) {
  return fit_motion(initial, initial, observations, options);
}

template <class S>
MotionFitResultT<S> fit_motion(std::shared_ptr<const SkeletonT<S>> skeleton, std::size_t frames,
                               double interval, const MotionObservationsT<S> &observations,
                               const MotionFitOptions &options, double start) {
  const auto rest = rest_pose<S>(skeleton);
  SampledMotionT<S> initial;
  initial.skeleton = std::move(skeleton);
  initial.interval = interval;
  initial.start = start;
  if (frames > std::numeric_limits<std::size_t>::max() / rest.local.size())
    throw std::length_error("Fitting frame count overflow");
  initial.local.reserve(frames * rest.local.size());
  for (std::size_t f = 0; f < frames; ++f)
    initial.local.insert(initial.local.end(), rest.local.begin(), rest.local.end());
  const auto variables = check_fit(initial, initial, observations, options);
  std::vector<int> root(initial.skeleton->size());
  for (int j : initial.skeleton->traversal()) {
    int parent = initial.skeleton->joints()[j].parent;
    root[j] = parent < 0 ? j : root[parent];
  }
  for (int joint : variables.translations) {
    if (initial.skeleton->joints()[joint].parent >= 0)
      continue;
    std::vector<V3> offsets(frames, V3::Zero());
    std::vector<double> weights(frames, 0);
    for (const auto &obs : observations.positions) {
      if (obs.confidence == 0 || options.position_weight == 0)
        continue;
      bool in_tree = true;
      for (const auto &influence : obs.point.influences)
        if (influence.weight > 0 && root[influence.joint] != joint)
          in_tree = false;
      if (in_tree) {
        offsets[obs.frame] +=
            obs.confidence * (obs.position - skin_point(rest, obs.point)).template cast<double>();
        weights[obs.frame] += obs.confidence;
      }
    }
    std::vector<std::size_t> observed;
    for (std::size_t f = 0; f < frames; ++f)
      if (weights[f] > 0) {
        offsets[f] /= weights[f];
        observed.push_back(f);
      }
    if (observed.empty())
      continue;
    std::size_t next = 0;
    for (std::size_t f = 0; f < frames; ++f) {
      while (next < observed.size() && observed[next] < f)
        ++next;
      V3 value;
      if (next == 0)
        value = offsets[observed.front()];
      else if (next == observed.size())
        value = offsets[observed.back()];
      else {
        const std::size_t a = observed[next - 1], b = observed[next];
        const double t = double(f - a) / double(b - a);
        value = (1 - t) * offsets[a] + t * offsets[b];
      }
      initial.frame(f)[joint].translation += value.template cast<S>();
    }
  }
  return fit_motion(initial, observations, options);
}
#define I(S)                                                                                       \
  template MotionFitEvaluation evaluate_motion_fit(                                                \
      const SampledMotionT<S> &, const SampledMotionT<S> &, const MotionObservationsT<S> &,        \
      const MotionFitOptions &);                                                                   \
  template MotionFitResultT<S> fit_motion(                                                         \
      const SampledMotionT<S> &, const MotionObservationsT<S> &, const MotionFitOptions &);        \
  template MotionFitResultT<S> fit_motion(const SampledMotionT<S> &, const SampledMotionT<S> &,    \
                                          const MotionObservationsT<S> &,                          \
                                          const MotionFitOptions &);                               \
  template MotionFitResultT<S> fit_motion(std::shared_ptr<const SkeletonT<S>>, std::size_t,        \
                                          double, const MotionObservationsT<S> &,                  \
                                          const MotionFitOptions &, double);
I(float) I(double)
#undef I
} // namespace anima
