// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "rotation_derivatives.h"
#include <algorithm>
#include <anima/ik.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <anima/skeleton_tools.h>
#include <cmath>
#include <limits>
#include <set>
namespace anima {
IKCapabilities ik_capabilities(IKMethod method) {
  switch (method) {
  case IKMethod::DampedLeastSquares:
    return {"Damped least squares", true, true, true, false, true, true, true, true};
  case IKMethod::CCD:
    return {"CCD", false, true, true, false, true, true, false, true};
  case IKMethod::FABRIK:
    return {"FABRIK", false, true, true, false, true, false, false, false};
  case IKMethod::TwoBone:
    return {"Two-bone analytic", false, true, true, true, true, false, false, false};
  default:
    throw std::invalid_argument("Unknown IK method");
  }
}
namespace {
template <class S> void fk(const PoseT<S> &p, std::vector<Mat4<S>> &g) {
  forward_kinematics(*p.skeleton, {p.local.data(), p.local.size()}, g);
  for (const auto &m : g)
    if (!m.allFinite())
      throw std::overflow_error("IK global transform overflow");
}
template <class S> Quat<S> rotation(const Mat4<S> &g) {
  return normalized(Quat<S>(Mat3<S>(g.template block<3, 3>(0, 0))));
}
template <class S> Vec3<S> position(const Mat4<S> &g) {
  return g.template block<3, 1>(0, 3);
}
template <class S>
void check_request(const PoseT<S> &p, const std::vector<IKTargetT<S>> &targets, const IKOptions &o,
                   IKStateT<S> &s, const std::vector<IKTermT<S>> &terms = {}) {
  validate(p);
  if (!terms.empty() && o.method != IKMethod::DampedLeastSquares)
    throw std::invalid_argument("Custom terms require DLS");
  for (const auto &term : terms) validate(term);
  const auto cap = ik_capabilities(o.method);
  if ((targets.empty() && terms.empty()) || (!cap.multiple_targets && targets.size() != 1))
    throw std::invalid_argument("Unsupported IK target count");
  if (o.max_iterations < 0 || !std::isfinite(o.damping) || o.damping <= 0 ||
      !std::isfinite(o.position_tolerance) || o.position_tolerance <= 0 ||
      !std::isfinite(o.orientation_tolerance) || o.orientation_tolerance <= 0 ||
      !std::isfinite(o.max_step_radians) || o.max_step_radians <= 0 ||
      !std::isfinite(o.reference_weight) || o.reference_weight < 0)
    throw std::invalid_argument("Invalid IK settings");
  if (o.method != IKMethod::DampedLeastSquares)
    for (const auto &t : p.local)
      if (!t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
        throw std::invalid_argument("Chain IK requires unit scales; use DLS for scaled rigs");
  for (const auto &t : targets) {
    if (t.joint < 0 || t.joint >= int(p.local.size()) || (!t.position && !t.orientation))
      throw std::invalid_argument("Invalid IK target");
    if (t.position &&
        (!t.position->allFinite() || !std::isfinite(t.position_weight) || t.position_weight <= 0))
      throw std::invalid_argument("Invalid IK position/weight");
    if (t.orientation && (!t.orientation->coeffs().allFinite() ||
                          std::abs(t.orientation->squaredNorm() - 1) > S(1e-4) ||
                          !std::isfinite(t.orientation_weight) || t.orientation_weight <= 0))
      throw std::invalid_argument("Invalid IK orientation/weight");
  }
  if (o.pole_target && (!cap.pole || !o.pole_target->allFinite()))
    throw std::invalid_argument("Pole target unsupported or nonfinite");
  if (!o.joint_weights.empty()) {
    if (!cap.joint_weights || o.joint_weights.size() != p.local.size())
      throw std::invalid_argument("Joint mobility unsupported or wrong size");
    for (double w : o.joint_weights)
      if (!std::isfinite(w) || w < 0 || w > 1)
        throw std::invalid_argument("Joint mobility must be in [0,1]");
  }
  if (o.reference_weight > 0 || !o.reference_rotations.empty()) {
    if (!cap.pose_preference || o.reference_rotations.size() != p.local.size())
      throw std::invalid_argument("Rotation prior unsupported or wrong size");
    for (const auto &q : o.reference_rotations)
      if (!q.coeffs().allFinite() || std::abs(q.squaredNorm() - 1) > 1e-6)
        throw std::invalid_argument("Invalid reference rotation");
  }
  if (!std::isfinite(o.soften_ratio) || o.soften_ratio < 0 || o.soften_ratio > 1 ||
      !std::isfinite(o.twist_angle) || !std::isfinite(o.two_bone_weight) || o.two_bone_weight < 0 ||
      o.two_bone_weight > 1 ||
      (o.method != IKMethod::TwoBone &&
       (o.soften_ratio != 1 || o.twist_angle != 0 || o.two_bone_weight != 1)))
    throw std::invalid_argument(
        "Soft reach, twist, and analytic weight require TwoBone with valid values");
  s.active.clear();
  if (o.method == IKMethod::DampedLeastSquares) {
    if (!o.chain.empty())
      throw std::invalid_argument("DLS uses active_joints, not a chain");
    if (o.active_joints.empty()) {
      for (int j : p.skeleton->traversal())
        if (!p.skeleton->joints()[j].end_site)
          s.active.push_back(j);
    } else
      s.active = o.active_joints;
  } else {
    if (o.chain.size() < 2 || (o.method == IKMethod::TwoBone && o.chain.size() != 3) ||
        !targets[0].position)
      throw std::invalid_argument("Chain IK requires a chain and one positional target");
    std::set<int> seen;
    for (size_t k = 0; k < o.chain.size(); ++k) {
      int j = o.chain[k];
      if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
        throw std::invalid_argument("Invalid chain joint");
      if (k) {
        int parent = p.skeleton->joints()[j].parent;
        if (o.method == IKMethod::TwoBone) {
          while (parent >= 0 && parent != o.chain[k - 1])
            parent = p.skeleton->joints()[parent].parent;
          if (parent < 0)
            throw std::invalid_argument("TwoBone nodes must follow ancestors");
        } else if (parent != o.chain[k - 1])
          throw std::invalid_argument("Chain must follow consecutive parents from root to tip");
        auto globals = forward_kinematics(p);
        if ((position(globals[j]) - position(globals[o.chain[k - 1]])).stableNorm() <= S(1e-8))
          throw std::invalid_argument("Chain IK requires nonzero effective bone lengths");
      }
    }
    if (targets[0].joint != o.chain.back())
      throw std::invalid_argument("Chain tip must equal target joint");
    if (!o.active_joints.empty() && !cap.active_joints)
      throw std::invalid_argument("Active-joint selection unsupported by this solver");
    s.active = o.active_joints.empty() ? o.chain : o.active_joints;
    for (int j : s.active)
      if (std::find(o.chain.begin(), o.chain.end(), j) == o.chain.end())
        throw std::invalid_argument("Active joint is outside IK chain");
  }
  std::set<int> seen;
  for (int j : s.active)
    if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid or duplicate active joint");
  (void)enforce_joint_limits(p, o.limits);
}
template <class S>
void residual(const PoseT<S> &p, const std::vector<IKTargetT<S>> &targets, const IKOptions &o,
              const std::vector<int> &active, std::vector<Mat4<S>> &g,
              Eigen::Matrix<S, Eigen::Dynamic, 1> &error, const std::vector<IKTermT<S>> &terms = {}) {
  fk(p, g);
  const auto rotations = forward_rotations(p);
  size_t rows = o.reference_weight > 0 ? 3 * active.size() : 0;
  for (const auto &t : targets)
    rows += (t.position ? 3 : 0) + (t.orientation ? 3 : 0);
  for (const auto &term : terms) rows += term.rows;
  error.resize(rows);
  size_t row = 0;
  for (const auto &t : targets) {
    if (t.position) {
      error.template segment<3>(row) =
          std::sqrt(t.position_weight) * (*t.position - position(g[t.joint]));
      row += 3;
    }
    if (t.orientation) {
      error.template segment<3>(row) =
          std::sqrt(t.orientation_weight) *
          rotation_log<S>(*t.orientation * rotations[t.joint].conjugate());
      row += 3;
    }
  }
  if (o.reference_weight > 0)
    for (int j : active) {
      error.template segment<3>(row) = S(std::sqrt(o.reference_weight)) *
                                       rotation_log<S>(p.local[j].rotation.conjugate() *
                                                       o.reference_rotations[j].template cast<S>());
      row += 3;
    }
  for (const auto &term : terms) {
    error.segment(row, term.rows) = S(std::sqrt(term.weight)) * evaluate_ik_term(term,p,active).residual;
    row += term.rows;
  }
  if (!error.allFinite())
    throw std::overflow_error("IK residual overflow");
}
template <class S>
bool report(IKResultT<S> &r, const std::vector<IKTargetT<S>> &targets, const IKOptions &o,
            IKStateT<S> &s, const std::vector<IKTermT<S>> &terms = {}) {
  residual(r.pose, targets, o, s.active, s.globals, s.error, terms);
  const auto rotations = forward_rotations(r.pose);
  bool converged = true;
  r.position_residuals.clear();
  r.orientation_residuals.clear();
  for (const auto &t : targets) {
    S p = t.position ? (*t.position - position(s.globals[t.joint])).stableNorm() : S(0),
      q = t.orientation ? angular_distance(*t.orientation, rotations[t.joint]) : S(0);
    r.position_residuals.push_back(p);
    r.orientation_residuals.push_back(q);
    converged = converged && p <= o.position_tolerance && q <= o.orientation_tolerance;
  }
  r.custom_terms.clear();
  for (const auto &term : terms) {
    auto report = ik_term_report(term,evaluate_ik_term(term,r.pose,s.active));
    converged &= report.satisfied; r.custom_terms.push_back(std::move(report));
  }
  r.limit_residuals.clear();
  auto projected = enforce_joint_limits(r.pose, o.limits);
  for (const auto &l : o.limits) {
    S e = angular_distance(r.pose.local[l.joint].rotation, projected.local[l.joint].rotation);
    r.limit_residuals.push_back(e);
    converged = converged && e <= o.orientation_tolerance;
  }
  r.reference_residual = 0;
  if (o.reference_weight > 0 && !s.active.empty()) {
    double sum = 0;
    for (int j : s.active) {
      double a =
          angular_distance(r.pose.local[j].rotation, o.reference_rotations[j].template cast<S>());
      sum += a * a;
    }
    r.reference_residual = S(std::sqrt(sum / s.active.size()));
  }
  r.objective = double(s.error.template cast<double>().squaredNorm());
  if (!std::isfinite(r.objective))
    throw std::overflow_error("IK objective overflow");
  return converged;
}
template<class S> void trace_step(IKResultT<S> &r,const IKOptions &o,const IKStateT<S> &s,bool final=false) {
  if(o.record_trace)r.trace.push_back({r.iterations,final,r.pose,r.objective,
    r.position_residuals,r.orientation_residuals,r.limit_residuals,s.active,r.custom_terms});
}
template <class S>
void dls(IKResultT<S> &r, const std::vector<IKTargetT<S>> &targets, const IKOptions &o,
         IKStateT<S> &s, const std::vector<IKTermT<S>> &terms = {}) {
  for (int it = 0; it <= o.max_iterations; ++it) {
    r.iterations = it;
    bool reached = report(r, targets, o, s, terms);
    trace_step(r,o,s);
    if (reached && o.reference_weight == 0) {
      r.status = SolverStatus::Converged;
      return;
    }
    if (it == o.max_iterations) {
      r.status = reached ? SolverStatus::Converged : SolverStatus::IterationLimit;
      return;
    }
    s.jacobian.setZero(s.error.size(), 3 * s.active.size());
    const auto rotations = forward_rotations(r.pose);
    size_t row = 0;
    for (const auto &t : targets) {
      const auto jac = pose_jacobian(r.pose, t.joint, s.active);
      if (t.position) {
        s.jacobian.middleRows(row, 3) = std::sqrt(t.position_weight) * jac.topRows(3);
        row += 3;
      }
      if (t.orientation) {
        Vec3<S> e = rotation_log<S>(*t.orientation * rotations[t.joint].conjugate());
        s.jacobian.middleRows(row, 3) =
            std::sqrt(t.orientation_weight) * detail::left_jacobian_inverse<S>(Vec3<S>(-e)) *
            jac.bottomRows(3);
        row += 3;
      }
    }
    if (o.reference_weight > 0)
      for (size_t c = 0; c < s.active.size(); ++c) {
        int j = s.active[c];
        Vec3<S> e = rotation_log<S>(r.pose.local[j].rotation.conjugate() *
                                    o.reference_rotations[j].template cast<S>());
        s.jacobian.template block<3, 3>(row, 3 * c) =
            S(std::sqrt(o.reference_weight)) * detail::left_jacobian_inverse(e);
        row += 3;
      }
    for (const auto &term : terms) {
      s.jacobian.middleRows(row,term.rows) = -S(std::sqrt(term.weight)) * evaluate_ik_term(term,r.pose,s.active).jacobian;
      row += term.rows;
    }
    if (!s.jacobian.allFinite()) throw std::overflow_error("IK Jacobian overflow");
    for (size_t c = 0; c < s.active.size(); ++c)
      if (!o.joint_weights.empty())
        s.jacobian.middleCols(3 * c, 3) *= S(std::sqrt(o.joint_weights[s.active[c]]));
    s.normal.noalias() = s.jacobian * s.jacobian.transpose();
    s.normal.diagonal().array() += S(o.damping * o.damping);
    s.factorization.compute(s.normal);
    if (s.factorization.info() != Eigen::Success) {
      r.status = reached ? SolverStatus::Converged : SolverStatus::Stalled;
      return;
    }
    s.rhs = s.factorization.solve(s.error);
    s.delta.noalias() = s.jacobian.transpose() * s.rhs;
    for (size_t c = 0; c < s.active.size(); ++c)
      if (!o.joint_weights.empty())
        s.delta.template segment<3>(3 * c) *= S(std::sqrt(o.joint_weights[s.active[c]]));
    if (!s.delta.allFinite()) {
      r.status = reached ? SolverStatus::Converged : SolverStatus::Stalled;
      return;
    }
    S largest = 0;
    for (size_t c = 0; c < s.active.size(); ++c)
      largest = std::max(largest, s.delta.template segment<3>(3 * c).norm());
    if (largest > o.max_step_radians)
      s.delta *= S(o.max_step_radians) / largest;
    bool accepted = false;
    for (int trial = 0; trial < 12; ++trial) {
      S scale = std::ldexp(S(1), -trial);
      s.candidate = r.pose;
      for (size_t c = 0; c < s.active.size(); ++c) {
        int j = s.active[c];
        s.candidate.local[j].rotation =
            normalized<S>(s.candidate.local[j].rotation *
                          rotation_exp<S>(Vec3<S>(scale * s.delta.template segment<3>(3 * c))));
      }
      if (!o.limits.empty())
        s.candidate = enforce_joint_limits(s.candidate, o.limits);
      residual(s.candidate, targets, o, s.active, s.candidate_globals, s.candidate_error, terms);
      if (s.candidate_error.template cast<double>().squaredNorm() < r.objective) {
        std::swap(r.pose, s.candidate);
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      r.status = reached ? SolverStatus::Converged : SolverStatus::Stalled;
      return;
    }
  }
}
template <class S>
void world_rotate(PoseT<S> &p, int j, const Quat<S> &delta, const IKOptions &o, IKStateT<S> &s,
                  bool limit_step, S mobility = S(1)) {
  fk(p, s.globals);
  Quat<S> d = normalized(delta);
  Vec3<S> v = rotation_log(d);
  S angle = v.norm();
  if (limit_step && angle > o.max_step_radians)
    v *= S(o.max_step_radians) / angle;
  v *= mobility;
  d = rotation_exp(v);
  int parent = p.skeleton->joints()[j].parent;
  Quat<S> frame = parent < 0 ? Quat<S>::Identity() : rotation(s.globals[parent]);
  p.local[j].rotation = normalized<S>(frame.conjugate() * d * frame * p.local[j].rotation);
  for (const auto &l : o.limits)
    if (l.joint == j) {
      p = enforce_joint_limits(p, std::vector<JointLimit>{l});
      break;
    }
}
template <class S> bool active(const IKStateT<S> &s, int j) {
  return std::find(s.active.begin(), s.active.end(), j) != s.active.end();
}
template <class S>
void orient_tip(PoseT<S> &p, const IKTargetT<S> &target, const IKOptions &o, IKStateT<S> &s,
                bool limit_step) {
  if (!target.orientation || !active(s, target.joint))
    return;
  S mobility = o.joint_weights.empty() ? S(1) : S(o.joint_weights[target.joint]);
  if (mobility <= 0)
    return;
  fk(p, s.globals);
  world_rotate(p, target.joint,
               Quat<S>(*target.orientation * rotation(s.globals[target.joint]).conjugate()), o, s,
               limit_step, mobility);
}
template <class S>
void ccd_step(PoseT<S> &p, const IKTargetT<S> &t, const IKOptions &o, IKStateT<S> &s) {
  for (size_t index = o.chain.size() - 1; index-- > 0;) {
    int j = o.chain[index];
    if (!active(s, j))
      continue;
    S mobility = o.joint_weights.empty() ? S(1) : S(o.joint_weights[j]);
    if (mobility <= 0)
      continue;
    fk(p, s.globals);
    Vec3<S> u = position(s.globals[t.joint]) - position(s.globals[j]),
            v = *t.position - position(s.globals[j]);
    if (u.stableNorm() < S(1e-8) || v.stableNorm() < S(1e-8))
      continue;
    world_rotate(p, j, Quat<S>::FromTwoVectors(u.normalized(), v.normalized()), o, s, true,
                 mobility);
  }
  orient_tip(p, t, o, s, true);
}
template <class S>
void two_bone(PoseT<S> &p, const IKTargetT<S> &t, const IKOptions &o, IKStateT<S> &s) {
  const auto input = p;
  fk(p, s.globals);
  int root = o.chain[0], mid = o.chain[1], tip = o.chain[2];
  Vec3<S> a = position(s.globals[root]), b = position(s.globals[mid]), c = position(s.globals[tip]);
  S l1 = (b - a).norm(), l2 = (c - b).norm();
  Vec3<S> direction = *t.position - a;
  S distance = direction.norm();
  if (distance > S(1e-8))
    direction /= distance;
  else {
    direction = c - a;
    if (direction.norm() < S(1e-8))
      direction = b - a;
    direction.normalize();
  }
  Vec3<S> bend = o.pole_target ? Vec3<S>(o.pole_target->template cast<S>() - a) : Vec3<S>(b - a);
  bend -= direction * bend.dot(direction);
  if (bend.norm() < S(1e-7)) {
    bend = b - a;
    bend -= direction * bend.dot(direction);
    if (bend.norm() < S(1e-7))
      bend = direction.unitOrthogonal();
  }
  bend.normalize();
  bend = Quat<S>(Eigen::AngleAxis<S>(S(o.twist_angle), direction)) * bend;
  const S total = l1 + l2, start = S(o.soften_ratio) * total, softness = total - start;
  S softened = distance;
  if (softness > S(0) && distance > start)
    softened = start - softness * std::expm1(-(distance - start) / softness);
  S reach = std::clamp(softened, std::abs(l1 - l2), total);
  S along = reach > S(1e-8) ? (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach) : S(0);
  S height = std::sqrt(std::max(S(0), l1 * l1 - along * along));
  Vec3<S> desired_mid = a + along * direction + height * bend, desired_tip = a + reach * direction;
  world_rotate(p, root, Quat<S>::FromTwoVectors(Vec3<S>(b - a), Vec3<S>(desired_mid - a)), o, s,
               false);
  fk(p, s.globals);
  Vec3<S> now_mid = position(s.globals[mid]), now_tip = position(s.globals[tip]);
  Vec3<S> goal = desired_tip - now_mid;
  if (goal.norm() > S(1e-8))
    world_rotate(p, mid, Quat<S>::FromTwoVectors(Vec3<S>(now_tip - now_mid), goal), o, s, false);
  orient_tip(p, t, o, s, false);
  if (o.two_bone_weight < 1) {
    for (int j : o.chain)
      p.local[j].rotation =
          slerp(input.local[j].rotation, p.local[j].rotation, S(o.two_bone_weight));
    p = enforce_joint_limits(p, o.limits);
  }
}
template <class S>
void fabrik_step(PoseT<S> &p, const IKTargetT<S> &t, const IKOptions &o, IKStateT<S> &s) {
  fk(p, s.globals);
  size_t n = o.chain.size();
  s.positions.resize(n);
  s.lengths.resize(n - 1);
  S total = 0;
  for (size_t i = 0; i < n; ++i) {
    s.positions[i] = position(s.globals[o.chain[i]]);
    if (i) {
      s.lengths[i - 1] = p.local[o.chain[i]].translation.norm();
      total += s.lengths[i - 1];
    }
  }
  Vec3<S> base = s.positions.front(), axis = *t.position - base;
  S distance = axis.norm();
  if (distance > S(1e-8))
    axis /= distance;
  else
    axis = (s.positions[1] - base).normalized();
  auto unit = [](const Vec3<S> &v, const Vec3<S> &fallback) {
    S n = v.norm();
    return n > S(1e-8) ? Vec3<S>(v / n) : fallback;
  };
  if (distance >= total) {
    for (size_t i = 1; i < n; ++i)
      s.positions[i] = s.positions[i - 1] + s.lengths[i - 1] * axis;
  } else {
    bool collinear = true;
    for (size_t i = 1; i + 1 < n; ++i)
      if ((s.positions[i] - base - axis * axis.dot(s.positions[i] - base)).norm() > S(1e-6) * total)
        collinear = false;
    if (collinear && distance < total - S(o.position_tolerance)) {
      Vec3<S> bend = axis.unitOrthogonal();
      for (size_t i = 1; i + 1 < n; ++i)
        s.positions[i] += S(.05) * total * S(std::sin(std::acos(-1.) * i / (n - 1))) * bend;
    }
    s.positions.back() = *t.position;
    for (size_t i = n - 1; i-- > 0;) {
      Vec3<S> delta = s.positions[i] - s.positions[i + 1];
      s.positions[i] = s.positions[i + 1] + s.lengths[i] * unit(delta, Vec3<S>(-axis));
    }
    s.positions.front() = base;
    for (size_t i = 1; i < n; ++i) {
      Vec3<S> delta = s.positions[i] - s.positions[i - 1];
      s.positions[i] = s.positions[i - 1] + s.lengths[i - 1] * unit(delta, axis);
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    fk(p, s.globals);
    int j = o.chain[i], child = o.chain[i + 1];
    Vec3<S> current = position(s.globals[child]) - position(s.globals[j]);
    Vec3<S> desired = s.positions[i + 1] - position(s.globals[j]);
    if (desired.norm() > S(1e-8))
      world_rotate(p, j, Quat<S>::FromTwoVectors(current, desired), o, s, true);
  }
  orient_tip(p, t, o, s, true);
}
template <class S>
void chain_solve(IKResultT<S> &r, const std::vector<IKTargetT<S>> &targets, const IKOptions &o,
                 IKStateT<S> &s) {
  auto best = r.pose;
  double best_cost = std::numeric_limits<double>::infinity();
  int idle = 0;
  for (int it = 0; it <= o.max_iterations; ++it) {
    r.iterations = it;
    bool reached = report(r, targets, o, s);
    trace_step(r,o,s);
    if (r.objective < best_cost) {
      best_cost = r.objective;
      best = r.pose;
      idle = 0;
    } else
      ++idle;
    if (reached &&
        !(o.method == IKMethod::TwoBone &&
          (o.pole_target || o.soften_ratio < 1 || o.twist_angle != 0 || o.two_bone_weight < 1) &&
          it == 0 && o.max_iterations > 0)) {
      r.status = SolverStatus::Converged;
      return;
    }
    if (it == o.max_iterations) {
      r.pose = best;
      report(r, targets, o, s);
      r.status = SolverStatus::IterationLimit;
      return;
    }
    if (o.method == IKMethod::TwoBone) {
      two_bone(r.pose, targets[0], o, s);
      r.iterations = 1;
      r.status = report(r, targets, o, s) ? SolverStatus::Converged : SolverStatus::Stalled;
      return;
    }
    if (idle >= 8) {
      r.pose = best;
      report(r, targets, o, s);
      r.status = SolverStatus::Stalled;
      return;
    }
    if (o.method == IKMethod::CCD)
      ccd_step(r.pose, targets[0], o, s);
    else
      fabrik_step(r.pose, targets[0], o, s);
  }
}
} // namespace
template <class S>
IKResultT<S> solve_ik_custom(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                      const std::vector<IKTermT<S>> &terms, IKStateT<S> &state, const IKOptions &options) {
  check_request(initial, targets, options, state, terms);
  IKResultT<S> result;
  result.pose = initial;
  result.method = options.method;
  if (options.warm_start && state.previous_pose) {
    validate(*state.previous_pose);
    if (compatible(*state.previous_pose->skeleton, *initial.skeleton)) {
      for (int j : state.active)
        if (options.joint_weights.empty() || options.joint_weights[j] > 0)
          result.pose.local[j].rotation = state.previous_pose->local[j].rotation;
      result.used_warm_start = true;
    }
  }
  result.pose = enforce_joint_limits(result.pose, options.limits);
  if (options.method == IKMethod::DampedLeastSquares)
    dls(result, targets, options, state, terms);
  else
    chain_solve(result, targets, options, state);
  (void)report(result, targets, options, state, terms);
  trace_step(result,options,state,true);
  state.previous_pose = result.pose;
  return result;
}
template <class S>
IKResultT<S> solve_ik(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                      const IKOptions &options) {
  IKStateT<S> state;
  return solve_ik(initial, targets, state, options);
}
template<class S>IKResultT<S> solve_ik(const PoseT<S>&p,const std::vector<IKTargetT<S>>&targets,IKStateT<S>&state,const IKOptions&o){return solve_ik_custom(p,targets,{},state,o);}
template<class S>IKResultT<S> solve_ik_custom(const PoseT<S>&p,const std::vector<IKTargetT<S>>&targets,const std::vector<IKTermT<S>>&terms,const IKOptions&o){IKStateT<S> state;return solve_ik_custom(p,targets,terms,state,o);}
#define I(S) \
  template IKResultT<S> solve_ik_custom(const PoseT<S>&, const std::vector<IKTargetT<S>>&, const std::vector<IKTermT<S>>&, const IKOptions&); \
  template IKResultT<S> solve_ik_custom(const PoseT<S>&, const std::vector<IKTargetT<S>>&, const std::vector<IKTermT<S>>&, IKStateT<S>&, const IKOptions&);                                                                                       \
  template IKResultT<S> solve_ik(const PoseT<S> &, const std::vector<IKTargetT<S>> &,              \
                                 const IKOptions &);                                               \
  template IKResultT<S> solve_ik(const PoseT<S> &, const std::vector<IKTargetT<S>> &,              \
                                 IKStateT<S> &, const IKOptions &);
I(float)
I(double)
#undef I
template <class S>
IKMultiStartT<S> solve_ik_multistart(const PoseT<S> &initial,
                                     const std::vector<IKTargetT<S>> &targets,
                                     const std::vector<PoseT<S>> &seeds, const IKOptions &options) {
  IKMultiStartT<S> out;
  out.best = solve_ik(initial, targets, options);
  out.objectives.push_back(out.best.objective);
  std::vector<bool> mobile(initial.local.size(), false);
  if (!options.active_joints.empty() || !options.chain.empty()) {
    for (int joint : options.active_joints.empty() ? options.chain : options.active_joints)
      mobile.at(joint) = true;
  } else {
    for (const auto &target : targets)
      for (int j = target.joint; j >= 0; j = initial.skeleton->joints()[j].parent)
        mobile.at(j) = true;
  }
  for (const auto &seed : seeds) {
    validate(seed);
    if (!compatible(*seed.skeleton, *initial.skeleton))
      throw std::invalid_argument("IK seed hierarchy mismatch");
    auto trial = initial;
    for (std::size_t j = 0; j < mobile.size(); ++j)
      if (mobile[j] && (options.joint_weights.empty() || options.joint_weights[j] > 0))
        trial.local[j].rotation = seed.local[j].rotation;
    auto result = solve_ik(trial, targets, options);
    const bool feasible = result.status == SolverStatus::Converged,
               best = out.best.status == SolverStatus::Converged;
    if ((feasible && !best) || (feasible == best && result.objective < out.best.objective)) {
      out.selected = out.objectives.size();
      out.best = std::move(result);
    }
    // Save the objective independently of moving the pose/trace into the winner.
    out.objectives.push_back(out.selected == out.objectives.size() ? out.best.objective
                                                                   : result.objective);
  }
  return out;
}
template <class S>
IKResultT<S> solve_ik_scale_aware(const PoseT<S> &initial, const std::vector<IKTargetT<S>> &targets,
                                  const IKOptions &preferred, const IKOptions &numerical) {
  validate(initial);
  if (numerical.method != IKMethod::DampedLeastSquares)
    throw std::invalid_argument("Scaled fallback must use DLS");
  const bool scaled = std::any_of(initial.local.begin(), initial.local.end(), [](const auto &t) {
    return !t.scale.isApprox(Vec3<S>::Ones(), S(1e-6));
  });
  return solve_ik(initial, targets,
                  scaled && preferred.method != IKMethod::DampedLeastSquares ? numerical
                                                                             : preferred);
}
template IKMultiStartT<float> solve_ik_multistart(const PoseT<float> &,
                                                  const std::vector<IKTargetT<float>> &,
                                                  const std::vector<PoseT<float>> &,
                                                  const IKOptions &);
template IKMultiStartT<double> solve_ik_multistart(const PoseT<double> &,
                                                   const std::vector<IKTargetT<double>> &,
                                                   const std::vector<PoseT<double>> &,
                                                   const IKOptions &);
template IKResultT<float> solve_ik_scale_aware(const PoseT<float> &,
                                               const std::vector<IKTargetT<float>> &,
                                               const IKOptions &, const IKOptions &);
template IKResultT<double> solve_ik_scale_aware(const PoseT<double> &,
                                                const std::vector<IKTargetT<double>> &,
                                                const IKOptions &, const IKOptions &);
} // namespace anima
