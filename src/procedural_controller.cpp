// SPDX-License-Identifier: MPL-2.0
#include <anima/foot_landmarks.h>
#include <anima/kinematics.h>
#include <anima/procedural_controller.h>
#include <cmath>
#include <queue>

namespace anima {
namespace {
double cycle_phase(double x) {
  double p = x - std::floor(x);
  return p > 1 - 1e-11 || p < 1e-11 ? 0 : p;
}
double ease(double u) {
  return u * u * u * (10 + u * (-15 + 6 * u));
}
void check(const GaitControl &c, double dt) {
  if (!std::isfinite(c.speed) || !std::isfinite(c.turn_rate) || !std::isfinite(c.period) ||
      c.period < .02 || !std::isfinite(c.foot_lift) || c.foot_lift < 0 ||
      !std::isfinite(c.speed * c.period) || !std::isfinite(c.turn_rate * c.period) ||
      !std::isfinite(dt) || dt < 0 || dt > 10)
    throw std::invalid_argument(
        "Invalid procedural control; period must be >= .02 s and dt in [0,10]");
}
template <class S>
Vec3<S> travel(const Vec3<S> &forward, const Vec3<S> &up, const Quat<S> &heading,
               const GaitControl &c, double dt) {
  Vec3<S> f = heading * forward;
  double angle = c.turn_rate * dt;
  // Stable sinc form also handles straight motion without division by turn rate.
  double sinc = std::abs(angle) < 1e-5 ? 1 - angle * angle / 6 : std::sin(angle) / angle;
  double cosc = std::abs(angle) < 1e-5 ? angle / 2 - angle * angle * angle / 24
                                       : (1 - std::cos(angle)) / angle;
  return S(c.speed * dt) * (S(sinc) * f + S(cosc) * up.cross(f));
}
template <class R> std::pair<double, double> response(const R &r, double duration, double t) {
  if (t >= duration)
    return {r.target, 0};
  double u = t / duration, u2 = u * u, u3 = u2 * u, u4 = u3 * u;
  double h = 1 - 10 * u3 + 15 * u4 - 6 * u4 * u, g = u - 6 * u3 + 8 * u4 - 3 * u4 * u;
  double dh = (-30 * u2 + 60 * u3 - 30 * u4) / duration, dg = 1 - 18 * u2 + 32 * u3 - 15 * u4;
  return {r.target + (r.start - r.target) * h + r.slope * duration * g,
          (r.start - r.target) * dh + r.slope * dg};
}
template <class R> double response_integral(const R &r, double duration, double t) {
  double u = std::min(t / duration, 1.), u2 = u * u, u4 = u2 * u2, u5 = u4 * u, u6 = u5 * u;
  return r.target * t + duration * (r.start - r.target) * (u - 2.5 * u4 + 3 * u5 - u6) +
         duration * (duration * r.slope) * (u2 / 2 - 1.5 * u4 + 1.6 * u5 - .5 * u6);
}
} // namespace
template <class S>
ProceduralGaitControllerT<S>::ProceduralGaitControllerT(const GaitRigT<S> &rig,
                                                        const GaitPattern &pattern)
    : ProceduralGaitControllerT(rig, pattern, GaitControllerOptions{GaitIdleMode::StepInPlace}) {}
template <class S>
ProceduralGaitControllerT<S>::ProceduralGaitControllerT(const GaitRigT<S> &rig,
                                                        const GaitPattern &pattern,
                                                        const GaitControllerOptions &options)
    : options_(options), rig_(rig), pattern_(pattern) {
  if ((options.idle != GaitIdleMode::Plant && options.idle != GaitIdleMode::StepInPlace) ||
      !std::isfinite(options.response_time) || options.response_time < .02 ||
      !std::isfinite(options.idle_threshold) || options.idle_threshold < 0)
    throw std::invalid_argument("Invalid gait response options");
  // Validate editable rig fields through the public setup path.
  std::vector<int> ids;
  std::vector<LimbSetupHintsT<S>> hints;
  for (const auto &limb : rig.limbs) {
    ids.push_back(limb.chain[2]);
    LimbSetupHintsT<S> hint;
    hint.chain = limb.chain;
    hint.pole = limb.pole;
    hints.push_back(hint);
  }
  rig_ = setup_gait(rig.calibration, ids, hints, rig.root, rig.forward, rig.up);
  GaitOptions probe;
  probe.speed = 0;
  probe.foot_lift = 0;
  (void)sample_gait(rig_, pattern_, 0, probe);
  for (double &offset : pattern_.touchdown)
    offset = cycle_phase(offset);
  auto world = forward_kinematics(rig_.calibration);
  origin_ = rig_.calibration.local[rig_.root].translation;
  for (const auto &limb : rig_.limbs) {
    nominal_.push_back(world[limb.chain[2]].template block<3, 1>(0, 3));
    foot_rotation_.push_back(Quat<S>(world[limb.chain[2]].template block<3, 3>(0, 0)));
  }
  initial_pattern_ = pattern_;
  reset();
}
template <class S>
ProceduralGaitControllerT<S>::ProceduralGaitControllerT(const GaitRigT<S> &rig,
                                                        const GaitPattern &pattern,
                                                        const GaitControllerOptions &options,
                                                        const GaitTerrainT<S> &terrain)
    : ProceduralGaitControllerT(rig, pattern, options) {
  terrain_ = terrain;
  auto &t = *terrain_;
  t.placement.up = rig_.up.template cast<double>();
  const auto &o = t.placement;
  if (t.swing_samples < 2 || t.swing_samples > 4096 || !std::isfinite(t.max_step_height) ||
      t.max_step_height < 0 || !std::isfinite(t.max_lift) || t.max_lift < 0 ||
      !std::isfinite(t.body_height_softness) || t.body_height_softness <= 0 ||
      !std::isfinite(o.ray_above) || o.ray_above < 0 || !std::isfinite(o.ray_below) ||
      o.ray_below < 0 || !std::isfinite(o.ray_above + o.ray_below) ||
      o.ray_above + o.ray_below <= 0 || !std::isfinite(o.max_slope) || o.max_slope < 0 ||
      o.max_slope >= std::acos(-1.) / 2 || !std::isfinite(o.clearance) || o.clearance < 0 ||
      (!o.local_up.empty() && o.local_up.size() != rig_.limbs.size()))
    throw std::invalid_argument("Invalid terrain gait settings");
  if (t.feet.empty()) {
    std::vector<int> ankles;
    for (const auto &limb : rig_.limbs)
      ankles.push_back(limb.chain[2]);
    FootLandmarkOptions settings;
    settings.up = o.up;
    t.feet = setup_foot_landmarks(rig_.calibration, ankles, settings).limbs();
  }
  if (t.feet.size() != rig_.limbs.size())
    throw std::invalid_argument("Terrain soles must match the gait foot order");
  for (std::size_t i = 0; i < t.feet.size(); ++i) {
    const auto &foot = t.feet[i];
    const Vec3<S> axis = foot.toe - foot.heel;
    if (foot.chain != rig_.limbs[i].chain || !foot.heel.allFinite() || !foot.toe.allFinite() ||
        axis.norm() < S(1e-6))
      throw std::invalid_argument("Invalid terrain sole landmarks");
    Vec3<S> normal = o.local_up.empty() ? Vec3<S>(foot_rotation_[i].conjugate() * rig_.up)
                                        : Vec3<S>(o.local_up[i].template cast<S>());
    normal -= axis * normal.dot(axis) / axis.squaredNorm();
    if (!normal.allFinite() || normal.norm() < S(1e-6))
      throw std::invalid_argument("Terrain sole normal must be independent of its length axis");
    sole_up_.push_back(normal.normalized());
  }
}
template <class S>
std::optional<MeshRayHitT<S>>
ProceduralGaitControllerT<S>::terrain_hit(const Vec3<S> &point) const {
  const auto &o = terrain_->placement;
  auto hit = raycast(terrain_->surface, Vec3<S>(point + S(o.ray_above) * rig_.up),
                     Vec3<S>(-rig_.up), o.ray_above + o.ray_below);
  if (hit && hit->normal.dot(rig_.up) < 0)
    hit->normal = -hit->normal;
  return hit;
}
template <class S> S ProceduralGaitControllerT<S>::terrain_height() const {
  S height = 0;
  for (std::size_t i = 0; i < feet_.size(); ++i)
    height += (feet_[i].start - nominal_[i]).dot(rig_.up);
  return height / S(feet_.size());
}
template <class S>
GaitTerrainStatus ProceduralGaitControllerT<S>::project_terrain(std::size_t i, Vec3<S> &position,
                                                                Quat<S> &rotation) const {
  const auto &foot = terrain_->feet[i];
  const auto &o = terrain_->placement;
  const Vec3<S> midpoint = (foot.heel + foot.toe) * S(.5);
  auto center = terrain_hit(Vec3<S>(position + rotation * midpoint));
  if (!center)
    return GaitTerrainStatus::NoSurface;
  const Vec3<S> n = center->normal;
  if (n.dot(rig_.up) < S(std::cos(o.max_slope)))
    return GaitTerrainStatus::TooSteep;
  Vec3<S> heading = rotation * (foot.toe - foot.heel);
  heading -= n * n.dot(heading);
  if (heading.norm() < S(1e-6))
    return GaitTerrainStatus::TooSteep;
  heading.normalize();
  Mat3<S> world, local;
  world.col(0) = heading;
  world.col(1) = n;
  world.col(2) = heading.cross(n);
  local.col(0) = (foot.toe - foot.heel).normalized();
  local.col(1) = sole_up_[i];
  local.col(2) = local.col(0).cross(local.col(1));
  rotation = normalized(Quat<S>(Mat3<S>(world * local.transpose())));
  position = center->point - rotation * midpoint;
  S shift = std::numeric_limits<S>::lowest();
  for (const auto &landmark : {foot.heel, foot.toe}) {
    const Vec3<S> p = position + rotation * landmark;
    const auto hit = terrain_hit(p);
    if (!hit)
      return GaitTerrainStatus::NoSurface;
    if (hit->normal.dot(rig_.up) < S(std::cos(o.max_slope)))
      return GaitTerrainStatus::TooSteep;
    shift = std::max(shift, (hit->point - p).dot(rig_.up) + S(o.clearance));
  }
  position += shift * rig_.up;
  return GaitTerrainStatus::Placed;
}
template <class S> void ProceduralGaitControllerT<S>::plan_terrain_swing(std::size_t i) {
  if (!terrain_)
    return;
  auto &foot = feet_[i];
  foot.end += terrain_height() * rig_.up;
  foot.terrain_status = project_terrain(i, foot.end, foot.end_rotation);
  if (foot.terrain_status != GaitTerrainStatus::Placed)
    return;
  if (std::abs((foot.end - foot.start).dot(rig_.up)) > S(terrain_->max_step_height)) {
    foot.terrain_status = GaitTerrainStatus::StepTooHigh;
    return;
  }
  for (int k = 1; k < terrain_->swing_samples; ++k) {
    const double u = double(k) / terrain_->swing_samples;
    const Vec3<S> base = foot.start + S(ease(u)) * (foot.end - foot.start);
    const Quat<S> q = slerp(foot.start_rotation, foot.end_rotation, S(ease(u)));
    const double shape = std::pow(std::sin(std::acos(-1.) * u), 2);
    for (const auto &landmark : {terrain_->feet[i].heel, terrain_->feet[i].toe}) {
      const Vec3<S> p = base + q * landmark;
      const auto hit = terrain_hit(p);
      if (hit)
        foot.lift = std::max(
            foot.lift,
            (double((hit->point - p).dot(rig_.up)) + terrain_->placement.clearance) / shape);
    }
  }
  if (foot.lift > terrain_->max_lift)
    foot.terrain_status = GaitTerrainStatus::SwingBlocked;
}
template <class S> void ProceduralGaitControllerT<S>::initialize_terrain() {
  if (!terrain_)
    return;
  for (std::size_t i = 0; i < feet_.size(); ++i) {
    auto &foot = feet_[i];
    foot.terrain_status = project_terrain(i, foot.start, foot.start_rotation);
    if (foot.terrain_status != GaitTerrainStatus::Placed)
      continue;
    if (options_.idle == GaitIdleMode::Plant) {
      foot.end = foot.start;
      foot.end_rotation = foot.start_rotation;
    } else
      plan_terrain_swing(i);
  }
}
template <class S> GaitPattern ProceduralGaitControllerT<S>::pattern_at(double phase) const {
  if (!pattern_transition_)
    return pattern_;
  const auto &t = *pattern_transition_;
  const double w = ease(std::clamp((phase - t.begin) / t.cycles, 0., 1.));
  auto result = t.from;
  for (std::size_t i = 0; i < result.touchdown.size(); ++i) {
    const double delta = std::remainder(t.target.touchdown[i] - t.from.touchdown[i], 1.);
    result.touchdown[i] = cycle_phase(t.from.touchdown[i] + w * delta);
    result.duty_factor[i] += w * (t.target.duty_factor[i] - t.from.duty_factor[i]);
  }
  return result;
}
template <class S>
void ProceduralGaitControllerT<S>::transition_gait(const GaitPattern &pattern, double cycles) {
  if (!std::isfinite(cycles) || cycles <= 0)
    throw std::invalid_argument("Gait transition cycles must be positive");
  GaitOptions probe;
  probe.speed = probe.foot_lift = 0;
  (void)sample_gait(rig_, pattern, 0, probe);
  auto target = pattern;
  for (auto &offset : target.touchdown)
    offset = cycle_phase(offset);
  pattern_transition_ = PatternTransition{pattern_at(phase_), target, phase_, cycles};
}
template <class S> bool ProceduralGaitControllerT<S>::transitioning() const {
  if (!pattern_transition_)
    return false;
  const auto &t = *pattern_transition_;
  if (phase_ < t.begin + t.cycles)
    return true;
  for (std::size_t i = 0; i < feet_.size(); ++i) {
    const auto &f = feet_[i];
    const double event = f.stance ? f.next_liftoff : f.swing_begin + f.swing_duration;
    const double desired = t.target.touchdown[i] + (f.stance ? t.target.duty_factor[i] : 0);
    if (std::abs(std::remainder(event - desired, 1.)) > 1e-8)
      return true;
  }
  return false;
}
template <class S> void ProceduralGaitControllerT<S>::schedule_stance(std::size_t i) {
  const auto p = pattern_at(phase_);
  const double duration = p.duty_factor[i];
  const double nominal = phase_ + duration;
  // Bound phase correction so a changed schedule never causes an immediate
  // lift or extends a stance by an entire cycle.
  const double correction = std::clamp(std::remainder(p.touchdown[i] + duration - nominal, 1.),
                                       -.5 * duration, .5 * duration);
  feet_[i].next_liftoff = nominal + correction;
}
template <class S> void ProceduralGaitControllerT<S>::reset() {
  time_ = phase_ = 0;
  pattern_ = initial_pattern_;
  pattern_transition_.reset();
  heading_ = Quat<S>::Identity();
  center_ = origin_;
  feet_.assign(rig_.limbs.size(), Foot{});
  initialized_ = false;
  speed_response_ = turn_response_ = {};
  idle_ = true;
}
template <class S> void ProceduralGaitControllerT<S>::initialize(const GaitControl &c) {
  for (std::size_t i = 0; i < feet_.size(); ++i) {
    double offset = pattern_.touchdown[i], p = cycle_phase(-offset);
    double step = std::floor(-offset) + offset + pattern_.duty_factor[i] / 2;
    auto &foot = feet_[i];
    foot.stance = p < pattern_.duty_factor[i] - 1e-11;
    foot.swing_duration = 1 - pattern_.duty_factor[i];
    foot.swing_begin = phase_ - (p - pattern_.duty_factor[i]);
    foot.next_liftoff = phase_ + pattern_.duty_factor[i] - p;
    foot.start = nominal_[i] + rig_.forward * S(c.speed * c.period * step);
    foot.end = foot.start + rig_.forward * S(c.speed * c.period);
    foot.start_rotation = foot.end_rotation = foot_rotation_[i];
    foot.lift = c.foot_lift;
  }
  initialized_ = true;
}
template <class S>
void ProceduralGaitControllerT<S>::advance_root(const GaitControl &c, double dt) {
  center_ += travel(rig_.forward, rig_.up, heading_, c, dt);
  heading_ = normalized(Quat<S>(Eigen::AngleAxis<S>(S(c.turn_rate * dt), rig_.up) * heading_));
  phase_ += dt / c.period;
  time_ += dt;
}
template <class S> GaitControllerFrameT<S> ProceduralGaitControllerT<S>::solve() const {
  GaitControllerFrameT<S> result;
  TransformT<S> placement;
  placement.rotation = heading_;
  placement.translation = center_ - heading_ * origin_;
  std::vector<Quat<S>> orientations;
  for (std::size_t i = 0; i < feet_.size(); ++i) {
    const auto &foot = feet_[i];
    double p = cycle_phase(phase_ - pattern_.touchdown[i]);
    Vec3<S> target = foot.start;
    Quat<S> orientation = foot.start_rotation;
    if (!foot.stance) {
      double u = std::clamp((phase_ - foot.swing_begin) / foot.swing_duration, 0., 1.);
      target += S(ease(u)) * (foot.end - foot.start) +
                rig_.up * S(foot.lift * std::pow(std::sin(std::acos(-1.) * u), 2));
      orientation = slerp(foot.start_rotation, foot.end_rotation, S(ease(u)));
      if (terrain_)
        result.terrain_body_shift +=
            (foot.start + S(ease(u)) * (foot.end - foot.start) - nominal_[i]).dot(rig_.up) /
            S(feet_.size());
    } else if (terrain_)
      result.terrain_body_shift += (foot.start - nominal_[i]).dot(rig_.up) / S(feet_.size());
    orientations.push_back(orientation);
    result.foot_targets.push_back(target);
    result.terrain_status.push_back(foot.terrain_status);
    result.phases.push_back(p);
    result.stance.push_back(foot.stance);
  }
  if (terrain_) {
    const auto baseline = place_pose(rig_.calibration, placement);
    const auto positions = joint_positions(baseline);
    S lower = std::numeric_limits<S>::lowest(), upper = std::numeric_limits<S>::max();
    for (std::size_t i = 0; i < feet_.size(); ++i) {
      const auto &chain = rig_.limbs[i].chain;
      const S reach = (positions[chain[1]] - positions[chain[0]]).norm() +
                      (positions[chain[2]] - positions[chain[1]]).norm();
      const Vec3<S> delta = result.foot_targets[i] - positions[chain[0]];
      const S vertical = delta.dot(rig_.up);
      const S horizontal = (delta - vertical * rig_.up).squaredNorm();
      if (horizontal > reach * reach) {
        result.accepted = false;
        continue;
      }
      const S height = std::sqrt(std::max(S(0), reach * reach - horizontal));
      lower = std::max(lower, vertical - height);
      upper = std::min(upper, vertical + height);
    }
    if (lower > upper)
      result.accepted = false;
    else {
      const S softness = S(terrain_->body_height_softness);
      auto smooth_min = [&](S a, S b) {
        return std::min(a, b) - softness * std::log1p(std::exp(-std::abs(a - b) / softness));
      };
      const S raised = -smooth_min(-result.terrain_body_shift, -lower);
      result.terrain_body_shift = std::clamp(smooth_min(raised, upper), lower, upper);
    }
  }
  placement.translation += result.terrain_body_shift * rig_.up;
  result.pose = place_pose(rig_.calibration, placement);
  for (std::size_t i = 0; i < feet_.size(); ++i) {
    const auto &limb = rig_.limbs[i];
    const auto &target = result.foot_targets[i];
    const auto &orientation = orientations[i];
    if (terrain_) {
      result.accepted &= result.terrain_status[i] == GaitTerrainStatus::Placed;
      if (result.terrain_status[i] == GaitTerrainStatus::Placed)
        for (const auto &landmark : {terrain_->feet[i].heel, terrain_->feet[i].toe}) {
          const Vec3<S> p = target + orientation * landmark;
          const auto hit = terrain_hit(p);
          if (hit && (p - hit->point).dot(rig_.up) < S(terrain_->placement.clearance - 1e-5)) {
            result.terrain_status[i] = GaitTerrainStatus::SwingBlocked;
            result.accepted = false;
          }
        }
    }
    IKTargetT<S> ik;
    ik.joint = limb.chain[2];
    ik.position = target;
    ik.orientation = orientation;
    auto options = two_bone_options(limb);
    options.pole_target =
        (placement.rotation * (*limb.pole) + placement.translation).template cast<double>();
    options.position_tolerance = std::is_same<S, float>::value ? 1e-5 : 1e-8;
    options.orientation_tolerance = options.position_tolerance;
    auto solved = solve_ik(result.pose, {ik}, options);
    result.pose = std::move(solved.pose);
    result.accepted = result.accepted && solved.status == SolverStatus::Converged;
    result.residuals.push_back(solved.position_residuals[0]);
  }
  result.idle = options_.idle == GaitIdleMode::Plant && idle_;
  return result;
}
template <class S>
GaitControllerFrameT<S> ProceduralGaitControllerT<S>::update(const GaitControl &c, double dt) {
  check(c, dt);
  return update_planted(c, dt);
}

template <class S>
GaitControllerFrameT<S> ProceduralGaitControllerT<S>::update_planted(const GaitControl &c,
                                                                     double dt) {
  if (!std::isfinite(time_ + dt) || phase_ + dt / c.period > 1e9)
    throw std::overflow_error("Procedural controller clock exceeded its supported range");
  auto next = *this;
  if (!next.initialized_) {
    if (options_.idle == GaitIdleMode::StepInPlace) {
      next.initialize(c);
      next.idle_ = false;
    } else {
      for (size_t i = 0; i < feet_.size(); ++i) {
        next.feet_[i].start = next.feet_[i].end = nominal_[i];
        next.feet_[i].start_rotation = next.feet_[i].end_rotation = foot_rotation_[i];
        double until = cycle_phase(pattern_.touchdown[i] + pattern_.duty_factor[i] - next.phase_);
        next.feet_[i].next_liftoff = next.phase_ + (until < 1e-11 ? 1. : until);
      }
      next.initialized_ = true;
    }
    next.initialize_terrain();
  }
  const double duration = options_.response_time;
  const double requested_speed = std::abs(c.speed) <= options_.idle_threshold ? 0 : c.speed;
  const double requested_turn = std::abs(c.turn_rate) <= options_.idle_threshold ? 0 : c.turn_rate;
  auto command = [&](Response &r, double target) {
    if (r.target != target) {
      auto current = response(r, duration, r.elapsed);
      r = {current.first, current.second, target, 0};
    }
  };
  command(next.speed_response_, requested_speed);
  command(next.turn_response_, requested_turn);
  const bool stopping =
      options_.idle == GaitIdleMode::Plant && requested_speed == 0 && requested_turn == 0;
  if (!stopping)
    next.idle_ = false;
  auto result = next.solve();
  if (!result.accepted)
    return result;
  std::vector<DispatchedEvent> events;
  double remaining = dt;
  while (remaining > 1e-12) {
    double h = std::min(remaining, 1. / 120);
    if (!next.idle_) {
      for (size_t i = 0; i < feet_.size(); ++i) {
        const auto &foot = next.feet_[i];
        double until;
        if (!foot.stance)
          until = foot.swing_begin + foot.swing_duration - next.phase_;
        else if (!stopping) {
          until = foot.next_liftoff - next.phase_;
          if (until <= 1e-11) {
            next.schedule_stance(i);
            until = next.feet_[i].next_liftoff - next.phase_;
          }
        } else
          continue;
        if (until > 1e-11)
          h = std::min(h, until * c.period);
      }
    }
    auto integrate = [&](Response &r, double interval) {
      if (r.elapsed >= duration)
        return r.target * interval;
      double end = std::min(duration, r.elapsed + interval);
      double value = response_integral(r, duration, end) -
                     response_integral(r, duration, r.elapsed) +
                     r.target * std::max(0., r.elapsed + interval - duration);
      r.elapsed = end;
      return value;
    };
    GaitControl averaged = c;
    if (options_.idle == GaitIdleMode::Plant) {
      averaged.speed = integrate(next.speed_response_, h) / h;
      averaged.turn_rate = integrate(next.turn_response_, h) / h;
    }
    next.center_ += travel(rig_.forward, rig_.up, next.heading_, averaged, h);
    next.heading_ = normalized(
        Quat<S>(Eigen::AngleAxis<S>(S(averaged.turn_rate * h), rig_.up) * next.heading_));
    next.time_ += h;
    if (!next.idle_)
      next.phase_ += h / c.period;
    remaining -= h;
    next.pattern_ = next.pattern_at(next.phase_);
    for (size_t i = 0; i < feet_.size(); ++i) {
      auto &foot = next.feet_[i];
      bool changed = false;
      if (!foot.stance && next.phase_ >= foot.swing_begin + foot.swing_duration - 1e-11) {
        foot.stance = true;
        foot.start = foot.end;
        foot.start_rotation = foot.end_rotation;
        next.schedule_stance(i);
        changed = true;
      } else if (foot.stance && !stopping && next.phase_ >= foot.next_liftoff - 1e-11) {
        foot.stance = false;
        foot.swing_begin = next.phase_;
        foot.swing_duration = 1 - next.pattern_.duty_factor[i];
        changed = true;
        double lookahead = c.period * (1 - next.pattern_.duty_factor[i] / 2);
        GaitControl forecast = c;
        if (options_.idle == GaitIdleMode::Plant) {
          forecast.speed =
              (response_integral(next.speed_response_, duration,
                                 next.speed_response_.elapsed + lookahead) -
               response_integral(next.speed_response_, duration, next.speed_response_.elapsed)) /
              lookahead;
          forecast.turn_rate =
              (response_integral(next.turn_response_, duration,
                                 next.turn_response_.elapsed + lookahead) -
               response_integral(next.turn_response_, duration, next.turn_response_.elapsed)) /
              lookahead;
        }
        Vec3<S> center =
            next.center_ + travel(rig_.forward, rig_.up, next.heading_, forecast, lookahead);
        Quat<S> heading = normalized(Quat<S>(
            Eigen::AngleAxis<S>(S(forecast.turn_rate * lookahead), rig_.up) * next.heading_));
        foot.end = center + heading * (nominal_[i] - origin_);
        foot.end_rotation = normalized(Quat<S>(heading * foot_rotation_[i]));
        foot.lift = c.foot_lift;
        next.plan_terrain_swing(i);
      }
      if (changed)
        events.push_back(
            {i, rig_.calibration.skeleton->joints()[rig_.limbs[i].chain[2]].name + " stance",
             foot.stance ? EventBoundary::Begin : EventBoundary::End, next.time_,
             std::int64_t(std::floor(next.phase_ - pattern_.touchdown[i] + 1e-11)), false});
    }
    if (stopping && next.speed_response_.elapsed >= duration &&
        next.turn_response_.elapsed >= duration &&
        std::all_of(next.feet_.begin(), next.feet_.end(), [](const Foot &f) { return f.stance; }))
      next.idle_ = true;
    result = next.solve();
    if (!result.accepted)
      return result;
  }
  result.events = std::move(events);
  *this = std::move(next);
  return result;
}
std::vector<std::size_t> gait_route(const std::vector<Eigen::Vector3d> &points,
                                    const std::vector<std::pair<std::size_t, std::size_t>> &edges,
                                    std::size_t start, std::size_t goal) {
  if (start >= points.size() || goal >= points.size())
    throw std::out_of_range("Unknown route vertex");
  for (const auto &p : points)
    if (!p.allFinite())
      throw std::invalid_argument("Nonfinite waypoint");
  std::vector<std::vector<std::size_t>> adjacent(points.size());
  for (const auto &edge : edges) {
    if (edge.first >= points.size() || edge.second >= points.size())
      throw std::out_of_range("Unknown route endpoint");
    adjacent[edge.first].push_back(edge.second);
  }
  std::vector<double> distance(points.size(), std::numeric_limits<double>::infinity());
  std::vector<std::size_t> parent(points.size(), points.size());
  using Node = std::pair<double, std::size_t>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> queue;
  distance[start] = 0;
  queue.emplace(0, start);
  while (!queue.empty()) {
    auto [cost, here] = queue.top();
    queue.pop();
    if (here == goal)
      break;
    if (cost != distance[here])
      continue;
    for (auto next : adjacent[here]) {
      const double further = cost + (points[here] - points[next]).stableNorm();
      if (!std::isfinite(further))
        throw std::overflow_error("Route length overflow");
      if (further < distance[next]) {
        distance[next] = further;
        parent[next] = here;
        queue.emplace(further, next);
      }
    }
  }
  if (!std::isfinite(distance[goal]))
    return {};
  std::vector<std::size_t> path{goal};
  while (path.back() != start)
    path.push_back(parent[path.back()]);
  std::reverse(path.begin(), path.end());
  return path;
}
template <class S>
GaitControllerFrameT<S>
ProceduralGaitControllerT<S>::follow_route(const std::vector<Vec3<S>> &points, std::size_t &cursor,
                                           const GaitControl &control, double dt,
                                           const GaitRouteOptions &options) {
  if (cursor > points.size() || !std::isfinite(options.arrival_radius) ||
      options.arrival_radius <= 0 || !std::isfinite(options.turn_gain) || options.turn_gain <= 0 ||
      !std::isfinite(options.maximum_turn_rate) || options.maximum_turn_rate <= 0 ||
      !std::isfinite(control.speed) || control.speed < 0 || !std::isfinite(dt) || dt < 0)
    throw std::invalid_argument("Invalid route-following settings");
  std::size_t next = cursor;
  GaitControl cmd = control;
  cmd.speed = 0;
  cmd.turn_rate = 0;
  while (next < points.size()) {
    if (!points[next].allFinite())
      throw std::invalid_argument("Nonfinite route waypoint");
    Vec3<S> delta = points[next] - center_;
    delta -= rig_.up * rig_.up.dot(delta);
    const auto dist = delta.stableNorm();
    if (dist <= options.arrival_radius) {
      ++next;
      continue;
    }
    const Vec3<S> heading = heading_ * rig_.forward;
    const double angle =
        std::atan2(double(rig_.up.dot(heading.cross(delta))), double(heading.dot(delta)));
    cmd.turn_rate = std::clamp(options.turn_gain * angle, -options.maximum_turn_rate,
                               options.maximum_turn_rate);
    const double response = std::max({dt, options_.response_time, .001});
    cmd.speed = std::min(control.speed, double(dist) / response) * std::max(0., std::cos(angle));
    break;
  }
  auto frame = update(cmd, dt);
  if (frame.accepted)
    cursor = next;
  return frame;
}
template class ProceduralGaitControllerT<float>;
template class ProceduralGaitControllerT<double>;
} // namespace anima
