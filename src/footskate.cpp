// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <algorithm>
#include <anima/footskate.h>
#include <anima/kinematics.h>
#include <anima/rigid.h>
#include <cmath>
#include <set>
namespace anima {
namespace {
template <class S>
void check_limbs(const SampledMotionT<S> &m, const std::vector<FootLimbT<S>> &limbs) {
  validate(m);
  if (limbs.empty())
    throw std::invalid_argument("Foot cleanup needs at least one limb");
  std::set<int> used;
  for (const auto &l : limbs) {
    if (!l.heel.allFinite() || !l.toe.allFinite() || (l.toe - l.heel).norm() < S(1e-6))
      throw std::invalid_argument("Invalid sole landmarks");
    for (int k = 0; k < 3; ++k) {
      int j = l.chain[k];
      if (j < 0 || j >= int(m.skeleton->size()) || !used.insert(j).second ||
          m.skeleton->joints()[j].end_site ||
          (k && m.skeleton->joints()[j].parent != l.chain[k - 1]))
        throw std::invalid_argument("Foot limbs must be disjoint consecutive three-joint chains");
    }
    for (std::size_t f = 0; f < m.frames(); ++f)
      if (m.frame(f)[l.chain[1]].translation.norm() < S(1e-6) ||
          m.frame(f)[l.chain[2]].translation.norm() < S(1e-6))
        throw std::invalid_argument("Foot limbs need nonzero bone lengths");
  }
  // No limb may be an ancestor of another limb, including through unlisted joints.
  for (const auto &l : limbs)
    for (int p = m.skeleton->joints()[l.chain[0]].parent; p >= 0;
         p = m.skeleton->joints()[p].parent)
      if (used.count(p))
        throw std::invalid_argument("Nested foot limbs are unsupported");
}
template <class S> bool unit_scales(const SampledMotionT<S> &m) {
  return std::all_of(m.local.begin(), m.local.end(),
                     [](const auto &t) { return t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)); });
}
template <class S>
IKTermT<S> root_shift_bound(int root, const Vec3<S> &origin, double maximum, double tolerance) {
  IKTermT<S> term;
  term.name = "root shift bound";
  term.unit = "metres";
  term.rows = 1;
  term.tolerance = tolerance;
  term.evaluate = [=](const PoseT<S> &pose, const std::vector<int> &joints) {
    IKTermEvaluationT<S> e;
    e.residual.resize(1);
    e.residual[0] = std::max(S(0), (pose.local[root].translation - origin).norm() - S(maximum));
    e.jacobian = Matrix<S>::Zero(1, 3 * joints.size());
    return e;
  };
  term.translation_jacobian = [=](const PoseT<S> &pose, const std::vector<int> &joints) {
    Matrix<S> j = Matrix<S>::Zero(1, 3 * joints.size());
    const Vec3<S> delta = pose.local[root].translation - origin;
    if (delta.norm() > S(maximum) && delta.norm() > 0)
      for (std::size_t k = 0; k < joints.size(); ++k)
        if (joints[k] == root)
          j.template block<1, 3>(0, 3 * k) = delta.normalized().transpose();
    return j;
  };
  return term;
}
template <class S>
FootskateResultT<S>
affine_cleanup(const SampledMotionT<S> &motion, const std::vector<FootLimbT<S>> &limbs,
               const std::vector<FootPlantT<S>> &plants,
               const std::vector<std::vector<int>> &active, const FootskateOptions &options) {
  auto settings = options.temporal;
  {
    std::set<std::size_t> fixed;
    for (auto f : settings.fixed_frames)
      if (f >= motion.frames() || !fixed.insert(f).second)
        throw std::invalid_argument("Invalid or repeated fixed foot-cleanup frame");
  }
  if (!settings.solver.variables) {
    PoseVariables variables;
    variables.translations = {options.root};
    for (const auto &limb : limbs)
      variables.rotations.insert(variables.rotations.end(), limb.chain.begin(), limb.chain.end());
    settings.solver.variables = variables;
  }
  for (int joint : settings.solver.variables->translations)
    if (joint != options.root)
      throw std::invalid_argument("Foot cleanup preserves local bone offsets");
  settings.solver.position_tolerance = options.position_tolerance;
  settings.solver.limits.insert(settings.solver.limits.end(), options.limits.begin(),
                                options.limits.end());
  FrameConstraintsT<S> frames(motion.frames());
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const double time = motion.start + f * motion.interval;
    IKPriorityT<S> bounds, contacts, floor;
    bounds.custom_terms.push_back(
        root_shift_bound(options.root, motion.frame(f)[options.root].translation,
                         options.max_root_shift, options.position_tolerance));
    frames[f].push_back(std::move(bounds));
    bool adjustable = options.ground_height.has_value() || !options.limits.empty();
    for (const auto &plant : plants)
      adjustable |= time >= plant.begin - options.blend_duration &&
                    time <= plant.end + options.blend_duration;
    if (!adjustable)
      settings.fixed_frames.push_back(f);
    for (std::size_t l = 0; l < limbs.size(); ++l) {
      const auto &limb = limbs[l];
      const auto heel = joint_point<S>(limb.chain[2], limb.heel);
      const auto toe = joint_point<S>(limb.chain[2], limb.toe);
      if (active[f][l] >= 0) {
        const auto &plant = plants[active[f][l]];
        if (plant.heel)
          contacts.point_targets.push_back({heel, *plant.heel, S(1)});
        if (plant.toe)
          contacts.point_targets.push_back({toe, *plant.toe, S(1)});
        if (plant.orientation) {
          IKTargetT<S> target;
          target.joint = limb.chain[2];
          target.orientation = plant.orientation;
          contacts.targets.push_back(target);
        }
      }
      if (options.ground_height) {
        const GeometryT<S> plane = PlaneT<S>{Vec3<S>::UnitY(), S(*options.ground_height)};
        floor.separations.push_back({heel, plane, 0, 1});
        floor.separations.push_back({toe, plane, 0, 1});
      }
    }
    if (!contacts.point_targets.empty() || !contacts.targets.empty())
      frames[f].push_back(std::move(contacts));
    if (!floor.separations.empty())
      frames[f].push_back(std::move(floor));
  }
  std::sort(settings.fixed_frames.begin(), settings.fixed_frames.end());
  settings.fixed_frames.erase(
      std::unique(settings.fixed_frames.begin(), settings.fixed_frames.end()),
      settings.fixed_frames.end());
  FootskateResultT<S> result;
  result.method = FootskateMethod::WholeBody;
  result.motion = motion;
  if (motion.frames() >= 3) {
    const auto refined = refine_whole_body(motion, frames, settings);
    result.motion = refined.motion;
    result.satisfied = refined.constraints_satisfied;
  } else {
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      if (std::binary_search(settings.fixed_frames.begin(), settings.fixed_frames.end(), f) ||
          settings.pin_endpoints) {
        auto validation = settings.solver;
        validation.max_iterations = 0;
        (void)solve_whole_body(sample(motion, motion.start + f * motion.interval), frames[f],
                               validation);
        continue;
      }
      auto solved = solve_whole_body(sample(motion, motion.start + f * motion.interval), frames[f],
                                     settings.solver);
      std::copy(solved.pose.local.begin(), solved.pose.local.end(), result.motion.frame(f).begin());
      for (const auto &level : solved.levels)
        result.satisfied &= level.satisfied;
    }
  }
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const auto pose = sample(result.motion, motion.start + f * motion.interval);
    FootskateFrameReportT<S> report;
    report.frame = f;
    report.root_shift =
        pose.local[options.root].translation - motion.frame(f)[options.root].translation;
    report.satisfied =
        report.root_shift.norm() <= S(options.max_root_shift + options.position_tolerance);
    const auto projected = enforce_joint_limits(pose, settings.solver.limits);
    for (const auto &limit : settings.solver.limits)
      report.satisfied &= angular_distance(pose.local[limit.joint].rotation,
                                           projected.local[limit.joint].rotation) <=
                          S(settings.solver.orientation_tolerance);
    for (const auto &bound : settings.solver.translation_bounds) {
      const auto translation = pose.local[bound.joint].translation.template cast<double>();
      report.satisfied &=
          (translation.array() >= bound.minimum.array() - options.position_tolerance).all() &&
          (translation.array() <= bound.maximum.array() + options.position_tolerance).all();
    }
    for (std::size_t l = 0; l < limbs.size(); ++l) {
      const auto &limb = limbs[l];
      const int index = active[f][l];
      const Vec3<S> h = skin_point(pose, joint_point<S>(limb.chain[2], limb.heel));
      const Vec3<S> t = skin_point(pose, joint_point<S>(limb.chain[2], limb.toe));
      const S he = index >= 0 && plants[index].heel ? (h - *plants[index].heel).norm() : S(0);
      const S te = index >= 0 && plants[index].toe ? (t - *plants[index].toe).norm() : S(0);
      const S penetration = options.ground_height
                                ? std::max(S(0), S(*options.ground_height) - std::min(h.y(), t.y()))
                                : S(0);
      report.planted.push_back(index >= 0);
      report.heel_error.push_back(he);
      report.toe_error.push_back(te);
      report.stretch.push_back(1);
      report.penetration.push_back(penetration);
      report.satisfied &= he <= S(options.position_tolerance) &&
                          te <= S(options.position_tolerance) &&
                          penetration <= S(options.position_tolerance);
      if (index >= 0 && plants[index].orientation)
        report.satisfied &=
            angular_distance(forward_rotations(pose)[limb.chain[2]], *plants[index].orientation) <=
            S(settings.solver.orientation_tolerance);
    }
    result.satisfied &= report.satisfied;
    result.reports.push_back(std::move(report));
  }
  return result;
}
template <class S> TransformT<S> world(const PoseT<S> &p, int j) {
  const auto g = forward_kinematics(p);
  TransformT<S> t;
  t.translation = g[j].template block<3, 1>(0, 3);
  t.rotation = Quat<S>(g[j].template block<3, 3>(0, 0)).normalized();
  return t;
}
double ease(double x) {
  x = std::clamp(x, 0., 1.);
  return x * x * (3 - 2 * x);
}
} // namespace
template <class S>
std::vector<FootPlantT<S>> footplants(const SampledMotionT<S> &m,
                                      const std::vector<FootLimbT<S>> &limbs,
                                      const ContactTrackT<S> &c, std::optional<double> ground) {
  check_limbs(m, limbs);
  validate(c);
  if (!compatible(*m.skeleton, *c.skeleton) || c.start != m.start || c.end != m.end() ||
      (ground && !std::isfinite(*ground)))
    throw std::invalid_argument("Foot contact track or ground differs from motion");
  std::vector<FootPlantT<S>> out;
  for (const auto &contact : c.contacts) {
    auto it = std::find_if(limbs.begin(), limbs.end(),
                           [&](const auto &l) { return l.chain[2] == contact.joint; });
    if (it == limbs.end())
      throw std::invalid_argument("Contact joint is not a supplied ankle");
    Vec3<S> h = Vec3<S>::Zero(), t = h;
    int count = 0;
    S mean_length = 0;
    for (std::size_t f = 0; f < m.frames(); ++f) {
      double time = m.start + f * m.interval;
      if (time + 1e-10 < contact.begin || time - 1e-10 > contact.end)
        continue;
      const auto pose = sample(m, time);
      const Vec3<S> heel = skin_point(pose, joint_point<S>(contact.joint, it->heel));
      const Vec3<S> toe = skin_point(pose, joint_point<S>(contact.joint, it->toe));
      h += heel;
      t += toe;
      mean_length += (toe - heel).norm();
      ++count;
    }
    if (!count)
      throw std::invalid_argument("Plant interval contains no motion samples");
    h /= S(count);
    t /= S(count);
    Vec3<S> direction = t - h;
    if (ground)
      direction.y() = 0;
    if (direction.norm() < S(1e-6))
      throw std::invalid_argument("Mean foot direction is degenerate");
    const Vec3<S> mid = (h + t) * S(.5),
                  delta = direction.normalized() *
                          (unit_scales(m) ? (it->toe - it->heel).norm() : mean_length / S(count)) *
                          S(.5);
    h = mid - delta;
    t = mid + delta;
    if (ground)
      h.y() = t.y() = S(*ground);
    out.push_back({std::size_t(it - limbs.begin()), contact.begin, contact.end, h, t, {}});
  }
  return out;
}
template <class S>
FootskateResultT<S>
cleanup_footskate(const SampledMotionT<S> &m, const std::vector<FootLimbT<S>> &limbs,
                  const std::vector<FootPlantT<S>> &plants, const FootskateOptions &o) {
  check_limbs(m, limbs);
  const bool unit = unit_scales(m);
  if (o.method != FootskateMethod::Automatic && o.method != FootskateMethod::Analytic &&
      o.method != FootskateMethod::WholeBody)
    throw std::invalid_argument("Unknown foot cleanup method");
  const auto method = o.method == FootskateMethod::Automatic
                          ? (unit ? FootskateMethod::Analytic : FootskateMethod::WholeBody)
                          : o.method;
  if (!unit && method == FootskateMethod::Analytic)
    throw std::invalid_argument(
        "Analytic foot cleanup requires unit scales; select WholeBody or Automatic");
  if (o.root < 0 || o.root >= int(m.skeleton->size()) || m.skeleton->joints()[o.root].parent >= 0 ||
      o.root_projection_iterations < 1 || o.root_filter_radius < 0 ||
      o.root_filter_radius > 1000000 || !std::isfinite(o.blend_duration) || o.blend_duration < 0 ||
      !std::isfinite(o.max_root_shift) || o.max_root_shift < 0 || !std::isfinite(o.max_stretch) ||
      o.max_stretch < 1 || !std::isfinite(o.position_tolerance) || o.position_tolerance <= 0 ||
      (o.ground_height && !std::isfinite(*o.ground_height)))
    throw std::invalid_argument("Invalid foot cleanup options");
  for (const auto &j : m.skeleton->joints())
    if (j.parent < 0 && &j != &m.skeleton->joints()[o.root])
      throw std::invalid_argument("Foot cleanup requires one root");
  std::set<int> leg_joints;
  for (const auto &l : limbs) {
    for (int j : l.chain)
      leg_joints.insert(j);
    if (l.chain[0] == o.root)
      throw std::invalid_argument("Limb hip must be below root");
  }
  for (const auto &limit : o.limits)
    if (!leg_joints.count(limit.joint))
      throw std::invalid_argument("Foot limits must belong to supplied limbs");
  (void)enforce_joint_limits(sample(m, m.start), o.limits);
  const std::size_t n = m.frames(), k = limbs.size();
  std::vector<std::vector<int>> active(n, std::vector<int>(k, -1));
  for (std::size_t i = 0; i < plants.size(); ++i) {
    const auto &p = plants[i];
    if (p.limb >= k || !std::isfinite(p.begin) || !std::isfinite(p.end) || p.begin > p.end ||
        p.begin < m.start || p.end > m.end() + 1e-10 || (!p.heel && !p.toe) ||
        (p.heel && !p.heel->allFinite()) || (p.toe && !p.toe->allFinite()) ||
        (p.orientation && (!p.orientation->coeffs().allFinite() ||
                           std::abs(p.orientation->norm() - S(1)) > S(1e-5))))
      throw std::invalid_argument("Invalid foot plant");
    if (method == FootskateMethod::Analytic && p.heel && p.toe &&
        std::abs((*p.toe - *p.heel).norm() - (limbs[p.limb].toe - limbs[p.limb].heel).norm()) >
            S(o.position_tolerance))
      throw std::invalid_argument("Two sole anchors must match rigid foot length");
    if (method == FootskateMethod::Analytic && p.orientation && p.heel && p.toe &&
        ((*p.orientation * (limbs[p.limb].toe - limbs[p.limb].heel)) - (*p.toe - *p.heel)).norm() >
            S(o.position_tolerance))
      throw std::invalid_argument("Foot orientation is inconsistent with sole anchors");
    int count = 0;
    for (std::size_t f = 0; f < n; ++f) {
      double t = m.start + f * m.interval;
      if (t + 1e-10 < p.begin || t - 1e-10 > p.end)
        continue;
      if (active[f][p.limb] >= 0)
        throw std::invalid_argument("Overlapping plants for one limb");
      active[f][p.limb] = int(i);
      ++count;
    }
    if (!count)
      throw std::invalid_argument("Plant interval contains no samples");
  }
  if (method == FootskateMethod::WholeBody)
    return affine_cleanup(m, limbs, plants, active, o);
  std::vector<PoseT<S>> poses;
  std::vector<std::vector<TransformT<S>>> targets(n, std::vector<TransformT<S>>(k));
  std::vector<Vec3<S>> shift(n, Vec3<S>::Zero());
  std::vector<bool> constrained(n, false);
  for (std::size_t f = 0; f < n; ++f) {
    poses.push_back(sample(m, m.start + f * m.interval));
    poses.back().local.assign(m.frame(f).begin(), m.frame(f).end());
    for (std::size_t l = 0; l < k; ++l) {
      auto &target = targets[f][l];
      target = world(poses.back(), limbs[l].chain[2]);
      int i = active[f][l];
      if (i < 0)
        continue;
      constrained[f] = true;
      const auto &p = plants[i];
      if (p.orientation)
        target.rotation = *p.orientation;
      else if (p.heel && p.toe) {
        Vec3<S> from = target.rotation * (limbs[l].toe - limbs[l].heel), to = *p.toe - *p.heel;
        target.rotation = (Quat<S>::FromTwoVectors(from, to) * target.rotation).normalized();
      }
      target.translation = p.heel ? Vec3<S>(*p.heel - target.rotation * limbs[l].heel)
                                  : Vec3<S>(*p.toe - target.rotation * limbs[l].toe);
    }
    for (int iter = 0; iter < o.root_projection_iterations; ++iter) {
      auto previous = shift[f];
      for (std::size_t l = 0; l < k; ++l)
        if (active[f][l] >= 0) {
          const auto &chain = limbs[l].chain;
          auto hip = world(poses.back(), chain[0]).translation;
          S reach = poses.back().local[chain[1]].translation.norm() +
                    poses.back().local[chain[2]].translation.norm();
          Vec3<S> d = hip + shift[f] - targets[f][l].translation;
          if (d.norm() > reach)
            shift[f] -= d * (S(1) - reach / d.norm());
        }
      if (shift[f].norm() > S(o.max_root_shift))
        shift[f] *= S(o.max_root_shift) / shift[f].norm();
      if ((previous - shift[f]).norm() < S(1e-7))
        break;
    }
  }
  // Filter only within each contiguous constrained block; blend its ends afterward.
  auto raw_shift = shift;
  for (std::size_t f = 0; f < n; ++f)
    if (constrained[f]) {
      Vec3<S> sum = raw_shift[f];
      S weight = 1;
      for (int direction : {-1, 1})
        for (int d = 1; d <= o.root_filter_radius; ++d) {
          int at = int(f) + direction * d;
          if (at < 0 || at >= int(n) || !constrained[at])
            break;
          S w = S(o.root_filter_radius + 1 - d) / S(o.root_filter_radius + 1);
          sum += w * raw_shift[at];
          weight += w;
        }
      shift[f] = sum / weight;
    }
  std::vector<PoseT<S>> solved = poses;
  auto solve_limb = [&](PoseT<S> &p, std::size_t l, const TransformT<S> &target,
                        const PoseT<S> &baseline, const PoseT<S> *previous = nullptr) {
    const auto &chain = limbs[l].chain;
    auto g = forward_kinematics(p);
    Vec3<S> hip = g[chain[0]].template block<3, 1>(0, 3),
            knee = g[chain[1]].template block<3, 1>(0, 3);
    if (previous) {
      const auto old = forward_kinematics(*previous);
      knee =
          hip + old[chain[1]].template block<3, 1>(0, 3) - old[chain[0]].template block<3, 1>(0, 3);
    }
    S length =
        baseline.local[chain[1]].translation.norm() + baseline.local[chain[2]].translation.norm();
    S current = p.local[chain[1]].translation.norm() / baseline.local[chain[1]].translation.norm();
    S scale = std::clamp(std::max(current, (target.translation - hip).norm() / length), S(1),
                         S(o.max_stretch));
    p.local[chain[1]].translation = baseline.local[chain[1]].translation * scale;
    p.local[chain[2]].translation = baseline.local[chain[2]].translation * scale;
    IKOptions ik;
    ik.method = IKMethod::TwoBone;
    ik.chain = {chain[0], chain[1], chain[2]};
    ik.position_tolerance = o.position_tolerance;
    ik.pole_target = knee.template cast<double>();
    for (const auto &limit : o.limits)
      if (std::find(chain.begin(), chain.end(), limit.joint) != chain.end())
        ik.limits.push_back(limit);
    IKTargetT<S> goal;
    goal.joint = chain[2];
    goal.position = target.translation;
    goal.orientation = target.rotation;
    p = solve_ik(p, std::vector<IKTargetT<S>>{goal}, ik).pose;
  };
  for (std::size_t f = 0; f < n; ++f) {
    solved[f].local[o.root].translation += shift[f];
    for (std::size_t l = 0; l < k; ++l)
      if (active[f][l] >= 0)
        solve_limb(solved[f], l, targets[f][l], poses[f],
                   f && active[f - 1][l] == active[f][l] ? &solved[f - 1] : nullptr);
  }
  // Interpolate correction fields from nearest active samples on either side.
  auto neighbors = [&](std::size_t f, const auto &is_active) {
    std::array<int, 2> found{-1, -1};
    for (int side = 0; side < 2; ++side)
      for (int at = int(f) + (side ? 1 : -1); at >= 0 && at < int(n); at += (side ? 1 : -1)) {
        if (std::abs(at - int(f)) * m.interval > o.blend_duration)
          break;
        if (is_active(std::size_t(at))) {
          found[side] = at;
          break;
        }
      }
    return found;
  };
  FootskateResultT<S> result;
  result.motion = m;
  for (std::size_t f = 0; f < n; ++f) {
    auto p = solved[f];
    if (!constrained[f]) {
      const auto nb = neighbors(f, [&](std::size_t a) { return constrained[a]; });
      Vec3<S> delta = Vec3<S>::Zero();
      S norm = 0;
      for (int a : nb)
        if (a >= 0) {
          S w = S(ease(1 - std::abs(a - int(f)) * m.interval / o.blend_duration));
          delta += w * shift[a];
          norm += w;
        }
      if (norm > S(1))
        delta /= norm;
      p.local[o.root].translation += delta;
    }
    for (std::size_t l = 0; l < k; ++l)
      if (active[f][l] < 0) {
        const auto nb = neighbors(f, [&](std::size_t a) { return active[a][l] >= 0; });
        for (int j : limbs[l].chain) {
          Vec3<S> offset = Vec3<S>::Zero();
          Quat<S> correction = Quat<S>::Identity();
          S norm = 0;
          for (int a : nb)
            if (a >= 0) {
              S w = S(ease(1 - std::abs(a - int(f)) * m.interval / o.blend_duration));
              if (w <= 0)
                continue;
              Quat<S> q = (poses[a].local[j].rotation.conjugate() * solved[a].local[j].rotation)
                              .normalized();
              if (norm == 0)
                correction = q;
              else
                correction = correction.slerp(w / (norm + w), q).normalized();
              offset += w * (solved[a].local[j].translation - poses[a].local[j].translation);
              norm += w;
            }
          if (norm > 0) {
            p.local[j].rotation =
                (p.local[j].rotation * Quat<S>::Identity().slerp(std::min(S(1), norm), correction))
                    .normalized();
            p.local[j].translation += offset / std::max(S(1), norm);
          }
        }
      }
    // Include stance boundaries in the same continuity rule as interior samples.
    // The first pass supplies look-ahead blend fields; this pass has the actual
    // preceding output, including its swing-floor correction.
    if (f) {
      const auto previous = sample(result.motion, m.start + (f - 1) * m.interval);
      for (std::size_t l = 0; l < k; ++l)
        if (active[f][l] >= 0)
          solve_limb(p, l, targets[f][l], poses[f], &previous);
    }
    p = enforce_joint_limits(p, o.limits);
    if (o.ground_height)
      for (std::size_t l = 0; l < k; ++l)
        if (active[f][l] < 0) {
          auto t = world(p, limbs[l].chain[2]);
          S low = std::min((t.translation + t.rotation * limbs[l].heel).y(),
                           (t.translation + t.rotation * limbs[l].toe).y());
          if (low < S(*o.ground_height)) {
            t.translation.y() += S(*o.ground_height) - low;
            const auto previous =
                f ? sample(result.motion, m.start + (f - 1) * m.interval) : poses[f];
            solve_limb(p, l, t, poses[f], f ? &previous : nullptr);
          }
        }
    // Future blend windows must use the delivered contact pose, including its
    // transported knee direction, rather than the preliminary look-ahead solve.
    solved[f] = p;
    FootskateFrameReportT<S> report;
    report.frame = f;
    report.root_shift = p.local[o.root].translation - m.frame(f)[o.root].translation;
    for (std::size_t l = 0; l < k; ++l) {
      auto t = world(p, limbs[l].chain[2]);
      Vec3<S> h = t.translation + t.rotation * limbs[l].heel,
              toe = t.translation + t.rotation * limbs[l].toe;
      const int i = active[f][l];
      S he = i >= 0 && plants[i].heel ? (h - *plants[i].heel).norm() : S(0),
        te = i >= 0 && plants[i].toe ? (toe - *plants[i].toe).norm() : S(0);
      S pen =
          o.ground_height ? std::max(S(0), S(*o.ground_height) - std::min(h.y(), toe.y())) : S(0);
      report.planted.push_back(i >= 0);
      report.heel_error.push_back(he);
      report.toe_error.push_back(te);
      report.penetration.push_back(pen);
      int j = limbs[l].chain[1];
      report.stretch.push_back(p.local[j].translation.norm() / m.frame(f)[j].translation.norm());
      report.satisfied = report.satisfied && he <= S(o.position_tolerance) &&
                         te <= S(o.position_tolerance) && pen <= S(o.position_tolerance);
    }
    result.satisfied = result.satisfied && report.satisfied;
    result.reports.push_back(report);
    std::copy(p.local.begin(), p.local.end(), result.motion.local.begin() + f * m.skeleton->size());
  }
  validate(result.motion);
  return result;
}
#define INSTANTIATE(S)                                                                             \
  template std::vector<FootPlantT<S>> footplants(const SampledMotionT<S> &,                        \
                                                 const std::vector<FootLimbT<S>> &,                \
                                                 const ContactTrackT<S> &, std::optional<double>); \
  template FootskateResultT<S> cleanup_footskate(                                                  \
      const SampledMotionT<S> &, const std::vector<FootLimbT<S>> &,                                \
      const std::vector<FootPlantT<S>> &, const FootskateOptions &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
