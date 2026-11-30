// SPDX-License-Identifier: MPL-2.0
#include <anima/gait.h>
#include <anima/kinematics.h>
#include <set>
#include <cmath>
#include <limits>

namespace anima {
GaitPattern quadruped_gait(QuadrupedGait gait) {
  switch (gait) {
  case QuadrupedGait::Walk: return {{.75, .25, .5, 0}, {.65, .65, .65, .65}};
  case QuadrupedGait::Trot: return {{0, .5, .5, 0}, {.42, .42, .42, .42}};
  case QuadrupedGait::Gallop: return {{.42, .58, 0, .16}, {.24, .24, .24, .24}};
  }
  throw std::invalid_argument("Unknown quadruped gait");
}
GaitPattern biped_gait(BipedGait gait) {
  switch (gait) {
  case BipedGait::Walk: return {{0, .5}, {.65, .65}};
  case BipedGait::Run: return {{0, .5}, {.36, .36}};
  }
  throw std::invalid_argument("Unknown biped gait");
}
namespace {
double wrap(double x) { return x - std::floor(x); }
void check(const GaitPattern &p, std::size_t n, const GaitOptions &o) {
  if (!n || p.touchdown.size() != n || p.duty_factor.size() != n)
    throw std::invalid_argument("Gait pattern must match selected feet");
  if (!std::isfinite(o.period) || o.period <= 0 || !std::isfinite(o.speed) || o.speed < 0 ||
      !std::isfinite(o.foot_lift) || o.foot_lift < 0 || !std::isfinite(o.phase) ||
      !std::isfinite(o.body_bounce) || o.body_bounce < 0 ||
      !std::isfinite(o.speed * o.period))
    throw std::invalid_argument("Invalid gait timing or distance");
  for (std::size_t i = 0; i < n; ++i)
    if (!std::isfinite(p.touchdown[i]) || !std::isfinite(p.duty_factor[i]) ||
        p.duty_factor[i] <= 0 || p.duty_factor[i] >= 1)
      throw std::invalid_argument("Invalid touchdown or stance fraction");
}
}
template <class S>
GaitRigT<S> setup_gait(const PoseT<S> &pose, const std::vector<int> &feet,
                       const std::vector<LimbSetupHintsT<S>> &hints, int root,
                       const Vec3<S> &forward, const Vec3<S> &up) {
  validate(pose);
  if (root < 0 || std::size_t(root) >= pose.local.size() ||
      pose.skeleton->joints()[root].parent >= 0 || feet.empty() ||
      (!hints.empty() && hints.size() != feet.size()) || !forward.allFinite() ||
      !up.allFinite() || forward.norm() < S(1e-6) || up.norm() < S(1e-6) ||
      std::abs(forward.normalized().dot(up.normalized())) > S(1e-5))
    throw std::invalid_argument("Gait needs a root, feet, and orthogonal forward/up directions");
  GaitRigT<S> rig;
  rig.calibration = pose; rig.root = root;
  rig.forward = forward.normalized(); rig.up = up.normalized();
  std::set<int> used;
  for (std::size_t i = 0; i < feet.size(); ++i) {
    auto limb = setup_limb(pose, feet[i], hints.empty() ? LimbSetupHintsT<S>{} : hints[i]);
    if (!limb.pole) throw std::invalid_argument("Gait calibration needs a bend plane for every leg");
    int ancestor = limb.chain[0];
    while (ancestor >= 0 && ancestor != root) ancestor = pose.skeleton->joints()[ancestor].parent;
    if (ancestor != root || limb.chain[0] == root)
      throw std::invalid_argument("Every gait leg must be below the selected root");
    for (int joint : limb.chain)
      if (!used.insert(joint).second) throw std::invalid_argument("Gait leg chains must be disjoint");
    rig.limbs.push_back(limb);
  }
  return rig;
}
template <class S>
GaitSampleT<S> sample_gait(const GaitRigT<S> &rig, const GaitPattern &pattern,
                           double time, const GaitOptions &o) {
  check(pattern, rig.limbs.size(), o);
  if (!std::isfinite(time) || time < 0 || !std::isfinite(time / o.period) ||
      time / o.period > 1e12 || !std::isfinite(time * o.speed))
    throw std::invalid_argument("Invalid gait time");
  // Revalidate editable rig fields and capture poles without guessing anatomy.
  std::vector<int> feet; std::vector<LimbSetupHintsT<S>> hints;
  for (const auto &limb : rig.limbs) {
    feet.push_back(limb.chain[2]);
    LimbSetupHintsT<S> hint; hint.chain = limb.chain; hint.pole = limb.pole; hints.push_back(hint);
  }
  auto valid = setup_gait(rig.calibration, feet, hints, rig.root, rig.forward, rig.up);
  auto world = forward_kinematics(rig.calibration);
  GaitSampleT<S> result; result.pose = rig.calibration;
  const double phase = wrap(o.phase), cycles = time / o.period + phase;
  const double pi = std::acos(-1.);
  const Vec3<S> displacement = valid.forward * S(o.speed * time) +
      valid.up * S(o.body_bounce * std::pow(std::sin(2 * pi * wrap(cycles)), 2));
  result.pose.local[rig.root].translation += displacement;
  for (std::size_t i = 0; i < valid.limbs.size(); ++i) {
    double offset = wrap(pattern.touchdown[i]);
    double cycle = std::floor(cycles - offset), local = cycles - offset - cycle;
    double duty = pattern.duty_factor[i], step = cycle + offset - phase + duty / 2;
    double lift = 0;
    bool stance = local < duty;
    if (!stance) {
      double u = (local - duty) / (1 - duty);
      step += u * u * u * (10 + u * (-15 + 6 * u));
      lift = o.foot_lift * std::pow(std::sin(pi * u), 2);
    }
    const auto &limb = valid.limbs[i]; const int foot = limb.chain[2];
    Vec3<S> target = world[foot].template block<3, 1>(0, 3) +
        valid.forward * S(o.speed * o.period * step) + valid.up * S(lift);
    IKTargetT<S> ik; ik.joint = foot; ik.position = target;
    ik.orientation = Quat<S>(world[foot].template block<3, 3>(0, 0));
    auto options = two_bone_options(limb);
    options.pole_target = (*limb.pole + displacement).template cast<double>();
    options.position_tolerance = std::is_same<S, float>::value ? 1e-5 : 1e-8;
    options.orientation_tolerance = options.position_tolerance;
    auto solved = solve_ik(result.pose, {ik}, options);
    result.pose = std::move(solved.pose);
    result.reached = result.reached && solved.status == SolverStatus::Converged;
    result.residuals.push_back(solved.position_residuals[0]);
    result.foot_targets.push_back(target); result.phases.push_back(local);
    result.stance.push_back(stance);
  }
  return result;
}
template <class S>
SampledMotionT<S> generate_gait(const GaitRigT<S> &rig, const GaitPattern &pattern,
                                double duration, double fps, const GaitOptions &o) {
  check(pattern, rig.limbs.size(), o);
  if (!std::isfinite(duration) || duration <= 0 || !std::isfinite(fps) || fps <= 0 ||
      !std::isfinite(duration * fps) || duration * fps > 10000000 ||
      duration * fps < 1 || duration / o.period > 1000000)
    throw std::invalid_argument("Invalid gait duration or sampling rate");
  SampledMotionT<S> motion; motion.skeleton = rig.calibration.skeleton;
  motion.interval = 1 / fps; motion.name = "Procedural gait";
  for (std::size_t f = 0; f <= std::size_t(std::floor(duration * fps)); ++f) {
    auto result = sample_gait(rig, pattern, f / fps, o);
    if (!result.reached) throw std::runtime_error("Gait foot target exceeds reach; reduce speed, period, lift, or bounce");
    motion.local.insert(motion.local.end(), result.pose.local.begin(), result.pose.local.end());
  }
  for (std::size_t i = 0; i < rig.limbs.size(); ++i) {
    const double offset = wrap(pattern.touchdown[i]) - wrap(o.phase);
    for (int cycle = -2; cycle <= int(std::ceil(motion.end() / o.period)) + 1; ++cycle) {
      double begin = (cycle + offset) * o.period;
      double end = begin + pattern.duty_factor[i] * o.period;
      begin = std::max(0., begin); end = std::min(motion.end(), end);
      if (end > begin) motion.events.push_back({rig.calibration.skeleton->joints()[rig.limbs[i].chain[2]].name + " stance", begin, end});
    }
  }
  validate(motion); return motion;
}
#define ANIMA_GAIT(S) \
  template GaitRigT<S> setup_gait(const PoseT<S>&, const std::vector<int>&, const std::vector<LimbSetupHintsT<S>>&, int, const Vec3<S>&, const Vec3<S>&); \
  template GaitSampleT<S> sample_gait(const GaitRigT<S>&, const GaitPattern&, double, const GaitOptions&); \
  template SampledMotionT<S> generate_gait(const GaitRigT<S>&, const GaitPattern&, double, double, const GaitOptions&);
ANIMA_GAIT(float)
ANIMA_GAIT(double)
#undef ANIMA_GAIT
} // namespace anima
