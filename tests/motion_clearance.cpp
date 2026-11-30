// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
#include <random>
using namespace anima;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class S> SampledMotionT<S> arc() {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "tip";
  joints[1].parent = 0;
  joints[1].rest.translation = {0, -1, 0};
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  m.start = 2;
  m.interval = 1;
  for (double angle : {-.7, .7}) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation = {0, S(.9), 0};
    p.local[0].rotation = rotation_exp<S>({0, 0, S(angle)});
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  return m;
}
template <class S> void checks() {
  auto m = arc<S>();
  std::vector<PointSeparationT<S>> constraints{{joint_point<S>(1), PlaneT<S>{}, 0, 1}};
  require(skin_point(sample(m, 2.), constraints[0].point).y() > 0 &&
              skin_point(sample(m, 3.), constraints[0].point).y() > 0,
          "Arc endpoints are not clear");
  auto r = motion_clearance(m, constraints);
  require(r.has_violation() && !r.clear() && r.intervals[0].witness_time,
          "Interframe floor violation missed");
  require(r.intervals[0].witness_gap < S(-.09), "Wrong floor witness");
  for (std::size_t f = 0; f < m.frames(); ++f)
    m.frame(f)[0].translation.y() += S(.3);
  require(motion_clearance(m, constraints).clear(), "Clear arc not certified");
  MotionClearanceOptions budget;
  budget.max_queries = 2;
  m = arc<S>();
  r = motion_clearance(m, constraints, budget);
  require(!r.clear() && !r.has_violation() && r.intervals[0].state == ClearanceState::Unresolved,
          "Budget exhaustion incorrectly classified");
  constraints[0].weight = 0;
  require(motion_clearance(m, constraints).clear(), "Disabled clearance was enforced");
  constraints[0].weight = 1;
  // Translation crosses a small off-midpoint sphere/capsule. No stored sample
  // or global midpoint hits it, so adaptive subdivision must find the witness.
  for (auto &x : m.local) {
    x.rotation = Quat<S>::Identity();
    x.translation.setZero();
  }
  m.local[0].translation.x() = -1;
  m.local[2].translation.x() = 1;
  for (bool capsule : {false, true}) {
    constraints[0].obstacle = SphereT<S>{{S(.31), 0, 0}, S(.03)};
    if (capsule)
      constraints[0].obstacle = CapsuleT<S>{{S(.31), 0, S(-.2)}, {S(.31), 0, S(.2)}, S(.03)};
    r = motion_clearance(m, constraints);
    require(r.has_violation(), "Off-midpoint obstacle violation missed");
    m.local[0].translation.y() = m.local[2].translation.y() = S(.1);
    require(motion_clearance(m, constraints).clear(), "Clear obstacle path unresolved");
    m.local[0].translation.y() = m.local[2].translation.y() = 0;
  }
  // Random affine hierarchies: every certified interval must also pass a dense
  // independent sample check. Include signed scale, varying scale, and skin sums.
  std::mt19937 rng(374);
  std::uniform_real_distribution<double> random(-1., 1.);
  std::vector<JointT<S>> joints(5);
  for (int j = 0; j < 5; ++j) {
    joints[j].name = std::to_string(j);
    joints[j].parent = j - 1;
  }
  m.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  m.local.resize(10);
  constraints[0].point.influences = {{3, {S(.2), 0, 0}, S(.4)}, {4, {0, S(.3), S(.2)}, S(.6)}};
  for (int trial = 0; trial < 30; ++trial) {
    for (auto &x : m.local) {
      x.rotation = rotation_exp<S>({S(random(rng)), S(random(rng)), S(random(rng))});
      for (int k = 0; k < 3; ++k) {
        x.scale[k] = S(1.8 * random(rng));
        x.translation[k] = S(random(rng));
      }
    }
    constraints[0].obstacle = PlaneT<S>{Vec3<S>::UnitY(), S(-2.5 + trial * .15)};
    r = motion_clearance(m, constraints);
    if (r.clear())
      for (int i = 0; i <= 1000; ++i)
        require(surface_query(constraints[0].obstacle,
                              skin_point(sample(m, 2. + i / 1000.), constraints[0].point))
                        .distance >= S(-1e-5),
                "Affine interval was falsely certified clear");
  }
}
template <class S> void refinement() {
  auto m = arc<S>();
  const auto first = sample(m, m.start), last = sample(m, m.end());
  m.local.clear();
  for (int f = 0; f < 5; ++f) {
    const auto &p = f < 2 ? first : last;
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"reach", 2.2, 3.1}};
  m.morph_weights[0].resize(5, 1);
  for (int f = 0; f < 5; ++f)
    m.morph_weights[0](f, 0) = S(.1 * f);
  TransitionConstraintsT<S> constraints;
  constraints.clearances = {{joint_point<S>(1), PlaneT<S>{}, 0, 1}};
  std::size_t callbacks = 0;
  constraints.at_time = [&](double) {
    ++callbacks;
    return std::vector<IKPriorityT<S>>{};
  };
  TransitionRefinementOptions options;
  options.preserve_root_motion = false;
  options.boundary_frames = 1;
  options.temporal.solver.variables = PoseVariables{{}, {0}};
  options.temporal.world_acceleration_weight = 0;
  options.max_refinements = 0;
  auto r = refine_transition(m, constraints, options);
  require(r.trajectory.constraints_satisfied && r.clearance.has_violation(),
          "Sample constraints confused with interval clearance");
  options.max_refinements = 8;
  r = refine_transition(m, constraints, options);
  require(r.intervals_checked && r.clearance.clear() && r.refinements > 0,
          "Interframe transition refinement did not clear the floor");
  require(r.trajectory.constraints_satisfied && callbacks > m.frames(),
          "Inserted sample constraints not evaluated");
  require(r.trajectory.motion.events.size() == 1 && r.trajectory.motion.events[0].begin == 2.2 &&
              r.trajectory.motion.end() == m.end(),
          "Refinement changed the timeline");
  for (int f = 0; f < 5; ++f) {
    const auto index = std::size_t(std::llround(f * m.interval / r.trajectory.motion.interval));
    require(r.trajectory.motion.morph_weights.at(0)(index, 0) == m.morph_weights.at(0)(f, 0),
            "Refinement changed original morph samples");
  }
  for (int f = 0; f <= 1000; ++f)
    require(skin_point(sample(r.trajectory.motion, m.start + m.duration() * f / 1000.),
                       constraints.clearances[0].point)
                    .y() >= S(-options.clearance.tolerance),
            "Refined transition crosses the floor");
  // A collision inside an originally pinned boundary interval still needs an
  // adjustable inserted sample. Pin the original samples, not that whole span.
  auto boundary = m;
  std::copy(last.local.begin(), last.local.end(), boundary.frame(1).begin());
  options.boundary_frames = 2;
  const auto b = refine_transition(boundary, constraints, options);
  require(b.trajectory.constraints_satisfied && b.clearance.clear() && b.refinements > 0,
          "Pinned boundary samples prevented interframe clearance correction");
  for (const auto f : {0, 1, 3, 4}) {
    const auto index = std::size_t(std::llround(f * boundary.interval / b.trajectory.motion.interval));
    for (std::size_t j = 0; j < boundary.skeleton->size(); ++j) {
      const auto &before = boundary.frame(f)[j];
      const auto &after = b.trajectory.motion.frame(index)[j];
      require(before.translation == after.translation && before.scale == after.scale &&
                  before.rotation.coeffs() == after.rotation.coeffs(),
              "Refinement moved an original fixed boundary pose");
    }
  }
  options.check_intervals = false;
  r = refine_transition(m, constraints, options);
  require(!r.intervals_checked && r.refinements == 0,
          "Disabled interval check reported as performed");
}
} // namespace
int main() {
  try {
    checks<float>();
    checks<double>();
    refinement<float>();
    refinement<double>();
    std::cout << "Interframe clearance checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
