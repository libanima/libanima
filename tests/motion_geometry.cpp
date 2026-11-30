// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void check(bool x, const char *message) {
  if (!x)
    throw std::runtime_error(message);
}
template <class S> CharacterT<S> box(Vec3<S> center, Vec3<S> half) {
  CharacterT<S> c;
  JointT<S> root;
  root.name = "root";
  c.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root});
  SkinnedMeshT<S> m;
  m.mesh_node = 0;
  m.name = "box";
  m.positions.resize(8, 3);
  m.positions << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1;
  m.positions = (m.positions * half.asDiagonal()).rowwise() + center.transpose();
  m.triangles.resize(12, 3);
  m.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0,
      5, 4, 3, 7, 6, 3, 6, 2;
  c.meshes = {m};
  return c;
}
template <class S>
SampledMotionT<S> clip(const CharacterT<S> &c, Vec3<S> a, Vec3<S> b, int frames = 3) {
  SampledMotionT<S> m;
  m.skeleton = c.skeleton;
  m.interval = .5;
  for (int f = 0; f < frames; ++f) {
    auto p = rest_pose(c.skeleton);
    p.local[0].translation = a + (b - a) * S(double(f) / (frames - 1));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  return m;
}
template <class S> void run() {
  using V = Vec3<S>;
  auto actor = box<S>(V::Zero(), V::Constant(S(.08)));
  auto obstacle = box<S>(V::Zero(), V(S(.025), S(.6), S(.5)));
  auto moving = clip<S>(actor, V(-1, 0, 0), V(1, 0, 0), 2);
  moving.events = {{"event", 0, .5}};
  moving.name = "input";
  auto stationary = clip<S>(obstacle, V::Zero(), V::Zero(), 2);
  auto actor_library = actor;
  auto action = to_clip(moving);
  action.name = "move";
  action.events = {{"cue", moving.start, moving.start}};
  actor_library.clips.push_back(action);
  auto library = assemble_motion_library<S>({obstacle, actor_library}, {stationary, moving},
                                            {"prop", "actor"});
  const auto &saved_action = library.character.clips.back();
  check(saved_action.name == "actor::move" && saved_action.events[0].name == "actor::cue" &&
            sample(saved_action, action.end)
                .local[library.parts[1].joint(0)]
                .matrix()
                .isApprox(sample(action, action.end).local[0].matrix()),
        "Assembly lost keyed motion library");
  auto assembled =
      assemble_motions<S>({actor, obstacle}, {moving, stationary}, {"actor", "obstacle"});
  auto extracted = extract_motion(assembled, 0, assembled.motion);
  check(extracted.skeleton == moving.skeleton && extracted.events[0].name == "event" &&
            extracted.name == "input" &&
            extracted.local[1].translation == moving.local[1].translation,
        "Assembly round trip");
  MotionGeometryPair pair{{0}, {1}, false};
  auto report = motion_collisions(assembled.character, assembled.motion, {pair});
  check(report.has_collision() && !report.clear(), "Between-frame thin obstacle missed");
  check(report.intervals[0].witness_time && *report.intervals[0].witness_time > 0 &&
            *report.intervals[0].witness_time < .5,
        "Interior collision witness");
  // Independently known AABB separation throughout two moving trajectories.
  for (auto &t : assembled.motion.local)
    t.translation.y() += S(2);
  assembled.motion.frame(0)[1].translation.y() = S(-1);
  assembled.motion.frame(1)[1].translation.y() = S(1);
  report = motion_collisions(assembled.character, assembled.motion, {pair});
  check(report.clear(), "Separated moving bodies not certified");
  MotionCollisionOptions limited;
  limited.max_queries = 1;
  report = motion_collisions(assembled.character, assembled.motion, {pair}, limited);
  check(!report.clear() && !report.has_collision(), "Budget exhaustion must remain unresolved");
  // Rotating offset geometry crosses an obstacle while the endpoints remain clear.
  actor = box<S>(V(1, 0, 0), V::Constant(S(.08)));
  obstacle = box<S>(V::Zero(), V::Constant(S(.1)));
  moving = clip<S>(actor, V::Zero(), V::Zero(), 2);
  moving.frame(0)[0].rotation = rotation_exp<S>(V(0, 0, S(-1)));
  moving.frame(1)[0].rotation = rotation_exp<S>(V(0, 0, S(1)));
  stationary = clip<S>(obstacle, V(1, 0, 0), V(1, 0, 0), 2);
  assembled = assemble_motions<S>({actor, obstacle}, {moving, stationary});
  check(motion_collisions(assembled.character, assembled.motion, {pair}).has_collision(),
        "Rotational sweep missed");
  // Morphing through a surface must contribute to the displacement bound.
  actor = box<S>(V::Zero(), V::Constant(S(.08)));
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(8, 3);
  morph.positions.col(0).setConstant(S(2));
  actor.meshes[0].morph_targets = {morph};
  actor.meshes[0].morph_defaults = {0};
  moving = clip<S>(actor, V(-1, 0, 0), V(-1, 0, 0), 2);
  moving.morph_weights[0] = Matrix<S>(2, 1);
  moving.morph_weights[0] << 0, 1;
  stationary = clip<S>(obstacle, V::Zero(), V::Zero(), 2);
  assembled = assemble_motions<S>({actor, obstacle}, {moving, stationary});
  check(motion_collisions(assembled.character, assembled.motion, {pair}).has_collision(),
        "Morph sweep missed");
  extracted = extract_motion(assembled, 0, assembled.motion);
  check(extracted.morph_weights[0].isApprox(moving.morph_weights[0]),
        "Morph channels not retained");
  // Full containment must be detected even without crossing triangle boundaries.
  actor = box<S>(V::Zero(), V::Constant(S(.08)));
  obstacle = box<S>(V::Zero(), V::Ones());
  assembled = assemble_motions<S>({actor, obstacle}, {clip<S>(actor, V::Zero(), V::Zero()),
                                                      clip<S>(obstacle, V::Zero(), V::Zero())});
  check(motion_collisions(assembled.character, assembled.motion, {pair}).has_collision(),
        "Containment missed");
  // Local sequence repair around a finite obstacle, with fixed start/end poses.
  obstacle = box<S>(V::Zero(), V(S(.12), S(.6), S(.5)));
  moving = clip<S>(actor, V(-1, S(.65), 0), V(1, S(.65), 0), 5);
  stationary = clip<S>(obstacle, V::Zero(), V(S(.05), 0, 0), 5);
  assembled = assemble_motions<S>({actor, obstacle}, {moving, stationary});
  GeometryMotionOptions fix;
  fix.temporal.solver.variables = PoseVariables{{}, {0}};
  fix.temporal.linear_acceleration_weight = .01;
  fix.temporal.max_iterations = 5;
  fix.temporal.derivative_limits = {
      {0, TemporalDerivativeSpace::WorldPosition, 1, 100, 1e-5},
      {0, TemporalDerivativeSpace::WorldPosition, 2, 1000, 1e-5}};
  fix.safety_margin = .03;
  auto corrected = refine_geometry_motion(assembled.character, assembled.motion, {pair},
                                          MotionConstraintScheduleT<S>{}, fix);
  check(corrected.before.has_collision(), "Repair fixture needs a collision");
  check(corrected.collision_free && corrected.constraints_satisfied,
        "Sequence clearance repair failed");
  check(corrected.derivative_limits_satisfied && corrected.derivative_reports.size() == 2,
        "Geometry derivative diagnostics missing");
  double peak_speed = 0, peak_acceleration = 0;
  Vec3<S> previous_velocity = Vec3<S>::Zero();
  for (std::size_t f = 1; f < corrected.motion.frames(); ++f) {
    Vec3<S> velocity = (corrected.motion.frame(f)[0].translation -
                        corrected.motion.frame(f - 1)[0].translation) / S(corrected.motion.interval);
    peak_speed = std::max(peak_speed, double(velocity.norm()));
    if (f > 1)
      peak_acceleration = std::max(peak_acceleration,
          double((velocity - previous_velocity).norm()) / corrected.motion.interval);
    previous_velocity = velocity;
  }
  check(std::abs(corrected.derivative_reports[0].peak - peak_speed) < 1e-4 &&
            std::abs(corrected.derivative_reports[1].peak - peak_acceleration) < 1e-3,
        "Geometry diagnostics do not describe the returned grid");
  check(corrected.motion.frame(0)[0].translation == assembled.motion.frame(0)[0].translation &&
            corrected.motion.frame(corrected.motion.frames() - 1)[0].translation ==
                assembled.motion.frame(4)[0].translation,
        "Pinned sequence endpoints changed");
  for (std::size_t f = 0; f < corrected.motion.frames(); ++f)
    check((corrected.motion.frame(f)[1].translation -
           sample(assembled.motion, corrected.motion.start + f * corrected.motion.interval)
               .local[1]
               .translation)
                  .norm() < S(1e-6),
          "Prescribed moving obstacle changed");
  // A priority that fixes the colliding body must remain fixed and report failure.
  MotionConstraintScheduleT<S> hold = [original = assembled.motion](double time) {
    IKPriorityT<S> level;
    level.targets.push_back({0, sample(original, time).local[0].translation});
    return std::vector<IKPriorityT<S>>{level};
  };
  auto locked = refine_geometry_motion(assembled.character, assembled.motion, {pair}, hold, fix);
  check(!locked.collision_free && locked.constraints_satisfied,
        "Conflicting contact must not be silently relaxed");
  // Two movable bodies retain their relative contact while clearing a third.
  auto carried = moving;
  for (auto &t : carried.local)
    t.translation.x() += S(.3);
  assembled = assemble_motions<S>({actor, actor, obstacle}, {moving, carried, stationary});
  fix.temporal.solver.variables = PoseVariables{{}, {0, 1}};
  MotionConstraintScheduleT<S> grip = [](double) {
    IKPriorityT<S> l;
    l.relationships.push_back({joint_point<S>(0), joint_point<S>(1), V(S(.3), 0, 0), S(1)});
    return std::vector<IKPriorityT<S>>{l};
  };
  auto coupled =
      refine_geometry_motion(assembled.character, assembled.motion,
                             std::vector<MotionGeometryPair>{{{0}, {2}}, {{1}, {2}}}, grip, fix);
  check(coupled.collision_free && coupled.constraints_satisfied,
        "Coupled actor/object sequence failed");
  for (std::size_t f = 0; f < coupled.motion.frames(); ++f)
    check((coupled.motion.frame(f)[1].translation - coupled.motion.frame(f)[0].translation -
           V(S(.3), 0, 0))
                  .norm() < S(2e-4),
          "Coupled contact drifted");
  // Off-midpoint narrow crossing: a single midpoint query cannot certify it.
  actor = box<S>(V::Zero(), V::Constant(S(.01)));
  obstacle = box<S>(V::Zero(), V::Constant(S(.005)));
  moving = clip<S>(actor, V(-1, 0, 0), V(1, 0, 0), 2);
  stationary = clip<S>(obstacle, V(S(.37), 0, 0), V(S(.37), 0, 0), 2);
  assembled = assemble_motions<S>({actor, obstacle}, {moving, stationary});
  MotionCollisionOptions shallow;
  shallow.max_depth = 0;
  auto unresolved = motion_collisions(assembled.character, assembled.motion, {pair}, shallow);
  check(!unresolved.clear() && !unresolved.has_collision(),
        "Unqueried narrow crossing falsely certified");
  auto crossing = motion_collisions(assembled.character, assembled.motion, {pair});
  check(crossing.has_collision(), "Adaptive narrow crossing missed");
  // Signed and changing scales use the affine LBS displacement bound.
  for (std::size_t f=0;f<assembled.motion.frames();++f)
    assembled.motion.frame(f)[0].scale={S(-1.2-.3*f),S(.7),S(1.4)};
  check(motion_collisions(assembled.character,assembled.motion,{pair}).has_collision(),
        "Scaled moving geometry crossing missed");
  const auto deformation=prepare_deformation_geometry(assembled.character);
  check(motion_collisions(deformation,assembled.motion,{pair}).has_collision(),
        "Prepared LBS scaled crossing missed");
  for (std::size_t f=0;f<assembled.motion.frames();++f)
    assembled.motion.frame(f)[0].translation.y()+=S(3);
  check(motion_collisions(assembled.character,assembled.motion,{pair}).clear(),
        "Separated scaled geometry not certified");
  // Collision-free motion with locked samples must not hide impossible speed bounds.
  moving = clip<S>(actor, V(-1, 3, 0), V(1, 3, 0));
  stationary = clip<S>(obstacle, V::Zero(), V::Zero());
  assembled = assemble_motions<S>({actor, obstacle}, {moving, stationary});
  GeometryMotionOptions bounded;
  bounded.temporal.fixed_frames = {0, 1, 2};
  bounded.temporal.derivative_limits = {
      {0, TemporalDerivativeSpace::WorldPosition, 1, .5, 1e-5}};
  auto failed = refine_geometry_motion(assembled.character, assembled.motion, {pair}, {}, bounded);
  check(failed.collision_free && !failed.constraints_satisfied &&
            !failed.derivative_limits_satisfied && failed.status != SolverStatus::Converged &&
            failed.derivative_reports.size() == 1 &&
            std::abs(failed.derivative_reports[0].peak - 2) < 1e-5,
        "Geometry solver hid an infeasible derivative limit");
  auto prepared = prepare_deformation_geometry(assembled.character);
  failed = refine_geometry_motion(prepared, assembled.motion, {pair}, {}, bounded);
  check(!failed.constraints_satisfied && !failed.derivative_limits_satisfied &&
            failed.status != SolverStatus::Converged,
        "Prepared deformation hid an infeasible derivative limit");
  bounded.temporal.derivative_limits[0].maximum = 3;
  auto feasible = refine_geometry_motion(assembled.character, assembled.motion, {pair}, {}, bounded);
  check(feasible.constraints_satisfied && feasible.derivative_limits_satisfied &&
            feasible.status == SolverStatus::Converged,
        "Feasible geometry limits rejected");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Assembly and conservative motion interval checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
