// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/anima.h>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool b, const char *message) {
  ++checks;
  if (!b)
    throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Malformed surface request accepted");
}
template <class S> PoseT<S> rig(S upper = 1, S lower = S(.8)) {
  std::vector<JointT<S>> j(4);
  for (int k = 0; k < 4; ++k) {
    j[k].name = "joint" + std::to_string(k);
    j[k].parent = k - 1;
  }
  j[2].rest.translation.x() = upper;
  j[3].rest.translation.x() = lower;
  return rest_pose(std::make_shared<const SkeletonT<S>>(j));
}
template <class S> void run() {
  auto p = rig<S>();
  p.local[0].translation = Vec3<S>(S(.3), S(-.2), S(.1));
  p.local[0].rotation = rotation_exp<S>(Vec3<S>(S(.1), S(.2), S(.3)));
  p.local[1].rotation = rotation_exp<S>(Vec3<S>(S(-.3), S(.2), S(.1)));
  p.local[2].rotation = rotation_exp<S>(Vec3<S>(S(.4), S(-.2), S(.5)));
  SkinnedMeshT<S> mesh;
  mesh.mesh_node = 0;
  mesh.positions.resize(3, 3);
  mesh.positions << S(.9), 0, S(.1), S(1.2), S(.2), 0, S(1.1), 0, S(.3);
  mesh.triangles.resize(1, 3);
  mesh.triangles << 0, 1, 2;
  mesh.joint_nodes = {1, 2};
  mesh.inverse_bind = {Mat4<S>::Identity(), Mat4<S>::Identity()};
  mesh.inverse_bind[1](0, 3) = -1;
  mesh.weights.resize(3, 2);
  mesh.weights << S(.2), S(.8), S(.6), S(.4), S(.9), S(.1);
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(3, 3);
  morph.positions.col(1).setConstant(S(.1));
  mesh.morph_targets = {morph};
  mesh.morph_defaults = {S(.4)};
  p.morph_weights[0] = {S(.7)};
  const Vec3<S> bary(S(.2), S(.3), S(.5));
  auto point = bind_surface_point(mesh, p, 0, bary);
  const auto deformed = deform_mesh(mesh, p);
  const Vec3<S> oracle = deformed.positions.transpose() * bary;
  const S tol = std::is_same<S, float>::value ? S(2e-5) : S(1e-10);
  check((skin_point(p, point) - oracle).norm() < tol, "Barycentric skin point differs from LBS");
  auto changed = p;
  changed.morph_weights[0][0] = S(.1);
  auto rebound = bind_surface_point(mesh, changed, 0, bary);
  check((skin_point(changed, rebound) - deform_mesh(mesh, changed).positions.transpose() * bary)
                .norm() < tol,
        "Morph rebinding differs from rendered mesh");
  check((skin_point(changed, rebound) - skin_point(changed, point)).norm() > S(.02),
        "Test did not change morph");
  const std::vector<int> active{0, 1, 2, 3};
  const auto jac = skin_point_jacobian(p, point, active);
  const S eps = std::is_same<S, float>::value ? S(.002) : S(1e-6);
  for (int c = 0; c < 12; ++c) {
    auto plus = p, minus = p;
    Vec3<S> delta = Vec3<S>::Zero();
    delta[c % 3] = eps;
    plus.local[active[c / 3]].rotation =
        normalized<S>(plus.local[active[c / 3]].rotation * rotation_exp(delta));
    minus.local[active[c / 3]].rotation =
        normalized<S>(minus.local[active[c / 3]].rotation * rotation_exp<S>(Vec3<S>(-delta)));
    const Vec3<S> fd = (skin_point(plus, point) - skin_point(minus, point)) / (2 * eps);
    check((fd - jac.col(c)).norm() < S(3e-4),
          "Analytic skin-point Jacobian differs from finite difference");
  }
  auto rigid = mesh;
  rigid.joint_nodes.clear();
  rigid.inverse_bind.clear();
  rigid.weights.resize(0, 0);
  check((skin_point(p, bind_surface_point(rigid, p, 0, bary)) -
         deform_mesh(rigid, p).positions.transpose() * bary)
                .norm() < tol,
        "Unskinned mesh landmark transform wrong");
  auto invalid = point;
  invalid.influences[0].weight = -1;
  rejects([&] { skin_point(p, invalid); });
  rejects([&] { bind_surface_point(mesh, p, 1, bary); });
  rejects([&] { bind_surface_point(mesh, p, 0, Vec3<S>(1, 1, -1)); });
  rejects([&] { skin_point_jacobian(p, point, {1, 1}); });
  auto scaled = p;
  scaled.local[0].scale.x() = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { skin_point_jacobian(scaled, point, active); });

  // A point offset on the wrist changes with wrist rotation, unlike its joint center.
  p = rig<S>();
  auto goal_pose = p;
  goal_pose.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.3)));
  goal_pose.local[2].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.9)));
  goal_pose.local[3].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(-.4)));
  const auto tip = joint_point<S>(3, Vec3<S>(S(.2), S(.08), 0));
  IKPriorityT<S> high, low;
  high.point_targets.push_back({tip, skin_point(goal_pose, tip), S(1)});
  for (const auto &t : p.local)
    low.reference_rotations.push_back(t.rotation);
  PriorityIKOptions solver;
  solver.active_joints = {1, 2, 3};
  solver.max_iterations = 160;
  auto solved = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high, low}, solver);
  check(solved.levels[0].point_residuals[0] < S(1.06e-4),
        "Surface contact lost to posture preference");
  check(solved.pose.local[0].matrix() == p.local[0].matrix(), "Inactive root changed");
  check(std::abs(solved.levels[0].point_residuals[0] -
                 (skin_point(solved.pose, tip) - high.point_targets[0].position).norm()) < tol,
        "Point residual not from returned pose");
  IKPriorityT<S> relative;
  relative.relationships.push_back({joint_point<S>(0), tip, skin_point(goal_pose, tip), S(1)});
  auto relative_result = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{relative}, solver);
  check(relative_result.levels[0].relationship_residuals[0] < S(1e-4),
        "Relative point goal failed");
  auto shifted = p;
  shifted.local[0].translation = Vec3<S>(4, 2, -3);
  auto invariant = solve_ik_prioritized(shifted, std::vector<IKPriorityT<S>>{relative}, solver);
  check(invariant.levels[0].relationship_residuals[0] < S(1.02e-4),
        "Relative goal depends on translation");
  IKPriorityT<S> clearance, below;
  const auto lever = joint_point<S>(1, Vec3<S>(1, 0, 0));
  clearance.separations.push_back({lever, PlaneT<S>{Vec3<S>::UnitY(), S(.2)}, S(.1), S(1)});
  below.point_targets.push_back({lever, Vec3<S>(1, -1, 0), S(1)});
  auto safe = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{clearance, below}, solver);
  check(skin_point(safe.pose, lever).y() >= S(.3 - 1.06e-4),
        "Lower task violated sampled clearance");
  check(safe.levels[1].point_residuals[0] > S(1), "Infeasible lower task residual hidden");
  auto bad_task = high;
  bad_task.point_targets[0].weight = 0;
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{bad_task}, solver); });
  bad_task = clearance;
  bad_task.separations[0].clearance = -1;
  rejects([&] { solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{bad_task}, solver); });

  CharacterT<S> source, target;
  source.skeleton = p.skeleton;
  target.skeleton = rig<S>(S(.85), S(.7)).skeleton;
  const auto target_tip = joint_point<S>(3, Vec3<S>(S(.28), S(.14), S(.02)));
  SurfaceRetargetOptionsT<S> options;
  options.correspondences = {{tip, target_tip}, {joint_point<S>(0), joint_point<S>(0)}};
  options.solver = solver;
  auto map = map_by_name(*source.skeleton, *target.skeleton);
  SurfaceContactT<S> c;
  c.begin = 2;
  c.end = 2.5;
  c.local_point = Vec3<S>(S(.03), S(.02), 0);
  c.reference.times.clear();
  c.reference.transforms.clear();
  SampledMotionT<S> motion;
  motion.skeleton = p.skeleton;
  motion.start = 2;
  motion.interval = .05;
  for (int f = 0; f < 11; ++f) {
    auto frame = goal_pose;
    frame.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.3 + .05 * std::sin(f * .2))));
    motion.local.insert(motion.local.end(), frame.local.begin(), frame.local.end());
    TransformT<S> object;
    object.rotation = rotation_exp<S>(Vec3<S>(S(.1), S(f * .02), 0));
    object.translation = skin_point(frame, tip) - object.rotation * c.local_point;
    c.reference.times.push_back(motion.start + f * motion.interval);
    c.reference.transforms.push_back(object);
  }
  options.contacts = {c};
  const auto result = retarget_surfaces(source, motion, target, map, options);
  check(result.mapping.valid() && result.motion.frames() == 11,
        "Surface motion transfer malformed");
  S baseline_error = 0;
  for (std::size_t f = 0; f < 11; ++f) {
    const auto &r = result.reports[f].contacts.at(0);
    check(r.effective_error < S(1.06e-4) && r.requested_error < S(1.06e-4),
          "Transferred object contact inaccurate");
    check(r.velocity_valid == (f > 0), "Contact velocity validity wrong");
    if (f)
      check(r.sliding_speed < S(.0043), "Transferred contact slides in object frame");
    auto original = sample(result.baseline, motion.start + f * motion.interval);
    auto object = sample(c.reference, motion.start + f * motion.interval);
    baseline_error = std::max(baseline_error, (skin_point(original, target_tip) -
                                               object.translation - object.rotation * c.local_point)
                                                  .norm());
    for (int j = 0; j < 4; ++j)
      check(result.motion.frame(f)[j].translation == result.baseline.frame(f)[j].translation,
            "Surface solve stretched skeleton");
  }
  check(baseline_error > S(.05), "Retarget test does not exercise geometry mismatch");
  options.contacts[0].fade_in = .2;
  options.contacts[0].fade_out = .2;
  auto faded = retarget_surfaces(source, motion, target, map, options);
  check(faded.reports.front().contacts.empty() && faded.reports.back().contacts.empty(),
        "Zero fade endpoints not omitted");
  check(faded.reports[1].contacts[0].requested_error >
            faded.reports[1].contacts[0].effective_error + S(.001),
        "Contact fade reports conceal requested error");
  check(!faded.reports[1].contacts[0].velocity_valid, "Velocity crossed inactive contact interval");
  options.contacts.clear();
  options.relationships = {{1, 0, 1, 1}};
  auto pose_result = retarget_surface_pose(source, goal_pose, target, map, options);
  check(pose_result.report.levels[0].relationship_residuals[0] < S(1.06e-4),
        "Retargeted surface relationship inaccurate");
  options.transfer.world_alignment = Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY());
  auto aligned = retarget_surface_pose(source, goal_pose, target, map, options);
  check(aligned.report.levels[0].relationship_residuals[0] < S(1.06e-4),
        "World alignment not applied to surface relationship");
  options.relationships[0].second = 99;
  rejects([&] { retarget_surfaces(source, motion, target, map, options); });
  options.relationships.clear();
  options.contacts = {c};
  options.contacts[0].begin = 0;
  rejects([&] { retarget_surfaces(source, motion, target, map, options); });
  options.contacts = {c};
  options.contacts[0].local_point.x() = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { retarget_surfaces(source, motion, target, map, options); });
  options.contacts = {c};
  options.contacts[0].local_point.x() = 100;
  auto impossible = retarget_surfaces(source, motion, target, map, options);
  check(impossible.reports[0].contacts[0].requested_error > 90 &&
            impossible.reports[0].status != SolverStatus::Converged,
        "Infeasible surface contact hidden");

  // Full mesh-landmark path, including different triangulations, weighted skinning,
  // mapped animated morphs, events, and residuals checked against deformed vertices.
  source.meshes = {mesh};
  target.meshes = {mesh};
  target.meshes[0].positions.col(2).array() += S(.04);
  target.meshes[0].triangles.resize(2, 3);
  target.meshes[0].triangles << 2, 0, 1, 0, 1, 2;
  motion.morph_weights[0] = Matrix<S>::Zero(11, 1);
  motion.events = {{"touch", motion.start, motion.end()}};
  options = SurfaceRetargetOptionsT<S>{};
  options.solver = solver;
  MeshLandmark source_landmark{0, 0, {.2, .3, .5}}, target_landmark{0, 1, {.2, .3, .5}};
  options.correspondences = {{source_landmark, target_landmark}};
  c.local_point.setZero();
  c.reference.transforms.clear();
  for (int f = 0; f < 11; ++f) {
    motion.morph_weights[0](f, 0) = S(.2 + .06 * f);
    auto frame = sample(motion, motion.start + f * motion.interval);
    TransformT<S> object;
    object.translation = deform_mesh(mesh, frame).positions.transpose() * bary;
    c.reference.transforms.push_back(object);
  }
  options.contacts = {c};
  const auto mesh_result = retarget_surfaces(source, motion, target, map, options);
  check(mesh_result.motion.morph_weights.at(0) == motion.morph_weights.at(0),
        "Surface transfer changed morph tracks");
  check(mesh_result.motion.events.size() == 1 && mesh_result.motion.events[0].name == "touch",
        "Surface transfer lost events");
  for (int f = 0; f < 11; ++f) {
    const auto frame = sample(mesh_result.motion, motion.start + f * motion.interval);
    const Vec3<S> actual = deform_mesh(target.meshes[0], frame).positions.transpose() * bary;
    const S residual = (actual - c.reference.transforms[f].translation).norm();
    check(residual < S(1.07e-4), "Animated mesh landmark contact not reached");
    check(std::abs(residual - mesh_result.reports[f].contacts[0].requested_error) < tol,
          "Mesh residual differs from actual LBS surface");
  }
  auto one_pose = retarget_surface_pose(source, sample(motion, 2.25), target, map, options, 2.25);
  check(one_pose.report.contacts[0].requested_error < S(1.07e-4),
        "Single pose mesh transfer failed");
  options.correspondences[0].target = MeshLandmark{3, 0, {1, 0, 0}};
  rejects([&] { retarget_surfaces(source, motion, target, map, options); });

  // Joint limits remain hard projections for surface tasks.
  high.point_targets = {{lever, Vec3<S>(0, 1, 0), S(1)}};
  JointLimit locked;
  locked.joint = 1;
  locked.axis = Eigen::Vector3d::UnitX();
  locked.max_swing = 0;
  locked.min_twist = locked.max_twist = 0;
  solver.limits = {locked};
  auto limited = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{high}, solver);
  check(limited.pose.local[1].rotation.isApprox(Quat<S>::Identity(), S(1e-6)),
        "Surface solver bypassed joint limit");
  check(limited.levels[0].point_residuals[0] > S(1), "Joint-limited target residual hidden");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " surface checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
