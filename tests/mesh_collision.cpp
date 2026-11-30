// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool v, const char *m) {
  ++checks;
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  check(caught, "Invalid collision request accepted");
}
template <class S> CharacterT<S> box(Vec3<S> center, Vec3<S> half) {
  CharacterT<S> c;
  std::vector<JointT<S>> joints(3);
  joints[0].name = "root";
  joints[1].name = "hinge";
  joints[1].parent = 0;
  joints[2].name = "tip";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(S(1.3), 0, 0);
  joints[2].end_site = true;
  c.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  SkinnedMeshT<S> m;
  m.mesh_node = 1;
  m.positions.resize(8, 3);
  m.positions << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1;
  m.positions = (m.positions * half.asDiagonal()).rowwise() + center.transpose();
  m.triangles.resize(12, 3);
  m.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0,
      5, 4, 3, 7, 6, 3, 6, 2;
  m.joint_nodes = {1};
  m.inverse_bind = {Mat4<S>::Identity()};
  m.weights = Matrix<S>::Ones(8, 1);
  c.meshes = {m};
  return c;
}
template <class S> void run() {
  using V = Vec3<S>;
  const S eps = S(3e-5);
  auto a = box<S>(V::Zero(), V::Ones());
  auto ap = rest_pose(a.skeleton);
  auto sa = collision_surface(a, ap);
  check(sa.topology().closed_oriented(), "Box must be closed");
  auto q = mesh_distance(sa, V(2, S(.1), S(.2)));
  check(q && q->location == MeshPointLocation::Outside && std::abs(q->distance - 1) < eps,
        "Analytic exterior distance");
  check((q->normal - V::UnitX()).norm() < eps, "Exterior gradient");
  q = mesh_distance(sa, V(S(.2), S(.3), S(.4)));
  check(q->location == MeshPointLocation::Inside && std::abs(*q->signed_distance + S(.6)) < eps,
        "Analytic interior distance");
  q = mesh_distance(sa, V(1, 0, 0));
  check(q->location == MeshPointLocation::Boundary && q->signed_distance == 0, "Boundary distance");
  auto rev = a;
  for (int f = 0; f < 12; ++f)
    std::swap(rev.meshes[0].triangles(f, 1), rev.meshes[0].triangles(f, 2));
  auto sr = collision_surface(rev, ap);
  check(sr.topology().closed_oriented() &&
            mesh_distance(sr, V::Zero().eval())->location == MeshPointLocation::Inside,
        "Reversed winding should retain volume");
  check((mesh_distance(sr, V(1, 0, 0))->normal - V::UnitX()).norm() < eps,
        "Reversed boundary normal must point out");
  // Full containment has no triangle intersections and must still be reported.
  auto inner = box<S>(V::Zero(), V::Constant(S(.2)));
  auto si = collision_surface(inner, rest_pose(inner.skeleton));
  auto contained = mesh_collisions(si, sa);
  check(contained.pairs.empty() && !contained.penetrations.empty() && contained.has_intersections(),
        "Contained mesh missed");
  check(std::abs(contained.deepest_witness - S(.8)) < eps, "Contained depth witness");
  for (const auto &w : contained.penetrations) {
    check(w.first_inside_second, "Wrong containment side");
    check((skin_point(rest_pose(inner.skeleton), bind_landmark(inner, rest_pose(inner.skeleton),
                                                               SurfaceLandmarkT<S>(w.point))) -
           w.position)
                  .norm() < eps,
          "Containment material point mismatch");
  }
  auto cavity = a;
  auto hole = inner.meshes[0];
  for (int f = 0; f < 12; ++f)
    std::swap(hole.triangles(f, 1), hole.triangles(f, 2));
  cavity.meshes.push_back(hole);
  auto sc = collision_surface(cavity, ap);
  check(mesh_distance(sc, V::Zero().eval())->location == MeshPointLocation::Outside,
        "Oriented cavity filled incorrectly");
  check(mesh_distance(sc, V(S(.5), 0, 0))->location == MeshPointLocation::Inside,
        "Solid region around cavity missed");
  // Independent axis-aligned box overlap and distance oracles across BVH leaves.
  for (int i = 0; i < 24; ++i) {
    V delta(S(-2.7 + .23 * i), S(-1.4 + .17 * (i % 7)), S(-.5 + .31 * (i % 5)));
    auto other = box<S>(delta, V(S(.4), S(.6), S(.3)));
    auto so = collision_surface(other, ap);
    V separation = delta.cwiseAbs() - V(S(1.4), S(1.6), S(1.3));
    bool overlap = (separation.array() <= 0).all();
    check(mesh_collisions(sa, so).has_intersections() == overlap, "Box overlap oracle mismatch");
    if (!overlap) {
      double expected = separation.cwiseMax(S(0)).norm();
      MeshCollisionOptions range;
      range.clearance = expected + .01;
      auto rr = mesh_collisions(sa, so, range);
      S minimum = std::numeric_limits<S>::infinity();
      for (const auto &pair : rr.pairs)
        minimum = std::min(minimum, pair.distance);
      check(std::abs(minimum - S(expected)) < eps, "Box distance oracle mismatch");
    }
  }
  // Crossing bars: no vertex of either box is inside the other.
  auto barA = box<S>(V::Zero(), V(2, S(.2), S(.15))), barB = box<S>(V::Zero(), V(S(.2), 2, S(.1)));
  auto sbarA = collision_surface(barA, rest_pose(barA.skeleton)),
       sbarB = collision_surface(barB, rest_pose(barB.skeleton));
  for (int i = 0; i < 8; ++i) {
    check(mesh_distance(sbarB, V(barA.meshes[0].positions.row(i)))->location ==
              MeshPointLocation::Outside,
          "Bar fixture vertex inside");
    check(mesh_distance(sbarA, V(barB.meshes[0].positions.row(i)))->location ==
              MeshPointLocation::Outside,
          "Bar fixture vertex inside");
  }
  auto crossed = mesh_collisions(sbarA, sbarB);
  check(crossed.has_intersections() && !crossed.penetrations.empty(), "Edge-only crossing missed");
  // Known separation, proximity, and BVH pruning with full containment disabled.
  auto far = box<S>(V(S(3.25), 0, 0), V::Ones());
  auto sf = collision_surface(far, ap);
  auto separated = mesh_collisions(sa, sf);
  check(!separated.has_intersections() && separated.pairs.empty(), "Separated boxes collide");
  MeshCollisionOptions opt;
  opt.clearance = 1.3;
  auto near = mesh_collisions(sa, sf, opt);
  S gap = std::numeric_limits<S>::infinity();
  for (const auto &p : near.pairs)
    gap = std::min(gap, p.distance);
  check(std::abs(gap - S(1.25)) < eps && !near.has_intersections(), "Pair clearance distance");
  // Coplanar overlap and an edge crossing with all endpoints outside the other triangle.
  Matrix<S> va(3, 3), vb(3, 3);
  va << -2, -1, 0, 2, -1, 0, 0, 2, 0;
  vb << -2, 1, 0, 2, 1, 0, 0, -2, 0;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(1, 3);
  faces << 0, 1, 2;
  CollisionSurfaceT<S> ta(va, faces), tb(vb, faces);
  check(mesh_collisions(ta, tb).has_intersections(), "Coplanar crossing missed");
  auto openq = mesh_distance(ta, V(0, 0, 1));
  check(!openq->signed_distance && openq->location == MeshPointLocation::Unknown,
        "Open surface assigned a volume");
  Matrix<S> vb3 = vb;
  vb3.col(2) = vb.col(1);
  vb3.col(1).setZero();
  CollisionSurfaceT<S> tc(vb3, faces);
  check(mesh_collisions(ta, tc).has_intersections(), "Noncoplanar crossing missed");
  // Nonadjacent self-intersections, adjacency defaults, and explicit pair exclusions.
  auto self = a;
  self.meshes = {};
  auto ma = a.meshes[0];
  ma.positions = va;
  ma.triangles = faces;
  ma.weights = Matrix<S>::Ones(3, 1);
  self.meshes.push_back(ma);
  ma.positions = vb3;
  self.meshes.push_back(ma);
  auto ss = collision_surface(self, ap);
  check(self_mesh_collisions(ss).has_intersections(), "Self intersection missed");
  opt = {};
  opt.ignored_mesh_pairs = {{0, 1}};
  check(!self_mesh_collisions(ss, opt).has_intersections(), "Self mesh-pair exclusion ignored");
  check(!self_mesh_collisions(sa).has_intersections(),
        "Adjacent box triangles treated as self collisions");
  opt = {};
  opt.exclude_adjacent = false;
  check(self_mesh_collisions(sa, opt).has_intersections(), "Adjacency override ignored");
  // Duplicate-position seams are welded only for topology; faces/material indices survive.
  Matrix<S> seam(36, 3);
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> seamF(12, 3);
  for (int f = 0; f < 12; ++f)
    for (int k = 0; k < 3; ++k) {
      seam.row(3 * f + k) = a.meshes[0].positions.row(a.meshes[0].triangles(f, k));
      seamF(f, k) = 3 * f + k;
    }
  CollisionSurfaceT<S> seamS(seam, seamF);
  check(seamS.topology().closed_oriented(), "Exact seams not recognized");
  auto bad = a;
  bad.meshes[0].triangles.conservativeResize(11, 3);
  check(!collision_surface(bad, ap).topology().closed_oriented(), "Open box declared closed");
  bad = a;
  std::swap(bad.meshes[0].triangles(0, 1), bad.meshes[0].triangles(0, 2));
  check(collision_surface(bad, ap).topology().inconsistent_edges > 0,
        "Inconsistent winding not reported");
  bad = a;
  bad.meshes[0].triangles.row(0) << 0, 0, 0;
  check(collision_surface(bad, ap).topology().degenerate_triangles == 1,
        "Degenerate face diagnostic");
  bad = a;
  bad.meshes[0].triangles.conservativeResize(13, 3);
  bad.meshes[0].triangles.row(12) = bad.meshes[0].triangles.row(0);
  check(collision_surface(bad, ap).topology().nonmanifold_edges > 0, "Nonmanifold edge diagnostic");
  // Immutable snapshot and pose/morph-aware rebuild; material points are reusable.
  auto p = ap;
  p.local[0].translation = V(2, -1, 3);
  p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.57), V(1, 2, 3).normalized()));
  auto moved = collision_surface(a, p);
  V original(2, S(.1), S(.2)), world = p.local[0].translation + p.local[0].rotation * original;
  auto qm = mesh_distance(moved, world);
  check(std::abs(qm->distance - 1) < eps, "Rigid covariance of distance");
  check((skin_point(p, bind_landmark(a, p, SurfaceLandmarkT<S>(qm->landmark))) - qm->point).norm() <
            eps,
        "Posed material point mismatch");
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(8, 3);
  morph.positions.col(0).setConstant(S(.2));
  a.meshes[0].morph_targets = {morph};
  a.meshes[0].morph_defaults = {S(1)};
  auto morphed = collision_surface(a, ap);
  check(std::abs(mesh_distance(morphed, V(2, 0, 0))->distance - S(.8)) < eps,
        "Morph not applied to collision surface");
  check(std::abs(mesh_distance(sa, V(2, 0, 0))->distance - 1) < eps,
        "Snapshot changed with source");
  CollisionSurfaceT<S> empty;
  check(!mesh_distance(empty, V::Zero().eval()), "Empty query needs nullopt");
  check(!mesh_collisions(empty, sa).has_intersections(), "Empty pair query");
  opt = {};
  opt.max_pairs = 1;
  rejects([&] {
    mesh_collisions(ta, tb, opt);
    mesh_collisions(sa, sa, opt);
  });
  opt = {};
  opt.max_witnesses = 1;
  rejects([&] { mesh_collisions(si, sa, opt); });
  opt = {};
  opt.tolerance = 0;
  rejects([&] { mesh_collisions(sa, sf, opt); });
  rejects([&] { mesh_distance(sa, V::Zero().eval(), -1); });
  rejects([&] { collision_surface(a, ap, {9}); });
  rejects([&] { collision_surface(a, ap, {0, 0}); });
  auto invalid = faces;
  invalid(0, 0) = 12;
  rejects([&] { CollisionSurfaceT<S> x(va, invalid); });
  // Kinematic correction is checked against independently known box geometry.
  auto arm = box<S>(V(1, 0, 0), V(S(.3), S(.07), S(.06)));
  auto armPose = rest_pose(arm.skeleton);
  auto obstacle = box<S>(V(1, S(.12), 0), V(S(.2), S(.1), S(.2)));
  auto os = collision_surface(obstacle, rest_pose(obstacle.skeleton));
  MeshCorrectionOptions co;
  co.collision.clearance = .005;
  co.solver.active_joints = {1};
  co.solver.max_iterations = 30;
  auto solved = correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{os},
                                        std::vector<IKPriorityT<S>>{}, co);
  check(solved.before[0].has_intersections(), "Correction fixture not penetrating");
  check(solved.collision_free && !solved.after[0].has_intersections(),
        "Reachable mesh correction failed");
  auto worldMesh = deform_mesh(arm.meshes[0], solved.pose).positions;
  // A vertex outside the obstacle's X range need not lie below its bottom plane.
  // Clip every edge to that range and check the independently known Y boundary.
  for (int f = 0; f < arm.meshes[0].triangles.rows(); ++f)
    for (int k = 0; k < 3; ++k) {
      V a = worldMesh.row(arm.meshes[0].triangles(f, k)),
        b = worldMesh.row(arm.meshes[0].triangles(f, (k + 1) % 3));
      if (a.x() >= S(.8) && a.x() <= S(1.2))
        check(a.y() < S(.02), "Corrected vertex inside obstacle height");
      if (std::abs(b.x() - a.x()) > S(1e-8))
        for (S x : {S(.8), S(1.2)}) {
          S u = (x - a.x()) / (b.x() - a.x());
          if (u >= 0 && u <= 1)
            check((a + u * (b - a)).y() < S(.02), "Corrected edge inside obstacle height");
        }
    }
  check(solved.pose.local[0].translation == armPose.local[0].translation, "Correction moved root");
  IKPriorityT<S> keep;
  IKTargetT<S> target;
  target.joint = 1;
  target.orientation = Quat<S>::Identity();
  keep.targets = {target};
  auto blocked = correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{os},
                                         std::vector<IKPriorityT<S>>{keep}, co);
  check(!blocked.collision_free && blocked.status != SolverStatus::Converged,
        "Infeasible preservation falsely converged");
  check(rotation_log(blocked.pose.local[1].rotation).norm() < S(.0002),
        "Preserved orientation changed");
  // Symmetric overlap produces opposing nearest-face requests. A coherent
  // escape must resolve it without a large twist or moving the fixed root.
  auto enclosing = box<S>(V(1, 0, 0), V(S(.08), S(.08), S(.08)));
  auto enclosed = collision_surface(enclosing, rest_pose(enclosing.skeleton));
  auto local_only = co;
  local_only.max_escape_attempts = 0;
  auto stalled = correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed},
                                         {}, local_only);
  check(!stalled.collision_free && stalled.escape_attempts == 0,
        "Symmetric local-only regression no longer exercises a stall");
  auto escaped =
      correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed}, {}, co);
  check(escaped.collision_free && escaped.status == SolverStatus::Converged,
        "Coherent escape failed on symmetric overlap");
  check(escaped.escape_attempts > 0 && escaped.escape_attempts <= co.max_escape_attempts,
        "Coherent escape budget/report incorrect");
  check(rotation_log(escaped.pose.local[1].rotation).norm() < S(.35),
        "Coherent escape unnecessarily twisted the arm");
  check(escaped.pose.local[0].matrix().isApprox(armPose.local[0].matrix(), eps),
        "Coherent escape moved excluded root");
  // Independent separating-axis test between the transformed arm box and the
  // obstacle. Use all face normals and edge cross products of the two boxes.
  auto vertices = deform_mesh(arm.meshes[0], escaped.pose).positions;
  Mat3<S> rotation = escaped.pose.local[1].rotation.toRotationMatrix();
  std::vector<V> axes{V::UnitX(), V::UnitY(), V::UnitZ()};
  for (int i = 0; i < 3; ++i) {
    axes.push_back(rotation.col(i));
    for (int j = 0; j < 3; ++j)
      axes.push_back(rotation.col(i).cross(V::Unit(j)));
  }
  bool separated_analytically = false;
  for (auto axis : axes) {
    if (axis.norm() < S(1e-5))
      continue;
    axis.normalize();
    auto first_projection = (vertices * axis).eval();
    auto second_projection = (enclosed.positions() * axis).eval();
    separated_analytically |= first_projection.maxCoeff() < second_projection.minCoeff() - eps ||
                              second_projection.maxCoeff() < first_projection.minCoeff() - eps;
  }
  check(separated_analytically, "Independent box SAT found no separating axis");
  // The escape directions must come from geometry after world placement, and
  // reversing a closed shell must not make the solver push into the solid.
  auto transformed_arm = armPose, transformed_obstacle = rest_pose(enclosing.skeleton);
  transformed_arm.local[0].translation = V(2, -1, S(.3));
  transformed_arm.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), V(1, 2, 3).normalized()));
  transformed_obstacle.local[0] = transformed_arm.local[0];
  auto reversed_enclosing = enclosing;
  for (int f = 0; f < reversed_enclosing.meshes[0].triangles.rows(); ++f)
    std::swap(reversed_enclosing.meshes[0].triangles(f, 1),
              reversed_enclosing.meshes[0].triangles(f, 2));
  auto rotated_surface = collision_surface(reversed_enclosing, transformed_obstacle);
  auto rotated_escape = correct_mesh_collisions(
      arm, transformed_arm, std::vector<CollisionSurfaceT<S>>{rotated_surface}, {}, co);
  check(rotated_escape.collision_free &&
            rotated_escape.pose.local[0].matrix().isApprox(transformed_arm.local[0].matrix(), eps),
        "Escape failed after rigid placement or reversed obstacle winding");
  auto second_box = box<S>(rotation * V(1, 0, 0), V::Constant(S(.08)));
  auto second_surface = collision_surface(second_box, rest_pose(second_box.skeleton));
  auto two_obstacles = correct_mesh_collisions(
      arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed, second_surface}, {}, co);
  check(two_obstacles.after.size() == 2 && two_obstacles.collision_free,
        "Escape failed with a second obstacle obstructing the first solution");
  for (const auto &report : two_obstacles.after)
    check(!report.has_intersections(), "Escape accepted a collision with another obstacle");
  auto locked = co;
  JointLimit lock;
  lock.joint = 1;
  lock.max_swing = 0;
  lock.min_twist = lock.max_twist = 0;
  locked.solver.limits = {lock};
  auto limited = correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed},
                                         {}, locked);
  check(!limited.collision_free && limited.status != SolverStatus::Converged &&
            rotation_log(limited.pose.local[1].rotation).norm() < eps,
        "Coherent escape bypassed a joint lock");
  auto protected_escape =
      correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed},
                              std::vector<IKPriorityT<S>>{keep}, co);
  check(!protected_escape.collision_free && protected_escape.preserved[0].satisfied,
        "Coherent escape bypassed preservation priority");
  auto one_attempt = co;
  one_attempt.max_escape_attempts = 1;
  auto bounded = correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed},
                                         {}, one_attempt);
  check(bounded.escape_attempts == 1, "Escape trial limit ignored");
  auto clear_input = correct_mesh_collisions(arm, escaped.pose,
                                             std::vector<CollisionSurfaceT<S>>{enclosed}, {}, co);
  check(clear_input.collision_free && clear_input.escape_attempts == 0 &&
            clear_input.pose.local[1].matrix().isApprox(escaped.pose.local[1].matrix(), eps),
        "Clear input unnecessarily changed");
  auto negative_budget = co;
  negative_budget.max_escape_attempts = -1;
  rejects([&] {
    correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{enclosed}, {},
                            negative_budget);
  });
  rejects([&] {
    correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{ta}, {}, co);
  });
  co.collision.containment = false;
  rejects([&] {
    correct_mesh_collisions(arm, armPose, std::vector<CollisionSurfaceT<S>>{os}, {}, co);
  });
}
int main() {
  try {
    run<double>();
    run<float>();
    std::cout << checks << " mesh collision checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
