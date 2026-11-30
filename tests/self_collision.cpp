// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
  if (!b)
    throw std::runtime_error(s);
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
  auto c = box<S>(V(S(.8), 0, 0), V(S(.35), S(.09), S(.08)));
  auto obstacle = box<S>(V(S(.8), S(.13), 0), V(S(.3), S(.09), S(.08))).meshes[0];
  obstacle.joint_nodes = {0};
  c.meshes.push_back(obstacle);
  auto pose = rest_pose(c.skeleton);
  SelfCollisionOptions options;
  options.solver.active_joints = {1};
  options.collision.clearance = .002;
  options.max_constraints = 48;
  options.solver.max_iterations = 40;
  auto out = correct_self_mesh_collisions(c, pose, {}, options);
  check(out.before[0].has_intersections(), "Input self intersection detected");
  std::cout << "Self correction: " << out.collision_free << "; steps " << out.iterations
            << "; reports " << out.after.size() << "\n";
  check(out.collision_free, "Local self collision corrected");
  check(
      !self_mesh_collisions(collision_surface(c, out.pose), options.collision).has_intersections(),
      "Independent final surface requery");
  for (std::size_t j = 0; j < pose.local.size(); ++j)
    check(out.pose.local[j].translation.isApprox(pose.local[j].translation),
          "Local offsets preserved");
  check(out.pose.local[0].matrix().isApprox(pose.local[0].matrix()), "Inactive root fixed");
  auto repeated = correct_self_mesh_collisions(c, out.pose, {}, options);
  check(repeated.collision_free && repeated.iterations == 0, "Already clear remains unchanged");
  IKPriorityT<S> preserve;
  IKTargetT<S> target;
  target.joint = 2;
  target.position = joint_positions(pose)[2];
  preserve.targets = {target};
  auto constrained = correct_self_mesh_collisions(c, pose, {preserve}, options);
  check(!constrained.collision_free, "Conflicting preserved target reports residual collision");
  check((joint_positions(constrained.pose)[2] - *target.position).norm() < S(2e-4),
        "Preserved target bound retained");
  options.collision.ignored_mesh_pairs = {{0, 1}};
  auto ignored = correct_self_mesh_collisions(c, pose, {}, options);
  check(ignored.collision_free && ignored.iterations == 0, "Intentional mesh overlap excluded");
  options.collision.ignored_mesh_pairs.clear();
  auto inner = box<S>(V(S(.8), 0, 0), V(S(.04), S(.04), S(.04)));
  auto shell = box<S>(V(S(.8), 0, 0), V(S(.3), S(.3), S(.3))).meshes[0];
  shell.joint_nodes = {0};
  inner.meshes.push_back(shell);
  auto contained = correct_self_mesh_collisions(inner, rest_pose(inner.skeleton), {}, options);
  check(contained.before.size() > 1 && !contained.before[1].penetrations.empty(),
        "Distinct closed-piece containment detected");
  if (contained.collision_free)
    check(!mesh_collisions(collision_surface(inner, contained.pose, {0}),
                           collision_surface(inner, contained.pose, {1}), options.collision)
               .has_intersections(),
          "Contained piece only clear after full volume requery");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " self collision checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
