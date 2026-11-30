// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void require(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F fn) {
  try {
    fn();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("Invalid setup accepted");
}
template <class S> void run() {
  Matrix<S> p(4, 3);
  p << -1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1;
  auto fit = fit_plane(p);
  require(fit.plane.normal.isApprox(Vec3<S>::UnitY()) && fit.rms < S(1e-6), "Horizontal fit");
  Quat<S> r(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitX()));
  Vec3<S> translation(S(.2), S(2), S(-.3));
  Matrix<S> transformed = p;
  for (int k = 0; k < 4; ++k)
    transformed.row(k) = (translation + r * Vec3<S>(p.row(k))).transpose();
  auto moved = fit_plane(transformed);
  require(moved.plane.normal.isApprox(r * Vec3<S>::UnitY(), S(1e-5)) &&
              moved.max_distance < S(1e-5),
          "Rigid plane fitting");
  auto flipped = fit_plane(transformed, Vec3<S>(-(r * Vec3<S>::UnitY())));
  require(flipped.plane.normal.isApprox(-moved.plane.normal, S(1e-5)), "Manual normal sign");
  require(fit_plane(p, Vec3<S>(Vec3<S>::UnitX())).orientation_ambiguous,
          "Perpendicular hint ambiguity");
  for (S scale : {S(.001), S(1000)})
    require(fit_plane(Matrix<S>(p * scale)).plane.normal.isApprox(Vec3<S>::UnitY(), S(1e-5)),
            "Scale-invariant rank test");
  Matrix<S> line = p;
  line.col(2).setZero();
  rejects([&] { fit_plane(line); });
  rejects([&] { fit_plane(p, Vec3<S>(Vec3<S>::Zero())); });
  rejects([&] { fit_plane(p, Vec3<S>(Vec3<S>::UnitY()), std::vector<S>{1, -1, 1, 1}); });
  JointT<S> root, tip;
  root.name = "root";
  tip.name = "tip";
  tip.parent = 0;
  tip.rest.translation = {0, 1, 0};
  auto sk = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root, tip});
  auto pose = rest_pose(sk);
  SkinnedMeshT<S> mesh;
  mesh.mesh_node = 0;
  mesh.positions = p;
  mesh.triangles.resize(2, 3);
  mesh.triangles << 0, 1, 2, 0, 2, 3;
  mesh.joint_nodes = {0};
  mesh.inverse_bind = {Mat4<S>::Identity()};
  mesh.weights = Matrix<S>::Ones(4, 1);
  CharacterT<S> character;
  character.skeleton = sk;
  character.meshes = {mesh};
  auto surface = fit_surface_plane(mesh, pose, {0, 1});
  require(surface.center.norm() < S(1e-6) && surface.rms < S(1e-6), "Surface fit");
  rejects([&] { fit_surface_plane(mesh, pose, {}); });
  rejects([&] { fit_surface_plane(mesh, pose, {0, 0}); });
  auto colliders = setup_joint_colliders(character, pose);
  require(colliders.sample_counts == std::vector<std::size_t>{4, 0} &&
              colliders.estimated_joints == std::vector<int>{1},
          "Collider provenance");
  require(std::abs(colliders.colliders[0].radius - std::sqrt(2.)) < 1e-5 &&
              std::abs(colliders.colliders[1].radius - .1) < 1e-5,
          "Collider radii");
  pose.local[0].translation = translation;
  pose.local[0].rotation = r;
  auto other = setup_joint_colliders(character, pose);
  require(std::abs(other.colliders[0].radius - colliders.colliders[0].radius) < 1e-5,
          "Collider world conversion");
  ColliderSetupOptions options;
  options.margin = .03;
  options.joints = {0};
  require(std::abs(setup_joint_colliders(character, pose, options).colliders[0].radius -
                   other.colliders[0].radius - .03) < 1e-5,
          "Collider overrides");
  auto cloud = setup_graph_landmarks(pose);
  require(cloud.landmarks.size() == 14 && cloud.fallback_joints.empty(), "Orientation cloud");
  for (int j : {0, 1}) {
    S weight = 0;
    for (const auto &l : cloud.landmarks)
      if (l.joint == j)
        weight += l.weight;
    require(std::abs(weight - 1) < S(1e-5), "Probe normalization");
  }
  auto initial = forward_kinematics(pose);
  pose.local[1].rotation = Eigen::AngleAxis<S>(S(.7), Vec3<S>::UnitY());
  auto rotated = forward_kinematics(pose);
  require(initial[1].col(3).isApprox(rotated[1].col(3), S(1e-6)), "Rotation moved origin");
  S change = 0;
  for (const auto &l : cloud.landmarks)
    if (l.joint == 1)
      change += (point_to_world(initial[1], l.offset) - point_to_world(rotated[1], l.offset))
                    .squaredNorm();
  require(change > S(.001), "Probes failed to see terminal rotation");
  // Parent/child rotations with nonuniform signed scales produce affine shear.
  pose.local[0].scale = {S(-2), S(.5), S(3)};
  pose.local[1].scale = {S(.7), S(1.5), S(-.8)};
  auto affine = forward_kinematics(pose);
  auto scaled_colliders = setup_joint_colliders(character, pose);
  require(std::abs(scaled_colliders.colliders[0].radius - std::sqrt(13.)) < 1e-5 &&
              std::abs(scaled_colliders.colliders[1].radius - .05) < 1e-5,
          "Scaled collider radius not measured in world coordinates");
  auto scaled_cloud = setup_graph_landmarks(pose);
  for (const auto &landmark : scaled_cloud.landmarks) {
    if (landmark.offset.isZero())
      continue;
    Vec3<S> displacement = affine[landmark.joint].template topLeftCorner<3, 3>() * landmark.offset;
    require(std::abs(displacement.norm() - S(.075)) < S(1e-5),
            "Scaled/sheared graph probe calibrated twice");
  }
  // A global rigid transform preserves both the local probes and world radii.
  auto globally_moved = pose;
  globally_moved.local[0].rotation = r * pose.local[0].rotation;
  globally_moved.local[0].translation = translation + r * pose.local[0].translation;
  const auto moved_cloud = setup_graph_landmarks(globally_moved);
  for (std::size_t i = 0; i < scaled_cloud.landmarks.size(); ++i)
    require(scaled_cloud.landmarks[i].offset.isApprox(moved_cloud.landmarks[i].offset, S(1e-5)),
            "Graph probes changed under rigid placement");
  pose.local[0].scale.x() = 0;
  require(std::isfinite(setup_joint_colliders(character, pose).colliders[0].radius),
          "Collapsed mesh direction should still allow sphere fitting");
  rejects([&] { setup_graph_landmarks(pose); });
  auto isolated = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root});
  auto single = rest_pose(isolated);
  rejects([&] { setup_graph_landmarks(single); });
  GraphLandmarkOptions explicit_radius;
  explicit_radius.fallback_radius = .2;
  require(setup_graph_landmarks(single, explicit_radius).fallback_joints == std::vector<int>{0},
          "Collapsed skeleton override");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Geometry setup passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
