// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/skin_binding.h>
#include <iostream>
#include <limits>
namespace {
int checks = 0;
void check(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, "Expected rejection");
}
template <class S> void run() {
  using namespace anima;
  using W = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  using F = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;
  const S eps = std::is_same_v<S, float> ? S(3e-5) : S(1e-10);
  // Arbitrary joint order, a point leaf, and a second disconnected root.
  std::vector<JointT<S>> joints(4);
  joints[0].name = "tip";
  joints[0].parent = 2;
  joints[0].end_site = true;
  joints[0].rest.translation = Vec3<S>(1, 0, 0);
  joints[1].name = "other";
  joints[1].rest.translation = Vec3<S>(0, 3, 0);
  joints[2].name = "elbow";
  joints[2].parent = 3;
  joints[2].rest.translation = Vec3<S>(1, 0, 0);
  joints[3].name = "root";
  auto rig = std::make_shared<const SkeletonT<S>>(joints);
  auto pose = rest_pose(rig);
  Matrix<S> p(6, 3);
  p << 0, S(.1), 0, S(.5), S(.1), 0, 1, S(.1), 0, 1, S(.1), S(.1), S(1.5), S(.1), 0, 2, S(.1), 0;
  F faces(4, 3);
  faces << 0, 1, 3, 1, 2, 3, 2, 4, 3, 3, 4, 5;
  SkinBindingOptionsT<S> options;
  options.joints = {3, 2};
  options.max_influences = 0;
  options.smoothing_iterations = 0;
  const auto b = automatic_skin_weights(p, faces, pose, options);
  check(b.weights.rows() == 6 && b.weights.cols() == 2, "Binding shape");
  check(b.connected_components == 1 && b.isolated_vertices == 0, "Binding components");
  check(b.weights(0, 0) > S(.99) && b.weights(5, 1) > S(.99), "Outgoing-bone ownership");
  check((b.weights.rowwise().sum().array() - S(1)).abs().maxCoeff() < eps, "Partition of unity");
  check((b.weights.array() >= S(0)).all(), "Nonnegative skin weights");
  SkinBindingOptionsT<S> defaults;
  const auto all = automatic_skin_weights(p, faces, pose, defaults);
  check(all.joint_nodes == std::vector<int>({1, 2, 3}),
        "End sites excluded; arbitrary order retained");
  check(all.owner_vertices[0] == 0 && all.fallback_seeds > 0, "Poorly seeded handle diagnostic");
  SkinnedMeshT<S> mesh;
  mesh.positions = p;
  mesh.triangles = faces;
  mesh.name = "binding fixture";
  mesh.material.roughness = .4;
  auto bound = bind_skin(mesh, pose, options);
  auto rest = deform_mesh(bound, pose);
  check(rest.positions.isApprox(p, eps), "Bind pose reproduces mesh");
  check(bound.name == mesh.name && bound.material.roughness == .4, "Preserved mesh attributes");
  // Mesh coordinates are arbitrary affine source coordinates, not assumed world.
  options.mesh_to_world = Mat4<S>::Identity();
  (*options.mesh_to_world)(0, 0) = S(1.5);
  (*options.mesh_to_world)(1, 1) = S(.5);
  (*options.mesh_to_world)(0, 3) = S(.1);
  (*options.mesh_to_world)(2, 3) = S(.2);
  auto adjusted = pose;
  adjusted.local[1].translation *= S(1.25);
  const auto rebound = rebind_skin(bound, pose, adjusted);
  check((rebound.weights == bound.weights) &&
            deform_mesh(rebound, adjusted)
                .positions.isApprox(deform_mesh(bound, pose).positions, eps),
        "Calibrated inverse binds changed skin weights or the bind surface");
  auto transformed = bind_skin(mesh, pose, options);
  Matrix<S> expected =
      (p * options.mesh_to_world->template block<3, 3>(0, 0).transpose()).rowwise() +
      options.mesh_to_world->template block<3, 1>(0, 3).transpose();
  check(deform_mesh(transformed, pose).positions.isApprox(expected, eps),
        "Explicit mesh frame retained");
  options.mesh_to_world.reset();
  mesh.mesh_node = 2;
  auto inferred = bind_skin(mesh, pose, options);
  expected = p;
  expected.col(0).array() += S(1);
  check(deform_mesh(inferred, pose).positions.isApprox(expected, eps), "Default mesh-node frame");
  // Rigidly transforming rig and source geometry leaves distance weights unchanged.
  pose.local[3].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitZ()));
  pose.local[3].translation = Vec3<S>(3, -2, 4);
  const Mat4<S> rigid = pose.local[3].matrix();
  Matrix<S> rotated = (p * rigid.template block<3, 3>(0, 0).transpose()).rowwise() +
                      rigid.template block<3, 1>(0, 3).transpose();
  const auto invariant = automatic_skin_weights(rotated, faces, pose, options);
  check(invariant.weights.isApprox(b.weights, eps * S(3)), "Binding rigid equivariance");
  pose = rest_pose(rig);
  options.joints = {2, 2};
  rejects([&] { automatic_skin_weights(p, faces, pose, options); });
  options.joints = {-1};
  rejects([&] { automatic_skin_weights(p, faces, pose, options); });
  options.joints = {2};
  options.relative_softening = 0;
  rejects([&] { automatic_skin_weights(p, faces, pose, options); });
  options.relative_softening = .01;
  options.mesh_to_world = Mat4<S>::Zero();
  rejects([&] { bind_skin(mesh, pose, options); });
  options.mesh_to_world.reset();
  F none(0, 3);
  auto isolated = automatic_skin_weights(p, none, pose, options);
  check(isolated.isolated_vertices == 6 && isolated.connected_components == 6,
        "Point clouds reported");

  // Very close disconnected sheets must not exchange weight through smoothing.
  Matrix<S> disconnected(6, 3);
  disconnected << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, S(.0001), 1, 0, S(.0001), 0, 1, S(.0001);
  F two(2, 3);
  two << 0, 1, 2, 3, 4, 5;
  W w = W::Zero(6, 3);
  w.topRows(3).col(0).setOnes();
  w.bottomRows(3).col(1).setOnes();
  check(smooth_skin_weights(disconnected, two, w).isApprox(w, eps),
        "No disconnected smoothing leakage");
  w << S(.2), S(.3), S(.5), 1, 0, 0, 0, 1, 0, S(.2), S(.8), 0, S(.3), S(.2), S(.5), 0, 0, 1;
  SkinWeightSmoothingOptions smooth;
  smooth.iterations = 20;
  smooth.strength = .8;
  smooth.locks.vertices = {false, true, false, false, false, false};
  smooth.locks.entries = Eigen::MatrixXi::Zero(6, 3);
  smooth.locks.entries(0, 0) = 1;
  SkinWeightLocks brush_locks;
  SkeletonEstimateOptions slices;
  slices.bands = 3;
  slices.slice_axis = Eigen::Vector3d::UnitY();
  const auto proposed = estimate_skeleton(disconnected, two, slices);
  check(proposed.skeleton && proposed.vertex_joints.size() == std::size_t(disconnected.rows()),
        "Surface regions map every vertex");
  int roots = 0;
  for (const auto &j : proposed.skeleton->joints())
    roots += (j.parent < 0);
  check(roots >= 2, "Disconnected surfaces retain separate skeleton roots");
  brush_locks.vertices = std::vector<bool>(w.rows(), false);
  brush_locks.vertices[1] = true;
  const auto painted = paint_skin_weights<S>(disconnected, w, 1, disconnected.row(0).transpose(),
                                             1., .75, 1., brush_locks);
  check(std::abs(painted(0, 1) - .75) < eps && painted.row(1) == w.row(1) &&
            painted.row(0).sum() > S(.999),
        "Skin paint strength, normalization, or locked vertex changed");
  auto filtered = smooth_skin_weights(disconnected, two, w, smooth);
  check(filtered(0, 0) == w(0, 0), "Entry lock exact");
  check((filtered.row(1).array() == w.row(1).array()).all(), "Row lock exact");
  check((filtered.rowwise().sum().array() - S(1)).abs().maxCoeff() < eps,
        "Locked partition of unity");
  check((filtered - w).norm() > S(.2), "Unlocked entries actually smooth");
  // A fully locked neighbor may leave zero proposed free mass; preserve the
  // original free proportions instead of dividing by zero or unlocking entries.
  W scarce = W::Zero(6, 3);
  scarce.col(0).setOnes();
  scarce.row(0) << S(.2), S(.6), S(.2);
  SkinWeightSmoothingOptions fallback;
  fallback.iterations = 1;
  fallback.strength = 1;
  fallback.locks.entries = Eigen::MatrixXi::Zero(6, 3);
  fallback.locks.entries(0, 0) = 1;
  auto recovered = smooth_skin_weights(disconnected, two, scarce, fallback);
  check(recovered.row(0).isApprox(scarce.row(0), eps), "Zero free-mass fallback");
  fallback.locks.entries.setOnes();
  check((smooth_skin_weights(disconnected, two, scarce, fallback).array() == scarce.array()).all(),
        "All entry locks exact");
  auto wrong = smooth;
  wrong.locks.entries.resize(3, 2);
  rejects([&] { smooth_skin_weights(disconnected, two, w, wrong); });
  wrong = smooth;
  wrong.strength = 2;
  rejects([&] { smooth_skin_weights(disconnected, two, w, wrong); });
  wrong = smooth;
  wrong.locks.entries(0, 0) = 2;
  rejects([&] { smooth_skin_weights(disconnected, two, w, wrong); });
  check(smooth_skin_weights(disconnected, none, w).isApprox(w, eps), "Isolated weights preserved");
  auto bad_faces = two;
  bad_faces(0, 0) = 6;
  rejects([&] { smooth_skin_weights(disconnected, bad_faces, w); });

  // Exact barycentric transfer, independently specified target sample/topology.
  Matrix<S> source(3, 3);
  source << 0, 0, 0, 1, 0, 0, 0, 1, 0;
  F tri(1, 3);
  tri << 0, 1, 2;
  W source_weights = W::Identity(3, 3);
  Matrix<S> target(2, 3);
  target << S(.25), S(.25), S(.1), S(.6), S(.2), 0;
  auto transferred = transfer_skin_weights(source, tri, source_weights, target);
  check(std::abs(transferred.weights(0, 0) - S(.5)) < eps &&
            std::abs(transferred.weights(0, 1) - S(.25)) < eps,
        "Barycentric weights");
  check(std::abs(transferred.distances[0] - S(.1)) < eps, "Surface distance report");
  check(transferred.source_landmarks.size() == 2, "Transfer source correspondence");
  SkinWeightTransferOptionsT<S> transfer;
  transfer.columns = {2, 0, 1};
  transfer.source_to_target(0, 3) = 2;
  target.col(0).array() += S(2);
  auto permuted = transfer_skin_weights(source, tri, source_weights, target, transfer);
  check(std::abs(permuted.weights(0, 2) - S(.5)) < eps &&
            std::abs(permuted.weights(0, 0) - S(.25)) < eps,
        "Alignment and palette mapping");
  transfer.columns = {0, 0, -1};
  transfer.target_columns = 2;
  auto merged = transfer_skin_weights(source, tri, source_weights, target, transfer);
  check(std::abs(merged.discarded_mass[0] - S(.25)) < eps && merged.weights(0, 0) == S(1),
        "Explicit dropped/merged influences");
  transfer.columns = {0, 1, 2};
  transfer.target_columns = 3;
  transfer.locks.entries = Eigen::MatrixXi::Zero(2, 3);
  transfer.locks.entries(0, 0) = 1;
  transfer.locks.vertices = {false, true};
  W original(2, 3);
  original << S(.8), S(.1), S(.1), S(.1), S(.2), S(.7);
  auto retained = transfer_skin_weights(source, tri, source_weights, target, transfer, original);
  check(retained.weights(0, 0) == original(0, 0) &&
            (retained.weights.row(1).array() == original.row(1).array()).all(),
        "Transfer preserves locks");
  check(std::abs(retained.weights(0, 1) - S(.1)) < eps, "Transfer remaining mass");
  rejects([&] { transfer_skin_weights(source, tri, source_weights, target, transfer); });
  transfer.locks = {};
  transfer.maximum_distance = .05;
  rejects([&] { transfer_skin_weights(source, tri, source_weights, target, transfer); });
  transfer.maximum_distance = 1;
  transfer.columns = {-1, -1, -1};
  rejects([&] { transfer_skin_weights(source, tri, source_weights, target, transfer); });
  transfer.columns = {0};
  rejects([&] { transfer_skin_weights(source, tri, source_weights, target, transfer); });
  transfer.columns = {};
  rejects([&] { transfer_skin_weights(source, none, source_weights, target, transfer); });
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " skin binding checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
