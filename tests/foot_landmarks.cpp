// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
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
  check(caught, "Invalid landmark request accepted");
}
template <class S> void run() {
  using V = Vec3<S>;
  using Source = FootLandmarkSource;
  std::vector<JointT<S>> joints(6);
  for (int j = 0; j < 6; ++j)
    joints[j].name = "node" + std::to_string(j);
  joints[1].parent = 0;
  joints[2].parent = 1;
  joints[2].rest.translation = V(0, S(-.5), 0);
  joints[3].parent = 2;
  joints[3].rest.translation = V(0, S(-.5), 0);
  joints[4].parent = 3;
  joints[4].rest.translation = V(0, S(-.04), S(.2));
  joints[4].labels = {"foot.toe"};
  joints[5].parent = 3;
  joints[5].rest.translation = V(0, S(-.04), S(-.06));
  joints[5].labels = {"foot.heel"};
  auto pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  auto setup = [&](const PoseT<S> &p) { return setup_foot_landmarks(p, std::vector<int>{3}); };
  auto result = setup(pose);
  check(result.complete() && result.limbs().size() == 1, "Labeled foot not resolved");
  check(result.feet[0].chain == std::array<int, 3>{1, 2, 3}, "Wrong chain");
  check(result.feet[0].heel.source == Source::Joint && result.feet[0].toe.joint == 4,
        "Lost provenance");
  check(result.limbs()[0].toe.isApprox(joints[4].rest.translation, S(1e-5)),
        "Wrong toe coordinates");
  // Calibration motion and root scale must not leak into ankle-local offsets.
  pose.local[0].translation = V(4, 2, -3);
  pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), V::UnitY()));
  pose.local[0].scale = V::Constant(S(2));
  pose.local[3].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), V::UnitX()));
  auto transformed = setup(pose);
  check(transformed.limbs()[0].heel.isApprox(result.limbs()[0].heel, S(2e-5)),
        "World-to-local heel failed");
  check(transformed.limbs()[0].toe.isApprox(result.limbs()[0].toe, S(2e-5)),
        "World-to-local toe failed");
  FootLandmarkHintsT<S> hint;
  hint.ankle = 3;
  hint.heel = V(0, S(-.06), S(-.09));
  auto overridden = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint});
  check(overridden.feet[0].heel.source == Source::Supplied &&
            *overridden.feet[0].heel.offset == *hint.heel,
        "Manual heel lost");
  check(overridden.feet[0].toe.source == Source::Joint, "Manual heel replaced automatic toe");
  joints.resize(5);
  joints[4].labels.clear();
  joints[4].name = "mixamorig:LeftToeBase";
  pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  result = setup(pose);
  check(result.feet[0].heel.source == Source::Estimated &&
            result.feet[0].toe.source == Source::Joint,
        "Skeleton fallback not labeled");
  check(result.limbs()[0].heel.isApprox(V(0, S(-.04), S(-.04)), S(1e-5)),
        "Heel not proportional to toe");
  FootLandmarkOptions strict;
  strict.allow_heel_estimate = false;
  auto incomplete = setup_foot_landmarks(pose, std::vector<int>{3}, strict);
  check(!incomplete.complete() && !incomplete.feet[0].heel.offset, "Strict mode invented heel");
  rejects([&] { incomplete.limbs(); });
  joints[4].name = "tip";
  joints[4].end_site = true;
  pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  check(setup(pose).complete(), "Unique end-site toe not resolved");
  joints.push_back(joints[4]);
  joints[5].name = "another_tip";
  pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  check(!setup(pose).complete(), "Ambiguous tips silently selected");
  hint.heel.reset();
  hint.toe_joint = 4;
  check(setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}).complete(),
        "Explicit toe hint failed");
  joints[4].labels = {"foot.toe"};
  pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  check(setup(pose).complete(), "Semantic label did not resolve ambiguity");
  joints[5].labels = {"foot.toe"};
  pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  check(!setup(pose).complete(), "Duplicate semantic labels silently selected");
  hint.toe_joint = -1;
  hint.toe = V(0, S(-.04), S(.2));
  auto manual_ambiguous = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint});
  check(manual_ambiguous.complete(), "Manual toe did not resolve ambiguous rig");
  for (const auto &message : manual_ambiguous.feet[0].messages)
    check(message.find("Multiple toe") == std::string::npos,
          "Manual toe retained ambiguity warning");
  hint.toe.reset();
  joints.resize(4);
  pose = rest_pose(std::make_shared<const SkeletonT<S>>(joints));
  check(!setup(pose).complete(), "Toe invented on rig without foot geometry");
  // A foot box with known sole corners and an unrelated root-weighted outlier.
  SkinnedMeshT<S> mesh;
  mesh.mesh_node = 0;
  mesh.joint_nodes = {0, 3};
  auto globals = forward_kinematics(pose);
  mesh.inverse_bind = {globals[0].inverse(), globals[3].inverse()};
  mesh.positions.resize(9, 3);
  int row = 0;
  for (S x : {S(-.05), S(.05)})
    for (S y : {S(-.05), S(.05)})
      for (S z : {S(-.08), S(.25)})
        mesh.positions.row(row++) =
            (V(x, y, z) + globals[3].template block<3, 1>(0, 3)).transpose();
  mesh.positions.row(8) = V(100, -100, 100).transpose();
  mesh.weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Zero(9, 2);
  mesh.weights.col(1).head(8).setOnes();
  mesh.weights(8, 0) = 1;
  hint.toe_joint = -1;
  hint.forward = V::UnitZ();
  auto geometry = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}, strict,
                                       std::vector<SkinnedMeshT<S>>{mesh});
  check(geometry.complete(), "Mesh-only foot not resolved");
  check(geometry.feet[0].heel.source == Source::Geometry &&
            geometry.feet[0].toe.source == Source::Geometry,
        "Geometry not labeled");
  check(geometry.limbs()[0].heel.isApprox(V(0, S(-.05), S(-.08)), S(1e-5)), "Wrong mesh heel");
  check(geometry.limbs()[0].toe.isApprox(V(0, S(-.05), S(.25)), S(1e-5)), "Wrong mesh toe");
  auto sloped = mesh;
  for (int v = 0; v < 8; ++v)
    if (sloped.positions(v, 2) > S(.1))
      sloped.positions(v, 1) += S(.01);
  auto flat_options = strict;
  flat_options.project_to_support_plane = true;
  auto flat = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}, flat_options,
                                   std::vector<SkinnedMeshT<S>>{sloped});
  check(std::abs(flat.limbs()[0].heel.y() - S(-.05)) < S(1e-5) &&
            std::abs(flat.limbs()[0].toe.y() - S(-.05)) < S(1e-5),
        "Flat support plane projection");
  auto manual_hint = hint;
  manual_hint.toe = V(0, S(.02), S(.25));
  auto manual_flat = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{manual_hint},
                                          flat_options, std::vector<SkinnedMeshT<S>>{sloped});
  check(manual_flat.limbs()[0].toe.isApprox(*manual_hint.toe, S(1e-5)),
        "Projection changed manual override");
  auto rigid_mesh = mesh;
  rigid_mesh.mesh_node = 3;
  rigid_mesh.joint_nodes.clear();
  rigid_mesh.inverse_bind.clear();
  rigid_mesh.weights.resize(0, 0);
  rigid_mesh.positions = mesh.positions.topRows(8).eval();
  for (int v = 0; v < 8; ++v)
    rigid_mesh.positions.row(v) -= globals[3].template block<3, 1>(0, 3).transpose();
  auto rigid_geometry = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}, strict,
                                             std::vector<SkinnedMeshT<S>>{rigid_mesh});
  check(rigid_geometry.limbs()[0].heel.isApprox(geometry.limbs()[0].heel, S(1e-5)),
        "Rigid attachment heel differs from skinned geometry");
  check(rigid_geometry.limbs()[0].toe.isApprox(geometry.limbs()[0].toe, S(1e-5)),
        "Rigid attachment toe differs from skinned geometry");
  pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), V::UnitX()));
  pose.local[0].translation = V(3, 4, 5);
  hint.forward = pose.local[0].rotation * V::UnitZ();
  auto rotated_options = strict;
  rotated_options.up = (pose.local[0].rotation * V::UnitY()).template cast<double>();
  auto moved_geometry = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint},
                                             rotated_options, std::vector<SkinnedMeshT<S>>{mesh});
  check(moved_geometry.limbs()[0].heel.isApprox(geometry.limbs()[0].heel, S(2e-5)),
        "Rotated mesh heel failed");
  check(moved_geometry.limbs()[0].toe.isApprox(geometry.limbs()[0].toe, S(2e-5)),
        "Rotated mesh toe failed");
  hint.heel = V(0, 0, S(-.1));
  auto manual_geometry = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint},
                                              rotated_options, std::vector<SkinnedMeshT<S>>{mesh});
  check(*manual_geometry.feet[0].heel.offset == *hint.heel &&
            manual_geometry.feet[0].heel.source == Source::Supplied,
        "Geometry overwrote manual point");
  check(manual_geometry.feet[0].toe.source == Source::Geometry,
        "Manual point disabled other geometry point");
  hint.forward.reset();
  hint.heel.reset();
  check(!setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}, strict,
                              std::vector<SkinnedMeshT<S>>{mesh})
             .complete(),
        "Mesh forward invented");
  rejects([&] { setup_foot_landmarks(pose, std::vector<int>{-1}); });
  rejects([&] { setup_foot_landmarks(pose, std::vector<int>{1}); });
  rejects([&] { setup_foot_landmarks(pose, std::vector<int>{3, 3}); });
  hint.toe_joint = 0;
  rejects([&] { setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}); });
  hint.toe_joint = -1;
  hint.forward = rotated_options.up.template cast<S>();
  rejects([&] {
    setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}, rotated_options);
  });
  hint.forward.reset();
  hint.heel = V::Constant(std::numeric_limits<S>::quiet_NaN());
  rejects([&] { setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint}); });
  hint.heel = V::Zero();
  hint.toe = V::Zero();
  auto coincident = setup_foot_landmarks(pose, std::vector<FootLandmarkHintsT<S>>{hint});
  check(!coincident.complete(), "Coincident points accepted");
  rejects([&] { coincident.limbs(); });
  strict.min_foot_weight = 2;
  rejects([&] { setup_foot_landmarks(pose, std::vector<int>{3}, strict); });
}
int main() {
  try {
    run<float>();
    run<double>();
    for (const auto &kind : {"humanoid", "humanoid-hands", "quadruped", "trex"}) {
      auto source = examples::locomotion(kind, .4, .2, 30);
      auto setup = setup_foot_landmarks(rest_pose(source.motion.skeleton), source.feet);
      check(setup.complete() && setup.feet.size() == source.legs.size(),
            "Procedural feet unresolved");
      auto limbs = setup.limbs();
      for (std::size_t l = 0; l < limbs.size(); ++l) {
        check(limbs[l].chain == source.legs[l], "Procedural chain mismatch");
        check(setup.feet[l].heel.source == FootLandmarkSource::Estimated,
              "Procedural heel mislabeled");
      }
    }
    std::cout << checks << " foot landmark checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
