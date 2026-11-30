// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "deformation_fixture.h"
#include <iostream>
#include <limits>
namespace {
int checks = 0;
void check(bool b, const char *why) {
  ++checks;
  if (!b)
    throw std::runtime_error(why);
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
  const S eps = std::is_same_v<S, float> ? S(2e-5) : S(1e-10);
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> w(2, 5);
  w << 4, 3, 2, 1, 0, 1, 1, 1, 1, 1;
  auto r = prune_weights(w, 2);
  check(std::abs(r.weights(0, 0) - S(4) / 7) < eps, "Pruning normalization");
  check(std::abs(r.removed_mass[0] - S(.3)) < eps, "Removed mass");
  check(r.weights(1, 0) == S(.5) && r.weights(1, 1) == S(.5) && r.weights(1, 2) == 0,
        "Stable tie order");
  auto threshold = prune_weights(w, 5, S(.9));
  check(threshold.weights(0, 0) == 1 && threshold.weights(1, 0) == 1, "Strongest fallback");
  check(std::abs(threshold.removed_mass[1] - S(.8)) < eps, "Threshold removed mass");
  check(prune_weights(w, 20).weights.isApprox(normalize_weights(w), eps), "Oversized limit");
  rejects([&] { prune_weights(w, 0); });
  rejects([&] { prune_weights(w, 2, S(-1)); });
  rejects([&] { prune_weights(w, 2, std::numeric_limits<S>::quiet_NaN()); });
  auto bad = w;
  bad.row(0).setZero();
  rejects([&] { prune_weights(bad); });
  bad = w;
  bad(0, 0) = -1;
  rejects([&] { prune_weights(bad); });
  deformation_test::Fixture<S> f;
  const S angle = S(std::acos(-1.) / 3);
  f.pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(angle, Vec3<S>::UnitY()));
  f.pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(-angle, Vec3<S>::UnitY()));
  auto lbs = deform_mesh(f.mesh, f.pose);
  auto dq = deform_mesh(f.mesh, f.pose, SkinningMethod::DualQuaternion);
  check((lbs.positions.row(0) - Eigen::Matrix<S, 1, 3>(S(.5), 0, 0)).norm() < eps,
        "Analytic LBS twist");
  check((dq.positions.row(0) - Eigen::Matrix<S, 1, 3>(1, 0, 0)).norm() < eps, "Analytic DQ twist");
  for (const auto *d : {&lbs, &dq})
    for (int i = 0; i < 3; ++i) {
      check(std::abs(d->normals.row(i).norm() - 1) < eps, "Unit normal");
      check(std::abs(d->tangents.row(i).head(3).norm() - 1) < eps, "Unit tangent");
      check(std::abs(d->normals.row(i).dot(d->tangents.row(i).head(3))) < eps, "Orthogonal frame");
      check(d->tangents(i, 3) == -1, "Preserved handedness");
    }
  f.pose = rest_pose(f.skeleton);
  f.pose.local[0].scale = Vec3<S>(-2, 3, 4);
  f.pose.local[1].scale = f.pose.local[0].scale;
  auto scaled = deform_mesh(f.mesh, f.pose);
  check((scaled.positions.row(0) - Eigen::Matrix<S, 1, 3>(-2, 0, 0)).norm() < eps,
        "Scaled position");
  check((scaled.normals.row(0) - Eigen::Matrix<S, 1, 3>(-1, 0, 0)).norm() < eps,
        "Reflected normal");
  check(scaled.tangents(0, 3) == 1, "Reflected handedness");
  rejects([&] { deform_mesh(f.mesh, f.pose, SkinningMethod::DualQuaternion); });
  // A known shear uses inverse transpose for normals and forward transform for tangents.
  f.pose = rest_pose(f.skeleton);
  f.mesh.normals.rowwise() = Vec3<S>::UnitY().transpose();
  f.mesh.tangents.rowwise() = Eigen::Matrix<S, 1, 4>(1, 0, 0, 1);
  for (auto &m : f.mesh.inverse_bind)
    m(1, 0) = S(.4);
  auto sheared = deform_mesh(f.mesh, f.pose);
  check((sheared.normals.row(0) - Vec3<S>(S(-.4), 1, 0).normalized().transpose()).norm() < eps,
        "Sheared normal");
  check((sheared.tangents.row(0).head(3) - Vec3<S>(1, S(.4), 0).normalized().transpose()).norm() <
            eps,
        "Sheared tangent");
  f = deformation_test::Fixture<S>();
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(3, 3);
  morph.positions.col(2).setConstant(S(.5));
  morph.normals = Matrix<S>::Zero(3, 3);
  morph.normals.col(1).setConstant(S(.4));
  morph.tangents = Matrix<S>::Zero(3, 3);
  morph.tangents.col(2).setConstant(S(.6));
  f.mesh.morph_targets = {morph};
  f.mesh.morph_defaults = {S(.2)};
  auto defaulted = deform_mesh(f.mesh, f.pose);
  check(std::abs(defaulted.positions(0, 2) - S(.1)) < eps, "Default morph");
  f.pose.morph_weights[0] = {S(.5)};
  auto morphed = deform_mesh(f.mesh, f.pose);
  check(std::abs(morphed.positions(0, 2) - S(.25)) < eps, "Pose morph overrides default");
  check(morphed.tangents(0, 2) > S(.2), "Tangent morph applied");
  check(morphed.tangents(0, 3) == -1, "Morph preserves handedness");
  auto unskinned = f.mesh;
  unskinned.joint_nodes.clear();
  unskinned.inverse_bind.clear();
  unskinned.weights.resize(0, 0);
  f.pose.local[0].translation = Vec3<S>(2, 3, 4);
  f.pose.local[0].scale = Vec3<S>(-1, 2, 3);
  auto unskin = deform_mesh(unskinned, f.pose, SkinningMethod::DualQuaternion);
  check(unskin.tangents(0, 3) == 1 && std::abs(unskin.positions(0, 2) - S(4.75)) < eps,
        "Unskinned node and morph transform");
  f.pose.local[0].scale.setOnes();
  auto no_tangent = f.mesh;
  no_tangent.tangents.resize(0, 0);
  no_tangent.morph_targets[0].tangents.resize(0, 0);
  check(deform_mesh(no_tangent, f.pose).tangents.size() == 0, "Absent tangents remain absent");
  f = deformation_test::Fixture<S>();
  f.mesh.tangents(0, 3) = 0;
  rejects([&] { deform_mesh(f.mesh, f.pose); });
  f.mesh.tangents(0, 3) = 1;
  f.mesh.tangents.row(0).head(3) = f.mesh.normals.row(0);
  rejects([&] { deform_mesh(f.mesh, f.pose); });
  f = deformation_test::Fixture<S>();
  f.pose.local[1].scale = Vec3<S>(-1, -1, -1);
  rejects([&] { deform_mesh(f.mesh, f.pose); });
  rejects([&] { deform_mesh(f.mesh, f.pose, static_cast<SkinningMethod>(90)); });
  // Large translations must not contaminate direction vectors through subtraction.
  f = deformation_test::Fixture<S>();
  for (auto &l : f.pose.local)
    l.translation = Vec3<S>::Constant(S(1e9));
  auto far = deform_mesh(f.mesh, f.pose, SkinningMethod::DualQuaternion);
  check((far.normals - f.mesh.normals).norm() < eps &&
            (far.tangents - f.mesh.tangents).norm() < eps,
        "DQ directions independent of translation");
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " deformation checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
