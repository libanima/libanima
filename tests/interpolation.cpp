// SPDX-License-Identifier: MPL-2.0
#include "deformation_fixture.h"
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool value, const char *why) {
  ++checks;
  if (!value)
    throw std::runtime_error(why);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  check(caught, "Expected rejection");
}
void rbf_tests() {
  Eigen::MatrixXd x(5, 2);
  x << 0, 0, 1, 0, 0, 1, 1, 1, .4, .6;
  for (auto kernel : {RBFKernel::Gaussian, RBFKernel::Cubic}) {
    RBFOptions o;
    o.kernel = kernel;
    auto m = fit_rbf(x, o);
    check(m.sample_residual < 1e-10, "RBF cardinal interpolation");
    Eigen::MatrixXd values(5, 2);
    values.col(0) = 2 * x.col(0) - 3 * x.col(1);
    values.col(1) = x.col(0).array() + 4;
    for (Eigen::Vector2d q : {Eigen::Vector2d(.3, .4), Eigen::Vector2d(1.3, -.4)}) {
      auto v = interpolate_rbf(m, values, q);
      check((v - Eigen::Vector2d(2 * q[0] - 3 * q[1], q[0] + 4)).norm() < 1e-10,
            "Affine reproduction including extrapolation");
      check(std::abs(rbf_weights(m, q).sum() - 1) < 1e-10, "Partition of unity");
    }
  }
  auto duplicate = x;
  duplicate.row(1) = duplicate.row(0);
  rejects([&] { fit_rbf(duplicate); });
  rejects([&] { fit_rbf(Eigen::MatrixXd::Zero(3, 2)); });
  RBFOptions o;
  o.polynomial = RBFPolynomial::None;
  o.scales = Eigen::Vector2d::Ones();
  auto m = fit_rbf(x, o);
  check(rbf_weights(m, Eigen::Vector2d(100, 100)).norm() < 1e-15, "Gaussian falloff");
  o.regularization = .1;
  m = fit_rbf(x, o);
  check(m.sample_residual > .001, "Reported regularization residual");
  m.cardinal.resize(1, 1);
  rejects([&] { rbf_weights(m, Eigen::Vector2d::Zero()); });
}
template <class S> void run() {
  const S eps = std::is_same_v<S, float> ? S(2e-5) : S(1e-10);
  std::vector<JointT<S>> js(1);
  js[0].name = "root";
  auto sk = std::make_shared<const SkeletonT<S>>(js);
  auto p = rest_pose(sk), q = p;
  q.local[0].translation.x() = 2;
  q.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.8), Vec3<S>::UnitZ()));
  p.morph_weights[0] = {S(.2)};
  q.morph_weights[0] = {S(.8)};
  Eigen::MatrixXd x(2, 1);
  x << 0, 1;
  auto m = fit_rbf(x);
  Eigen::VectorXd query(1);
  query << .25;
  auto blend = interpolate_pose(m, std::vector<PoseT<S>>{p, q}, query);
  check(std::abs(blend.local[0].translation.x() - S(.5)) < eps, "Pose translation");
  check(std::abs(rotation_log(blend.local[0].rotation).z() - S(.2)) < eps, "Pose rotation");
  check(std::abs(blend.morph_weights[0][0] - S(.35)) < eps, "Pose morph");
  q.local[0].rotation.coeffs() *= -1;
  check(angular_distance(interpolate_pose(m, std::vector<PoseT<S>>{p, q}, query).local[0].rotation,
                         blend.local[0].rotation) < eps,
        "Quaternion sign invariance");
  SampledMotionT<S> motion;
  motion.skeleton = sk;
  motion.start = 2;
  motion.interval = .02;
  for (int f = 0; f < 100; ++f) {
    auto t = p.local[0];
    t.translation.x() = S(.3 * std::sin(.1 * f) + .04 * std::sin(1.4 * f));
    t.rotation = rotation_exp<S>(Vec3<S>(S(.4 * std::sin(.1 * f)), S(.2 * std::cos(.23 * f)), 0));
    motion.local.push_back(t);
  }
  motion.morph_weights[0] = Matrix<S>::Random(100, 2);
  motion.events = {{"marker", 2.5, 2.5}};
  auto bands = decompose_motion(motion, 4);
  auto restored = reconstruct_motion(bands);
  S error = 0;
  for (size_t i = 0; i < motion.local.size(); ++i) {
    error = std::max(error, (restored.local[i].translation - motion.local[i].translation).norm());
    error = std::max(error, angular_distance(restored.local[i].rotation, motion.local[i].rotation));
  }
  check(error < eps, "Noncommuting rotation reconstruction");
  check(restored.morph_weights[0].isApprox(motion.morph_weights[0], eps),
        "Morph band reconstruction");
  check(restored.start == motion.start && restored.interval == motion.interval &&
            restored.events[0].name == "marker",
        "Band metadata");
  auto coarse = reconstruct_motion(bands, std::vector<S>(4, 0));
  check(coarse.local[50].translation.isApprox(bands.coarse.local[50].translation, eps),
        "Zero band gains");
  Matrix<S> signal = Matrix<S>::Zero(9, 1);
  signal(4, 0) = 1;
  auto scalar = decompose_signal(signal, 1);
  check(std::abs(scalar.coarse(4, 0) - S(6) / 16) < eps &&
            std::abs(scalar.coarse(3, 0) - S(4) / 16) < eps,
        "Independent filter impulse");
  check(reconstruct_signal(scalar).isApprox(signal, eps), "Signal reconstruction");
  rejects([&] { reconstruct_motion(bands, std::vector<S>{S(1)}); });
  rejects([&] { decompose_signal(signal, -1); });
  auto invalid = bands;
  invalid.details[0].rotation.resize(2, 1);
  rejects([&] { reconstruct_motion(invalid); });
  deformation_test::Fixture<S> f;
  auto neutral = f.pose, bent = neutral;
  bent.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.8)));
  auto n = deform_mesh(f.mesh, neutral).positions, b = deform_mesh(f.mesh, bent).positions;
  b.row(0) += Vec3<S>(0, S(.2), S(.1)).transpose();
  auto psd = fit_pose_space(f.mesh, std::vector<PoseT<S>>{neutral, bent},
                            std::vector<Matrix<S>>{n, b}, std::vector<int>{1}, .7);
  check(deform_pose_space(psd, neutral).positions.isApprox(n, eps), "PSD neutral sculpt");
  check(deform_pose_space(psd, bent).positions.isApprox(b, eps), "PSD bent sculpt");
  auto antipodal = bent;
  antipodal.local[1].rotation.coeffs() *= -1;
  check(pose_parameters(bent, {1}).isApprox(pose_parameters(antipodal, {1}), double(eps)),
        "PSD antipodal invariance");
  auto translated = bent;
  for (size_t j = 0; j < translated.local.size(); ++j)
    if (translated.skeleton->joints()[j].parent < 0)
      translated.local[j].translation += Vec3<S>(2, 1, 3);
  auto moved = deform_pose_space(psd, translated).positions;
  Matrix<S> expected = b;
  expected.rowwise() += Vec3<S>(2, 1, 3).transpose();
  check(moved.isApprox(expected, eps), "PSD root translation covariance");
  check(deform_pose_space(psd, bent).tangents.size() == 0, "PSD stale tangents discarded");
  rejects([&] {
    fit_pose_space(f.mesh, std::vector<PoseT<S>>{neutral, neutral}, std::vector<Matrix<S>>{n, b},
                   std::vector<int>{1});
  });
  rejects([&] { pose_parameters(bent, {1, 1}); });
}
int main() {
  try {
    rbf_tests();
    run<float>();
    run<double>();
    std::cout << checks << " interpolation, band, and PSD checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
