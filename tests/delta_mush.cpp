// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <Eigen/SVD>
#include <anima/delta_mush.h>
#include <anima/kinematics.h>
#include <anima/skinning.h>
#include <iostream>
#include <limits>
#include <set>
namespace {
int checks = 0;
void check(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, "Expected input rejection");
}
// Independent reference: explicitly form the smoother, skin every source point,
// and fit each full weighted point cloud. No cached moment blocks are used.
template <class S>
anima::Matrix<S> reference(const anima::Matrix<S> &p,
                           const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &faces,
                           const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                           const std::vector<anima::Mat4<S>> &matrices,
                           const anima::DeltaMushOptions &o) {
  using namespace anima;
  const int n = int(p.rows());
  std::vector<std::set<int>> adjacency(static_cast<std::size_t>(n));
  for (int f = 0; f < faces.rows(); ++f)
    for (int k = 0; k < 3; ++k) {
      const int a = faces(f, k), b = faces(f, (k + 1) % 3);
      adjacency[std::size_t(a)].insert(b);
      adjacency[std::size_t(b)].insert(a);
    }
  for (int i = 0; i < o.additional_edges.rows(); ++i) {
    const int a = o.additional_edges(i, 0), b = o.additional_edges(i, 1);
    adjacency[std::size_t(a)].insert(b);
    adjacency[std::size_t(b)].insert(a);
  }
  const auto make_smoothing = [&](double amount, const Eigen::VectorXd &control) {
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(n, n);
    for (int i = 0; i < n; ++i) {
      if (adjacency[std::size_t(i)].empty())
        continue;
      const double s = amount * (control.size() ? control[i] : 1);
      a(i, i) += s;
      for (int j : adjacency[std::size_t(i)])
        a(i, j) -= s / adjacency[std::size_t(i)].size();
    }
    const Eigen::MatrixXd inv = a.inverse();
    Eigen::MatrixXd result = Eigen::MatrixXd::Identity(n, n);
    for (int k = 0; k < o.iterations; ++k)
      result = (inv * result).eval();
    return result;
  };
  const auto b = make_smoothing(o.rotation_smoothing, o.rotation_weights);
  const auto c = make_smoothing(o.translation_smoothing, o.translation_weights);
  Eigen::Matrix<S, Eigen::Dynamic, 3> fixed_p = p;
  const Eigen::MatrixXd v =
      linear_blend_skinning(fixed_p, weights, matrices).template cast<double>();
  const Eigen::MatrixXd u = p.template cast<double>();
  const Eigen::MatrixXd translated = c * weights.template cast<double>();
  Matrix<S> out(n, 3);
  for (int i = 0; i < n; ++i) {
    const Eigen::Vector3d avg_u = (b.row(i) * u).transpose();
    const Eigen::Vector3d avg_v = (b.row(i) * v).transpose();
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (int k = 0; k < n; ++k)
      covariance +=
          b(i, k) * (v.row(k).transpose() - avg_v) * (u.row(k).transpose() - avg_u).transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d correction = Eigen::Matrix3d::Identity();
    correction(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1 : 1;
    const Eigen::Matrix3d rotation = svd.matrixU() * correction * svd.matrixV().transpose();
    Eigen::Vector3d mixed = Eigen::Vector3d::Zero();
    for (int j = 0; j < weights.cols(); ++j)
      mixed +=
          translated(i, j) *
          (matrices[std::size_t(j)].template block<3, 3>(0, 0).template cast<double>() * avg_u +
           matrices[std::size_t(j)].template block<3, 1>(0, 3).template cast<double>());
    const double alpha = o.translation_blend * (o.blend_weights.size() ? o.blend_weights[i] : 1);
    out.row(i) = ((1 - alpha) * avg_v + alpha * mixed + rotation * (u.row(i).transpose() - avg_u))
                     .template cast<S>()
                     .transpose();
  }
  return out;
}
template <class S> void run() {
  using namespace anima;
  const S eps = std::is_same_v<S, float> ? S(4e-4) : S(2e-10);
  Matrix<S> p(9, 3);
  for (int i = 0; i < 9; ++i)
    p.row(i) << S(i % 3), S(i / 3), S(.1 * (i % 3) * (i / 3));
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(8, 3);
  int f = 0;
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 2; ++x) {
      const int a = 3 * y + x;
      faces.row(f++) << a, a + 1, a + 3;
      faces.row(f++) << a + 1, a + 4, a + 3;
    }
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> weights(9, 2);
  for (int i = 0; i < 9; ++i)
    weights.row(i) << S(i % 3) / S(2), S(1) - S(i % 3) / S(2);
  std::vector<Mat4<S>> matrices(2, Mat4<S>::Identity());
  DeltaMushOptions options;
  options.iterations = 4;
  options.rotation_smoothing = .8;
  options.translation_smoothing = .2;
  auto data = prepare_delta_mush(p, faces, weights, options);
  check(delta_mush_skinning(data, matrices).isApprox(p, eps), "Rest shape preserved");
  matrices[0].template block<3, 3>(0, 0) =
      Eigen::AngleAxis<S>(S(.7), Vec3<S>(1, 2, 3).normalized()).toRotationMatrix();
  matrices[0].template block<3, 1>(0, 3) = Vec3<S>(S(.2), S(-.3), S(.7));
  matrices[1].template block<3, 3>(0, 0) =
      Eigen::AngleAxis<S>(S(-.9), Vec3<S>::UnitY()).toRotationMatrix();
  matrices[1].template block<3, 1>(0, 3) = Vec3<S>(S(-.1), S(.5), S(.3));
  for (int mode = 0; mode < 3; ++mode) {
    options.translation_blend = mode == 0 ? 0 : .85;
    if (mode == 2) {
      options.rotation_weights = Eigen::VectorXd::LinSpaced(9, .2, 1);
      options.translation_weights = Eigen::VectorXd::LinSpaced(9, 1, .1);
      options.blend_weights = Eigen::VectorXd::LinSpaced(9, 0, 1);
    }
    data = prepare_delta_mush(p, faces, weights, options);
    const auto actual = delta_mush_skinning(data, matrices);
    check(actual.isApprox(reference(p, faces, weights, matrices, options), eps),
          "Cached DDM matches explicit weighted point-cloud fit");
    Mat4<S> common = Mat4<S>::Identity();
    common.template block<3, 3>(0, 0) =
        Eigen::AngleAxis<S>(S(.8), Vec3<S>::UnitX()).toRotationMatrix();
    common.template block<3, 1>(0, 3) = Vec3<S>(4, -3, 7);
    std::vector<Mat4<S>> changed = matrices;
    for (auto &m : changed)
      m = (common * m).eval();
    Matrix<S> expected(actual.rows(), 3);
    for (int i = 0; i < actual.rows(); ++i)
      expected.row(i) = (common.template block<3, 3>(0, 0) * actual.row(i).transpose() +
                         common.template block<3, 1>(0, 3))
                            .transpose();
    check(delta_mush_skinning(data, changed).isApprox(expected, eps),
          "Rigid output-coordinate equivariance");
    for (auto &m : changed)
      m = common;
    for (int i = 0; i < p.rows(); ++i)
      expected.row(i) = (common.template block<3, 3>(0, 0) * p.row(i).transpose() +
                         common.template block<3, 1>(0, 3))
                            .transpose();
    check(delta_mush_skinning(data, changed).isApprox(expected, eps),
          "Single common rigid transformation preserved");
  }
  // Near-unit translation blending must not destroy the rotation covariance.
  options = DeltaMushOptions{};
  options.iterations = 4;
  options.rotation_smoothing = .8;
  options.translation_blend = std::nextafter(1.0, 0.0);
  data = prepare_delta_mush(p, faces, weights, options);
  check(delta_mush_skinning(data, matrices)
            .isApprox(reference(p, faces, weights, matrices, options), eps),
        "Near-unit translation blend preserves stable rotation");
  std::vector<Mat4<S>> identities(2, Mat4<S>::Identity());
  check(delta_mush_skinning(data, identities).isApprox(p, eps),
        "Near-unit blend preserves rest shape");
  options = DeltaMushOptions{};
  options.iterations = 0;
  data = prepare_delta_mush(p, faces, weights, options);
  Eigen::Matrix<S, Eigen::Dynamic, 3> fixed_p = p;
  check(delta_mush_skinning(data, matrices)
            .isApprox(linear_blend_skinning(fixed_p, weights, matrices), eps),
        "Zero smoothing equals LBS");
  // No topology gives isolated vertices. An explicit edge creates a rank-one
  // patch, whose rotation needs a deterministic completion.
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> empty(0, 3);
  options = DeltaMushOptions{};
  data = prepare_delta_mush(p, empty, weights, options);
  std::vector<int> deficient;
  check(delta_mush_skinning(data, matrices, &deficient)
            .isApprox(linear_blend_skinning(fixed_p, weights, matrices), eps),
        "Isolated vertices retained");
  Matrix<S> line(3, 3);
  line << 0, 0, 0, 1, 0, 0, 2, 0, 0;
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> one = decltype(one)::Ones(3, 1);
  options.additional_edges.resize(2, 2);
  options.additional_edges << 0, 1, 1, 2;
  auto line_data = prepare_delta_mush(line, empty, one, options);
  std::vector<Mat4<S>> line_matrices{matrices[0]};
  auto line_result = delta_mush_skinning(line_data, line_matrices, &deficient);
  check(deficient.size() == 3, "Rank-one diagnostics reported");
  for (int i = 0; i < 3; ++i)
    check((line_result.row(i).transpose() -
           (matrices[0].template block<3, 3>(0, 0) * line.row(i).transpose() +
            matrices[0].template block<3, 1>(0, 3)))
                  .norm() < eps,
          "Rank-one rigid result");
  // Disconnected components retain no influences from the other component.
  Matrix<S> disconnected(18, 3);
  disconnected.topRows(9) = p;
  disconnected.bottomRows(9) = p;
  disconnected.bottomRows(9).col(0).array() += S(10);
  auto split_faces = faces;
  split_faces.conservativeResize(16, 3);
  split_faces.bottomRows(8) = faces.array() + 9;
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> split_weights =
      decltype(split_weights)::Zero(18, 2);
  split_weights.topRows(9).col(0).setOnes();
  split_weights.bottomRows(9).col(1).setOnes();
  auto split = prepare_delta_mush(disconnected, split_faces, split_weights);
  for (int i = 0; i < 18; ++i)
    check(split.influences[std::size_t(i)].size() == 1,
          "Disconnected parts do not exchange influences");
  // High-level mesh and fixed morph shape.
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "second";
  joints[1].parent = 0;
  auto skeleton = std::make_shared<const SkeletonT<S>>(joints);
  auto pose = rest_pose(skeleton);
  SkinnedMeshT<S> mesh;
  mesh.positions = p;
  mesh.triangles = faces;
  mesh.mesh_node = 0;
  mesh.joint_nodes = {0, 1};
  mesh.inverse_bind = {Mat4<S>::Identity(), Mat4<S>::Identity()};
  mesh.weights = weights;
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(9, 3);
  morph.positions.col(2).setConstant(S(.25));
  mesh.morph_targets = {morph};
  mesh.morph_defaults = {S(.5)};
  auto model = prepare_delta_mush(mesh, pose);
  auto deformed = deform_delta_mush(model, pose);
  check(deformed.positions.isApprox(Matrix<S>(p + S(.5) * morph.positions), eps),
        "Prepared morph shape preserved");
  check(deformed.normals.rows() == 9 && deformed.tangents.size() == 0,
        "Normals rebuilt and stale tangents omitted");
  pose.morph_weights[0] = {S(.7)};
  rejects([&] { deform_delta_mush(model, pose); });
  pose.morph_weights.clear();
  pose.local[0].scale[0] = S(2);
  rejects([&] { deform_delta_mush(model, pose); });
  auto invalid = matrices;
  invalid[0](0, 0) = S(2);
  rejects([&] { delta_mush_skinning(data, invalid); });
  invalid = matrices;
  invalid[0].col(0) *= S(-1);
  rejects([&] { delta_mush_skinning(data, invalid); });
  auto bad_weights = weights;
  bad_weights(0, 0) = -1;
  rejects([&] { prepare_delta_mush(p, faces, bad_weights); });
  bad_weights = weights;
  bad_weights.row(0).setZero();
  rejects([&] { prepare_delta_mush(p, faces, bad_weights); });
  auto bad_faces = faces;
  bad_faces(0, 2) = 99;
  rejects([&] { prepare_delta_mush(p, bad_faces, weights); });
  bad_faces = faces;
  bad_faces(0, 2) = bad_faces(0, 0);
  rejects([&] { prepare_delta_mush(p, bad_faces, weights); });
  options = DeltaMushOptions{};
  options.translation_blend = 1;
  rejects([&] { prepare_delta_mush(p, faces, weights, options); });
  options = DeltaMushOptions{};
  options.rotation_weights = Eigen::VectorXd::Ones(8);
  rejects([&] { prepare_delta_mush(p, faces, weights, options); });
  options = DeltaMushOptions{};
  options.rotation_smoothing = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { prepare_delta_mush(p, faces, weights, options); });
}
} // namespace
int main() {
  try {
    run<double>();
    run<float>();
    std::cout << checks << " Direct Delta Mush checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
