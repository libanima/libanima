// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>

int checks = 0;
void check(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const char *message) {
  bool failed = false;
  try {
    f();
  } catch (const std::exception &) {
    failed = true;
  }
  check(failed, message);
}

template <class S> void numerical_tests() {
  using namespace anima;
  const S tolerance = std::is_same<S, float>::value ? S(2e-4) : S(1e-8),
          pi = static_cast<S>(std::acos(-1.0));
  const Quat<S> q(Eigen::AngleAxis<S>(pi / S(2), Vec3<S>::UnitZ()));
  Quat<S> negative = q;
  negative.coeffs() *= -1;
  check(angular_distance(slerp(q, negative, S(.5)), q) < tolerance, "antipodal slerp");
  check(angular_distance(rotation_exp(rotation_log(q)), q) < tolerance, "rotation log/exp");
  check(angular_distance(from_rotation_6d(rotation_6d(q)), q) < tolerance, "rotation 6D");
  rejects([&] { from_rotation_6d<S>(Eigen::Matrix<S, 6, 1>::Zero()); }, "reject degenerate 6D");
  for (auto order :
       {std::array<int, 3>{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}) {
    const auto r = from_euler<S>(Vec3<S>(S(.2), S(-.4), S(.8)), order);
    check(angular_distance(r, from_euler(to_euler(r, order), order)) < tolerance,
          "Euler order roundtrip");
  }
  check(angular_distance(average_rotations<S>({q, negative}, {S(1), S(1)}), q) < tolerance,
        "quaternion average sign independence");
  std::vector<JointT<S>> joints(3);
  // Deliberately not parent-before-child in storage.
  joints[0].name = "tip";
  joints[0].parent = 2;
  joints[0].rest.translation = Vec3<S>(1, 0, 0);
  joints[1].name = "root";
  joints[1].rest.rotation = q;
  joints[2].name = "middle";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(1, 0, 0);
  std::shared_ptr<const SkeletonT<S>> skeleton = std::make_shared<const SkeletonT<S>>(joints);
  auto p = rest_pose(skeleton);
  const auto global = forward_kinematics(p);
  check((global[0].template block<3, 1>(0, 3) - Vec3<S>(0, 2, 0)).norm() < tolerance,
        "FK independent expected position");
  const auto recovered = local_pose(skeleton, global);
  for (std::size_t j = 0; j < p.local.size(); ++j)
    check(recovered.local[j].matrix().isApprox(p.local[j].matrix(), tolerance),
          "local/global roundtrip");
  check(joint_chain(*skeleton, 0, 1) == std::vector<int>({1, 2, 0}), "chain traversal");
  auto cycle = joints;
  cycle[1].parent = 0;
  rejects([&] { SkeletonT<S> s(cycle); }, "cycle rejected");
  SampledMotionT<S> m;
  m.skeleton = skeleton;
  m.interval = .5;
  m.start = 2;
  for (int f = 0; f < 5; ++f) {
    auto pose = p;
    pose.local[1].translation.x() = S(f);
    m.local.insert(m.local.end(), pose.local.begin(), pose.local.end());
  }
  m.events = {{"contact", 2.5, 3.5}};
  check(std::abs(sample(m, 2.25).local[1].translation.x() - S(.5)) < tolerance,
        "sample interpolation");
  check(std::abs(sample(m, 1.5, Boundary::Loop).local[1].translation.x() - S(3)) < tolerance,
        "negative loop time");
  const auto sampled = resample(m, 4);
  check(sampled.frames() == 9, "resample count");
  check(std::abs(sampled.frame(8)[1].translation.x() - S(4)) < tolerance, "resample endpoint");
  const auto trimmed = crop(m, 1, 4);
  check(trimmed.start == 2.5 && trimmed.frames() == 3, "crop time base");
  const auto fast = retime(m, 2);
  check(fast.events[0].begin == 2.25 && fast.events[0].end == 2.75, "retime annotations");
  const auto velocities = joint_velocities(m, 0);
  for (const auto &v : velocities)
    check((v - Vec3<S>(2, 0, 0)).norm() < tolerance, "central and endpoint velocities");
  check((smooth(m).frame(2)[1].translation - m.frame(2)[1].translation).norm() < tolerance,
        "smooth linear motion interior");
  check((reverse(reverse(m)).frame(1)[1].translation - m.frame(1)[1].translation).norm() <
            tolerance,
        "reverse involution");
  rejects([&] { resample(m, 0); }, "zero fps rejected");
  rejects([&] { sample(m, std::numeric_limits<double>::quiet_NaN()); }, "NaN time rejected");
  auto bad = m;
  bad.local.pop_back();
  rejects([&] { validate(bad); }, "incomplete frame rejected");
  const auto edited = offset_joint<S>(m, 1, Vec3<S>(1, 0, 0), Quat<S>::Identity());
  check(std::abs(blend(m, edited, S(.5), EventPolicy::First).frame(0)[1].translation.x() - S(.5)) <
            tolerance,
        "motion blend");
  check(m.frame(0)[1].translation.x() == 0, "editing preserves input");
}

void bvh_tests() {
  const char *text =
      "HIERARCHY\nROOT root\n{\n OFFSET 0 0 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation "
      "Xrotation Yrotation\n JOINT child\n {\n OFFSET 100 0 0\n CHANNELS 3 Zrotation Xrotation "
      "Yrotation\n End Site\n {\n OFFSET 100 0 0\n }\n }\n}\nMOTION\nFrames: 2\nFrame Time: 0.5\n0 "
      "0 0 90 0 0 0 0 0\n100 0 0 90 0 0 0 0 0\n";
  anima::BvhOptions options;
  options.unit_scale = .01;
  std::istringstream input(text);
  auto m = anima::read_bvh(input, options);
  const auto p = anima::joint_positions(anima::sample(m, 0));
  check((p[2] - Eigen::Vector3d(0, 2, 0)).norm() < 1e-8, "BVH degrees, units, hierarchy");
  std::ostringstream output;
  anima::write_bvh(output, m);
  std::istringstream again(output.str());
  const auto copy = anima::read_bvh(again);
  for (std::size_t f = 0; f < m.frames(); ++f) {
    const auto a = anima::joint_positions(anima::sample(m, f * m.interval)),
               b = anima::joint_positions(anima::sample(copy, f * copy.interval));
    for (std::size_t j = 0; j < a.size(); ++j)
      check((a[j] - b[j]).norm() < 1e-8, "BVH physical roundtrip");
  }
  auto scaled = m;
  scaled.frame(0)[0].scale *= 2;
  rejects(
      [&] {
        std::ostringstream s;
        anima::write_bvh(s, scaled);
      },
      "BVH rejects scale loss");
  m.events = {{"step", 0, .5}};
  rejects(
      [&] {
        std::ostringstream s;
        anima::write_bvh(s, m);
      },
      "BVH rejects annotation loss");
  rejects(
      [&] {
        std::istringstream bad(std::string(text) + "9");
        anima::read_bvh(bad, options);
      },
      "BVH rejects extra frames");
  rejects(
      [&] {
        std::istringstream bad(text);
        auto limited = options;
        limited.max_transforms = 2;
        anima::read_bvh(bad, limited);
      },
      "BVH storage guard");
  std::istringstream floats(text);
  auto mf = anima::read_bvh<float>(floats, options);
  check(mf.frames() == 2, "float BVH reader linked");
}
template <class S> void ik_skinning_tests() {
  using namespace anima;
  const S tolerance = std::is_same<S, float>::value ? S(3e-4) : S(1e-7),
          pi = static_cast<S>(std::acos(-1.0));
  std::vector<JointT<S>> joints(3);
  joints[0].name = "root";
  joints[1].name = "elbow";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(1, 0, 0);
  joints[2].name = "tip";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(1, 0, 0);
  std::shared_ptr<const SkeletonT<S>> skeleton = std::make_shared<const SkeletonT<S>>(joints);
  const auto p = rest_pose(skeleton);
  IKTargetT<S> target;
  target.joint = 2;
  target.position = Vec3<S>(S(1.2), S(.8), 0);
  IKOptions options;
  options.active_joints = {0, 1};
  auto solved = solve_ik<S>(p, {target}, options);
  check(solved.status == SolverStatus::Converged, "IK reachable target");
  check((joint_positions(solved.pose)[2] - *target.position).norm() < S(1e-4),
        "IK reported position matches FK");
  check((joint_positions(p)[2] - Vec3<S>(2, 0, 0)).norm() < tolerance, "IK preserves source pose");
  target.orientation = Quat<S>(Eigen::AngleAxis<S>(pi / 4, Vec3<S>::UnitZ()));
  options.active_joints = {0, 1, 2};
  solved = solve_ik<S>(p, {target}, options);
  check(solved.status == SolverStatus::Converged, "IK position and orientation");
  check(solved.orientation_residuals[0] < S(1e-4), "IK orientation residual");
  target.position = Vec3<S>(20, 0, 0);
  target.orientation.reset();
  solved = solve_ik<S>(p, {target}, options);
  check(solved.status != SolverStatus::Converged && solved.position_residuals[0] > 1,
        "IK does not claim infeasible convergence");
  auto scaled = p;
  scaled.local[0].scale.x() = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { solve_ik<S>(scaled, {target}); }, "IK rejects nonfinite scale");
  using Positions = Eigen::Matrix<S, Eigen::Dynamic, 3>;
  using Weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  Positions vertices(2, 3);
  vertices << 0, 1, 0, 0, 0, 1;
  Weights w(2, 2);
  w << S(.5), S(.5), S(.5), S(.5);
  std::vector<Mat4<S>> matrices(2, Mat4<S>::Identity());
  check(linear_blend_skinning(vertices, w, matrices).isApprox(vertices, tolerance), "LBS identity");
  check(dual_quaternion_skinning(vertices, w, matrices).isApprox(vertices, tolerance),
        "DQS identity");
  for (auto &m : matrices)
    m.template block<3, 1>(0, 3) = Vec3<S>(1, 2, 3);
  const Positions translated = vertices.rowwise() + Eigen::Matrix<S, 1, 3>(1, 2, 3);
  check(dual_quaternion_skinning(vertices, w, matrices).isApprox(translated, tolerance),
        "DQS translation");
  check(linear_blend_skinning(vertices, w, matrices).isApprox(translated, tolerance),
        "LBS translation");
  for (int j = 0; j < 2; ++j) {
    matrices[j] = Mat4<S>::Identity();
    matrices[j].template block<3, 3>(0, 0) =
        Eigen::AngleAxis<S>((j ? S(-1) : S(1)) * pi / 2, Vec3<S>::UnitX()).toRotationMatrix();
  }
  check(linear_blend_skinning(vertices, w, matrices).norm() < tolerance,
        "LBS opposing twist collapse reference");
  const auto dq = dual_quaternion_skinning(vertices, w, matrices);
  check(std::abs(dq.row(0).norm() - 1) < tolerance, "DQS preserves radius under opposing twist");
  matrices[0](0, 0) = 2;
  rejects([&] { dual_quaternion_skinning(vertices, w, matrices); }, "DQS rejects scale");
  Weights bad = w;
  bad.row(0).setZero();
  rejects([&] { normalize_weights(bad); }, "Zero influence rejected");
  Weights doubled = w * 2;
  check(normalize_weights(doubled).isApprox(w, tolerance), "Explicit weight normalization");
}
int main() {
  try {
    numerical_tests<double>();
    numerical_tests<float>();
    bvh_tests();
    ik_skinning_tests<double>();
    ik_skinning_tests<float>();
    std::cout << checks << " checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "FAIL after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
