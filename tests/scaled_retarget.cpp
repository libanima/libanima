// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <Eigen/SVD>
#include <anima/anima.h>
#include <functional>
#include <iostream>
#include <type_traits>
using namespace anima;
namespace {
std::size_t checks = 0;
void check(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F operation, const char *message) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, message);
}
template <class S> Quat<S> rotation(S angle, int axis) {
  return Quat<S>(Eigen::AngleAxis<S>(angle, Vec3<S>::Unit(axis)));
}
template <class S> std::shared_ptr<const SkeletonT<S>> rig() {
  // Arbitrary node order, a rotated anisotropic parent, and distinct local axes.
  std::vector<JointT<S>> joints(4);
  for (int i = 0; i < 4; ++i)
    joints[i].name = "joint" + std::to_string(i);
  joints[2].rest.translation = Vec3<S>(S(.3), S(.7), S(-.2));
  joints[2].rest.rotation = rotation(S(.35), 1);
  joints[2].rest.scale = Vec3<S>(S(1.7), S(.8), S(1.2));
  joints[0].parent = 2;
  joints[0].rest.translation = Vec3<S>(S(.4), S(.6), S(.1));
  joints[0].rest.rotation = rotation(S(.7), 2);
  joints[0].rest.scale = Vec3<S>(S(.7), S(1.3), S(.9));
  joints[3].parent = 0;
  joints[3].rest.translation = Vec3<S>(S(.3), S(-.2), S(.5));
  joints[3].rest.rotation = rotation(S(-.4), 0);
  joints[3].rest.scale = Vec3<S>(S(1.1), S(.6), S(1.4));
  joints[1].parent = 3;
  joints[1].rest.translation = Vec3<S>(S(.2), S(.5), S(-.3));
  joints[1].rest.rotation = rotation(S(.2), 2);
  joints[1].labels = {"fixture.tip"};
  return std::make_shared<const SkeletonT<S>>(joints);
}
template <class S> SampledMotionT<S> motion(std::shared_ptr<const SkeletonT<S>> skeleton) {
  SampledMotionT<S> result;
  result.skeleton = std::move(skeleton);
  result.start = 1.3;
  result.interval = .2;
  result.name = "anisotropic channel fixture";
  result.events = {{"marker", 1.4, 1.8}};
  result.morph_weights[1] = Matrix<S>(5, 2);
  for (int f = 0; f < 5; ++f) {
    auto pose = rest_pose(result.skeleton);
    for (int j = 0; j < 4; ++j) {
      pose.local[j].rotation = normalized(Quat<S>(
          pose.local[j].rotation * rotation(S(.13 * f * (j + 1)), (j + 1) % 3)));
      pose.local[j].scale = pose.local[j].scale.cwiseProduct(
          Vec3<S>(S(1 + .07 * f), S(1 - .04 * f), S(1 + .03 * f * (j + 1))));
    }
    pose.local[2].translation += Vec3<S>(S(.2 * f), S(-.03 * f), S(.08 * f));
    result.local.insert(result.local.end(), pose.local.begin(), pose.local.end());
    result.morph_weights[1](f, 0) = S(.1 * f);
    result.morph_weights[1](f, 1) = S(1 - .15 * f);
  }
  return result;
}
// Independent parent recursion and rotation matrices, with no cached traversal,
// library FK, quaternion extraction from affine matrices, or orientation helper.
template <class S> std::vector<Mat3<S>> orientation_oracle(const PoseT<S> &pose) {
  std::vector<Mat3<S>> out(pose.local.size());
  std::vector<bool> ready(out.size(), false);
  std::function<void(int)> visit = [&](int j) {
    if (ready[j])
      return;
    out[j] = pose.local[j].rotation.normalized().toRotationMatrix();
    int parent = pose.skeleton->joints()[j].parent;
    if (parent >= 0) {
      visit(parent);
      out[j] = out[parent] * out[j];
    }
    ready[j] = true;
  };
  for (std::size_t j = 0; j < out.size(); ++j)
    visit(int(j));
  return out;
}
template <class S> std::vector<Mat4<S>> matrix_oracle(const PoseT<S> &pose) {
  std::vector<Mat4<S>> out(pose.local.size());
  std::vector<bool> ready(out.size(), false);
  std::function<void(int)> visit = [&](int j) {
    if (ready[j])
      return;
    out[j].setIdentity();
    out[j].template block<3, 3>(0, 0) =
        pose.local[j].rotation.toRotationMatrix() * pose.local[j].scale.asDiagonal();
    out[j].template block<3, 1>(0, 3) = pose.local[j].translation;
    int parent = pose.skeleton->joints()[j].parent;
    if (parent >= 0) {
      visit(parent);
      out[j] = out[parent] * out[j];
    }
    ready[j] = true;
  };
  for (std::size_t j = 0; j < out.size(); ++j)
    visit(int(j));
  return out;
}
template <class S> PoseT<S> frame(const SampledMotionT<S> &m, std::size_t f) {
  PoseT<S> p;
  p.skeleton = m.skeleton;
  p.local.assign(m.frame(f).begin(), m.frame(f).end());
  return p;
}
template <class S> void run() {
  const S tolerance = std::is_same<S, float>::value ? S(4e-5) : S(3e-12);
  const auto skeleton = rig<S>();
  const auto input = motion(skeleton);
  const auto original = input;
  const auto map = map_by_name(*skeleton, *skeleton);
  RetargetOptions options;
  options.source_root = options.target_root = 2;
  const auto identity = retarget(input, skeleton, map, options);
  check(identity.unmapped_target_joints.empty(), "Identity mapping left an unmapped joint");
  check(identity.motion.start == input.start && identity.motion.interval == input.interval &&
            identity.motion.frames() == input.frames(),
        "Scale-aware retarget changed timing");
  check(identity.motion.events.size() == 1 &&
            identity.motion.events[0].name == input.events[0].name &&
            identity.motion.events[0].begin == input.events[0].begin &&
            identity.motion.events[0].end == input.events[0].end &&
            identity.motion.morph_weights.at(1) == input.morph_weights.at(1),
        "Scale-aware retarget changed events or morph samples");
  for (std::size_t f = 0; f < input.frames(); ++f) {
    const auto a = frame(input, f), b = frame(identity.motion, f);
    const auto expected = matrix_oracle(a), actual = forward_kinematics(b);
    const auto expected_orientation = orientation_oracle(a);
    const auto actual_orientation = forward_rotations(a);
    for (int j = 0; j < 4; ++j) {
      check((a.local[j].matrix() - b.local[j].matrix()).norm() < tolerance,
            "Identity retarget changed local TRS");
      check((expected[j] - actual[j]).norm() < tolerance * S(5),
            "Identity retarget changed affine world motion");
      check((expected_orientation[j] - actual_orientation[j].toRotationMatrix()).norm() < tolerance,
            "Nominal world orientation differs from channel product");
      check(input.frame(f)[j].matrix() == original.frame(f)[j].matrix(), "Source mutated");
    }
    // A weighted pair of rest-bound points checks scale-sensitive surface motion.
    const auto rest = matrix_oracle(rest_pose(skeleton));
    Eigen::Matrix<S, 4, 1> point(S(.4), S(.6), S(-.2), 1);
    const auto before = (S(.3) * expected[0] * rest[0].inverse() * point +
                         S(.7) * expected[3] * rest[3].inverse() * point).eval();
    const auto after = (S(.3) * actual[0] * rest[0].inverse() * point +
                        S(.7) * actual[3] * rest[3].inverse() * point).eval();
    check((before - after).norm() < tolerance * S(10), "Identity scale transfer changed skin point");
  }
  // Establish that the fixture distinguishes nominal rotations from polar rotations.
  const auto posed = frame(input, 3);
  const auto affine = matrix_oracle(posed);
  Eigen::JacobiSVD<Mat3<S>> svd(affine[3].template block<3, 3>(0, 0),
                               Eigen::ComputeFullU | Eigen::ComputeFullV);
  check((svd.matrixU() * svd.matrixV().transpose() - orientation_oracle(posed)[3]).norm() > S(.01),
        "Fixture does not exercise hierarchy-induced shear");
  // TargetRest is an explicit alternative, not a silent removal of animation scales.
  options.scale_mode = RetargetScaleMode::TargetRest;
  auto fixed = retarget(input, skeleton, map, options).motion;
  for (std::size_t f = 0; f < fixed.frames(); ++f)
    for (int j = 0; j < 4; ++j)
      check(fixed.frame(f)[j].scale == skeleton->joints()[j].rest.scale,
            "TargetRest did not preserve target scale");
  // Unrelated topology, reference orientation, signed target scale, and world alignment.
  auto target_joints = skeleton->joints();
  target_joints[0].parent = -1;
  target_joints[2].parent = 0;
  target_joints[3].parent = 2;
  target_joints[1].parent = 0;
  for (int j = 0; j < 4; ++j) {
    target_joints[j].name = "foreign" + std::to_string(j);
    target_joints[j].rest.rotation = rotation(S(-.17 * (j + 1)), j % 3);
    target_joints[j].rest.scale = Vec3<S>(S(-.7 - .1 * j), S(1.3), S(.6 + .2 * j));
    target_joints[j].rest.translation += Vec3<S>(S(.1), S(-.2), S(.3));
  }
  const auto target = std::make_shared<const SkeletonT<S>>(target_joints);
  const SkeletonMap unrelated{{3, 0, 1, 2}};
  options = {};
  options.source_root = 0;
  options.target_root = 3;
  options.root_scale = .85;
  options.world_alignment = Eigen::Quaterniond(Eigen::AngleAxisd(.43, Eigen::Vector3d::UnitZ()));
  const auto mapped = retarget(input, target, unrelated, options).motion;
  const auto source_ref = rest_pose(skeleton), target_ref = rest_pose(target);
  const auto source_q0 = orientation_oracle(source_ref), target_q0 = orientation_oracle(target_ref);
  const auto source_m0 = matrix_oracle(source_ref), target_m0 = matrix_oracle(target_ref);
  const Mat3<S> alignment = options.world_alignment.cast<S>().toRotationMatrix();
  for (std::size_t f = 0; f < mapped.frames(); ++f) {
    const auto a = frame(input, f), b = frame(mapped, f);
    const auto aq = orientation_oracle(a), bq = orientation_oracle(b);
    const auto am = matrix_oracle(a), bm = matrix_oracle(b);
    for (int j = 0; j < 4; ++j) {
      const int s = unrelated.target_to_source[j];
      const Mat3<S> desired = alignment * aq[s] * source_q0[s].transpose() *
                              alignment.transpose() * target_q0[j];
      check((desired - bq[j]).norm() < tolerance, "Unrelated-rig nominal orientation transfer");
      const Vec3<S> scale = target_ref.local[j].scale.cwiseProduct(
          a.local[s].scale.cwiseQuotient(source_ref.local[s].scale));
      check((scale - b.local[j].scale).norm() < tolerance, "Signed relative scale transfer");
      if (j != options.target_root)
        check(b.local[j].translation == target_ref.local[j].translation,
              "Nonroot translation policy changed");
    }
    const Vec3<S> desired = target_m0[3].template block<3, 1>(0, 3) +
                           S(options.root_scale) * alignment *
                               Vec3<S>(am[0].template block<3, 1>(0, 3) -
                                       source_m0[0].template block<3, 1>(0, 3));
    check((bm[3].template block<3, 1>(0, 3) - desired).norm() < tolerance * S(5),
          "Motion root did not invert the scaled target parent affine transform");
  }
  // Signed source scales are preserved; a current zero is not a division by zero.
  auto reflected_joints = skeleton->joints();
  reflected_joints[2].rest.scale.x() *= -1;
  auto reflected = std::make_shared<const SkeletonT<S>>(reflected_joints);
  auto signed_motion = motion(reflected);
  signed_motion.frame(2)[0].scale.y() = 0;
  options = {};
  options.source_root = options.target_root = 2;
  const auto signed_result = retarget(signed_motion, reflected, map, options).motion;
  for (std::size_t f = 0; f < signed_motion.frames(); ++f)
    for (int j = 0; j < 4; ++j)
      check((signed_motion.frame(f)[j].matrix() - signed_result.frame(f)[j].matrix()).norm() <
                tolerance,
            "Reflection/current zero scale was lost in identity transfer");
  auto zero_joints = skeleton->joints();
  zero_joints[0].rest.scale.x() = 0;
  auto zero_ref = std::make_shared<const SkeletonT<S>>(zero_joints);
  const auto zero_motion = motion(zero_ref);
  rejects([&] { retarget(zero_motion, skeleton, map, options); },
          "Relative transfer accepted a mapped zero reference scale");
  auto partial = map;
  partial.target_to_source[0] = -1;
  auto skipped = retarget(zero_motion, skeleton, partial, options);
  check(skipped.unmapped_target_joints == std::vector<int>{0},
        "An unmapped zero reference scale rejected unrelated mapped joints");
  options.scale_mode = RetargetScaleMode::TargetRest;
  auto zero_fixed = retarget(zero_motion, skeleton, map, options).motion;
  for (std::size_t f = 0; f < zero_fixed.frames(); ++f)
    for (int j = 0; j < 4; ++j)
      check(zero_fixed.frame(f)[j].scale == skeleton->joints()[j].rest.scale,
            "TargetRest needs no source scale division");
  // A singular parent cannot define an arbitrary inverse world-to-local placement.
  auto singular_target_joints = target_joints;
  singular_target_joints[0].rest.scale.z() = 0;
  auto singular_target = std::make_shared<const SkeletonT<S>>(singular_target_joints);
  options.source_root = 0;
  options.target_root = 3;
  rejects([&] { retarget(input, singular_target, unrelated, options); },
          "Singular target parent inverse accepted");
  options.scale_mode = static_cast<RetargetScaleMode>(-1);
  rejects([&] { retarget(input, skeleton, map, options); }, "Unknown scale policy accepted");
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " scaled retarget checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
