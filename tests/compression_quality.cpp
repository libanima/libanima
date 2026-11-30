// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#ifdef ANIMA_QUALITY_IO
#include <anima/io.h>
#endif
#include <Eigen/LU>
#include <iostream>
#include <limits>
using namespace anima;
namespace {
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool failed = false;
  try {
    f();
  } catch (const std::exception &) {
    failed = true;
  }
  check(failed, "Expected invalid quality request to fail");
}
template <class S> SampledMotionT<S> chain() {
  std::vector<JointT<S>> joints(9);
  for (int j = 0; j < 9; ++j) {
    joints[j].name = "joint" + std::to_string(j);
    joints[j].parent = j - 1;
    joints[j].rest.translation = Vec3<S>(j ? S(.7) : 0, 0, 0);
  }
  SampledMotionT<S> motion;
  motion.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  motion.name = "Character error fixture";
  motion.start = 2;
  motion.interval = .05;
  for (int f = 0; f < 21; ++f) {
    auto pose = rest_pose(motion.skeleton);
    pose.local[0].translation = Vec3<S>(S(.025 * f), S(.02 * std::sin(.3 * f)), 0);
    for (int j = 0; j < 9; ++j)
      pose.local[j].rotation = Quat<S>(
          Eigen::AngleAxis<S>(S(.13 * std::sin(.19 * f + .3 * j)), Vec3<S>(1, 2, 3).normalized()));
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  }
  motion.events = {{"plant", 2.1, 2.3}, {"release", 2.7, 2.7}};
  motion.morph_weights[8].resize(21, 1);
  for (int f = 0; f < 21; ++f)
    motion.morph_weights[8](f, 0) = S(.5 + .2 * std::sin(.37 * f));
  return motion;
}
template <class S> CharacterT<S> surface_character(const SampledMotionT<S> &motion) {
  CharacterT<S> character;
  character.skeleton = motion.skeleton;
  SkinnedMeshT<S> mesh;
  mesh.mesh_node = 8;
  mesh.name = "surface";
  mesh.positions.resize(4, 3);
  mesh.positions << 4.8, 0, 0, 5.6, 0, 0, 5.6, .4, 0, 4.8, .4, 0;
  mesh.triangles.resize(2, 3);
  mesh.triangles << 0, 1, 2, 0, 2, 3;
  mesh.joint_nodes = {7, 8};
  mesh.weights.resize(4, 2);
  mesh.weights << .8, .2, .2, .8, .1, .9, .7, .3;
  auto rest = forward_kinematics(rest_pose(motion.skeleton));
  mesh.inverse_bind = {rest[7].inverse(), rest[8].inverse()};
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(4, 3);
  morph.positions.col(2).setConstant(S(.35));
  mesh.morph_targets = {morph};
  mesh.morph_defaults = {0};
  character.meshes.push_back(mesh);
  validate(character);
  return character;
}
template <class S> void run() {
  const double tolerance = std::is_same_v<S, float> ? 2e-6 : 1e-10;
  auto motion = chain<S>();
  CompressionQualityOptions q;
  q.joints = {8};
  q.joint_tolerance = tolerance;
  q.subdivisions = 4;
  q.extra_times = {2.017, 2.943, 2.017};
  auto result = compress_motion_quality(motion, q);
  check(result.report.initial.max_joint_error > q.joint_tolerance,
        "Local precision accumulates through a long chain");
  check(result.report.passed && result.report.final.max_joint_error <= q.joint_tolerance,
        "Selected end effector tolerance met");
  check(result.report.restored_tracks > 0, "Failing ancestors restored");
  check(result.report.validation_samples == 83,
        "Sources, subdivisions, and unique extra times checked");
  check(result.report.selected_joints == 1 && result.report.surface_points == 0,
        "Selection counts are exact");
  check(result.report.validation_passes == 2 && result.report.point_evaluations == 332,
        "Validation work reports both source and decoded selected points");
  check(result.motion.events().size() == 2 && result.motion.events()[1].name == "release" &&
            result.motion.start() == 2,
        "Metadata survives refinement");
  for (int i = 0; i < 113; ++i) {
    const double time = motion.start + motion.duration() * double(i) / 112;
    auto a = sample(motion, time), b = sample(result.motion, time);
    check((joint_positions(a)[8] - joint_positions(b)[8]).template cast<double>().norm() <=
              tolerance,
          "Restored dependencies agree at unseen times");
  }
  q.joint_tolerance = 10;
  auto loose = compress_motion_quality(motion, q);
  check(loose.report.restored_tracks == 0 && loose.report.passed, "Passing quantization retained");
  q = {};
  q.joint_tolerance = tolerance;
  check(compress_motion_quality(motion, q).report.selected_joints == 9,
        "Default selection checks all joints");
  q.joints = {0};
  q.joint_tolerance = tolerance;
  auto root_only = compress_motion_quality(motion, q);
  check(root_only.motion.statistics().quantized_tracks > 0,
        "Unrelated descendant tracks remain compressed");
  auto character = surface_character(motion);
  for (auto method : {SkinningMethod::LinearBlend, SkinningMethod::DualQuaternion}) {
    q = {};
    q.check_joints = false;
    q.surfaces = {{0, {}, method}};
    q.surface_tolerance = tolerance;
    auto surface = compress_motion_quality(character, motion, q);
    check(surface.report.surface_points == 4 && surface.report.selected_joints == 0,
          "Empty vertex selection means every selected mesh vertex");
    check(surface.report.initial.max_surface_error > tolerance &&
              surface.report.final.max_surface_error <= tolerance,
          "Actual surface deformation and morph tolerance met");
    for (int i = 0; i < 43; ++i) {
      double time = motion.start + motion.duration() * (i + .37) / 43;
      auto a = deform_mesh(character.meshes[0], sample(motion, time), method).positions;
      auto b = deform_mesh(character.meshes[0], sample(surface.motion, time), method).positions;
      check((a - b).template cast<double>().rowwise().norm().maxCoeff() <= tolerance,
            "Deformed surface retains unseen-time accuracy");
    }
    q.surfaces[0].vertices = {2};
    check(compress_motion_quality(character, motion, q).report.surface_points == 1,
          "Explicit vertex selection retained");
  }
  auto scaled = motion;
  for (std::size_t f = 0; f < scaled.frames(); ++f)
    scaled.frame(f)[0].scale = Vec3<S>::Constant(S(1 + .03 * std::sin(.17 * f)));
  q = {};
  q.check_joints = false;
  q.surfaces = {{0}};
  q.surface_tolerance = tolerance;
  check(compress_motion_quality(character, scaled, q).report.passed,
        "LBS surface validation includes animated scales");
  q.surfaces[0].method = SkinningMethod::DualQuaternion;
  rejects([&] { compress_motion_quality(character, scaled, q); });
  // The custom evaluator checks prepared DDM, independently of the built-in skinning selector.
  auto fixed = motion;
  fixed.morph_weights[8].setConstant(S(.2));
  auto model = prepare_delta_mush(character.meshes[0], sample(fixed, fixed.start));
  CompressionPointEvaluatorT<S> points = [&](const PoseT<S> &p) {
    return deform_delta_mush(model, p).positions;
  };
  q = {};
  q.check_joints = false;
  q.surface_tolerance = tolerance;
  auto mush = compress_motion_quality(fixed, q, {}, points);
  check(mush.report.passed && mush.report.surface_points == 4,
        "Prepared DDM custom surface validated");
  // Quantization can select the other shortest arc near 180 degrees, although endpoints pass.
  std::vector<JointT<S>> bj(2);
  bj[0].name = "root";
  bj[1].name = "tip";
  bj[1].parent = 0;
  bj[1].rest.translation = Vec3<S>(1, 0, 0);
  SampledMotionT<S> branch;
  branch.skeleton = std::make_shared<const SkeletonT<S>>(bj);
  branch.interval = 1;
  auto a = rest_pose(branch.skeleton), b = a;
  a.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.00246), Vec3<S>(1, 2, 3).normalized()));
  b.local[0].rotation =
      a.local[0].rotation *
      Quat<S>(Eigen::AngleAxis<S>(S(3.141592653589793 + 1e-7), Vec3<S>(2, -1, 3).normalized()));
  branch.local = a.local;
  branch.local.insert(branch.local.end(), b.local.begin(), b.local.end());
  auto local = compress_motion(branch);
  check(local.statistics().max_angular_error < 1e-3, "Near-pi endpoint local tolerance passes");
  q = {};
  q.joints = {1};
  q.joint_tolerance = 1e-3;
  auto safe = compress_motion_quality(branch, q);
  check(safe.report.initial.max_joint_error > .1, "Intermediate branch error is detected");
  check(safe.report.final.max_joint_error < 1e-3 && safe.report.restored_tracks > 0,
        "Source rotation restores intermediate path");
  for (int i = 1; i < 91; ++i) {
    const double time = (i + .123) / 92;
    check((joint_positions(sample(branch, time))[1] - joint_positions(sample(safe.motion, time))[1])
                  .norm() < S(1e-5),
          "Unseen near-pi interpolation agrees after fallback");
  }
#ifdef ANIMA_QUALITY_IO
  const auto bundle = compressed_motion_bundle(result.motion);
  check(bundle.metadata.at("version") == 1,
        "Quality compression retains native packed version one");
  auto restored = bundle_compressed_motion<S>(bundle);
  for (int i = 0; i < 33; ++i) {
    const double time = motion.start + i / 32.;
    auto a = sample(result.motion, time), b = sample(restored, time);
    check((joint_positions(a)[8] - joint_positions(b)[8]).norm() == S(0),
          "Quality refined clip survives existing serializer exactly");
    check(a.morph_weights == b.morph_weights, "Morphs survive packed round trip");
  }
#endif
  q = {};
  q.joints = {9};
  rejects([&] { compress_motion_quality(motion, q); });
  q.joints = {2, 2};
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.check_joints = false;
  rejects([&] { compress_motion_quality(motion, q); });
  q.joints = {1};
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.subdivisions = 1;
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.subdivisions = std::numeric_limits<std::size_t>::max();
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.max_validation_samples = 1;
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.max_point_evaluations = 1;
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.extra_times = {motion.end() + .1};
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.extra_times = {std::numeric_limits<double>::quiet_NaN()};
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.surface_tolerance = -1;
  rejects([&] { compress_motion_quality(motion, q); });
  q = {};
  q.surfaces = {{0}};
  rejects([&] { compress_motion_quality(motion, q); });
  q.surfaces = {{1}};
  rejects([&] { compress_motion_quality(character, motion, q); });
  q.surfaces = {{0}, {0}};
  rejects([&] { compress_motion_quality(character, motion, q); });
  q.surfaces = {{0, {4}}};
  rejects([&] { compress_motion_quality(character, motion, q); });
  q.surfaces = {{0, {1, 1}}};
  rejects([&] { compress_motion_quality(character, motion, q); });
  q = {};
  q.check_joints = false;
  CompressionPointEvaluatorT<S> bad = [](const PoseT<S> &) { return Matrix<S>::Zero(1, 2).eval(); };
  rejects([&] { compress_motion_quality(motion, q, {}, bad); });
  bad = [](const PoseT<S> &) {
    return Matrix<S>::Constant(1, 3, std::numeric_limits<S>::infinity()).eval();
  };
  rejects([&] { compress_motion_quality(motion, q, {}, bad); });
  bad = [](const PoseT<S> &) { return Matrix<S>(0, 3); };
  rejects([&] { compress_motion_quality(motion, q, {}, bad); });
  int calls = 0;
  bad = [&](const PoseT<S> &) { return Matrix<S>::Zero(++calls, 3).eval(); };
  rejects([&] { compress_motion_quality(motion, q, {}, bad); });
  const auto certificate_geometry = prepare_deformation_geometry(character);
  const auto short_clip = crop(motion, 0, 3);
  const auto compact = compress_motion(short_clip);
  const auto certified = certify_compression(certificate_geometry, short_clip, compact, 1.);
  check(certified.status == CompressionBoundStatus::WithinTolerance &&
            certified.intervals_checked >= 2,
        "All-vertex compression bound");
  check(certify_compression(certificate_geometry, short_clip, compact, .05, 0).status ==
            CompressionBoundStatus::Unresolved,
        "Insufficient comparison budget certified the motion");
  auto displaced = short_clip;
  displaced.frame(0)[0].translation.x() += S(2);
  const auto violation = certify_compression(certificate_geometry, displaced, compact, .1);
  check(violation.status == CompressionBoundStatus::ExceedsTolerance &&
            violation.measured_max > 1 && violation.witness_time == short_clip.start,
        "Compression witness lost");
  auto single = crop(motion, 0, 1);
  q = {};
  check(compress_motion_quality(single, q).report.validation_samples == 1,
        "Single-frame clip validated once");
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " compression quality checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
