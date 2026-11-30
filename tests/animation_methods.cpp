// SPDX-License-Identifier: MPL-2.0
#include <anima/animation_methods.h>
#include <anima/controller_methods.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace anima;
int checks = 0;
void check(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
}
const MethodDiagnostic &diagnostic(const MethodDiagnostics &value, const std::string &name) {
  for (const auto &measurement : value.measurements)
    if (measurement.name == name)
      return measurement;
  throw std::runtime_error("Expected method diagnostic missing");
}
template <class F> void rejects(F operation, const char *message) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, message);
}
template <class S> S tolerance() {
  return std::is_same_v<S, float> ? S(3e-4) : S(1e-9);
}
template <class S> std::shared_ptr<const SkeletonT<S>> skeleton(bool different = false) {
  std::vector<JointT<S>> joints(3);
  joints[0].name = "root";
  joints[1].name = "arm";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(0, different ? S(1.1) : S(1), 0);
  joints[2].name = "tip";
  joints[2].parent = 1;
  joints[2].rest.translation = Vec3<S>(1, 0, 0);
  return std::make_shared<const SkeletonT<S>>(joints);
}
template <class S> void same_pose(const PoseT<S> &a, const PoseT<S> &b) {
  check(compatible(*a.skeleton, *b.skeleton), "Equivalent pose skeletons");
  check(a.local.size() == b.local.size(), "Equivalent pose sizes");
  for (std::size_t j = 0; j < a.local.size(); ++j)
    check(a.local[j].matrix().isApprox(b.local[j].matrix(), tolerance<S>()),
          "Adapter preserves native pose transforms");
  check(a.morph_weights.size() == b.morph_weights.size(), "Equivalent morph node layout");
  for (const auto &entry : a.morph_weights) {
    const auto &other = b.morph_weights.at(entry.first);
    check(entry.second.size() == other.size(), "Equivalent morph channel layout");
    for (std::size_t i = 0; i < other.size(); ++i)
      check(std::abs(entry.second[i] - other[i]) < tolerance<S>(),
            "Adapter preserves native morph values");
  }
}
template <class S> MotionAssetT<S> asset() {
  MotionAssetT<S> result;
  result.id = "translated-turn";
  result.motion.skeleton = skeleton<S>();
  result.motion.start = 2;
  result.motion.interval = .1;
  for (int f = 0; f < 11; ++f) {
    auto pose = rest_pose(result.motion.skeleton);
    pose.local[0].translation = Vec3<S>(S(.2 * f), S(1), 0);
    pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(std::acos(-1.0) / 2), Vec3<S>::UnitY()));
    result.motion.local.insert(result.motion.local.end(), pose.local.begin(), pose.local.end());
  }
  ContactTrackT<S> contacts;
  contacts.skeleton = result.motion.skeleton;
  contacts.start = 2;
  contacts.end = 3;
  contacts.contacts = {{2, 2.2, 2.35, Vec3<S>(1, 2, 0), {}}};
  result.contacts = contacts;
  return result;
}
template <class S> SkinnedMeshT<S> mesh(const PoseT<S> &bind) {
  SkinnedMeshT<S> result;
  result.mesh_node = 0;
  result.positions.resize(4, 3);
  result.positions << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
  result.triangles.resize(4, 3);
  result.triangles << 0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3;
  result.normals = vertex_normals(result.positions, result.triangles);
  result.joint_nodes = {0, 1};
  const auto globals = forward_kinematics(bind);
  result.inverse_bind = {globals[0].inverse(), globals[1].inverse()};
  result.weights.resize(4, 2);
  result.weights << 1, 0, .25, .75, 0, 1, .6, .4;
  return result;
}
template <class S> void blending_test() {
  const auto rig = skeleton<S>();
  auto a = rest_pose(rig), b = a, c = a;
  a.morph_weights[0] = {S(.1), S(.8)};
  b.morph_weights[0] = {S(.9), S(.2)};
  c.morph_weights[0] = {S(.5), S(.6)};
  b.local[0].translation = Vec3<S>(4, 0, 0);
  c.local[0].translation = Vec3<S>(0, 3, 0);
  b.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(2), Vec3<S>::UnitZ()));
  c.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(-.4), Vec3<S>::UnitX()));
  BlendRequestT<S> request;
  request.poses = {a, b, c};
  request.weights = {S(1), S(2), S(3)};
  request.masks = {{S(1), S(.2), S(0)}, {S(.5), S(1), S(0)}, {S(.8), S(.4), S(0)}};
  const auto weighted = make_weighted_blend_method<S>();
  check(!weighted.descriptor().id.empty() && weighted.descriptor().version == 1,
        "Native method supplies a stable versioned identity");
  same_pose(weighted(request).result,
            weighted_blend(request.poses, request.weights, request.masks));
  check(weighted(request).result.local[2].matrix().isApprox(a.local[2].matrix(), tolerance<S>()),
        "Unweighted joint preserves the first pose");

  request.poses = {a, b};
  request.weights = {S(3), S(1)};
  request.masks.clear();
  const auto pairwise = make_pairwise_blend_method<S>();
  same_pose(pairwise(request).result, blend(a, b, S(.25)));
  check(!pairwise(request).result.local[1].matrix().isApprox(
            weighted(request).result.local[1].matrix(), S(.005)),
        "SLERP and weighted quaternion averaging remain distinct algorithms");
  request.masks = {{S(1), S(.2), S(0)}, {S(.5), S(.6), S(0)}};
  // Expected pair weights: root .5/(3+.5), arm .6/(.6+.6), tip 0.
  const std::vector<S> fractions{S(1.0 / 7), S(.5), S(0)};
  same_pose(pairwise(request).result, blend(a, b, S(1), fractions));
  check(std::abs(pairwise(request).result.morph_weights.at(0)[0] - S(.1 + .8 / 7)) < tolerance<S>(),
        "Morphs follow the same node mask as transforms");

  bool called = false;
  auto descriptor = weighted.descriptor();
  auto callback = [&](const BlendRequestT<S> &r) {
    called = true;
    return weighted_blend(r.poses, r.weights, r.masks);
  };
  decltype(make_weighted_blend_method<S>()) custom(descriptor, callback);
  same_pose(custom(request).result, weighted(request).result);
  check(called, "Custom blending dispatch");
  auto invalid_descriptor = descriptor;
  invalid_descriptor.version = 0;
  rejects([&] { BlendMethodAdapterT<S> bad(invalid_descriptor, callback); },
          "Nonpositive method schema version rejected");
  descriptor.capabilities.clear();
  decltype(make_weighted_blend_method<S>()) unsupported(descriptor, callback);
  called = false;
  rejects([&] { unsupported(request); }, "Unsupported blending capability rejected");
  check(!called, "Capability rejection precedes custom blending dispatch");

  const auto invalid_request = [&](const BlendRequestT<S> &invalid) {
    called = false;
    rejects([&] { custom(invalid); }, "Invalid blending request rejected");
    check(!called, "Malformed blending input rejected before callback");
  };
  auto invalid = request;
  invalid.weights = {S(0), S(0)};
  invalid_request(invalid);
  invalid = request;
  invalid.weights[0] = S(-1);
  invalid_request(invalid);
  invalid = request;
  invalid.weights[0] = std::numeric_limits<S>::quiet_NaN();
  invalid_request(invalid);
  invalid = request;
  invalid.poses[1] = rest_pose(skeleton<S>(true));
  invalid.weights[1] = 0;
  invalid_request(invalid);
  invalid = request;
  invalid.poses[1].morph_weights[0].pop_back();
  invalid_request(invalid);
  invalid = request;
  invalid.masks[1].pop_back();
  invalid_request(invalid);
  invalid = request;
  invalid.masks[1][0] = S(1.1);
  invalid_request(invalid);
  invalid = request;
  invalid.poses.clear();
  invalid_request(invalid);
  invalid = request;
  invalid.poses.push_back(c);
  invalid.weights.push_back(1);
  invalid.masks.push_back({});
  rejects([&] { pairwise(invalid); }, "Pairwise adapter rejects more than two poses");

  const auto invalid_output = [&](PoseT<S> result) {
    decltype(make_weighted_blend_method<S>()) bad(
        weighted.descriptor(), [result](const BlendRequestT<S> &) { return result; });
    rejects([&] { bad(request); }, "Invalid custom blended pose rejected");
  };
  auto broken = a;
  broken.local.pop_back();
  invalid_output(broken);
  broken = a;
  broken.morph_weights.clear();
  invalid_output(broken);
  broken = rest_pose(skeleton<S>(true));
  broken.morph_weights = a.morph_weights;
  invalid_output(broken);
  broken = a;
  broken.local[0].translation.x() = std::numeric_limits<S>::quiet_NaN();
  invalid_output(broken);
}
template <class S> void deformation_test() {
  auto bind = rest_pose(skeleton<S>());
  auto source = mesh(bind);
  auto pose = bind;
  pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.8), Vec3<S>::UnitZ()));
  DeformationRequestT<S> request{&source, pose, {}};
  request.options.normals = NormalOutput::PreserveInput;
  for (const auto method : {SkinningMethod::LinearBlend, SkinningMethod::DualQuaternion}) {
    const auto adapter = make_deformation_method<S>(method);
    const auto actual = adapter(request).result.mesh;
    const auto native = deform_mesh(source, pose, method);
    check(actual.positions.isApprox(native.positions, tolerance<S>()),
          "Deformation adapter matches native positions");
    check(actual.normals.isApprox(native.normals, tolerance<S>()),
          "Deformation adapter preserves requested normal policy");
    check(actual.tangents.size() == 0, "Missing source tangents remain absent");
  }
  request.options.normals = NormalOutput::Geometric;
  const auto lbs = make_deformation_method<S>(SkinningMethod::LinearBlend);
  const auto geometric = lbs(request).result.mesh;
  check(geometric.normals.isApprox(vertex_normals(geometric.positions, source.triangles),
                                   tolerance<S>()),
        "Explicit geometric normals follow the deformed surface");
  DeltaMushOptions mush_options;
  mush_options.iterations = 2;
  mush_options.rotation_smoothing = .3;
  const auto model = prepare_delta_mush(source, bind, mush_options);
  const auto mush = make_delta_mush_method<S>(model);
  const auto actual_mush = mush(request).result.mesh;
  const auto native_mush = deform_delta_mush(model, pose);
  check(actual_mush.positions.isApprox(native_mush.positions, tolerance<S>()),
        "Prepared deformation adapter matches native Delta Mush");
  check(actual_mush.normals.isApprox(native_mush.normals, tolerance<S>()),
        "Prepared deformation retains native geometric normals");
  check(!diagnostic(lbs(request).diagnostics, "rank_deficient_vertices").value,
        "Uncomputed rank diagnostics remain unavailable for skinning");
  check(diagnostic(mush(request).diagnostics, "rank_deficient_vertices").value.has_value(),
        "Prepared deformation declares observed rank diagnostics");

  auto common = bind;
  common.local[0].translation = Vec3<S>(2, 3, -1);
  common.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitY()));
  request.pose = common;
  Matrix<S> expected(source.positions.rows(), 3);
  for (Eigen::Index v = 0; v < expected.rows(); ++v)
    expected.row(v) = (common.local[0].rotation * source.positions.row(v).transpose() +
                       common.local[0].translation)
                          .transpose();
  for (const auto &method : {lbs, make_deformation_method<S>(SkinningMethod::DualQuaternion), mush})
    check(method(request).result.mesh.positions.isApprox(expected, tolerance<S>()),
          "All deformation methods preserve a common rigid transformation");

  auto equivalent = source;
  request.mesh = &equivalent;
  check(mush(request).result.mesh.positions.isApprox(expected, tolerance<S>()),
        "Prepared mesh compatibility is structural, not pointer identity");
  equivalent.positions(0, 0) += S(.1);
  rejects([&] { mush(request); }, "Prepared mesh position mismatch rejected");
  equivalent = source;
  equivalent.weights(0, 0) = S(.9);
  equivalent.weights(0, 1) = S(.1);
  rejects([&] { mush(request); }, "Prepared binding mismatch rejected");
  equivalent = source;
  equivalent.inverse_bind[0](0, 3) += S(.1);
  rejects([&] { mush(request); }, "Prepared inverse bind mismatch rejected");
  equivalent = source;
  std::swap(equivalent.triangles(0, 1), equivalent.triangles(0, 2));
  rejects([&] { mush(request); }, "Prepared topology mismatch rejected");
  request.mesh = &source;
  request.options.normals = NormalOutput::PreserveInput;
  rejects([&] { mush(request); }, "Prepared deformation rejects unsupported normal policy");
  request.options.normals = NormalOutput::Geometric;
  request.pose = rest_pose(skeleton<S>(true));
  rejects([&] { mush(request); }, "Prepared deformation rejects incompatible rest skeleton");
  request.pose = common;
  request.pose.local[0].scale.x() = S(1.2);
  rejects([&] { mush(request); }, "Prepared deformation rejects nonrigid skin maps");
  rejects([&] { make_deformation_method<S>(SkinningMethod::DualQuaternion)(request); },
          "Dual quaternion method rejects nonrigid skin maps");
  check(lbs(request).result.mesh.positions.allFinite(), "Linear blending retains affine support");
  bool affine_called = false;
  DeformationMethodAdapterT<S> rigid_only(
      make_deformation_method<S>(SkinningMethod::DualQuaternion).descriptor(),
      [&](const DeformationRequestT<S> &r) {
        affine_called = true;
        return lbs(r).result;
      });
  rejects([&] { rigid_only(request); }, "Unsupported affine skin map capability rejected");
  check(!affine_called, "Affine capability rejection precedes custom deformation dispatch");

  request.pose = common;
  bool called = false;
  DeformationMethodAdapterT<S> custom(lbs.descriptor(), [&](const DeformationRequestT<S> &r) {
    called = true;
    return lbs(r).result;
  });
  auto missing = request;
  missing.mesh = nullptr;
  rejects([&] { custom(missing); }, "Missing mesh rejected");
  check(!called, "Missing mesh rejected before custom callback");
  auto descriptor = lbs.descriptor();
  descriptor.capabilities.clear();
  DeformationMethodAdapterT<S> unsupported(descriptor, [&](const DeformationRequestT<S> &r) {
    called = true;
    return lbs(r).result;
  });
  rejects([&] { unsupported(request); }, "Unsupported deformation capabilities rejected");
  check(!called, "Deformation capability checks precede dispatch");
  const auto invalid_output = [&](DeformationResultT<S> result) {
    DeformationMethodAdapterT<S> bad(lbs.descriptor(),
                                     [result](const DeformationRequestT<S> &) { return result; });
    rejects([&] { bad(request); }, "Invalid custom deformed mesh rejected");
  };
  auto broken = lbs(request).result;
  broken.mesh.positions.conservativeResize(3, 3);
  invalid_output(broken);
  broken = lbs(request).result;
  broken.mesh.normals(0, 0) = std::numeric_limits<S>::quiet_NaN();
  invalid_output(broken);
  broken = lbs(request).result;
  broken.rank_deficient_vertices = {int(source.positions.rows())};
  broken.rank_diagnostics_available = true;
  invalid_output(broken);

  auto with_tangents = source;
  with_tangents.tangents.resize(with_tangents.positions.rows(), 4);
  for (Eigen::Index i = 0; i < with_tangents.positions.rows(); ++i) {
    const Vec3<S> normal = with_tangents.normals.row(i).transpose();
    with_tangents.tangents.row(i).template head<3>() = normal.unitOrthogonal().transpose();
    with_tangents.tangents(i, 3) = 1;
  }
  request.mesh = &with_tangents;
  request.options.normals = NormalOutput::PreserveInput;
  check(lbs(request).result.mesh.tangents.isApprox(deform_mesh(with_tangents, common).tangents,
                                                   tolerance<S>()),
        "Transported tangent directions and handedness match native deformation");
  request.options.normals = NormalOutput::Geometric;
  rejects([&] { mush(request); }, "Prepared deformation rejects requested tangent preservation");
  request.options.tangents = false;
  check(mush(request).result.mesh.tangents.size() == 0,
        "Explicit tangent omission allows prepared deformation substitution");
  check(lbs(request).result.mesh.tangents.size() == 0,
        "Explicit tangent omission also applies to linear blending");
  request.options.tangents = true;

  auto morph_source = source;
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(4, 3);
  morph.positions.col(2).setConstant(S(.2));
  morph_source.morph_targets = {morph};
  morph_source.morph_defaults = {S(.25)};
  const auto morph_model = prepare_delta_mush(morph_source, bind, mush_options);
  const auto morph_method = make_delta_mush_method<S>(morph_model);
  request.mesh = &morph_source;
  request.pose = bind;
  check(morph_method(request).result.mesh.positions.isApprox(
            Matrix<S>(source.positions + S(.25) * morph.positions), tolerance<S>()),
        "Prepared morph value remains part of the fixed rest shape");
  request.pose.morph_weights[0] = {S(.5)};
  rejects([&] { morph_method(request); }, "Changed prepared morph values rejected");
  request.pose = bind;
  morph_source.morph_targets[0].positions(0, 0) += S(.1);
  rejects([&] { morph_method(request); }, "Changed prepared morph geometry rejected");
}
template <class S> void features_test() {
  auto motion = asset<S>();
  FeatureRequestT<S> request;
  request.asset = &motion;
  request.time = 2.4;
  request.options.joints = {2};
  request.options.windows = {-.1, 0};
  request.options.orientations = true;
  request.options.contacts = true;
  request.options.trajectory_times = {.2};
  const auto method = make_feature_method<S>();
  auto result = method(request).result;
  check(result.values.isApprox(motion_features(motion, request.time, request.options),
                               tolerance<S>()),
        "Feature adapter matches native extraction");
  check(result.layout == motion_feature_layout(motion, request.options, "m"),
        "Returned feature schema matches declared extraction layout");
  // The root moves along world +X at two metres/second while facing +X.
  // Relative feature axes are the heading axes at the query time, even for
  // the earlier window. This analytic vector tests order and reference frames.
  FeatureVectorT<S> expected(37);
  expected << 1, 1, -.2, 0, 0, 2, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 2, 1, 0, 0, 0, 1, 0, 0, 0, 0,
      2, 0, 1, 0, 0, .4, 0, 0, 1;
  check(result.values.isApprox(expected, tolerance<S>()),
        "Feature values follow window/joint/root/trajectory order and query heading");
  check(
      result.layout.size() == 37 && result.layout[0].unit == "m" &&
          result.layout[3].unit == "m/s" && result.layout[6].unit == "1" &&
          result.layout[12].unit == "1" && result.layout[29].unit == "rad/s" &&
          result.layout[30].unit == "m",
      "Feature metadata distinguishes lengths, speeds, orientations, contacts, and angular rates");
  check(result.layout[30].frame != result.layout[0].frame,
        "World root height does not claim the joint heading-relative frame");
  request.options.root_relative = false;
  const auto world = method(request).result;
  check(std::abs(world.values[3] - S(2)) < tolerance<S>() &&
            std::abs(world.values[5]) < tolerance<S>(),
        "World feature velocities keep world axes");
  check(world.layout[0].frame != result.layout[0].frame,
        "Coordinate-frame choice changes feature metadata");
  request.options.root_relative = true;
  request.length_unit = "cm";
  const auto relabeled = method(request).result;
  check(relabeled.values.isApprox(result.values, tolerance<S>()),
        "Feature unit labels do not silently rescale values");
  check(relabeled.layout[0].unit == "cm" && relabeled.layout[3].unit == "cm/s",
        "Feature length labels propagate to derivative dimensions");
  request.length_unit = "m";
  request.time = motion.motion.end() + 10;
  check(diagnostic(method(request).diagnostics, "query_time").value == request.time,
        "Feature diagnostics report the actual request time");
  check(method(request).result.values.isApprox(
            motion_features(motion, motion.motion.end(), request.options), tolerance<S>()),
        "Feature query endpoint clamping remains native behavior");
  request.time = 2.4;

  bool called = false;
  FeatureMethodAdapterT<S> custom(method.descriptor(), [&](const FeatureRequestT<S> &r) {
    called = true;
    return method(r).result;
  });
  const auto invalid_request = [&](const FeatureRequestT<S> &r) {
    called = false;
    rejects([&] { custom(r); }, "Invalid feature request rejected");
    check(!called, "Invalid feature input rejected before custom dispatch");
  };
  auto invalid = request;
  invalid.asset = nullptr;
  invalid_request(invalid);
  invalid = request;
  invalid.time = std::numeric_limits<double>::quiet_NaN();
  invalid_request(invalid);
  invalid = request;
  invalid.options.joints = {99};
  invalid_request(invalid);
  invalid = request;
  invalid.options.windows.clear();
  invalid_request(invalid);
  invalid = request;
  invalid.length_unit.clear();
  invalid_request(invalid);
  auto partial = motion;
  partial.contacts->start = 2.2;
  partial.contacts->end = 2.35;
  auto query_partial = request;
  query_partial.asset = &partial;
  check(
      method(query_partial)
          .result.values.isApprox(
              motion_features(partial, query_partial.time, query_partial.options), tolerance<S>()),
      "Feature adapter accepts a partial observation window and preserves unknowns");
  auto stale = motion;
  stale.contacts->detection_valid = false;
  invalid = request;
  invalid.asset = &stale;
  invalid_request(invalid);
  stale = motion;
  stale.contacts->skeleton = skeleton<S>(true);
  invalid_request(invalid);
  auto descriptor = method.descriptor();
  descriptor.capabilities.clear();
  FeatureMethodAdapterT<S> unsupported(descriptor, [&](const FeatureRequestT<S> &) {
    called = true;
    return result;
  });
  called = false;
  rejects([&] { unsupported(request); }, "Unsupported feature capabilities rejected");
  check(!called, "Feature capability checks precede dispatch");

  const auto invalid_output = [&](FeatureResultT<S> output) {
    FeatureMethodAdapterT<S> bad(method.descriptor(),
                                 [output](const FeatureRequestT<S> &) { return output; });
    rejects([&] { bad(request); }, "Malformed custom features rejected");
  };
  auto broken = result;
  broken.values.conservativeResize(broken.values.size() - 1);
  invalid_output(broken);
  broken = result;
  broken.values[0] = std::numeric_limits<S>::infinity();
  invalid_output(broken);
  broken = result;
  std::swap(broken.layout[0], broken.layout[1]);
  invalid_output(broken);
  broken = result;
  broken.layout[0].unit = "cm";
  invalid_output(broken);
  broken = result;
  broken.layout[0].frame = "world";
  invalid_output(broken);
  request.expected_layout = {{"root_height", "m", "world"}};
  FeatureMethodAdapterT<S> height(method.descriptor(), [](const FeatureRequestT<S> &r) {
    FeatureResultT<S> output;
    output.values =
        FeatureVectorT<S>::Constant(1, sample(r.asset->motion, r.time).local[0].translation.y());
    output.layout = r.expected_layout;
    return output;
  });
  check(height(request).result.values[0] == S(1), "Explicit custom feature schema accepted");
  rejects([&] { method(request); }, "Native feature adapter rejects an incompatible custom schema");
}
void same_measurements(const EvaluationResult &a, const EvaluationResult &b) {
  check(a.metrics.size() == b.metrics.size(), "Native metric series count");
  check(a.warnings == b.warnings, "Native measurement warnings retained");
  for (std::size_t k = 0; k < a.metrics.size(); ++k) {
    const auto &x = a.metrics[k];
    const auto &y = b.metrics[k];
    check(x.name == y.name && x.unit == y.unit && x.element_kind == y.element_kind &&
              x.settings == y.settings && x.input_id == y.input_id &&
              x.reference_id == y.reference_id,
          "Native metric identity, units, settings, and provenance retained");
    check(x.samples.size() == y.samples.size(), "Native metric observation count");
    for (std::size_t i = 0; i < x.samples.size(); ++i)
      check(x.samples[i].frame == y.samples[i].frame && x.samples[i].time == y.samples[i].time &&
                x.samples[i].element == y.samples[i].element &&
                std::abs(x.samples[i].value - y.samples[i].value) < 1e-10,
            "Native measurement values and observation locations retained");
  }
}
template <class S> void measurements_test() {
  const auto source = asset<S>();
  auto reference = source.motion;
  for (std::size_t f = 0; f < reference.frames(); ++f)
    reference.frame(f)[0].translation.y() += S(.25);
  MeasurementRequestT<S> request;
  request.context.motion = &source.motion;
  request.context.reference = &reference;
  request.context.input_id = "candidate";
  request.context.reference_id = "reference";
  request.context.options.transition_frames = {3, 7};
  const auto method = make_measurement_method<S>();
  auto result = method(request).result;
  same_measurements(result, evaluate_motion(request.context));
  const auto &position_error = result.metrics.front();
  check(position_error.name == "joint_position_error" &&
            std::abs(summarize(position_error).mean.value() - .25) < double(tolerance<S>()),
        "Known vertical reference offset produces a quarter-metre error");
  check(position_error.samples.front().time == 2 && position_error.samples.back().time == 3,
        "Measurement observations use the original nonzero timeline");

  bool called = false;
  MeasurementMethodAdapterT<S> custom(method.descriptor(), [&](const MeasurementRequestT<S> &r) {
    called = true;
    return evaluate_motion(r.context);
  });
  const auto invalid_request = [&](const MeasurementRequestT<S> &r) {
    called = false;
    rejects([&] { custom(r); }, "Invalid measurement request rejected");
    check(!called, "Malformed measurement input rejected before custom dispatch");
  };
  auto invalid = request;
  invalid.context.motion = nullptr;
  invalid_request(invalid);
  auto wrong_grid = reference;
  wrong_grid.start += .01;
  invalid = request;
  invalid.context.reference = &wrong_grid;
  invalid_request(invalid);
  wrong_grid = reference;
  wrong_grid.interval *= 2;
  invalid_request(invalid);
  wrong_grid = reference;
  wrong_grid.skeleton = skeleton<S>(true);
  invalid_request(invalid);
  invalid = request;
  invalid.context.options.length_scale = 0;
  invalid_request(invalid);
  invalid = request;
  invalid.context.options.joints = {1, 1};
  invalid_request(invalid);
  auto descriptor = method.descriptor();
  descriptor.capabilities.clear();
  MeasurementMethodAdapterT<S> unsupported(descriptor, [&](const MeasurementRequestT<S> &) {
    called = true;
    return result;
  });
  called = false;
  rejects([&] { unsupported(request); }, "Unsupported metric capabilities rejected");
  check(!called, "Measurement capabilities checked before dispatch");

  const auto invalid_output = [&](EvaluationResult output) {
    MeasurementMethodAdapterT<S> bad(method.descriptor(),
                                     [output](const MeasurementRequestT<S> &) { return output; });
    rejects([&] { bad(request); }, "Malformed custom metric output rejected");
  };
  auto broken = result;
  broken.metrics[0].unit = "cm";
  invalid_output(broken);
  broken = result;
  broken.metrics[0].samples[0].time += .01;
  invalid_output(broken);
  broken = result;
  broken.metrics[0].samples[0].frame += 1;
  invalid_output(broken);
  broken = result;
  broken.metrics[0].samples[0].element += 1;
  invalid_output(broken);
  broken = result;
  broken.metrics[0].samples[0].value = std::numeric_limits<double>::quiet_NaN();
  invalid_output(broken);
  broken = result;
  broken.metrics[0].input_id = "different-input";
  invalid_output(broken);
  broken = result;
  broken.metrics.pop_back();
  invalid_output(broken);

  request.context.reference = nullptr;
  request.context.reference_id.clear();
  request.context.options.derivatives = false;
  request.context.options.transition_frames.clear();
  check(method(request).result.metrics.empty(),
        "No requested observations is a valid empty result");
  auto single_frame = source.motion;
  single_frame.local.resize(single_frame.skeleton->size());
  request.context.motion = &single_frame;
  request.context.options.derivatives = true;
  const auto unavailable = method(request).result;
  check(unavailable.metrics.empty() && unavailable.warnings.size() == 3,
        "Unavailable derivatives remain absent with native warnings");
  check(method(request).diagnostics.warnings == unavailable.warnings,
        "Unavailable measurement warnings reach shared diagnostics");
  request.context.motion = &source.motion;
  request.context.options.derivatives = false;
  ContactScheduleT<S> contacts;
  contacts.skeleton = source.motion.skeleton;
  contacts.start = source.motion.start;
  contacts.end = source.motion.end();
  AttachmentT<S> attachment;
  attachment.begin = 2.2;
  attachment.end = 2.6;
  attachment.fade_in = .1;
  attachment.fade_out = .1;
  attachment.local_target.joint = 2;
  attachment.local_target.position = Vec3<S>(1, 2, 0);
  contacts.attachments.push_back(attachment);
  request.context.contacts = &contacts;
  const auto contact_result = method(request).result;
  same_measurements(contact_result, evaluate_motion(request.context));
  check(contact_result.metrics[1].samples.empty() && contact_result.metrics[3].samples.empty(),
        "Unspecified contact orientations produce valid empty series");
  check(!summarize(contact_result.metrics[1]).mean,
        "Missing orientation observations are not reported as zero error");
  request.context.contacts = nullptr;
  MetricDefinition custom_metric;
  custom_metric.name = "signed_height_change";
  custom_metric.unit = "m";
  custom_metric.element_kind = "frame";
  custom_metric.samples = {{2, -1}};
  request.expected_metrics = std::vector<MetricDefinition>{custom_metric};
  MeasurementMethodAdapterT<S> signed_metric(
      method.descriptor(), [](const MeasurementRequestT<S> &r) {
        MetricSeries metric;
        metric.name = "signed_height_change";
        metric.unit = "m";
        metric.element_kind = "frame";
        metric.input_id = r.context.input_id;
        metric.reference_id = r.context.reference_id;
        metric.samples = {{2, r.context.motion->start + 2 * r.context.motion->interval, -1, -.5}};
        return EvaluationResult{{metric}, {}};
      });
  check(signed_metric(request).result.metrics[0].samples[0].value == -.5,
        "Custom declared signed measurements remain valid");
  rejects([&] { method(request); }, "Native measurement adapter rejects a custom metric schema");
  request.expected_metrics = std::vector<MetricDefinition>{};
  MeasurementMethodAdapterT<S> empty(
      method.descriptor(), [](const MeasurementRequestT<S> &) { return EvaluationResult{}; });
  check(empty(request).result.metrics.empty(), "Explicitly empty custom metric schema accepted");
}
template <class S> void same_frame(const ControllerFrameT<S> &a, const ControllerFrameT<S> &b) {
  same_pose(a.pose, b.pose);
  check(a.root_owner == b.root_owner &&
            a.root_delta.matrix().isApprox(b.root_delta.matrix(), tolerance<S>()),
        "Controller preserves native root ownership and displacement");
  check(a.events.size() == b.events.size(), "Controller preserves native event count");
  for (std::size_t i = 0; i < a.events.size(); ++i) {
    const auto &x = a.events[i];
    const auto &y = b.events[i];
    check(x.index == y.index && x.name == y.name && x.boundary == y.boundary &&
              x.playback_time == y.playback_time && x.cycle == y.cycle && x.reverse == y.reverse,
          "Controller preserves event boundary, timing, cycle, and direction");
  }
}
template <class S> void controllers_test() {
  auto motion = asset<S>().motion;
  motion.events = {{"support", 2.2, 2.4}, {"step", 2.5, 2.5}};
  PlaybackOptions options;
  options.extract_root = true;
  for (const double speed : {1., -1.}) {
    options.speed = speed;
    auto player = make_player_controller(motion, options);
    PlaybackStateT<S> state;
    for (double dt : {0., .23, .45, .6, .1})
      same_frame(player({{}, dt}).result.frame, update_player(motion, state, dt, options));
    auto checkpoint = player;
    same_frame(player({{}, .17}).result.frame, checkpoint({{}, .17}).result.frame);
    player.reset();
    auto fresh = make_player_controller(motion, options);
    same_frame(player({{}, .31}).result.frame, fresh({{}, .31}).result.frame);
    ControllerRequest invalid;
    invalid.dt = .1;
    invalid.input.parameters["speed"] = 2;
    rejects([&] { player(invalid); },
            "Player rejects runtime keys instead of silently ignoring them");
    same_frame(player({{}, .17}).result.frame, fresh({{}, .17}).result.frame);
  }
  options.speed = 1;
  const auto packed = compress_motion(motion);
  auto packed_player = make_player_controller(packed, options);
  PlaybackStateT<S> packed_state;
  for (double dt : {0., .21, .8, .4})
    same_frame(packed_player({{}, dt}).result.frame,
               update_player(packed, packed_state, dt, options));

  auto second = motion;
  for (std::size_t f = 0; f < second.frames(); ++f)
    second.frame(f)[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitX()));
  StateMachineT<S> machine;
  machine.states = {{"walk", motion, {}, {}}, {"reach", second, {}, {}}};
  StateTransition transition;
  transition.to = 1;
  transition.blend_duration = .3;
  transition.condition = [](const RuntimeInput &input) {
    return input.parameters.at("reach") > .5;
  };
  machine.transitions.push_back(transition);
  auto state_method = make_state_machine_controller(machine);
  StateMachineStateT<S> state;
  ControllerRequest request;
  request.dt = .15;
  for (double trigger : {0., 1., 1., 0.}) {
    request.input.parameters["reach"] = trigger;
    same_frame(state_method(request).result.frame,
               update_state_machine(machine, state, request.input, request.dt));
  }
  BlendTreeT<S> tree;
  tree.clips = {motion, second};
  tree.nodes.resize(3);
  tree.nodes[1].clip = 1;
  tree.nodes[2].kind = BlendNodeKind::Weighted;
  tree.nodes[2].children = {0, 1};
  tree.nodes[2].weights = {S(.4), S(.6)};
  tree.nodes[2].weight_parameters = {"base", "reach"};
  tree.root = 2;
  auto blend_method = make_blend_tree_controller(tree);
  BlendTreeStateT<S> tree_state;
  request.input.parameters = {{"base", .4}, {"reach", .6}};
  for (double dt : {0., .2, .8, .3}) {
    request.dt = dt;
    same_frame(blend_method(request).result.frame,
               update_blend_tree(tree, tree_state, request.input, request.dt));
  }
  auto tree_checkpoint = blend_method;
  request.input.parameters["raech"] = .6;
  rejects([&] { blend_method(request); },
          "Blend tree rejects a misspelled parameter even when expected keys are present");
  request.input.parameters.erase("raech");
  same_frame(blend_method(request).result.frame, tree_checkpoint(request).result.frame);

  const auto rig = skeleton<S>();
  MethodDescriptor custom_descriptor{"Counter controller",
                                     "Value state contract test",
                                     "",
                                     "",
                                     {"controller", "reset", "checkpoint"}};
  struct Counter {
    int value = 5;
  };
  auto operation = [rig, calls = 0](Counter &counter, const ControllerRequest &r) mutable {
    ++counter.value;
    ++calls;
    ControllerStepT<S> step;
    step.frame.pose = rest_pose(rig);
    step.frame.pose.local[0].translation.x() = S(counter.value + 100 * calls);
    const auto found = r.input.parameters.find("mode");
    const int mode = found == r.input.parameters.end() ? 0 : int(found->second);
    if (mode == 1)
      step.accepted = false;
    else if (mode == 2)
      throw std::runtime_error("Deliberate operation failure");
    else if (mode == 3)
      step.frame.pose.skeleton = skeleton<S>(true);
    else if (mode == 4)
      step.frame.root_owner = RootOwnership::Separate;
    else if (mode == 5)
      step.frame.root_delta.translation.x() = 1;
    else if (mode == 6)
      step.frame.root_delta.rotation.coeffs().setZero();
    else if (mode == 7)
      step.frame.events.push_back({0, "", EventBoundary::Begin, 0, 0, false});
    else if (mode == 8)
      step.frame.events.push_back(
          {0, "bad", EventBoundary::Begin, std::numeric_limits<double>::infinity(), 0, false});
    return step;
  };
  ControllerMethodT<S> custom(custom_descriptor, rig, RootOwnership::Pose, Counter{}, operation);
  check(custom({{}, 0}).result.frame.pose.local[0].translation.x() == S(106),
        "Controller advances its owned state and callable state");
  auto copy = custom;
  const auto next = custom({{}, 0}).result.frame;
  same_frame(next, copy({{}, 0}).result.frame);
  check(next.pose.local[0].translation.x() == S(207),
        "Controller checkpoint copies callable state");
  request = {};
  request.input.parameters["mode"] = 1;
  const auto rejected = custom(request);
  check(!rejected.result.accepted && rejected.result.frame.pose.local[0].translation.x() == S(308),
        "Rejected candidate remains available for diagnostics");
  for (int mode = 2; mode <= 8; ++mode) {
    request.input.parameters["mode"] = mode;
    rejects([&] { custom(request); }, "Invalid controller output or exception rejected");
  }
  request = {};
  request.dt = -1;
  rejects([&] { custom(request); }, "Negative controller step rejected");
  request.dt = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { custom(request); }, "Nonfinite controller step rejected");
  request = {};
  request.input.parameters[""] = 1;
  rejects([&] { custom(request); }, "Unnamed controller parameter rejected");
  request.input.parameters = {{"mode", std::numeric_limits<double>::quiet_NaN()}};
  rejects([&] { custom(request); }, "Nonfinite controller input rejected");
  check(custom({{}, 0}).result.frame.pose.local[0].translation.x() == S(308),
        "Rejected, invalid, and throwing steps do not commit owned state");
  custom.reset();
  check(custom({{}, 0}).result.frame.pose.local[0].translation.x() == S(106),
        "Reset restores initial data and mutable callable state");
  auto invalid_descriptor = custom_descriptor;
  invalid_descriptor.capabilities.clear();
  rejects(
      [&] {
        ControllerMethodT<S> bad(invalid_descriptor, rig, RootOwnership::Pose, Counter{},
                                 operation);
      },
      "Controller capability declaration is required");
  std::function<ControllerStepT<S>(Counter &, const ControllerRequest &)> empty;
  rejects(
      [&] {
        ControllerMethodT<S> bad(custom_descriptor, rig, RootOwnership::Pose, Counter{}, empty);
      },
      "Empty controller callable rejected at construction");
}
template <class S> void gait_controller_test() {
  std::vector<JointT<S>> joints(7);
  joints[0].name = "body";
  joints[0].rest.translation.y() = S(1);
  for (int side = 0; side < 2; ++side) {
    const int hip = 1 + 3 * side;
    joints[hip].name = side ? "right_hip" : "left_hip";
    joints[hip].parent = 0;
    joints[hip].rest.translation.x() = side ? S(.15) : S(-.15);
    joints[hip + 1].name = side ? "right_knee" : "left_knee";
    joints[hip + 1].parent = hip;
    joints[hip + 1].rest.translation = Vec3<S>(0, S(-.5), S(.1));
    joints[hip + 2].name = side ? "right_foot" : "left_foot";
    joints[hip + 2].parent = hip + 1;
    joints[hip + 2].rest.translation = Vec3<S>(0, S(-.5), S(-.1));
  }
  const auto rig = setup_gait(rest_pose(std::make_shared<const SkeletonT<S>>(joints)), {3, 6});
  const auto pattern = biped_gait(BipedGait::Walk);
  GaitControl control;
  control.speed = .2;
  control.foot_lift = .04;
  auto method = make_gait_controller(rig, pattern, control);
  ProceduralGaitControllerT<S> native(rig, pattern);
  ControllerRequest request;
  for (const double speed : {.2, .3, -.1}) {
    request.dt = .08;
    request.input.parameters = {{"speed", speed}, {"period", .9}, {"turn_rate", .1}};
    control.speed = speed;
    control.period = .9;
    control.turn_rate = .1;
    const auto actual = method(request).result;
    const auto expected = native.update(control, request.dt);
    check(actual.accepted == expected.accepted, "Gait adapter preserves native step acceptance");
    same_frame(actual.frame, expected);
  }
  auto checkpoint = method;
  request.input.parameters["unrecognized"] = 1;
  rejects([&] { method(request); }, "Gait adapter rejects unknown controls");
  request.input.parameters.erase("unrecognized");
  same_frame(method(request).result.frame, checkpoint(request).result.frame);
  GaitControllerOptions planted_options;
  auto planted_method = make_gait_controller(rig, pattern, control, planted_options);
  ProceduralGaitControllerT<S> planted_native(rig, pattern, planted_options);
  request.dt = 1. / 60;
  for (int f = 0; f < 180; ++f) {
    control.speed = f < 60 ? .2 : f < 120 ? 0 : -.1;
    control.turn_rate = 0;
    request.input.parameters = {{"speed", control.speed}, {"turn_rate", 0}};
    const auto actual = planted_method(request).result;
    const auto expected = planted_native.update(control, request.dt);
    check(actual.accepted == expected.accepted, "Planted adapter preserves step acceptance");
    same_frame(actual.frame, expected);
  }
}
template <class S> void run() {
  blending_test<S>();
  deformation_test<S>();
  features_test<S>();
  measurements_test<S>();
  controllers_test<S>();
  gait_controller_test<S>();
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Animation method contracts: " << checks << " checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
