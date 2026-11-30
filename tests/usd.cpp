// SPDX-License-Identifier: MPL-2.0
// Interoperability tests use OpenUSD's evaluator as the deformation oracle.
// Fixtures are authored through the SDK, independently of anima::save_usd.
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <anima/usd.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec3h.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/blendShape.h>
#include <pxr/usd/usdSkel/blendShapeQuery.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <set>
#include <type_traits>

using namespace anima;
PXR_NAMESPACE_USING_DIRECTIVE
namespace {
std::size_t checks = 0;
std::string context;
void check(bool value, const std::string &message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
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

GfMatrix4d transform(const GfVec3d &axis, double degrees, const GfVec3d &translation) {
  return GfMatrix4d(GfRotation(axis, degrees), translation);
}
Eigen::Matrix4d canonical_basis(const UsdStageRefPtr &stage) {
  Eigen::Matrix4d c = Eigen::Matrix4d::Identity();
  if (UsdGeomGetStageUpAxis(stage) == UsdGeomTokens->z) {
    c.block<3, 3>(0, 0) << 1, 0, 0, 0, 0, 1, 0, -1, 0;
  }
  c.block<3, 3>(0, 0) *= UsdGeomGetStageMetersPerUnit(stage);
  return c;
}
Eigen::Matrix4d canonical_matrix(const GfMatrix4d &m, const Eigen::Matrix4d &c) {
  Eigen::Matrix4d column;
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      column(row, col) = m[col][row];
  return c * column * c.inverse();
}
Eigen::Vector3d canonical_point(const GfVec3d &p, const Eigen::Matrix4d &c) {
  return c.block<3, 3>(0, 0) * Eigen::Vector3d(p[0], p[1], p[2]);
}

UsdStageRefPtr author_fixture(const std::filesystem::path &path, const TfToken &up) {
  auto stage = UsdStage::CreateNew(path.string());
  check(bool(stage), "SDK fixture stage creation");
  UsdGeomSetStageMetersPerUnit(stage, .01);
  UsdGeomSetStageUpAxis(stage, up);
  stage->SetTimeCodesPerSecond(24);
  stage->SetFramesPerSecond(60); // Deliberately different from time-code units.
  stage->SetStartTimeCode(-24);
  stage->SetEndTimeCode(0);
  auto scene = UsdGeomXform::Define(stage, SdfPath("/Scene"));
  scene.AddTransformOp().Set(transform({0, 0, 1}, 17, {50, -10, 20}));
  auto root = UsdSkelRoot::Define(stage, SdfPath("/Scene/Character"));
  auto placement = root.AddTransformOp();
  placement.Set(transform({1, 0, 0}, 11, {7, 9, -5}));
  placement.Set(transform({1, 0, 0}, 11, {7, 9, -5}), -24);
  placement.Set(transform({1, 0, 0}, 11, {15, 3, 4}), 0);
  auto skel = UsdSkelSkeleton::Define(stage, SdfPath("/Scene/Character/Rig"));
  skel.AddTransformOp().Set(transform({0, 1, 0}, 23, {10, 5, 6}));
  const VtTokenArray joints = {TfToken("root"), TfToken("root/hinge"), TfToken("other")};
  skel.CreateJointsAttr().Set(joints);
  const VtMatrix4dArray rest = {transform({0, 0, 1}, 12, {2, 3, 4}),
                                transform({1, 0, 0}, -19, {0, 15, 5}),
                                transform({0, 1, 0}, 8, {-8, 4, 2})};
  skel.CreateRestTransformsAttr().Set(rest);
  // Intentionally not the concatenated rest pose.
  skel.CreateBindTransformsAttr().Set(VtMatrix4dArray{transform({0, 1, 0}, -10, {5, 1, -2}),
                                                      transform({0, 0, 1}, 31, {8, 17, 3}),
                                                      transform({1, 0, 0}, -7, {-5, 8, 1})});
  auto anim = UsdSkelAnimation::Define(stage, SdfPath("/Scene/Character/Action"));
  anim.CreateJointsAttr().Set(VtTokenArray{joints[1], joints[0]});
  for (int k = 0; k < 3; ++k) {
    const double code = -24 + 12 * k;
    anim.SetTransforms(VtMatrix4dArray{transform({1, 0, 0}, -19 + 35 * k, {0, 15, 5}),
                                       transform({0, 0, 1}, 12 - 15 * k, {2. + 5 * k, 3, 4})},
                       code);
  }
  auto binding = UsdSkelBindingAPI::Apply(root.GetPrim());
  binding.CreateSkeletonRel().SetTargets({skel.GetPath()});
  binding.CreateAnimationSourceRel().SetTargets({anim.GetPath()});
  auto mesh = UsdGeomMesh::Define(stage, SdfPath("/Scene/Character/Surface"));
  mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
  mesh.CreatePointsAttr().Set(VtVec3fArray{{-10, 0, 0}, {12, 3, 0}, {1, 18, 2}});
  mesh.CreateFaceVertexCountsAttr().Set(VtIntArray{3});
  mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2});
  mesh.CreateNormalsAttr().Set(VtVec3fArray{{0, 0, 1}, {0, 0, 1}, {0, 0, 1}});
  mesh.SetNormalsInterpolation(UsdGeomTokens->vertex);
  // This ordinary mesh transform must not be applied to skinned points.
  mesh.AddTransformOp().Set(transform({0, 0, 1}, 30, {9000, 8000, 7000}));
  auto skin = UsdSkelBindingAPI::Apply(mesh.GetPrim());
  skin.CreateJointsAttr().Set(VtTokenArray{joints[1], joints[2], joints[0]});
  skin.CreateGeomBindTransformAttr().Set(transform({0, 1, 0}, 26, {4, -3, 9}));
  skin.CreateJointIndicesPrimvar(false, 3).Set(VtIntArray{0, 1, 2, 0, 1, 2, 0, 1, 2});
  skin.CreateJointWeightsPrimvar(false, 3).Set(
      VtFloatArray{.6f, .1f, .3f, .15f, .65f, .2f, .1f, .25f, .65f});
  auto wide = UsdSkelBlendShape::Define(stage, SdfPath("/Scene/Character/Wide"));
  wide.CreateOffsetsAttr().Set(VtVec3fArray{{-3, 0, 0}, {4, 0, 0}, {0, 1, 0}});
  wide.CreateNormalOffsetsAttr().Set(VtVec3fArray{{.1f, 0, 0}, {0, .2f, 0}, {.1f, .1f, 0}});
  auto curl = UsdSkelBlendShape::Define(stage, SdfPath("/Scene/Character/Curl"));
  curl.CreatePointIndicesAttr().Set(VtIntArray{1});
  curl.CreateOffsetsAttr().Set(VtVec3fArray{{0, -2, 7}});
  auto half = curl.CreateInbetween(TfToken("half"));
  half.SetWeight(.5f);
  half.SetOffsets(VtVec3fArray{{0, 3, 2}});
  skin.CreateBlendShapesAttr().Set(VtTokenArray{TfToken("wide"), TfToken("curl")});
  skin.CreateBlendShapeTargetsRel().SetTargets({wide.GetPath(), curl.GetPath()});
  anim.CreateBlendShapesAttr().Set(VtTokenArray{TfToken("curl"), TfToken("wide")});
  anim.CreateBlendShapeWeightsAttr().Set(VtFloatArray{-.2f, .25f}, -24);
  anim.GetBlendShapeWeightsAttr().Set(VtFloatArray{.5f, .75f}, -12);
  anim.GetBlendShapeWeightsAttr().Set(VtFloatArray{1.2f, 1.4f}, 0);
  check(stage->GetRootLayer()->Save(), "SDK fixture save");
  return stage;
}

struct Oracle {
  UsdStageRefPtr stage;
  UsdSkelSkeleton skeleton;
  UsdSkelCache cache;
  UsdSkelSkeletonQuery query;
  Eigen::Matrix4d basis;
  Oracle(const UsdStageRefPtr &s, const UsdSkelSkeleton &skel)
      : stage(s), skeleton(skel), basis(canonical_basis(s)) {
    for (const auto &prim : stage->Traverse())
      if (prim.IsA<UsdSkelRoot>())
        check(cache.Populate(UsdSkelRoot(prim), UsdPrimDefaultPredicate), "SDK cache population");
    query = cache.GetSkelQuery(skeleton);
    check(bool(query), "SDK skeleton query");
  }
  std::vector<Eigen::Matrix4d> joints(double seconds, bool at_rest = false) {
    UsdGeomXformCache xf(UsdTimeCode(seconds * stage->GetTimeCodesPerSecond()));
    VtMatrix4dArray world;
    check(query.ComputeJointWorldTransforms(&world, &xf, at_rest), "SDK joint evaluation");
    std::vector<Eigen::Matrix4d> result;
    for (const auto &m : world)
      result.push_back(canonical_matrix(m, basis));
    return result;
  }
  std::vector<Eigen::Vector3d> points(const UsdGeomMesh &mesh, double seconds) {
    const UsdTimeCode time(seconds * stage->GetTimeCodesPerSecond());
    VtVec3fArray points;
    check(mesh.GetPointsAttr().Get(&points, time), "SDK mesh points");
    auto skin = cache.GetSkinningQuery(mesh.GetPrim());
    check(bool(skin), "SDK skin query");
    UsdSkelBlendShapeQuery shapes{UsdSkelBindingAPI(mesh.GetPrim())};
    if (shapes && shapes.GetNumBlendShapes()) {
      VtFloatArray animated, mapped, weights;
      VtUIntArray shape_indices, subshape_indices;
      check(query.GetAnimQuery().ComputeBlendShapeWeights(&animated, time), "SDK shape animation");
      check(bool(skin.GetBlendShapeMapper()) &&
                skin.GetBlendShapeMapper()->Remap(animated, &mapped),
            "SDK shape-name mapping");
      check(shapes.ComputeSubShapeWeights(mapped, &weights, &shape_indices, &subshape_indices),
            "SDK inbetween weights");
      check(shapes.ComputeDeformedPoints(weights, shape_indices, subshape_indices,
                                         shapes.ComputeBlendShapePointIndices(),
                                         shapes.ComputeSubShapePointOffsets(), points),
            "SDK shape deformation");
    }
    if (skin.HasJointInfluences()) {
      VtMatrix4dArray skin_matrices;
      check(query.ComputeSkinningTransforms(&skin_matrices, time), "SDK skinning transforms");
      check(skin.ComputeSkinnedPoints(skin_matrices, &points, time), "SDK skinning evaluation");
    }
    UsdGeomXformCache xf(time);
    const auto world = xf.GetLocalToWorldTransform(skin.HasJointInfluences() ? skeleton.GetPrim()
                                                                             : mesh.GetPrim());
    std::vector<Eigen::Vector3d> result;
    for (const auto &p : points)
      result.push_back(canonical_point(world.Transform(GfVec3d(p)), basis));
    return result;
  }
};

template <class S>
void check_points(const Matrix<S> &actual, const std::vector<Eigen::Vector3d> &expected,
                  const std::string &where, double tolerance = 3e-5) {
  check(std::size_t(actual.rows()) == expected.size(), where + " vertex count");
  for (std::size_t i = 0; i < expected.size(); ++i)
    check((actual.row(Eigen::Index(i)).template cast<double>().transpose() - expected[i]).norm() <
              tolerance,
          where + " deformed vertex " + std::to_string(i));
}

template <class S> void import_oracle(const std::filesystem::path &path) {
  context = "import " + path.filename().string();
  UsdReadReport report;
  auto c = load_usd<S>(path, {}, &report);
  auto stage = UsdStage::Open(path.string());
  auto skel = UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath("/Scene/Character/Rig")));
  Oracle oracle(stage, skel);
  const auto mesh = UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")));
  UsdOptions shot;
  shot.geometry_sample_time = -.37;
  const auto snapshot = load_usd<S>(path, shot);
  check(snapshot.clips.empty() && snapshot.skeleton->size() == 1 && snapshot.meshes.size() == 1,
        "Single-frame USD snapshot");
  check_points(snapshot.meshes[0].positions, oracle.points(mesh, *shot.geometry_sample_time),
               "Source-evaluated snapshot");
  check(c.meshes.size() == 1 && c.clips.size() == 1, "imported fixture mesh and clip");
  check(report.joint_paths == std::vector<std::string>({"root", "root/hinge", "other"}),
        "reported original joint paths");
  check(report.source_skeleton_path == skel.GetPath().GetString() &&
            report.meters_per_unit == .01 && report.time_codes_per_second == 24 &&
            report.up_axis == UsdGeomGetStageUpAxis(stage).GetString(),
        "reported source metadata");
  const auto &clip = c.clips.front();
  check(std::abs(clip.start + 1) < 1e-12 && std::abs(clip.end) < 1e-12,
        "time-code conversion preserves negative origin independently of FPS");
  check(report.sampled_frames >= 61 && report.sampled_values > 0, "sample accounting");
  const auto &native_mesh = c.meshes.front();
  check(native_mesh.morph_targets.size() >= 3, "inbetween represented by native morph targets");
  for (int f = 0; f <= 60; f += 4) {
    const double time = -1 + f / 60.;
    const auto pose = sample(clip, time);
    const auto globals = forward_kinematics(pose);
    const auto expected = oracle.joints(time);
    for (std::size_t j = 0; j < report.joint_paths.size(); ++j) {
      const int index = c.skeleton->find_joint(report.joint_paths[j]);
      check(index >= 0, "imported original joint identity");
      check((globals[std::size_t(index)].template cast<double>() - expected[j]).norm() < 3e-5,
            "SDK joint equivalence including sparse rest fallback and world placement");
    }
    check_points(deform_mesh(native_mesh, pose).positions, oracle.points(mesh, time),
                 "import SDK oracle");
  }
  UsdOptions explicit_paths;
  explicit_paths.skeleton_path = skel.GetPath().GetString();
  explicit_paths.animation_paths = {"/Scene/Character/Action"};
  auto selected = load_usd<S>(path, explicit_paths);
  check_points(deform_mesh(selected.meshes.front(), sample(selected.clips.front(), -.5)).positions,
               oracle.points(mesh, -.5), "explicit selection");
}

template <class S> CharacterT<S> native_character() {
  std::vector<JointT<S>> joints(4);
  joints[0].name = "hinge";
  joints[0].parent = 2; // Parent appears later in the native array.
  joints[0].rest.translation = Vec3<S>(S(.1), S(.45), S(.05));
  joints[0].rest.rotation = rotation_exp(Vec3<S>(S(.15), S(0), S(0)));
  joints[1].name = "other";
  joints[1].rest.translation = Vec3<S>(S(-.2), S(.1), S(.3));
  joints[2].name = "base";
  joints[2].rest.translation = Vec3<S>(S(.4), S(.3), S(-.2));
  joints[2].rest.rotation = rotation_exp(Vec3<S>(S(0), S(.35), S(0)));
  joints[3].name = "surface";
  joints[3].rest.translation = Vec3<S>(S(80), S(90), S(100));
  CharacterT<S> c;
  c.name = "SDK-consumed character";
  c.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  auto rest = rest_pose(c.skeleton);
  const auto globals = forward_kinematics(rest);
  SkinnedMeshT<S> mesh;
  mesh.name = "native_surface";
  mesh.mesh_node = 3;
  mesh.positions.resize(3, 3);
  mesh.positions << S(-.2), S(0), S(0), S(.3), S(.05), S(0), S(.1), S(.4), S(.1);
  mesh.normals.resize(3, 3);
  mesh.normals.rowwise() = Vec3<S>::UnitZ().transpose();
  mesh.triangles.resize(1, 3);
  mesh.triangles << 0, 1, 2;
  mesh.joint_nodes = {0, 2, 1};
  TransformT<S> bind;
  bind.translation = Vec3<S>(S(.1), S(.2), S(-.1));
  bind.rotation = rotation_exp(Vec3<S>(S(.1), S(.2), S(.3)));
  for (int joint : mesh.joint_nodes)
    mesh.inverse_bind.push_back(globals[std::size_t(joint)].inverse() * bind.matrix());
  mesh.weights.resize(3, 3);
  mesh.weights << S(.5), S(.3), S(.2), S(.1), S(.8), S(.1), S(.2), S(.3), S(.5);
  for (int i = 0; i < 2; ++i) {
    MorphTargetT<S> morph;
    morph.positions = Matrix<S>::Zero(3, 3);
    morph.positions(i, i) = S(.08);
    morph.positions(2, 2) = S(.03 * (i + 1));
    mesh.morph_targets.push_back(morph);
  }
  mesh.morph_defaults = {S(.1), S(.2)};
  c.meshes.push_back(mesh);
  MotionClipT<S> clip;
  clip.skeleton = c.skeleton;
  clip.name = "move";
  clip.start = -1;
  clip.end = .5;
  AnimationChannelT<S> translation;
  translation.joint = 2;
  translation.times = {-1, -.5, .5};
  translation.values.resize(3, 3);
  translation.values << S(.4), S(.3), S(-.2), S(.6), S(.4), S(.1), S(.8), S(.2), S(.3);
  clip.channels.push_back(translation);
  AnimationChannelT<S> rotation;
  rotation.joint = 0;
  rotation.property = ChannelProperty::Rotation;
  rotation.times = {-1, -.25, .5};
  rotation.values.resize(3, 4);
  for (int k = 0; k < 3; ++k)
    rotation.values.row(k) =
        rotation_exp(Vec3<S>(S(.15 + .3 * k), S(0), S(0))).coeffs().transpose();
  clip.channels.push_back(rotation);
  AnimationChannelT<S> morph;
  morph.joint = 3;
  morph.property = ChannelProperty::MorphWeights;
  morph.times = {-1, -.5, .5};
  morph.values.resize(3, 2);
  morph.values << S(-.2), S(.2), S(.6), S(.1), S(1.2), S(.9);
  clip.channels.push_back(morph);
  clip.morph_defaults[3] = mesh.morph_defaults;
  c.clips.push_back(clip);
  validate(c);
  return c;
}

template <class S> void export_oracle(const std::filesystem::path &out) {
  const auto c = native_character<S>();
  const auto package =
      out / (std::is_same_v<S, float> ? "portable-float.usdz" : "portable-double.usdz");
  auto packed = save_usd(package, c);
  auto unpacked = load_usd<S>(package);
  check(packed.bytes == std::filesystem::file_size(package) &&
            unpacked.clips.size() == c.clips.size() && unpacked.meshes.size() == c.meshes.size(),
        "USDZ character readback");
  for (std::size_t i = 0; i < c.meshes.size(); ++i)
    if (c.meshes[i].material.base_color_image)
      check(unpacked.meshes[i].material.base_color_image &&
                unpacked.meshes[i].material.base_color_image->rgba ==
                    c.meshes[i].material.base_color_image->rgba,
            "Packaged USDZ texture readback");
  for (bool z_up : {false, true}) {
    const auto path = out / (std::string(std::is_same<S, float>::value ? "float" : "double") +
                             (z_up ? "-z.usdc" : "-y.usda"));
    UsdWriteOptions options;
    options.up_axis = z_up ? "Z" : "Y";
    options.meters_per_unit = z_up ? .01 : 1;
    context = "write " + path.filename().string();
    const auto report = save_usd(path, c, options);
    check(report.bytes > 0 && report.sampled_frames >= 91 &&
              std::isfinite(report.max_float_absolute_error),
          "export size, samples, and precision reporting");
    context = "SDK read " + path.filename().string();
    auto stage = UsdStage::Open(path.string());
    check(bool(stage), "independent SDK opens exported file");
    check(UsdGeomGetStageUpAxis(stage).GetString() == options.up_axis &&
              UsdGeomGetStageMetersPerUnit(stage) == options.meters_per_unit,
          "explicit exported units and up axis");
    UsdSkelSkeleton skel;
    UsdGeomMesh mesh;
    for (const auto &prim : stage->Traverse()) {
      if (prim.IsA<UsdSkelSkeleton>()) {
        check(!skel, "one exported skeleton");
        skel = UsdSkelSkeleton(prim);
      }
      if (prim.IsA<UsdGeomMesh>()) {
        check(!mesh, "one exported mesh");
        mesh = UsdGeomMesh(prim);
      }
    }
    check(bool(skel) && bool(mesh), "exported SDK schemas");
    Oracle oracle(stage, skel);
    VtStringArray names;
    check(skel.GetPrim().GetAttribute(TfToken("anima:jointNames")).Get(&names) &&
              names.size() == c.skeleton->size(),
          "source joint names identify independently reordered export joints");
    for (int f = 0; f <= 90; f += 5) {
      const double time = -1 + f / 60.;
      const auto pose = sample(c.clips[0], time);
      const auto globals = forward_kinematics(pose);
      const auto expected = oracle.joints(time);
      check(expected.size() == names.size(), "SDK exported joint count");
      for (std::size_t j = 0; j < names.size(); ++j) {
        const int original = c.skeleton->find_joint(names[j]);
        check(original >= 0, "exported joint maps to original identity");
        check((globals[std::size_t(original)].template cast<double>() - expected[j]).norm() < 3e-5,
              "SDK exported joint transforms with arbitrary original order");
      }
      check_points(deform_mesh(c.meshes[0], pose).positions, oracle.points(mesh, time),
                   "export SDK oracle");
    }
    context = "reimport " + path.filename().string();
    auto copy = load_usd<S>(path);
    check(copy.clips.size() == 1 && std::abs(copy.clips[0].start + 1) < 1e-12 &&
              std::abs(copy.clips[0].end - .5) < 1e-12,
          "exported timeline remains absolute");
    context = "second import/export " + path.filename().string();
    const auto second_path = out / (path.stem().string() + "-again" + path.extension().string());
    save_usd(second_path, copy, options);
    const auto repeated = load_usd<S>(second_path);
    std::set<std::string> names_after_repeat;
    for (const auto &joint : repeated.skeleton->joints())
      check(names_after_repeat.insert(joint.name).second,
            "helper joint names remain unique after repeated import/export");
    check(repeated.meshes.size() == 1 && repeated.clips.size() == 1,
          "repeated interchange retains mesh and animation");
    check_points(deform_mesh(repeated.meshes[0], sample(repeated.clips[0], -.5)).positions,
                 oracle.points(mesh, -.5), "second interchange SDK oracle");
  }
}

template <class S> void multiple_clips(const std::filesystem::path &out) {
  const auto path = out / (std::string(std::is_same<S, float>::value ? "float" : "double") +
                           "-multiple-clips.usda");
  context = "separate clip timelines " + path.filename().string();
  auto c = native_character<S>();
  auto second = c.clips.front();
  second.name = "second";
  second.start += 3;
  second.end += 3;
  for (auto &channel : second.channels) {
    for (auto &time : channel.times)
      time += 3;
    if (channel.property == ChannelProperty::Translation)
      channel.values.col(2).array() += S(.6);
  }
  c.clips.push_back(second);
  save_usd(path, c);
  UsdOptions options;
  options.animation_paths = {"/Character/Animation_0", "/Character/Animation_1"};
  const auto imported = load_usd<S>(path, options);
  check(imported.clips.size() == 2, "two explicitly selected animation clips");
  auto stage = UsdStage::Open(path.string());
  auto root = stage->GetPrimAtPath(SdfPath("/Character"));
  auto variants = root.GetVariantSets().GetVariantSet("animation");
  for (std::size_t i = 0; i < c.clips.size(); ++i) {
    const auto &original = c.clips[i];
    const auto &copy = imported.clips[i];
    check(copy.name == original.name && copy.start == original.start && copy.end == original.end,
          "individual clip bounds survive a wider stage playback range");
    check(variants.SetVariantSelection("clip_" + std::to_string(i)), "SDK animation variant");
    Oracle oracle(stage, UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath("/Character/Skeleton"))));
    const auto mesh = UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Character/Mesh_0")));
    for (double fraction : {0., .5, 1.}) {
      const double time = original.start + fraction * (original.end - original.start);
      const auto sdk = oracle.points(mesh, time);
      check_points(deform_mesh(c.meshes[0], sample(original, time)).positions, sdk,
                   "SDK-selected exported clip");
      check_points(deform_mesh(imported.meshes[0], sample(copy, time)).positions, sdk,
                   "imported separately selected clip");
    }
  }
}

// Use the upstream Mesh primitives unchanged. The same upstream file also
// contains analytical Cube/Cylinder shapes, which this adapter explicitly does
// not tessellate. Deactivate only those non-Mesh bindings in a retained test copy.
template <class S> void upstream_oracle(const std::filesystem::path &path) {
  context = "upstream " + path.filename().string();
  auto stage = UsdStage::Open(path.string());
  UsdReadReport report;
  UsdOptions options;
  options.fps = 48;
  auto c = load_usd<S>(path, options, &report);
  auto skel = UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath(report.source_skeleton_path)));
  Oracle oracle(stage, skel);
  check(c.meshes.size() >= 3 && c.clips.size() == 1, "upstream polygon mesh coverage");
  for (double code : {1., 7.5, 15., 22.5, 30.}) {
    const double time = code / stage->GetTimeCodesPerSecond();
    const auto pose = sample(c.clips.front(), time);
    for (const auto &mesh : c.meshes) {
      check(mesh.mesh_node >= 0 && std::size_t(mesh.mesh_node) < c.source_node_names.size(),
            "upstream mesh source identity");
      const auto source = UsdGeomMesh(
          stage->GetPrimAtPath(SdfPath(c.source_node_names[std::size_t(mesh.mesh_node)])));
      check(bool(source), "upstream source Mesh exists");
      const auto points = oracle.points(source, time);
      VtIntArray corners;
      check(source.GetFaceVertexIndicesAttr().Get(&corners), "upstream polygon corners");
      std::vector<Eigen::Vector3d> expanded;
      for (int index : corners) {
        check(index >= 0 && std::size_t(index) < points.size(), "upstream corner point index");
        expanded.push_back(points[std::size_t(index)]);
      }
      check_points(deform_mesh(mesh, pose).positions, expanded, "upstream SDK oracle");
    }
  }
}
void prepare_upstream(const std::filesystem::path &source, const std::filesystem::path &out) {
  const auto input = source / "pxr/usd/usdSkel/testenv/testUsdSkelBakeSkinning/lbs.usda";
  auto upstream = UsdStage::Open(input.string());
  check(bool(upstream), "upstream fixture exists");
  const auto path = out / "upstream-lbs-meshes.usda";
  check(upstream->GetRootLayer()->Export(path.string()), "upstream fixture copy");
  auto stage = UsdStage::Open(path.string());
  UsdSkelCache cache;
  for (const auto &prim : stage->Traverse())
    if (prim.IsA<UsdSkelRoot>())
      check(cache.Populate(UsdSkelRoot(prim), UsdPrimDefaultPredicate), "upstream binding cache");
  std::vector<UsdPrim> analytical_shapes;
  for (const auto &prim : stage->Traverse())
    if (!prim.IsA<UsdGeomMesh>() && cache.GetSkinningQuery(prim))
      analytical_shapes.push_back(prim);
  check(!analytical_shapes.empty(), "upstream non-Mesh bindings identified");
  for (const auto &prim : analytical_shapes)
    prim.SetActive(false);
  check(stage->GetRootLayer()->Save(), "upstream mesh-only test copy save");
  upstream_oracle<float>(path);
  upstream_oracle<double>(path);
}

void influence_variants(const std::filesystem::path &out) {
  for (bool constant : {false, true}) {
    const auto path =
        out / (constant ? "sdk-constant-influences.usda" : "sdk-five-influences.usda");
    auto stage = author_fixture(path, UsdGeomTokens->y);
    auto skin = UsdSkelBindingAPI(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")));
    if (constant) {
      skin.CreateJointIndicesPrimvar(true, 3).Set(VtIntArray{0, 1, 2});
      skin.CreateJointWeightsPrimvar(true, 3).Set(VtFloatArray{.2f, .3f, .5f});
    } else {
      // Duplicate palette entries still contribute and must be accumulated.
      VtIntArray indices;
      VtFloatArray weights;
      for (int point = 0; point < 3; ++point) {
        for (int joint : {0, 1, 2, 0, 2})
          indices.push_back(joint);
        for (float weight : {.15f, .2f, .25f, .15f, .25f})
          weights.push_back(weight);
      }
      skin.CreateJointIndicesPrimvar(false, 5).Set(indices);
      skin.CreateJointWeightsPrimvar(false, 5).Set(weights);
    }
    check(stage->GetRootLayer()->Save(), "influence variant save");
    import_oracle<float>(path);
    import_oracle<double>(path);
  }
}

void morph_only(const std::filesystem::path &out) {
  const auto path = out / "sdk-morph-only.usda";
  auto stage = author_fixture(path, UsdGeomTokens->z);
  auto mesh = UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")));
  auto skin = UsdSkelBindingAPI(mesh.GetPrim());
  mesh.GetPrim().RemoveProperty(skin.GetJointIndicesAttr().GetName());
  mesh.GetPrim().RemoveProperty(skin.GetJointWeightsAttr().GetName());
  bool reset = false;
  auto transforms = mesh.GetOrderedXformOps(&reset);
  check(transforms.size() == 1, "morph-only mesh placement op");
  transforms[0].Set(transform({0, 0, 1}, 30, {25, 10, 5}), -24);
  transforms[0].Set(transform({0, 0, 1}, 30, {35, 5, 20}), 0);
  check(stage->GetRootLayer()->Save(), "morph-only fixture save");
  import_oracle<float>(path);
  import_oracle<double>(path);
}

void material_alpha(const std::filesystem::path &out) {
  context = "material alpha semantics";
  auto c = native_character<double>();
  auto image = std::make_shared<Image>();
  image->width = image->height = 1;
  image->rgba = {20, 80, 170, 30};
  auto &m = c.meshes[0].material;
  m.base_color_image = image;
  m.base_color[3] = .2;
  c.meshes[0].texcoords = Matrix<double>::Zero(3, 2);
  for (bool zero_mask : {false, true}) {
    m.alpha_mode = zero_mask ? AlphaMode::Mask : AlphaMode::Opaque;
    m.alpha_cutoff = 0;
    const auto path = out / (zero_mask ? "zero-mask.usda" : "opaque-texture.usda");
    save_usd(path, c);
    auto stage = UsdStage::Open(path.string());
    const auto prim = stage->GetPrimAtPath(SdfPath("/Character/Mesh_0"));
    const auto material = UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial();
    check(bool(material), "SDK bound preview material");
    const auto shader = material.ComputeSurfaceSource();
    check(bool(shader), "SDK preview shader");
    const auto opacity = shader.GetInput(TfToken("opacity"));
    float value = -1;
    check(bool(opacity) && opacity.Get(&value) && value == 1 && !opacity.HasConnectedSource(),
          "opaque and zero-threshold Mask ignore constant and texture alpha");
    const auto diffuse = shader.GetInput(TfToken("diffuseColor"));
    check(bool(diffuse) && diffuse.HasConnectedSource(), "opaque texture RGB retained");
    auto copied = load_usd(path);
    check(copied.meshes.size() == 1 && copied.meshes[0].material.base_color_image &&
              copied.meshes[0].material.base_color_image->rgba == image->rgba,
          "opaque texture pixel bytes retained through import");
    check(copied.meshes[0].material.alpha_mode == AlphaMode::Opaque,
          "opaque appearance retained after import");
  }
  m.unlit = true;
  m.mag_filter = 9728;
  m.alpha_mode = AlphaMode::Opaque;
  const auto unlit_file = out / "unlit.usda";
  save_usd(unlit_file, c);
  auto unlit = load_usd(unlit_file);
  check(unlit.meshes[0].material.unlit && unlit.meshes[0].material.mag_filter == 9728 &&
            unlit.meshes[0].material.base_color.head<3>().isApprox(m.base_color.head<3>(), 1e-6) &&
            unlit.meshes[0].material.base_color_image->rgba == image->rgba,
        "unlit texture and sampler intent round trip");
  m.alpha_mode = AlphaMode::Mask;
  m.alpha_cutoff = -.1;
  rejects([&] { save_usd(out / "negative-mask.usda", c); }, "negative Mask cutoff rejected");
}

void failed_replacement(const std::filesystem::path &out) {
  context = "failed stage replacement";
  const auto original = native_character<double>();
  auto changed = original;
  changed.clips.front().name = "replacement";
  for (const auto *extension : {".usda", ".usdc"}) {
    const auto path = out / (std::string("failed-replacement") + extension);
    auto bytes = [&]() {
      std::ifstream in(path, std::ios::binary);
      return std::string(std::istreambuf_iterator<char>(in), {});
    };
    save_usd(path, original);
    const auto baseline = bytes();
    for (std::size_t cap : {1, 400}) {
      UsdWriteOptions options;
      options.max_values = cap;
      rejects([&] { save_usd(path, changed, options); }, "USD budget must stop the save");
      check(!baseline.empty() && bytes() == baseline &&
                load_usd(path).clips.front().name == original.clips.front().name,
            "preserve bytes and readable original clip after a budget failure");
    }
    save_usd(path, changed);
    check(load_usd(path).clips.front().name == changed.clips.front().name,
          "successful retry replaces the original clip");
  }
}

void invalid_inputs(const std::filesystem::path &path, const std::filesystem::path &out) {
  context = "invalid inputs";
  for (double fps : {0., -1., std::numeric_limits<double>::quiet_NaN()}) {
    UsdOptions options;
    options.fps = fps;
    rejects([&] { load_usd(path, options); }, "invalid import rate rejected");
  }
  UsdOptions options;
  options.skeleton_path = "/Scene/Missing";
  rejects([&] { load_usd(path, options); }, "missing selected skeleton rejected");
  options = {};
  options.animation_paths = {"/Scene/Missing"};
  rejects([&] { load_usd(path, options); }, "missing selected animation rejected");
  options = {};
  options.max_vertices = 2;
  rejects([&] { load_usd(path, options); }, "vertex budget enforced");
  options = {};
  options.max_nodes = 1;
  rejects([&] { load_usd(path, options); }, "node budget enforced");
  options = {};
  options.max_values = 1;
  rejects([&] { load_usd(path, options); }, "value budget enforced");
  options = {};
  options.max_file_bytes = 1;
  rejects([&] { load_usd(path, options); }, "file budget enforced");
  const auto c = native_character<double>();
  UsdWriteOptions write;
  write.up_axis = "X";
  rejects([&] { save_usd(out / "invalid-axis.usda", c, write); }, "invalid export axis rejected");
  write = {};
  write.meters_per_unit = 0;
  rejects([&] { save_usd(out / "invalid-units.usda", c, write); }, "invalid export units rejected");
  write = {};
  write.max_values = 1;
  rejects([&] { save_usd(out / "invalid-budget.usda", c, write); }, "export budget enforced");
  auto distant = c;
  distant.clips[0].channels.clear();
  distant.clips[0].start = distant.clips[0].end = 1e307;
  validate(distant);
  rejects([&] { save_usd(out / "overflow-timecode.usda", distant); },
          "finite native time overflowing USD time codes rejected");

  auto invalid_fixture = [&](const std::string &name, auto mutate) {
    const auto invalid_path = out / ("invalid-" + name + ".usda");
    auto stage = author_fixture(invalid_path, UsdGeomTokens->y);
    mutate(stage);
    check(stage->GetRootLayer()->Save(), "invalid fixture save");
    rejects([&] { load_usd(invalid_path); }, (name + " rejected").c_str());
  };
  invalid_fixture("joint-order", [](const UsdStageRefPtr &stage) {
    UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath("/Scene/Character/Rig")))
        .GetJointsAttr()
        .Set(VtTokenArray{TfToken("root/hinge"), TfToken("root"), TfToken("other")});
  });
  invalid_fixture("bind-count", [](const UsdStageRefPtr &stage) {
    UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath("/Scene/Character/Rig")))
        .GetBindTransformsAttr()
        .Set(VtMatrix4dArray{GfMatrix4d(1)});
  });
  invalid_fixture("joint-shear", [](const UsdStageRefPtr &stage) {
    auto attr = UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath("/Scene/Character/Rig")))
                    .GetRestTransformsAttr();
    VtMatrix4dArray rest;
    check(attr.Get(&rest) && rest.size() == 3, "rest transforms for shear fixture");
    GfMatrix4d shear(1);
    shear[0][1] = .25;
    rest[1] = shear;
    attr.Set(rest);
  });
  invalid_fixture("palette-index", [](const UsdStageRefPtr &stage) {
    UsdSkelBindingAPI(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")))
        .GetJointIndicesAttr()
        .Set(VtIntArray{9, 1, 2, 0, 1, 2, 0, 1, 2});
  });
  invalid_fixture("negative-weight", [](const UsdStageRefPtr &stage) {
    UsdSkelBindingAPI(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")))
        .GetJointWeightsAttr()
        .Set(VtFloatArray{-.1f, .5f, .6f, .15f, .65f, .2f, .1f, .25f, .65f});
  });
  invalid_fixture("dual-quaternion", [](const UsdStageRefPtr &stage) {
    UsdSkelBindingAPI(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")))
        .CreateSkinningMethodAttr()
        .Set(TfToken("dualQuaternion"));
  });
  {
    const auto source = out / "invalid-dual-quaternion.usda";
    auto stage = UsdStage::Open(source.string());
    std::string original;
    check(stage->GetRootLayer()->ExportToString(&original), "Source layer serialization");
    const auto skel = UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath("/Scene/Character/Rig")));
    const auto mesh = UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")));
    Oracle oracle(stage, skel);
    UsdOptions snap;
    snap.geometry_sample_time = -.31;
    snap.skeleton_path = skel.GetPath().GetString();
    snap.animation_paths = {oracle.query.GetAnimQuery().GetPrim().GetPath().GetString()};
    const auto output = load_usd(source, snap);
    check_points(output.meshes.at(0).positions, oracle.points(mesh, *snap.geometry_sample_time),
                 "Dual quaternion skin with a selected source animation");
    std::string after;
    check(stage->GetRootLayer()->ExportToString(&after) && original == after,
          "Selecting snapshot animation preserves source layer");
  }
  invalid_fixture("animated-geometry-bind", [](const UsdStageRefPtr &stage) {
    auto attr = UsdSkelBindingAPI(stage->GetPrimAtPath(SdfPath("/Scene/Character/Surface")))
                    .GetGeomBindTransformAttr();
    attr.Set(GfMatrix4d(1), -24);
    attr.Set(transform({1, 0, 0}, 20, {2, 3, 4}), 0);
  });
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2)
      throw std::runtime_error("usage: anima_test_usd output-directory [OpenUSD-source-directory]");
    const std::filesystem::path out = argv[1];
    std::filesystem::create_directories(out);
    for (const auto &axis : {UsdGeomTokens->y, UsdGeomTokens->z}) {
      const auto path = out / ("sdk-" + axis.GetString() + ".usda");
      author_fixture(path, axis);
      import_oracle<float>(path);
      import_oracle<double>(path);
    }
    {
      const auto path = out / "animated-topology.usda";
      const auto stage = UsdStage::CreateNew(path.string());
      UsdGeomSetStageMetersPerUnit(stage, 1);
      auto mesh = UsdGeomMesh::Define(stage, SdfPath("/Surface"));
      mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
      mesh.CreatePointsAttr().Set(VtVec3fArray{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, 0);
      mesh.GetPointsAttr().Set(VtVec3fArray{{0, 0, 0}, {2, 0, 0}, {2, 1, 0}, {0, 1, 0}}, 24);
      mesh.CreateFaceVertexCountsAttr().Set(VtIntArray{3}, 0);
      mesh.GetFaceVertexCountsAttr().Set(VtIntArray{4}, 24);
      mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2}, 0);
      mesh.GetFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3}, 24);
      check(stage->GetRootLayer()->Save(), "Skelless topology fixture");
      UsdOptions shot;
      shot.geometry_sample_time = 0.;
      auto a = load_usd(path, shot);
      shot.geometry_sample_time = 1.;
      auto b = load_usd(path, shot);
      check(a.meshes[0].triangles.rows() == 1 && b.meshes[0].triangles.rows() == 2 &&
                std::abs(b.meshes[0].positions.col(0).maxCoeff() - 2) < 1e-8,
            "Sampled changes to point positions and polygon topology");
    }
    export_oracle<float>(out);
    export_oracle<double>(out);
    multiple_clips<float>(out);
    multiple_clips<double>(out);
    influence_variants(out);
    morph_only(out);
    material_alpha(out);
    failed_replacement(out);
    invalid_inputs(out / "sdk-Y.usda", out);
    if (argc > 2)
      prepare_upstream(argv[2], out);
    std::cout << checks << " USD SDK interoperability checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks (" << context << "): " << e.what() << '\n';
    return 1;
  }
}
