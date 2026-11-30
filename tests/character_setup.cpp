// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <anima/anima.h>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, "Unsupported preparation did not reject");
}
bool has(const CharacterInspection &r, CharacterIssueCode code, int joint = -2, int mesh = -2) {
  for (const auto &i : r.issues)
    if (i.code == code && (joint == -2 || i.joint == joint) && (mesh == -2 || i.mesh == mesh))
      return true;
  return false;
}
template <class S> CharacterT<S> fixture() {
  // Deliberately arbitrary node order; rotated children under anisotropic scale
  // exercise rest-world shear, not just a uniform unit-conversion root.
  std::vector<JointT<S>> joints(3);
  joints[2].name = "root";
  joints[2].rest.scale = Vec3<S>(S(.01), S(.02), S(.03));
  joints[2].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitY()));
  joints[0].name = "arm";
  joints[0].parent = 2;
  joints[0].rest.translation = Vec3<S>(20, 30, 10);
  joints[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()));
  joints[0].rest.scale = Vec3<S>(S(1.2), S(.8), 1);
  joints[1].name = "tip";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(15, 0, 0);
  joints[1].labels = {"fixture.tip"};
  CharacterT<S> c;
  c.name = "scaled fixture";
  c.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  c.source_node_names = {"arm original", "tip original", "root original"};
  c.warnings = {"retained importer warning"};
  SkinnedMeshT<S> m;
  m.name = "skin";
  m.mesh_node = 0;
  m.positions.resize(3, 3);
  m.positions << 0, 0, 0, 10, 0, 0, 0, 10, 0;
  m.normals.resize(3, 3);
  m.normals << 0, 0, 1, 0, 0, 1, 0, 0, 1;
  m.tangents.resize(3, 4);
  m.tangents << 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1;
  m.texcoords.resize(3, 2);
  m.texcoords << 0, 0, 1, 0, 0, 1;
  m.triangles.resize(1, 3);
  m.triangles << 0, 1, 2;
  m.joint_nodes = {2, 0};
  m.inverse_bind = {Mat4<S>::Identity(), Mat4<S>::Identity()};
  m.inverse_bind[1](0, 3) = S(-3);
  m.weights.resize(3, 2);
  m.weights << 1, 0, S(.3), S(.7), 0, 1;
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Constant(3, 3, S(.1));
  morph.normals = Matrix<S>::Zero(3, 3);
  morph.normals.col(1).setConstant(S(.03));
  morph.tangents = Matrix<S>::Zero(3, 3);
  morph.tangents.col(1).setConstant(S(.02));
  m.morph_targets = {morph};
  m.morph_defaults = {S(.25)};
  auto image = std::make_shared<Image>();
  image->width = image->height = 1;
  image->rgba = {120, 160, 200, 255};
  m.material.base_color_image = image;
  m.material.base_color = Eigen::Vector4d(.2, .3, .4, 1);
  c.meshes.push_back(m);
  m.name = "rigid attachment";
  m.mesh_node = 1;
  m.joint_nodes.clear();
  m.inverse_bind.clear();
  m.weights.resize(0, 0);
  c.meshes.push_back(m);
  SampledMotionT<S> motion;
  motion.skeleton = c.skeleton;
  motion.interval = .5;
  for (int f = 0; f < 3; ++f) {
    auto p = rest_pose(c.skeleton);
    p.local[0].rotation = normalized(
        Quat<S>(p.local[0].rotation * Quat<S>(Eigen::AngleAxis<S>(S(.1 * f), Vec3<S>::UnitY()))));
    p.local[2].scale *= S(1 + .05 * f); // Deliberately animated scale, retained separately.
    motion.local.insert(motion.local.end(), p.local.begin(), p.local.end());
  }
  motion.events = {{"fixture", 0, 1}};
  c.clips = {to_clip(motion)};
  validate(c);
  return c;
}
template <class S> void run() {
  const S tolerance = std::is_same<S, float>::value ? S(5e-5) : S(1e-10);
  auto input = fixture<S>();
  const auto original_globals = forward_kinematics(rest_pose(input.skeleton));
  auto inspection = inspect_character(input);
  check(inspection.can_prepare_target && !inspection.rigid_rest, "Scaled target not recognized");
  check(has(inspection, CharacterIssueCode::ShearedRestTransform, 0), "World shear not reported");
  check(has(inspection, CharacterIssueCode::ExistingClips) &&
            has(inspection, CharacterIssueCode::ScaleChannels),
        "Clip ownership not reported");
  auto result = prepare_retarget_target(input);
  const auto &output = result.character;
  check(inspect_character(output).rigid_rest, "Prepared rest is not rigid");
  check(result.rigid_meshes_bound == std::vector<int>{1}, "Rigid attachment conversion report");
  check(output.clips.empty() && result.original_clips.size() == 1,
        "Lost or misassigned existing clips");
  check(result.original_clips[0].skeleton == input.skeleton && input.clips.size() == 1,
        "Input animation ownership changed");
  check(output.source_node_names == input.source_node_names && output.warnings == input.warnings &&
            output.name == input.name,
        "Character metadata changed");
  const auto globals = forward_kinematics(rest_pose(output.skeleton));
  for (std::size_t j = 0; j < globals.size(); ++j) {
    const auto &a = input.skeleton->joints()[j], &b = output.skeleton->joints()[j];
    check(a.name == b.name && a.parent == b.parent && a.labels == b.labels &&
              a.end_site == b.end_site,
          "Hierarchy/labels changed");
    check(b.rest.scale == Vec3<S>::Ones(), "Output scale not exactly one");
    check((globals[j].template block<3, 1>(0, 3) - original_globals[j].template block<3, 1>(0, 3))
                  .norm() < tolerance,
          "Rest joint moved");
  }
  for (std::size_t m = 0; m < input.meshes.size(); ++m) {
    const auto &a = input.meshes[m], &b = output.meshes[m];
    check(a.positions == b.positions && a.normals == b.normals && a.tangents == b.tangents &&
              a.texcoords == b.texcoords && a.triangles == b.triangles,
          "Mesh coordinates/attributes changed");
    check(a.material.base_color_image == b.material.base_color_image &&
              a.material.base_color == b.material.base_color,
          "Material changed");
    if (!a.joint_nodes.empty())
      check(a.weights == b.weights && a.joint_nodes == b.joint_nodes,
            "Existing skin weights changed");
    for (std::size_t k = 0; k < b.joint_nodes.size(); ++k) {
      Mat4<S> expected = a.joint_nodes.empty()
                             ? original_globals[a.mesh_node]
                             : Mat4<S>(original_globals[a.joint_nodes[k]] * a.inverse_bind[k]);
      check((globals[b.joint_nodes[k]] * b.inverse_bind[k] - expected).norm() < tolerance,
            "Independent rest palette oracle failed");
    }
    for (S weight : {S(-.5), S(0), S(.25), S(1), S(2)}) {
      auto p = rest_pose(input.skeleton), q = rest_pose(output.skeleton);
      p.morph_weights[a.mesh_node] = {weight};
      q.morph_weights[b.mesh_node] = {weight};
      auto x = deform_mesh(a, p), y = deform_mesh(b, q);
      check((x.positions - y.positions).norm() < tolerance &&
                (x.normals - y.normals).norm() < tolerance &&
                (x.tangents - y.tangents).norm() < tolerance,
            "Morph or tangent frame changed");
    }
  }
  for (double time : {0., .25, .5, .75, 1.}) {
    auto a = sample(input.clips[0], time), b = sample(result.original_clips[0], time);
    for (std::size_t j = 0; j < a.local.size(); ++j)
      check(a.local[j].matrix() == b.local[j].matrix(), "Original animation changed");
  }
  auto twice = prepare_retarget_target(output);
  for (std::size_t m = 0; m < output.meshes.size(); ++m)
    check((deform_mesh(output.meshes[m], rest_pose(output.skeleton)).positions -
           deform_mesh(twice.character.meshes[m], rest_pose(twice.character.skeleton)).positions)
                  .norm() < tolerance,
          "Repeated preparation drifted");
  check(input.skeleton->joints()[2].rest.scale.x() == S(.01), "Input rest mutated");
  // It must now be accepted by the actual rigid retargeting algorithm.
  SampledMotionT<S> rest_motion;
  rest_motion.skeleton = output.skeleton;
  rest_motion.local = rest_pose(output.skeleton).local;
  check(retarget(rest_motion, output.skeleton, map_by_name(*output.skeleton, *output.skeleton))
                .motion.frames() == 1,
        "Prepared rig rejected by retarget");
  auto bad = fixture<S>();
  auto joints = bad.skeleton->joints();
  joints[2].rest.scale.x() = 0;
  bad.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  bad.clips.clear();
  check(!inspect_character(bad).can_prepare_target &&
            has(inspect_character(bad), CharacterIssueCode::SingularRestTransform, 2),
        "Singular rig not located");
  rejects([&] { prepare_retarget_target(bad); });
  joints[2].rest.scale.x() = S(-.01);
  bad.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  check(has(inspect_character(bad), CharacterIssueCode::ReflectedRestTransform, 2),
        "Reflected rig not located");
  rejects([&] { prepare_retarget_target(bad); });
  joints[2].rest.scale = Vec3<S>(S(.01), 1, 1);
  bad.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  CharacterPreparationOptions condition;
  condition.maximum_condition = 10;
  check(has(inspect_character(bad, condition), CharacterIssueCode::IllConditionedRestTransform, 2),
        "Condition limit ignored");
  rejects([&] { prepare_retarget_target(bad, condition); });
  bad = fixture<S>();
  bad.meshes[0].weights(0, 0) = S(.2);
  check(has(inspect_character(bad), CharacterIssueCode::InvalidMesh, -2, 0),
        "Invalid weights not located");
  rejects([&] { prepare_retarget_target(bad); });
  bad = fixture<S>();
  bad.meshes[0].inverse_bind[0].setZero();
  bad.meshes[0].inverse_bind[0](3, 3) = 1;
  check(has(inspect_character(bad), CharacterIssueCode::InvalidRestSurface, -2, 0),
        "Singular skin deformation not found");
  CharacterT<S> empty;
  check(has(inspect_character(empty), CharacterIssueCode::MissingSkeleton),
        "Missing rig not reported");
  rejects([&] { prepare_retarget_target(empty); });
  bad = fixture<S>();
  bad.clips[0].end = -1;
  check(has(inspect_character(bad), CharacterIssueCode::InvalidClip), "Invalid clip ignored");
  auto opt = CharacterPreparationOptions{};
  opt.minimum_scale = 0;
  rejects([&] { inspect_character(input, opt); });
  opt = {};
  opt.direction_tolerance = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { prepare_retarget_target(input, opt); });
  // Skeleton-only and rigid-only models remain legitimate preparation inputs.
  auto skeleton_only = input;
  skeleton_only.meshes.clear();
  skeleton_only.clips.clear();
  check(has(inspect_character(skeleton_only), CharacterIssueCode::NoSkin) &&
            prepare_retarget_target(skeleton_only).character.meshes.empty(),
        "Skeleton-only target rejected");
  joints = input.skeleton->joints();
  joints[1].parent = -1;
  skeleton_only.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  check(has(inspect_character(skeleton_only), CharacterIssueCode::MultipleRoots) &&
            inspect_character(skeleton_only).roots.size() == 2,
        "Multiple roots not reported");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " character preparation checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
