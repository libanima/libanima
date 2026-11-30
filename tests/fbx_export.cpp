// SPDX-License-Identifier: MPL-2.0
#include <anima/fbx.h>
#include <anima/kinematics.h>
#include <fstream>
#include <iostream>
#include <ufbx.h>
using namespace anima;
namespace {
void check(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class S> Mat4<S> matrix(const ufbx_matrix &m) {
  Mat4<S> out = Mat4<S>::Identity();
  for (int c = 0; c < 4; ++c)
    out.template block<3, 1>(0, c) = Vec3<S>(m.cols[c].x, m.cols[c].y, m.cols[c].z);
  return out;
}
template <class S> CharacterT<S> fixture() {
  std::vector<JointT<S>> joints(3);
  joints[0].name = "root";
  joints[0].rest.translation = {S(.4), S(.2), S(-.1)};
  joints[0].rest.scale = {S(-1.2), S(.8), S(1.1)};
  joints[0].labels = {"pelvis", "test"};
  joints[1].name = "tip";
  joints[1].parent = 0;
  joints[1].rest.translation = {0, S(.7), 0};
  joints[1].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ()));
  joints[2].name = "end";
  joints[2].parent = 1;
  joints[2].rest.translation = {0, S(.2), 0};
  joints[2].end_site = true;
  CharacterT<S> character;
  character.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  const auto rest = forward_kinematics(rest_pose(character.skeleton));
  SkinnedMeshT<S> mesh;
  mesh.name = "skin";
  mesh.mesh_node = 0;
  mesh.positions.resize(4, 3);
  mesh.positions << -.2, 0, 0, .2, 0, 0, .2, 1, 0, -.2, 1, 0;
  mesh.triangles.resize(2, 3);
  mesh.triangles << 0, 1, 2, 0, 2, 3;
  mesh.normals = Matrix<S>::Zero(4, 3);
  mesh.normals.col(2).setOnes();
  mesh.texcoords.resize(4, 2);
  mesh.texcoords << 0, 0, 1, 0, 1, 1, 0, 1;
  mesh.colors = Matrix<S>::Ones(4, 4);
  mesh.colors.col(1).setConstant(S(.6));
  mesh.joint_nodes = {0, 1};
  mesh.inverse_bind = {rest[0].inverse(), rest[1].inverse()};
  // Bind space is deliberately different from the skeleton's rest space.
  Mat4<S> bind = Mat4<S>::Identity();
  bind(0, 3) = S(.17);
  for (auto &m : mesh.inverse_bind)
    m = m * bind;
  mesh.weights.resize(4, 2);
  mesh.weights << 1, 0, .8, .2, .2, .8, 0, 1;
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(4, 3);
  morph.positions(2, 2) = S(.2);
  morph.positions(3, 2) = S(.1);
  mesh.morph_targets = {morph};
  mesh.morph_defaults = {S(.2)};
  auto image = std::make_shared<Image>();
  image->width = 2;
  image->height = 1;
  image->rgba = {255, 0, 0, 255, 0, 80, 255, 255};
  mesh.material.base_color_image = image;
  mesh.material.base_color = {.3, .6, .8, 1};
  mesh.material.metallic = .27;
  mesh.material.roughness = .63;
  mesh.material.alpha_mode = AlphaMode::Mask;
  mesh.material.alpha_cutoff = .37;
  mesh.material.double_sided = true;
  mesh.material.unlit = true;
  mesh.material.wrap_s = 33648;
  mesh.material.mag_filter = 9728;
  character.meshes = {mesh};
  auto rigid = mesh;
  rigid.name = "rigid";
  rigid.mesh_node = 1;
  rigid.joint_nodes.clear();
  rigid.inverse_bind.clear();
  rigid.weights.resize(0, 0);
  rigid.morph_targets.clear();
  rigid.morph_defaults.clear();
  character.meshes.push_back(rigid);
  MotionClipT<S> clip;
  clip.skeleton = character.skeleton;
  clip.name = "turn";
  clip.start = .25;
  clip.end = 1.25;
  AnimationChannelT<S> channel;
  channel.joint = 0;
  channel.times = {.25, .61, 1.25};
  channel.values.resize(3, 3);
  channel.values << .4, .2, -.1, .6, .3, .2, 1, .1, .3;
  clip.channels.push_back(channel);
  channel.property = ChannelProperty::Scale;
  channel.values << -1.2, .8, 1.1, -1.1, .9, 1, -1, 1.1, .9;
  clip.channels.push_back(channel);
  channel.joint = 1;
  channel.property = ChannelProperty::Rotation;
  channel.values.resize(3, 4);
  for (int k = 0; k < 3; ++k) {
    const Quat<S> q = Eigen::AngleAxis<S>(S(2.8 + k * .4), Vec3<S>::UnitY()) *
                      Eigen::AngleAxis<S>(S(.2 + k * .15), Vec3<S>::UnitX());
    channel.values.row(k) = q.coeffs().transpose();
  }
  clip.channels.push_back(channel);
  channel.joint = 0;
  channel.property = ChannelProperty::MorphWeights;
  channel.values.resize(3, 1);
  channel.values << .2, .8, .3;
  clip.channels.push_back(channel);
  clip.events = {{"support", .4, .7}};
  clip.morph_defaults = {{0, {S(.2)}}};
  character.clips.push_back(clip);
  clip.name = "step";
  for (auto &c : clip.channels)
    c.interpolation = Interpolation::Step;
  character.clips.push_back(clip);
  validate(character);
  return character;
}
template <class S> void run(const std::filesystem::path &directory) {
  auto c = fixture<S>();
  const auto path = directory / (std::is_same_v<S, float> ? "float.fbx" : "double.fbx");
  FbxWriteOptions options;
  options.bake_rate = 1;
  options.accuracy = FbxExportAccuracy{};
  options.accuracy->check_vertices = true;
  options.accuracy->bound_intervals = true;
  const auto report = save_fbx(path, c, options);
  check(report.bytes == std::filesystem::file_size(path) && report.keys > 0, "Export report");
  check(report.accuracy.size() == 2 && report.accuracy[0].tolerances_met &&
            report.accuracy[1].tolerances_met && report.accuracy[0].refinements > 0,
        "Adaptive export did not validate or refine");
  for (const auto &r : report.accuracy)
    check(r.interval_bounds_checked && r.interval_bounds_met &&
              r.position_bound <= options.accuracy->position_tolerance &&
              r.vertex_bound <= options.accuracy->position_tolerance,
          "interval error envelopes not met");
  ufbx_load_opts load{};
  load.target_axes = ufbx_axes_right_handed_y_up;
  load.target_unit_meters = 1;
  load.geometry_transform_handling = UFBX_GEOMETRY_TRANSFORM_HANDLING_HELPER_NODES;
  load.inherit_mode_handling = UFBX_INHERIT_MODE_HANDLING_HELPER_NODES;
  ufbx_error error{};
  auto *raw = ufbx_load_file(path.string().c_str(), &load, &error);
  if (!raw) {
    char message[1024];
    ufbx_format_error(message, sizeof(message), &error);
    throw std::runtime_error(message);
  }
  std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> source(raw, ufbx_free_scene);
  check(raw->anim_stacks.count == 2, "Missing animation stack");
  FbxOptions read_options;
  read_options.bake_rate = 120;
  const auto imported = load_fbx<S>(path, read_options);
  check(imported.clips.size() == 2 && imported.meshes.size() == 2, "Character round trip counts");
  int root = -1, tip = -1;
  for (std::size_t j = 0; j < imported.skeleton->size(); ++j) {
    const auto &joint = imported.skeleton->joints()[j];
    if (joint.name == "root") {
      root = int(j);
      check(joint.labels == c.skeleton->joints()[0].labels, "Semantic labels lost");
    }
    if (joint.name == "tip")
      tip = int(j);
    if (joint.name == "end")
      check(joint.end_site, "End site lost");
  }
  check(root >= 0 && tip >= 0, "Joint names lost");
  check(imported.clips[0].events.size() == 1 && imported.clips[0].events[0].name == "support" &&
            std::abs(imported.clips[0].events[0].begin - .4) < 1e-10,
        "Event metadata lost");
  for (const auto &mesh : imported.meshes) {
    check(mesh.material.base_color_image &&
              mesh.material.base_color_image->rgba == c.meshes[0].material.base_color_image->rgba,
          "Embedded texture lost");
    check(mesh.material.base_color.isApprox(c.meshes[0].material.base_color, 1e-5),
          "Material base color changed");
    const auto &original = c.meshes[0].material;
    check(std::abs(mesh.material.metallic - original.metallic) < 1e-8 &&
              std::abs(mesh.material.roughness - original.roughness) < 1e-8 &&
              mesh.material.alpha_mode == original.alpha_mode &&
              mesh.material.alpha_cutoff == original.alpha_cutoff &&
              mesh.material.double_sided == original.double_sided &&
              mesh.material.unlit == original.unlit && mesh.material.wrap_s == original.wrap_s &&
              mesh.material.mag_filter == original.mag_filter,
          "Material factors or rendering intent lost");
    check(mesh.colors.rows() > 0 && mesh.texcoords.rows() > 0 && mesh.normals.rows() > 0,
          "Vertex attributes lost");
  }
  double maximum_joint = 0, maximum_vertex = 0;
  for (std::size_t k = 0; k < c.clips.size(); ++k) {
    std::vector<double> times{.25, .61, 1.25, .6099, .6101};
    for (int f = 0; f <= 301; ++f)
      times.push_back(.25 + f / 301.);
    for (double time : times) {
      ufbx_evaluate_opts eval{};
      eval.evaluate_skinning = true;
      std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> scene(
          ufbx_evaluate_scene(raw, raw->anim_stacks[k]->anim, time, &eval, &error),
          ufbx_free_scene);
      check(bool(scene), "FBX evaluation failed");
      const auto pose = sample(c.clips[k], time);
      const auto global = forward_kinematics(pose);
      for (std::size_t j = 0; j < c.skeleton->size(); ++j) {
        auto *node = ufbx_find_node(scene.get(), c.skeleton->joints()[j].name.c_str());
        check(node != nullptr, "Export lost named node");
        double d = (global[j] - matrix<S>(node->node_to_world)).cwiseAbs().maxCoeff();
        maximum_joint = std::max(maximum_joint, d);
        check(d < 3e-4, "Exported animation transform differs");
        const double position_error = (global[j].template block<3, 1>(0, 3) -
                                       matrix<S>(node->node_to_world).template block<3, 1>(0, 3))
                                          .norm();
        check(position_error <= report.accuracy[k].position_bound + 2e-6,
              "Independent joint error exceeded reported interval bound");
      }
      for (const auto &mesh : c.meshes) {
        const auto *node = ufbx_find_node(scene.get(), mesh.name.c_str());
        check(node && node->mesh, "Mesh missing");
        const auto positions = deform_mesh(mesh, pose).positions;
        for (std::size_t corner = 0; corner < node->mesh->num_indices; ++corner) {
          auto p = ufbx_get_vertex_vec3(&node->mesh->skinned_position, corner);
          if (node->mesh->skinned_is_local)
            p = ufbx_transform_position(&node->geometry_to_world, p);
          auto v = node->mesh->vertex_indices.data[corner];
          double d = (positions.row(v).transpose() - Vec3<S>(p.x, p.y, p.z)).norm();
          maximum_vertex = std::max(maximum_vertex, d);
          check(d < 4e-4, "Exported deformation differs");
          check(d <= report.accuracy[k].vertex_bound + 2e-6,
                "Independent skin error exceeded reported interval bound");
        }
      }
    }
  }
  const auto bytes = std::filesystem::file_size(path);
  auto grid = c;
  auto &track = grid.clips[0].channels[0];
  track.times.clear();
  track.values.resize(61, 3);
  for (int f = 0; f <= 60; ++f) {
    track.times.push_back(.25 + f * (1. / 60));
    track.values.row(f) << S(.4 + f * .001), S(.2), S(-.1);
  }
  save_fbx(directory / "rounded-grid.fbx", grid, options);
  check(load_fbx<S>(directory / "rounded-grid.fbx").clips.size() == 2,
        "Equivalent source/grid times did not merge");
  for (bool keys : {false, true}) {
    auto low = options;
    if (keys)
      low.max_keys = 1;
    else
      low.max_file_bytes = 100;
    bool rejected = false;
    try {
      save_fbx(path, c, low);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(rejected && std::filesystem::file_size(path) == bytes,
          "Budget failure overwrote destination");
  }
  for (bool precision : {false, true}) {
    auto low = options;
    if (precision)
      low.accuracy->position_tolerance = 1e-14;
    else
      low.accuracy->max_refinements = 0;
    bool rejected = false;
    try {
      save_fbx(path, c, low);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(rejected && std::filesystem::file_size(path) == bytes,
          "Accuracy failure overwrote output");
  }
  auto permissive = options;
  permissive.accuracy->max_refinements = 0;
  permissive.accuracy->require_tolerance = false;
  const auto unmet = save_fbx(directory / "unmet.fbx", c, permissive);
  check(!unmet.accuracy[0].tolerances_met && !unmet.warnings.empty(),
        "Unmet accuracy not reported");
  auto cubic = c;
  cubic.clips.resize(1);
  for (auto &channel : cubic.clips[0].channels) {
    channel.interpolation = Interpolation::CubicSpline;
    channel.in_tangents = Matrix<S>::Zero(channel.values.rows(), channel.values.cols());
    channel.out_tangents = channel.in_tangents;
  }
  const auto bounded_cubic = save_fbx(directory / "cubic-bounds.fbx", cubic, options);
  check(bounded_cubic.accuracy[0].interval_bounds_met, "cubic interval envelope failed");
  c.clips.clear();
  c.meshes.clear();
  save_fbx(directory / "skeleton.fbx", c);
  check(load_fbx<S>(directory / "skeleton.fbx").clips.empty(), "Skeleton-only export failed");
  std::cout << (std::is_same_v<S, float> ? "float" : "double") << " FBX max matrix "
            << maximum_joint << ", vertex " << maximum_vertex << " m\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 1;
    std::filesystem::create_directories(argv[1]);
    run<float>(argv[1]);
    run<double>(argv[1]);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
