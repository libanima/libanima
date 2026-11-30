// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/fbx.h>
#include <anima/kinematics.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <ufbx.h>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class S> Mat4<S> matrix(const ufbx_matrix &m) {
  Mat4<S> out = Mat4<S>::Identity();
  for (int c = 0; c < 4; ++c)
    out.template block<3, 1>(0, c) = Vec3<S>(m.cols[c].x, m.cols[c].y, m.cols[c].z);
  return out;
}
template <class S> void run(const std::filesystem::path &path) {
  FbxOptions options;
  options.bake_rate = 120;
  FbxReport report;
  auto c = load_fbx<S>(path, options, &report);
  ufbx_load_opts load{};
  load.file_format = UFBX_FILE_FORMAT_FBX;
  load.target_axes = ufbx_axes_right_handed_y_up;
  load.target_unit_meters = 1;
  load.geometry_transform_handling = UFBX_GEOMETRY_TRANSFORM_HANDLING_HELPER_NODES;
  load.inherit_mode_handling = UFBX_INHERIT_MODE_HANDLING_HELPER_NODES;
  load.generate_missing_normals = true;
  load.use_blender_pbr_material = true;
  ufbx_error error{};
  auto *source = ufbx_load_file(path.string().c_str(), &load, &error);
  if (!source)
    throw std::runtime_error("reference load failed");
  std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> owner(source, &ufbx_free_scene);
  check(c.skeleton->size() == source->nodes.count && c.clips.size() == source->anim_stacks.count,
        "FBX source hierarchy and stack count");
  check(report.meshes.size() == c.meshes.size(), "FBX source corner references");
  auto rest = forward_kinematics(rest_pose(c.skeleton));
  for (std::size_t j = 0; j < rest.size(); ++j)
    check(rest[j].isApprox(matrix<S>(source->nodes[j]->node_to_world), S(2e-5)),
          "FBX rest hierarchy/geometry helpers");
  double max_joint = 0, max_vertex = 0;
  for (std::size_t k = 0; k < c.clips.size(); ++k) {
    const auto &clip = c.clips[k];
    for (int f = 0; f <= 24; ++f) {
      const double t = clip.start + (clip.end - clip.start) * f / 24.;
      ufbx_evaluate_opts evaluate{};
      evaluate.evaluate_skinning = true;
      auto *scene = ufbx_evaluate_scene(source, source->anim_stacks[k]->anim, t, &evaluate, &error);
      if (!scene)
        throw std::runtime_error("reference evaluation failed");
      std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> evaluated(scene, &ufbx_free_scene);
      auto p = sample(clip, t);
      auto global = forward_kinematics(p);
      for (std::size_t j = 0; j < global.size(); ++j) {
        double d = (global[j] - matrix<S>(scene->nodes[j]->node_to_world)).cwiseAbs().maxCoeff();
        max_joint = std::max(max_joint, d);
        check(d < .002, "FBX baked transform vs direct source evaluation");
      }
      for (std::size_t m = 0; m < c.meshes.size(); ++m) {
        const auto &mapping = report.meshes[m];
        const auto *node = scene->nodes[mapping.node];
        const auto *mesh = node->mesh;
        const auto positions = deform_mesh(c.meshes[m], p).positions;
        for (std::size_t v = 0; v < mapping.corners.size(); ++v) {
          auto q = ufbx_get_vertex_vec3(&mesh->skinned_position, mapping.corners[v]);
          if (mesh->skinned_is_local)
            q = ufbx_transform_position(&node->geometry_to_world, q);
          const double d = (positions.row(v).transpose() - Vec3<S>(S(q.x), S(q.y), S(q.z))).norm();
          max_vertex = std::max(max_vertex, d);
          check(d < .003, "FBX skin binding vs direct source deformation");
        }
      }
    }
  }
  std::cout << path.filename().string() << " "
            << (std::is_same<S, float>::value ? "float" : "double")
            << " nodes=" << c.skeleton->size() << " meshes=" << c.meshes.size()
            << " keys=" << report.baked_keys << " max_matrix=" << max_joint
            << " max_vertex_m=" << max_vertex << '\n';
}
int main(int argc, char **argv) {
  try {
    if (argc < 2)
      return 1;
    const std::filesystem::path data = argv[1];
    {
      FbxOptions options;
      options.geometry_sample_time = .5;
      auto first = load_fbx<double>(data / "maya_cache_sine_7500_binary.fbx", options);
      options.geometry_sample_time = .75;
      auto second = load_fbx<double>(data / "maya_cache_sine_7500_binary.fbx", options);
      check(!first.meshes.empty() && first.clips.empty() && first.skeleton->size() == 1 &&
                first.meshes.size() == second.meshes.size(),
            "FBX source-evaluated static snapshot");
      auto compare_source_snapshot = [&](const Character &captured, const char *name) {
        std::ifstream reference(data / name);
        std::vector<Eigen::Vector3d> points;
        for (std::string row; std::getline(reference, row);) {
          if (row.rfind("v ", 0) != 0)
            continue;
          std::istringstream input(row.substr(2));
          Eigen::Vector3d point;
          check(bool(input >> point.x() >> point.y() >> point.z()), "Reference OBJ position");
          points.push_back(.01 * point); // The source fixture specifies centimetres.
        }
        check(!points.empty(), "Independent source geometry is available");
        std::vector<bool> found(points.size(), false);
        for (const auto &mesh : captured.meshes)
          for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < points.size(); ++k) {
              const double error = (mesh.positions.row(v).transpose() - points[k]).norm();
              best = std::min(best, error);
              if (error < 2e-7)
                found[k] = true;
            }
            check(best < 2e-7, "Evaluated cache position agrees with source OBJ");
          }
        check(std::all_of(found.begin(), found.end(), [](bool hit) { return hit; }),
              "Every reference position occurs in snapshot");
      };
      compare_source_snapshot(first, "maya_cache_sine_12.obj");
      compare_source_snapshot(second, "maya_cache_sine_18.obj");
      double change = 0;
      for (std::size_t i = 0; i < first.meshes.size(); ++i)
        change = std::max(
            change, (first.meshes[i].positions - second.meshes[i].positions).cwiseAbs().maxCoeff());
      check(change > 1e-5, "External cache moves the sampled FBX geometry");
    }
    for (const char *file :
         {"maya_game_sausage_7500_binary_wiggle.fbx", "maya_transformed_skin_7700_binary.fbx",
          "maya_anim_pivot_rotate_7700_ascii.fbx", "maya_instanced_skin_7700_binary.fbx",
          "maya_blend_shape_cube_7700_binary.fbx", "maya_blend_inbetween_7500_binary.fbx",
          "blender440_shape_weight_anim_7400_binary.fbx", "maya_bone_radius_7500_ascii.fbx"}) {
      run<float>(data / file);
      run<double>(data / file);
    }
    auto skeleton_only = load_fbx(data / "maya_bone_radius_7500_ascii.fbx");
    check(skeleton_only.meshes.empty() && !skeleton_only.clips.empty(),
          "FBX skeletal animation without a character mesh");
    auto textured = load_fbx(data / "blender_293_embedded_textures_7400_binary.fbx");
    bool image = false;
    for (const auto &mesh : textured.meshes)
      image |= bool(mesh.material.base_color_image);
    check(image, "FBX embedded texture imported");
    auto external = load_fbx(data / "blender_293_textures_7400_binary.fbx");
    bool external_image = false;
    for (const auto &mesh : external.meshes)
      external_image |= bool(mesh.material.base_color_image);
    check(external_image, "FBX external base-color texture imported");
    FbxOptions no_images;
    no_images.load_textures = false;
    auto plain = load_fbx(data / "blender_293_embedded_textures_7400_binary.fbx", no_images);
    for (const auto &mesh : plain.meshes)
      check(!mesh.material.base_color_image, "texture opt-out");
    FbxOptions low;
    low.max_nodes = 1;
    bool rejected = false;
    try {
      load_fbx(data / "maya_game_sausage_7500_binary_wiggle.fbx", low);
    } catch (const std::exception &) {
      rejected = true;
    }
    check(rejected, "FBX node budget");
    std::cout << checks << " FBX checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
