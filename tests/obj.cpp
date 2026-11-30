// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/obj.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    std::filesystem::path p = std::filesystem::path(argv[1]) / "prop.obj";
    auto c = load_obj(p);
    check(c.meshes.size() == 1 && c.clips.empty(), "static OBJ mesh");
    const auto &m = c.meshes[0];
    check(m.triangles.rows() == 3, "concave triangulation");
    check(m.material.base_color_image && m.material.base_color_image->width == 2, "MTL texture");
    check((m.material.base_color.head<3>() - Eigen::Vector3d(.3, .46, .64)).norm() < 1e-6,
          "MTL diffuse factor");
    auto v = deform_mesh(m, rest_pose(c.skeleton)).positions;
    double area = 0;
    for (Eigen::Index i = 0; i < m.triangles.rows(); ++i) {
      Eigen::Vector3d a = (v.row(m.triangles(i, 1)) - v.row(m.triangles(i, 0))).transpose(),
                      b = (v.row(m.triangles(i, 2)) - v.row(m.triangles(i, 0))).transpose();
      area += a.cross(b).norm() / 2;
    }
    check(std::abs(area - 3) < 1e-8, "concave polygon area, no outside triangles");
    ObjOptions o;
    o.unit_scale = .01;
    o.basis(0, 0) = -1;
    auto scaled = load_obj(p, o);
    auto q = deform_mesh(scaled.meshes[0], rest_pose(scaled.skeleton)).positions;
    check(std::abs(q.col(0).minCoeff() + .02) < 1e-8, "OBJ units and reflected basis");
    o.resources.load_textures = false;
    auto plain = load_obj<float>(p, o);
    check(!plain.meshes[0].material.base_color_image, "OBJ image override");
    const auto isolated = std::filesystem::current_path() / "obj-texture-fixture";
    std::filesystem::create_directories(isolated);
    for (const auto *name : {"prop.obj", "prop.mtl"})
      std::filesystem::copy_file(p.parent_path() / name, isolated / name,
                                 std::filesystem::copy_options::overwrite_existing);
    auto missing = load_obj(isolated / "prop.obj");
    check(!missing.meshes[0].material.base_color_image && !missing.warnings.empty(),
          "Missing texture is visible in warnings");
    ObjOptions strict;
    strict.resources.strict_textures = true;
    bool rejected = false;
    try {
      load_obj(isolated / "prop.obj", strict);
    } catch (const std::exception &) {
      rejected = true;
    }
    check(rejected, "Strict missing-texture rejection");
    strict.resources.texture_directory = p.parent_path();
    check(bool(load_obj(isolated / "prop.obj", strict).meshes[0].material.base_color_image),
          "Replacement texture directory");
    strict.resources.max_image_pixels = 1;
    rejected = false;
    try {
      load_obj(isolated / "prop.obj", strict);
    } catch (const std::exception &) {
      rejected = true;
    }
    check(rejected, "Decoded image pixel limit");
    const auto exported = isolated / "posed mesh.obj";
    auto source_character = load_obj(p);
    const auto report = save_obj(exported, source_character);
    const auto readback = load_obj(exported);
    const auto &before = source_character.meshes.front();
    const auto &after = readback.meshes.front();
    check(report.textures == 1 && after.material.base_color_image &&
              after.material.base_color_image->rgba == before.material.base_color_image->rgba,
          "Textured OBJ image readback differs");
    const auto original_shape = deform_mesh(before, rest_pose(source_character.skeleton));
    const auto loaded_shape = deform_mesh(after, rest_pose(readback.skeleton));
    check(before.triangles.rows() == after.triangles.rows(), "OBJ triangle count changed");
    for (Eigen::Index face = 0; face < before.triangles.rows(); ++face) {
      for (int corner = 0; corner < 3; ++corner) {
        const int a = before.triangles(face, corner), b = after.triangles(face, corner);
        check(original_shape.positions.row(a).isApprox(loaded_shape.positions.row(b), 1e-6),
              "OBJ snapshot triangle geometry changed");
        check(before.texcoords.row(a).isApprox(after.texcoords.row(b), 1e-6),
              "OBJ snapshot triangle UV changed");
        check(original_shape.normals.row(a).isApprox(loaded_shape.normals.row(b), 1e-6),
              "OBJ snapshot triangle normal changed");
      }
    }
    for (const auto &name : {"posed mesh.obj", "posed_20mesh.mtl", "posed_20mesh-color-0.png"})
      std::filesystem::remove(isolated / name);
    std::filesystem::remove(isolated / "prop.obj");
    std::filesystem::remove(isolated / "prop.mtl");
    std::filesystem::remove(isolated);
    std::cout << "OBJ geometry, material, texture, and coordinate checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
