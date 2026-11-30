// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/anima.h>
// Original simple mesh fixture for surface algorithms. This does not change
// the viewer's default stick representation or infer geometry for imported rigs.
namespace examples {
inline anima::Character rigged_capsules(std::shared_ptr<const anima::Skeleton> skeleton,
                                        double thickness = 1, int slices = 24) {
  using namespace anima;
  Character result;
  result.skeleton = skeleton;
  auto pose = rest_pose(skeleton);
  auto x = joint_positions(pose);
  auto g = forward_kinematics(pose);
  auto style = stick_geometry(*skeleton);
  for (int j : skeleton->traversal()) {
    int parent = skeleton->joints()[j].parent;
    if (parent < 0)
      continue;
    Eigen::Vector3d axis = x[j] - x[parent];
    double length = axis.norm();
    if (length < 1e-8)
      continue;
    axis /= length;
    auto rotation = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitY(), axis);
    double radius = style.bone_radii[j] * thickness;
    std::vector<Eigen::Vector3d> vertices;
    std::vector<Eigen::Vector3i> faces;
    auto vertex = [&](const Eigen::Vector3d &v) {
      vertices.push_back(x[parent] + rotation * v);
      return int(vertices.size()) - 1;
    };
    int bottom = vertex({0, -radius, 0});
    const double pi = std::acos(-1.);
    std::vector<std::pair<double, double>> rings;
    for (int k = 1; k <= 5; ++k) {
      double a = -pi / 2 + pi * k / 10;
      rings.push_back({radius * std::sin(a), radius * std::cos(a)});
    }
    for (int k = 0; k < 5; ++k) {
      double a = pi * k / 10;
      rings.push_back({length + radius * std::sin(a), radius * std::cos(a)});
    }
    for (auto ring : rings)
      for (int k = 0; k < slices; ++k) {
        double a = 2 * pi * k / slices;
        vertex({ring.second * std::cos(a), ring.first, ring.second * std::sin(a)});
      }
    int top = vertex({0, length + radius, 0});
    for (int k = 0; k < slices; ++k) {
      int next = (k + 1) % slices;
      faces.push_back({bottom, 1 + k, 1 + next});
      int last = 1 + int(rings.size() - 1) * slices;
      faces.push_back({last + k, top, last + next});
      for (int r = 0; r < int(rings.size()) - 1; ++r) {
        int a = 1 + r * slices + k, b = 1 + r * slices + next;
        faces.push_back({a, a + slices, b});
        faces.push_back({b, a + slices, b + slices});
      }
    }
    SkinnedMesh m;
    m.name = skeleton->joints()[j].name + " surface";
    m.mesh_node = parent;
    m.positions.resize(vertices.size(), 3);
    m.triangles.resize(faces.size(), 3);
    for (std::size_t k = 0; k < vertices.size(); ++k)
      m.positions.row(k) = vertices[k];
    for (std::size_t k = 0; k < faces.size(); ++k)
      m.triangles.row(k) = faces[k];
    m.normals = vertex_normals(m.positions, m.triangles);
    m.joint_nodes = {parent};
    m.inverse_bind = {g[parent].inverse()};
    m.weights = Matrix<double>::Ones(vertices.size(), 1);
    m.material.base_color = {.48, .55, .62, 1};
    m.material.metallic = 0;
    m.material.roughness = .8;
    result.meshes.push_back(std::move(m));
  }
  validate(result);
  return result;
}
} // namespace examples
