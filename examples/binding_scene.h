// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/anima.h>

namespace examples {
// Original connected tube with a supplied three-joint rig. Different ring counts
// provide unrelated vertex layouts for the weight-transfer example.
inline anima::Character binding_scene(int rings = 25, int sides = 24, double bulge = 0) {
  using namespace anima;
  if (rings < 3 || sides < 3)
    throw std::invalid_argument("The tube needs at least three rings and sides");
  std::vector<Joint> joints(3);
  for (int j = 0; j < 3; ++j) {
    joints[j].name = "Joint" + std::to_string(j);
    joints[j].parent = j - 1;
    if (j)
      joints[j].rest.translation.y() = 1.2;
  }
  Character c;
  c.name = "Binding example";
  c.skeleton = std::make_shared<const Skeleton>(joints);
  SkinnedMesh m;
  m.mesh_node = 0;
  m.name = "Connected tube";
  m.positions.resize(rings * sides + 2, 3);
  m.colors = Matrix<double>::Ones(m.positions.rows(), 4);
  m.triangles.resize((rings - 1) * sides * 2 + sides * 2, 3);
  const double pi = std::acos(-1.);
  for (int r = 0; r < rings; ++r)
    for (int s = 0; s < sides; ++s) {
      const double y = 2.4 * r / (rings - 1), a = 2 * pi * s / sides;
      const double radius = .28 * (1 + bulge * std::sin(pi * y / 2.4));
      m.positions.row(r * sides + s) << radius * std::cos(a), y, radius * std::sin(a);
      if (s % 6 < 2)
        m.colors.row(r * sides + s).head(3).setConstant(.60);
    }
  int face = 0;
  for (int r = 0; r < rings - 1; ++r)
    for (int s = 0; s < sides; ++s) {
      int a = r * sides + s, b = a + sides, c0 = r * sides + (s + 1) % sides, d = c0 + sides;
      m.triangles.row(face++) << a, b, c0;
      m.triangles.row(face++) << c0, b, d;
    }
  for (int cap = 0; cap < 2; ++cap) {
    int center = rings * sides + cap, ring = cap * (rings - 1) * sides;
    m.positions.row(center) << 0, cap * 2.4, 0;
    for (int s = 0; s < sides; ++s) {
      int a = ring + s, b = ring + (s + 1) % sides;
      if (cap)
        m.triangles.row(face++) << center, b, a;
      else
        m.triangles.row(face++) << center, a, b;
    }
  }
  m.normals = vertex_normals(m.positions, m.triangles);
  m.material.base_color = {.30, .46, .64, 1};
  m.material.metallic = 0;
  m.material.roughness = .72;
  c.meshes = {m};
  validate(c);
  return c;
}
inline anima::SampledMotion binding_motion(std::shared_ptr<const anima::Skeleton> skeleton) {
  using namespace anima;
  SampledMotion motion;
  motion.skeleton = std::move(skeleton);
  motion.interval = 1. / 15;
  for (int f = 0; f <= 180; ++f) {
    auto pose = rest_pose(motion.skeleton);
    double t = f * motion.interval;
    int action = std::min(2, int(t / 4));
    double u = .5 - .5 * std::cos(2 * std::acos(-1.) * (t - 4 * action) / 4);
    if (action == 0)
      pose.local[1].rotation = rotation_exp<double>({0, 2.5 * u, 0});
    else if (action == 1)
      pose.local[1].rotation = rotation_exp<double>({0, 0, -1.4 * u});
    else {
      pose.local[1].rotation = rotation_exp<double>({0, 1.8 * u, -.9 * u});
      pose.local[2].rotation = rotation_exp<double>({.35 * u, 0, .25 * u});
    }
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  }
  validate(motion);
  return motion;
}
} // namespace examples
