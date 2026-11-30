// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <anima/anima.h>
#include <utility>

// Original procedural test geometry, distributed under libanima's license.
// A closed tube makes the difference between linear and DQ twist deformation visible.
inline std::pair<anima::Character, anima::SampledMotion> deformation_scene() {
  using namespace anima;
  constexpr int rings = 33, sides = 32;
  const double height = 2.4, radius = .28, pi = std::acos(-1.);
  std::vector<Joint> joints(3);
  for (int j = 0; j < 3; ++j) {
    joints[j].name = "tube_" + std::to_string(j);
    joints[j].parent = j - 1;
    if (j)
      joints[j].rest.translation.y() = height / 2;
  }
  Character c;
  c.name = "Procedural deformation tube";
  c.skeleton = std::make_shared<const Skeleton>(joints);
  SkinnedMesh m;
  m.name = "Tube";
  m.mesh_node = 0;
  m.joint_nodes = {0, 1, 2};
  const auto rest = forward_kinematics(rest_pose(c.skeleton));
  for (const auto &g : rest) {
    Mat4<double> inv = Mat4<double>::Identity();
    inv.block<3, 1>(0, 3) = -g.block<3, 1>(0, 3);
    m.inverse_bind.push_back(inv);
  }
  const int vertices = rings * sides + 2 * (sides + 1);
  m.positions.resize(vertices, 3);
  m.normals.resize(vertices, 3);
  m.tangents.resize(vertices, 4);
  m.weights = Eigen::MatrixXd::Zero(vertices, 3);
  m.colors = Matrix<double>::Ones(vertices, 4);
  m.triangles.resize((rings - 1) * sides * 2 + 2 * sides, 3);
  for (int r = 0; r < rings; ++r)
    for (int s = 0; s < sides; ++s) {
      const int i = r * sides + s;
      const double a = 2 * pi * s / sides, y = height * r / (rings - 1);
      m.positions.row(i) << radius * std::cos(a), y, radius * std::sin(a);
      m.normals.row(i) << std::cos(a), 0, std::sin(a);
      m.tangents.row(i) << -std::sin(a), 0, std::cos(a), -1;
      const double u = 2. * r / (rings - 1);
      const int j = std::min(1, int(u));
      m.weights(i, j) = 1 - (u - j);
      m.weights(i, j + 1) = u - j;
      // Alternating narrow stripes reveal twist while retaining a simple blue material.
      if (s % 8 < 2)
        m.colors.row(i).head(3).setConstant(.55);
    }
  int face = 0;
  for (int r = 0; r < rings - 1; ++r)
    for (int s = 0; s < sides; ++s) {
      const int a = r * sides + s, b = a + sides, c0 = r * sides + (s + 1) % sides, d = c0 + sides;
      m.triangles.row(face++) << a, b, c0;
      m.triangles.row(face++) << c0, b, d;
    }
  for (int cap = 0; cap < 2; ++cap) {
    const int center = rings * sides + cap * (sides + 1);
    m.positions.row(center) << 0, cap * height, 0;
    for (int s = 0; s < sides; ++s)
      m.positions.row(center + 1 + s) = m.positions.row(cap * (rings - 1) * sides + s);
    for (int k = 0; k <= sides; ++k) {
      const int i = center + k;
      m.normals.row(i) << 0, cap ? 1 : -1, 0;
      m.tangents.row(i) << 1, 0, 0, cap ? -1 : 1;
      m.weights(i, cap ? 2 : 0) = 1;
    }
    for (int s = 0; s < sides; ++s) {
      const int a = center + 1 + s, b = center + 1 + (s + 1) % sides;
      if (cap)
        m.triangles.row(face++) << center, b, a;
      else
        m.triangles.row(face++) << center, a, b;
    }
  }
  m.material.base_color << .30, .46, .64, 1;
  c.meshes.push_back(m);
  SampledMotion motion;
  motion.skeleton = c.skeleton;
  motion.name = c.name;
  motion.interval = 1. / 30;
  for (int f = 0; f <= 60; ++f) {
    auto pose = rest_pose(c.skeleton);
    const double phase = std::sin(pi * f / 60.);
    pose.local[1].rotation = Eigen::AngleAxisd(2.6 * phase, Eigen::Vector3d::UnitY());
    pose.local[2].rotation = Eigen::AngleAxisd(.25 * phase, Eigen::Vector3d::UnitZ());
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  }
  validate(c);
  validate(motion);
  return {c, motion};
}
