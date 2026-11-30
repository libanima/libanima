// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/gltf.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *msg) {
  ++checks;
  if (!b)
    throw std::runtime_error(msg);
}
template <class S> void analytic(const std::filesystem::path &path) {
  auto c = load_gltf<S>(path);
  const S tol = S(2e-4);
  check(c.skeleton->size() == 3 && c.meshes.size() == 1 && c.clips.size() == 1,
        "analytic hierarchy");
  const auto &m = c.meshes[0];
  check(m.joint_nodes == std::vector<int>({1, 0}), "inverse bind palette order");
  check(std::abs(m.positions(2, 1) - 1) < tol, "sparse interleaved positions");
  check(std::abs(m.weights(0, 0) - S(128) / S(255)) < tol, "normalized integer weights");
  check(m.material.base_color_image && m.material.base_color_image->width == 1 &&
            m.material.base_color_image->height == 2,
        "texture decoding");
  check(m.material.base_color_image->rgba[0] == 255 && m.material.base_color_image->rgba[6] == 255,
        "texture row orientation");
  auto p = sample(c.clips[0], 0);
  auto d = deform_mesh(m, p);
  check(d.positions.isApprox(m.positions, tol), "mesh node transform ignored for skinned geometry");
  p = sample(c.clips[0], .5);
  check(std::abs(p.local[0].translation.x() - S(2. / 3)) < tol, "independent translation times");
  check(std::abs(rotation_log(p.local[1].rotation).z() - S(std::acos(-1.) / 4)) < tol,
        "cubic quaternion component interpolation and normalization");
  check(std::abs(p.morph_weights[2][0] - S(.5)) < tol, "step morph interpolation");
  d = deform_mesh(m, p);
  check(std::abs(d.positions(0, 2) - S(.5)) < tol, "morph before skinning");
  check(d.positions.col(0).maxCoeff() < S(3), "mesh-node translation is not applied twice");
  auto sampled = resample(c.clips[0], 60);
  check(sampled.frames() == 61, "glTF sampling count");
  check(sampled.morph_weights.count(2) == 1, "sampled morph channel preserved");
}
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      return 1;
    for (const auto *file : {"analytic.gltf", "analytic-data.gltf", "analytic.glb"}) {
      analytic<float>(std::filesystem::path(argv[1]) / file);
      analytic<double>(std::filesystem::path(argv[1]) / file);
    }
    size_t frames = 0, vertices = 0;
    for (const auto *file : {"RiggedSimple.glb", "CesiumMan.glb", "Fox.glb"}) {
      auto c = load_gltf(std::filesystem::path(argv[2]) / file);
      for (const auto &m : c.meshes)
        vertices += m.positions.rows();
      for (const auto &clip : c.clips) {
        auto motion = resample(clip, 60);
        for (size_t f = 0; f < motion.frames(); ++f) {
          auto pose = sample(motion, motion.start + f * motion.interval);
          for (const auto &mesh : c.meshes) {
            auto d = deform_mesh(mesh, pose);
            check(d.positions.allFinite() && d.normals.allFinite(),
                  "finite deformation over whole clip");
            for (Eigen::Index i = 0; i < d.normals.rows(); ++i)
              check(d.normals.row(i).norm() < 1e-8 || std::abs(d.normals.row(i).norm() - 1) < 1e-7,
                    "unit deformed normals");
          }
          ++frames;
        }
      }
    }
    std::cout << checks << " glTF checks; " << frames << " animation frames; " << vertices
              << " source vertices\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
