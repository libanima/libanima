// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "deformation_scene.h"
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto scene = deformation_scene();
    auto neutral = rest_pose(scene.first.skeleton), bent = neutral;
    bent.local[1].rotation = rotation_exp<double>({0, 0, -1.1});
    const auto &mesh = scene.first.meshes[0];
    auto neutral_shape = deform_mesh(mesh, neutral).positions;
    // A procedural bulge stands in for an artist-provided sculpt, in world space.
    auto sculpt = deform_mesh(mesh, bent).positions;
    auto global = forward_kinematics(bent);
    for (Eigen::Index v = 0; v < sculpt.rows(); ++v) {
      double y = mesh.positions(v, 1), gain = .18 * std::exp(-std::pow((y - 1.2) / .3, 2));
      Vec3<double> radial(mesh.positions(v, 0), 0, mesh.positions(v, 2));
      sculpt.row(v) += (global[1].block<3, 3>(0, 0) * radial * gain).transpose();
    }
    auto model =
        fit_pose_space(mesh, std::vector<Pose>{neutral, bent},
                       std::vector<Matrix<double>>{neutral_shape, sculpt}, std::vector<int>{1}, .8);
    auto recovered = deform_pose_space(model, bent);
    double error = (recovered.positions - sculpt).rowwise().norm().maxCoeff();
    std::cout << "Sculpt reproduction error: " << error << " m\n";
    if (error > 1e-10)
      return 1;
    // Bake the evaluated examples into morph channels for the existing viewer.
    // The runtime algorithm above operates directly on arbitrary query poses.
    Character shown;
    shown.skeleton = scene.first.skeleton;
    auto plain = mesh;
    plain.joint_nodes.clear();
    plain.inverse_bind.clear();
    plain.weights.resize(0, 0);
    plain.mesh_node = 0;
    plain.tangents.resize(0, 0);
    plain.positions = neutral_shape;
    plain.normals = vertex_normals(plain.positions, plain.triangles);
    auto corrected = plain;
    SampledMotion playback;
    playback.skeleton = shown.skeleton;
    playback.interval = 1. / 30;
    constexpr int frames = 61;
    playback.morph_weights[0] = Matrix<double>::Zero(frames, frames);
    for (int f = 0; f < frames; ++f) {
      double u = .5 - .5 * std::cos(2 * std::acos(-1.) * f / (frames - 1));
      auto pose = neutral;
      pose.local[1].rotation = rotation_exp<double>({0, 0, -1.1 * u});
      auto a = deform_mesh(mesh, pose), b = deform_pose_space(model, pose);
      MorphTargetT<double> ma, mb;
      ma.positions = a.positions - plain.positions;
      ma.normals = vertex_normals(a.positions, plain.triangles) - plain.normals;
      mb.positions = b.positions - corrected.positions;
      mb.normals = b.normals - corrected.normals;
      plain.morph_targets.push_back(ma);
      corrected.morph_targets.push_back(mb);
      playback.morph_weights[0](f, f) = 1;
      playback.local.insert(playback.local.end(), neutral.local.begin(), neutral.local.end());
    }
    plain.morph_defaults.assign(frames, 0);
    corrected.morph_defaults.assign(frames, 0);
    shown.meshes = {plain};
    auto comparison = shown;
    comparison.meshes = {corrected};
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      viewer.add_character(shown, playback, "Linear skinning");
      viewer.add_character(comparison, playback, "Pose corrective");
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      method_view(viewer, argc, argv, 1);
#else
      throw std::invalid_argument("Build with ANIMA_BUILD_VIEWER for preview");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
