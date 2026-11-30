// SPDX-License-Identifier: MPL-2.0
#include "binding_scene.h"
#include "workflow_common.h"
#include <Eigen/LU>
#include <anima/delta_mush.h>
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto character = examples::binding_scene();
    auto bind = rest_pose(character.skeleton);
    auto &mesh = character.meshes[0];
    mesh.joint_nodes = {0, 1, 2};
    for (const auto &g : forward_kinematics(bind))
      mesh.inverse_bind.push_back(g.inverse());
    mesh.weights = Eigen::MatrixXd::Zero(mesh.positions.rows(), 3);
    // The same prescribed linear weights and poses isolate the deformation method.
    for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
      double u = mesh.positions(v, 1) / 1.2;
      int j = std::min(1, int(u));
      mesh.weights(v, j) = 1 - (u - j);
      mesh.weights(v, j + 1) = u - j;
    }
    validate(character);
    DeltaMushOptions options;
    auto model = prepare_delta_mush(mesh, bind, options);
    auto neutral = deform_delta_mush(model, bind);
    double rest_error = (neutral.positions - mesh.positions).rowwise().norm().maxCoeff();
    workflows::require(rest_error < 1e-8, "Direct Delta Mush changed the bind shape");
    auto motion = examples::binding_motion(character.skeleton);
    double difference = 0;
    Eigen::Vector3d lower = mesh.positions.colwise().minCoeff();
    Eigen::Vector3d upper = mesh.positions.colwise().maxCoeff();
#ifdef ANIMA_WORKFLOW_VIEWER
    std::vector<Character> shown(3, character);
    for (auto &c : shown) {
      auto &m = c.meshes[0];
      m.joint_nodes.clear();
      m.inverse_bind.clear();
      m.weights.resize(0, 0);
      m.tangents.resize(0, 0);
      m.morph_targets.clear();
      m.morph_defaults.assign(motion.frames(), 0);
    }
    shown[0].meshes[0].material.base_color = {.48, .55, .62, 1};
    shown[1].meshes[0].material.base_color = {.38, .53, .69, 1};
    auto playback = workflows::recording(character.skeleton, 15);
    playback.morph_weights[0] = Matrix<double>::Identity(motion.frames(), motion.frames());
#endif
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      auto pose = sample(motion, motion.start + f * motion.interval);
      std::vector<DeformedMesh> surfaces = {deform_mesh(mesh, pose),
                                            deform_mesh(mesh, pose, SkinningMethod::DualQuaternion),
                                            deform_delta_mush(model, pose)};
      for (const auto &s : surfaces) {
        workflows::require(s.positions.allFinite() && s.normals.allFinite(), "Invalid deformation");
        lower = lower.cwiseMin(Eigen::Vector3d(s.positions.colwise().minCoeff()));
        upper = upper.cwiseMax(Eigen::Vector3d(s.positions.colwise().maxCoeff()));
      }
      difference = std::max(
          difference, (surfaces[0].positions - surfaces[2].positions).rowwise().norm().maxCoeff());
#ifdef ANIMA_WORKFLOW_VIEWER
      if (args.visual()) {
        for (std::size_t method = 0; method < shown.size(); ++method) {
          MorphTargetT<double> shape;
          shape.positions = surfaces[method].positions - mesh.positions;
          // All comparisons use geometric normals from their deformed triangles.
          shape.normals = vertex_normals(surfaces[method].positions, mesh.triangles) - mesh.normals;
          shown[method].meshes[0].morph_targets.push_back(std::move(shape));
        }
        workflows::append(playback, bind);
      }
#endif
    }
    std::filesystem::create_directories(args.output);
    std::ofstream out(args.output / "deformation.txt");
    out << "duration_seconds " << motion.duration() << "\nrest_error_m " << rest_error
        << "\nmaximum_lbs_ddm_difference_m " << difference << '\n';
    if (!out)
      throw std::runtime_error("Cannot write deformation.txt");
    std::cout << "Bind-shape error " << rest_error << " m; maximum LBS/DDM difference "
              << difference << " m (a difference, not a quality score)\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      const std::vector<std::string> names = {"Linear blend", "Dual quaternion",
                                              "Direct Delta Mush"};
      for (std::size_t i = 0; i < shown.size(); ++i)
        v.add_character(shown[i], playback, names[i]);
      v.set_mesh_visible(true);
      v.set_skeleton_visible(false);
      workflows::style(v);
      v.set_root_trails_visible(false);
      // Fit the complete deformed sequence, including the widest bend. Use the
      // narrower recording viewport (960 / three panels / 600 pixels).
      auto camera = v.camera();
      camera.center = ((lower + upper) * .5).cast<float>();
      Eigen::Vector3d z(std::cos(camera.pitch) * std::sin(camera.yaw), std::sin(camera.pitch),
                        std::cos(camera.pitch) * std::cos(camera.yaw));
      Eigen::Vector3d x(std::cos(camera.yaw), 0, -std::sin(camera.yaw)), y = z.cross(x);
      double distance = 0;
      for (int corner = 0; corner < 8; ++corner) {
        Eigen::Vector3d point;
        for (int axis = 0; axis < 3; ++axis)
          point[axis] = (corner & (1 << axis)) ? upper[axis] : lower[axis];
        Eigen::Vector3d offset = point - camera.center.cast<double>();
        distance =
            std::max(distance, z.dot(offset) + std::max(std::abs(x.dot(offset)) /
                                                            (std::tan(.42) * (960. / 3 / 600)),
                                                        std::abs(y.dot(offset)) / std::tan(.42)));
      }
      camera.distance = float(distance * 1.08);
      v.set_camera(camera);
      workflows::show(v, args, 2);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
