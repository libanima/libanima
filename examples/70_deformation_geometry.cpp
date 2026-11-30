// SPDX-License-Identifier: MPL-2.0
#include "binding_scene.h"
#include "workflow_common.h"
#include <Eigen/LU>
#include <anima/deformation_geometry.h>
#include <fstream>
using namespace anima;
#ifdef ANIMA_WORKFLOW_VIEWER
namespace {
SkinnedMesh marker() {
  SkinnedMesh m;
  m.name = "Surface target";
  m.mesh_node = 0;
  m.positions.resize(8, 3);
  m.positions << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1;
  m.positions *= .045;
  m.triangles.resize(12, 3);
  m.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0,
      5, 4, 3, 7, 6, 3, 6, 2;
  m.normals = vertex_normals(m.positions, m.triangles);
  m.material.base_color = {.62, .66, .70, 1};
  m.material.metallic = 0;
  m.material.roughness = .7;
  return m;
}
} // namespace
#endif
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto character = examples::binding_scene(19, 18);
    auto bind = rest_pose(character.skeleton);
    auto &mesh = character.meshes[0];
    mesh.joint_nodes = {0, 1, 2};
    for (const auto &g : forward_kinematics(bind))
      mesh.inverse_bind.push_back(g.inverse());
    mesh.weights = Eigen::MatrixXd::Zero(mesh.positions.rows(), 3);
    for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
      double u = mesh.positions(v, 1) / 1.2;
      int j = std::min(1, int(u));
      mesh.weights(v, j) = 1 - (u - j);
      mesh.weights(v, j + 1) = u - j;
    }
    validate(character);
    const std::vector<GeometryDeformation> methods = {GeometryDeformation::LinearBlend,
                                                      GeometryDeformation::DualQuaternion,
                                                      GeometryDeformation::DirectDeltaMush};
    const std::vector<std::string> names = {"Linear blend", "Dual quaternion", "Direct Delta Mush"};
    std::vector<DeformationGeometry> models;
    for (auto method : methods) {
      DeformationGeometryOptions options;
      options.method = method;
      // Preserve local bend detail on this short demonstration tube.
      options.delta_mush.iterations = 4;
      options.delta_mush.rotation_smoothing = 1;
      options.delta_mush.translation_smoothing = .5;
      options.delta_mush.translation_blend = .5;
      models.push_back(prepare_deformation_geometry(character, options));
    }
    auto motion = examples::binding_motion(character.skeleton);
    // This triangle lies on the mixed-weight portion above the middle joint.
    MeshLandmark landmark{0, 12 * 18 * 2 + 2 * 4, Eigen::Vector3d(.2, .3, .5)};
    std::filesystem::create_directories(args.output);
    std::ofstream out(args.output / "surface-contact.csv");
    out << "method,time,input_error,output_error\n";
    double maximum = 0;
    Eigen::Vector3d lower = Eigen::Vector3d::Constant(1e9), upper = -lower;
#ifdef ANIMA_WORKFLOW_VIEWER
    std::vector<Character> shown(3, character);
    auto playback = workflows::recording(character.skeleton, 15);
    playback.morph_weights[0] = Matrix<double>::Identity(motion.frames(), motion.frames());
    for (auto &c : shown) {
      auto &m = c.meshes[0];
      m.joint_nodes.clear();
      m.inverse_bind.clear();
      m.weights.resize(0, 0);
      m.tangents.resize(0, 0);
      m.morph_defaults.assign(motion.frames(), 0);
      c.meshes.push_back(marker());
      c.meshes.back().morph_defaults.assign(motion.frames(), 0);
    }
#endif
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const double time = motion.start + f * motion.interval;
      auto pose = sample(motion, time);
      Eigen::Vector3d target = deformation_point(models[0], pose, landmark) +
                               Eigen::Vector3d(.04 * std::sin(time), .015, .025 * std::cos(time));
      for (std::size_t method = 0; method < models.size(); ++method) {
        IKPriority priority;
        priority.custom_terms = {deformation_target(models[method], landmark, target, 1e-5)};
        WholeBodyOptions solve;
        solve.variables = PoseVariables{{}, {0}};
        solve.position_tolerance = 1e-5;
        auto result = solve_whole_body(pose, {priority}, solve);
        double before = (deformation_point(models[method], pose, landmark) - target).norm();
        double after = (deformation_point(models[method], result.pose, landmark) - target).norm();
        workflows::require(after < 2e-5, "Selected deformation did not meet the surface target");
        maximum = std::max(maximum, after);
        out << names[method] << ',' << time << ',' << before << ',' << after << '\n';
        auto surface = deform_geometry(models[method], result.pose, 0);
        lower = lower.cwiseMin(Eigen::Vector3d(surface.positions.colwise().minCoeff()))
                    .cwiseMin(target - Eigen::Vector3d::Constant(.04));
        upper = upper.cwiseMax(Eigen::Vector3d(surface.positions.colwise().maxCoeff()))
                    .cwiseMax(target + Eigen::Vector3d::Constant(.04));
#ifdef ANIMA_WORKFLOW_VIEWER
        if (args.visual()) {
          MorphTargetT<double> shape;
          shape.positions = surface.positions - mesh.positions;
          shape.normals = vertex_normals(surface.positions, mesh.triangles) - mesh.normals;
          shown[method].meshes[0].morph_targets.push_back(std::move(shape));
          MorphTargetT<double> mark;
          mark.positions = Matrix<double>::Zero(8, 3);
          mark.positions.rowwise() += target.transpose();
          shown[method].meshes[1].morph_targets.push_back(std::move(mark));
        }
#endif
      }
#ifdef ANIMA_WORKFLOW_VIEWER
      if (args.visual())
        workflows::append(playback, bind);
#endif
    }
    if (!out)
      throw std::runtime_error("Cannot write surface-contact.csv");
    std::cout << "Three deformation methods, " << motion.frames()
              << " poses each; maximum surface-target error " << maximum << "\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      // One common display translation keeps the moving tube above the studio
      // floor; numerical contact coordinates and their CSV remain unchanged.
      const double lift = std::max(0., .04 - lower.y());
      for (std::size_t f = 0; f < playback.frames(); ++f)
        playback.frame(f)[0].translation.y() += lift;
      lower.y() += lift;
      upper.y() += lift;
      Viewer viewer;
      for (std::size_t i = 0; i < shown.size(); ++i)
        viewer.add_character(shown[i], playback, names[i]);
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      workflows::style(viewer);
      viewer.set_root_trails_visible(false);
      auto camera = viewer.camera();
      camera.center = ((lower + upper) * .5).cast<float>();
      camera.pitch = .2;
      camera.yaw = .5;
      Eigen::Vector3d z(std::cos(camera.pitch) * std::sin(camera.yaw), std::sin(camera.pitch),
                        std::cos(camera.pitch) * std::cos(camera.yaw));
      Eigen::Vector3d x(std::cos(camera.yaw), 0, -std::sin(camera.yaw)), y = z.cross(x);
      double distance = 0;
      for (int corner = 0; corner < 8; ++corner) {
        Eigen::Vector3d point;
        for (int axis = 0; axis < 3; ++axis)
          point[axis] = (corner & (1 << axis)) ? upper[axis] : lower[axis];
        auto offset = (point - camera.center.cast<double>()).eval();
        distance =
            std::max(distance, z.dot(offset) + std::max(std::abs(x.dot(offset)) /
                                                            (std::tan(.42) * (960. / 3 / 600)),
                                                        std::abs(y.dot(offset)) / std::tan(.42)));
      }
      camera.distance = float(distance * 1.08);
      viewer.set_camera(camera);
      workflows::show(viewer, args, 9);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
