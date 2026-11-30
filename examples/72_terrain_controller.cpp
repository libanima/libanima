// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    const auto fixture = examples::locomotion("quadruped", 0, 1, 30);
    const auto calibration = sample(fixture.motion, 0);
    const auto rig = setup_gait(calibration, fixture.feet);
    Matrix<double> vertices(4, 3);
    vertices << -3, -.24, -3, 3, -.24, -3, 3, .48, 6, -3, .48, 6;
    Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> triangles(2, 3);
    triangles << 0, 2, 1, 0, 3, 2;
    GaitTerrain terrain;
    terrain.surface = {vertices, triangles};
    terrain.feet =
        setup_foot_landmarks(calibration, examples::stick_sole_hints(calibration, fixture.feet))
            .limbs();
    ProceduralGaitController controller(rig, quadruped_gait(QuadrupedGait::Walk), {}, terrain);
    auto motion = workflows::recording(fixture.motion.skeleton);
    std::filesystem::create_directories(args.output);
    std::ofstream csv(args.output / "terrain.csv");
    csv << "time,body_height_shift,max_ik_residual\n";
    double maximum = 0, drift = 0;
    GaitControllerFrame previous;
    for (int f = 0; f <= 360; ++f) {
      const double t = f / 30.;
      GaitControl input;
      input.speed = t < 1 || t >= 10 ? 0 : .22;
      input.turn_rate = t >= 7 && t < 10 ? .10 : 0;
      input.period = 1.;
      input.foot_lift = .10;
      const auto frame = controller.update(input, f ? 1. / 30 : 0);
      workflows::require(frame.accepted, "Terrain gait request rejected");
      workflows::append(motion, frame.pose);
      for (std::size_t i = 0; i < fixture.feet.size(); ++i) {
        maximum = std::max(maximum, frame.residuals[i]);
        if (f && frame.stance[i] && previous.stance[i])
          drift = std::max(drift, (frame.foot_targets[i] - previous.foot_targets[i]).norm());
      }
      csv << t << ',' << frame.terrain_body_shift << ','
          << *std::max_element(frame.residuals.begin(), frame.residuals.end()) << '\n';
      previous = frame;
    }
    workflows::require(drift < 1e-8, "Terrain stance anchors moved");
    save_bvh(args.output / "terrain-controller.bvh", motion);
    std::cout << "Uphill walking, turning, and planted idle; stance drift " << drift
              << " m; maximum IK residual " << maximum << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(motion, "Terrain controller");
      auto environment = viewer_style(ViewerStyle::Studio);
      environment.grid = false;
      environment.shadow_mode = ViewerShadowMode::ShadowMap;
      environment.shadow_samples = 12;
      viewer.set_environment(environment);
      viewer.set_playing(false);
      viewer.set_color(0, {.30f, .46f, .64f});
      viewer.set_root_trails_visible(false);
      Character ground;
      ground.name = "Terrain";
      Joint root;
      root.name = "Terrain";
      ground.skeleton = std::make_shared<const Skeleton>(std::vector<Joint>{root});
      SkinnedMesh mesh;
      mesh.mesh_node = 0;
      mesh.positions = vertices;
      mesh.triangles = triangles;
      mesh.normals = vertex_normals(vertices, triangles);
      mesh.material.base_color = {.72, .76, .82, 1};
      mesh.material.double_sided = true;
      ground.meshes = {mesh};
      viewer.add_object(ground, "Ramp");
      viewer.look_at({2.8f, 2.0f, 4.5f}, {0, .85f, 1.2f});
      ViewerCapture capture;
      capture.width = 1280;
      capture.height = 720;
      capture.begin = 5.5;
      if (!args.capture.empty())
        viewer.capture_image(args.capture, capture);
      if (args.view)
        viewer.launch();
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
