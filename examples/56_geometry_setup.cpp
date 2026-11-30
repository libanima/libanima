// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("humanoid", 0, 1, 30);
    auto pose = sample(fixture.motion, .4);
    Matrix<double> selected(4, 3);
    selected << -1, .1, -1, 1, .3, -1, 1, .3, 1, -1, .1, 1;
    auto plane = fit_plane(selected);
    Character character;
    character.skeleton = pose.skeleton;
    auto colliders = setup_joint_colliders(character, pose); // No mesh: all estimates are reported.
    auto cloud = setup_graph_landmarks(pose);
    std::cout << "Plane normal: " << plane.plane.normal.transpose() << "; fit RMS: " << plane.rms
              << " m\n"
              << colliders.estimated_joints.size() << " skeleton-estimated collision radii; "
              << cloud.landmarks.size() << " weighted graph probes\n";
    // All outputs remain ordinary editable data.
    colliders.colliders.front().radius *= .8;
    MotionGraphOptions options;
    options.window = 4;
    options.stride = 5;
    auto graph =
        build_motion_graph(std::vector<SampledMotion>{fixture.motion}, options, cloud.landmarks);
    workflows::require(!graph.nodes.empty(), "Empty graph example");
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(fixture.motion, "Geometry setup");
      workflows::style(viewer);
      viewer.set_layout(ViewerLayout::FourViews);
      workflows::show(viewer, args, .4);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
