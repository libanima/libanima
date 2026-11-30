// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto source = examples::locomotion("humanoid", 0, 1);
    auto pose = sample(source.motion, .4);
    auto reference = rest_pose(source.motion.skeleton);
    for (const auto &leg : source.legs)
      for (int j : leg)
        pose.local[j] = reference.local[j];
    auto positions = joint_positions(pose);
    double lowest = positions[source.feet.front()].y();
    for (int j : source.feet)
      lowest = std::min(lowest, positions[j].y());
    pose.local[0].translation.y() += .025 - lowest;
    for (std::size_t f = 0; f < source.motion.frames(); ++f)
      std::copy(pose.local.begin(), pose.local.end(), source.motion.frame(f).begin());
    source.motion.events.clear();
    auto setup = setup_foot_landmarks(reference, source.feet);
    auto limbs = setup.limbs();
    ContactTrack contacts;
    contacts.skeleton = source.motion.skeleton;
    contacts.start = source.motion.start;
    contacts.end = source.motion.end();
    for (int j : source.feet)
      contacts.contacts.push_back({j, contacts.start, contacts.end, {}, {}});
    Matrix<double> vertices(4, 3);
    vertices << -.7, -.10, -.5, .7, .18, -.5, .7, .26, .5, -.7, -.02, .5;
    Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> triangles(2, 3);
    triangles << 0, 2, 1, 0, 3, 2;
    CollisionSurface terrain(vertices, triangles);
    TerrainFootOptions placement;
    placement.clearance = .025; // Stick segment radius keeps the rendered sole above the ramp.
    auto plants = terrain_footplants(source.motion, limbs, contacts, terrain, placement);
    if (!plants.complete)
      throw std::runtime_error("Terrain support incomplete");
    FootskateOptions options;
    options.max_stretch = 1;
    options.max_root_shift = .2;
    auto fixed = cleanup_footskate(source.motion, limbs, plants.plants, options);
    double error = 0;
    for (const auto &r : fixed.reports)
      for (std::size_t j = 0; j < limbs.size(); ++j)
        error = std::max({error, r.heel_error[j], r.toe_error[j]});
    std::cout << plants.plants.size() << " terrain plants; maximum sole-anchor residual " << error
              << " m\n";
    if (!fixed.satisfied || error > 1e-4)
      throw std::runtime_error("Terrain example residual exceeded");
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      Viewer viewer;
      viewer.add_motion(source.motion, "Input pose");
      viewer.add_motion(fixed.motion, "Terrain placement");
      viewer.set_color(0, {.48f, .55f, .62f});
      viewer.set_color(1, {.3f, .46f, .64f});
      Character object;
      object.name = "Ramp";
      std::vector<Joint> nodes(1);
      nodes[0].name = "Ramp";
      object.skeleton = std::make_shared<const Skeleton>(nodes);
      SkinnedMesh mesh;
      mesh.mesh_node = 0;
      mesh.positions = vertices;
      mesh.triangles = triangles;
      mesh.normals = vertex_normals(vertices, triangles);
      mesh.material.base_color = {.72, .75, .78, 1};
      mesh.material.double_sided = true;
      object.meshes.push_back(mesh);
      viewer.add_object(object, "Sloped support");
      viewer.set_camera({{0, .87f, 0}, -.65f, .22f, 2.55f});
      viewer.set_playing(false);
      auto env = viewer_style(ViewerStyle::Studio);
      env.grid = false;
      viewer.set_environment(env);
      ViewerOptions display;
      display.title = "libanima | Terrain foot placement";
      display.width = 1450;
      display.height = 750;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        display.visible = false;
        display.frame_limit = 3;
        display.show_controls = false;
        display.capture = argv[2];
        display.throw_on_render_error = true;
      } else if (argc != 2 || std::string(argv[1]) != "--view")
        throw std::invalid_argument("Use --view or --capture file.png");
      viewer.launch(display);
    }
#else
    if (argc > 1)
      throw std::invalid_argument("Enable viewer for display");
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
