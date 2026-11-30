// SPDX-License-Identifier: MPL-2.0
#include "classical_view.h"
#include "procedural.h"
#include <iostream>
int main(int argc, char **argv) {
  try {
    using namespace anima;
    auto source = examples::locomotion("humanoid", .4, 8.8, 30);
    const auto calibration = rest_pose(source.motion.skeleton);
    // Use the actual displayed sphere bottoms, with editable per-foot hints.
    auto hints = examples::stick_sole_hints(calibration, source.feet);
    auto setup = setup_foot_landmarks(calibration, hints);
    for (const auto &foot : setup.feet)
      for (const auto &message : foot.messages)
        std::cout << source.motion.skeleton->joints()[foot.chain[2]].name << ": " << message
                  << '\n';
    auto limbs = setup.limbs(); // Refuses unresolved landmarks; retains editable FootLimb data.
    ContactTrack contacts;
    contacts.skeleton = source.motion.skeleton;
    contacts.start = source.motion.start;
    contacts.end = source.motion.end();
    for (std::size_t l = 0; l < limbs.size(); ++l)
      for (const auto &event : source.motion.events)
        if (event.name == source.motion.skeleton->joints()[limbs[l].chain[2]].name + " stance")
          contacts.contacts.push_back({limbs[l].chain[2], event.begin, event.end, {}, {}});
    auto plants = footplants(source.motion, limbs, contacts);
    if (plants.size() < 12)
      throw std::runtime_error("The example must include several alternating planted intervals");
    auto edited = source.motion;
    for (std::size_t f = 0; f < edited.frames(); ++f) {
      double t = f * edited.interval;
      edited.frame(f)[0].translation.x() += .035 * std::sin(5 * t);
      edited.frame(f)[0].translation.z() += .025 * std::sin(7 * t);
    }
    FootskateOptions options;
    options.max_stretch = 1;
    options.ground_height = 0;
    options.blend_duration = .14;
    auto fixed = cleanup_footskate(edited, limbs, plants, options);
    double before = 0, after = 0, step = 0, penetration = 0;
    std::vector<Eigen::Vector3d> previous;
    for (std::size_t f = 0; f < edited.frames(); ++f) {
      double t = f * edited.interval;
      auto a = forward_kinematics(sample(edited, t)),
           b = forward_kinematics(sample(fixed.motion, t));
      for (const auto &plant : plants)
        if (t + 1e-10 >= plant.begin && t - 1e-10 <= plant.end) {
          int ankle = limbs[plant.limb].chain[2];
          Eigen::Vector3d ah =
              a[ankle].block<3, 1>(0, 3) + a[ankle].block<3, 3>(0, 0) * limbs[plant.limb].heel;
          before = std::max(before, (ah - *plant.heel).norm());
        }
      for (std::size_t l = 0; l < limbs.size(); ++l) {
        after = std::max(
            {after, double(fixed.reports[f].heel_error[l]), double(fixed.reports[f].toe_error[l])});
        penetration = std::max(penetration, double(fixed.reports[f].penetration[l]));
      }
      auto positions = joint_positions(sample(fixed.motion, t));
      for (std::size_t j = 0; j < positions.size(); ++j)
        if (!previous.empty())
          step = std::max(step, (positions[j] - previous[j]).norm());
      previous = positions;
    }
    std::cout << fixed.motion.frames() << " frames; plant error " << before << " -> " << after
              << " m; max joint step " << step << " m; sole penetration " << penetration << " m\n";
    if (!fixed.satisfied || after > 1e-4 || step > .12)
      throw std::runtime_error("Footskate example quality bounds exceeded");
    if (argc > 1) {
      std::string mode = argv[1];
      if (mode == "--export" && argc == 3) {
        auto output = fixed.motion;
        output.events.clear();
        save_bvh(argv[2], output);
        std::cout << "BVH omits source event tracks\n";
      } else {
#ifdef ANIMA_CLASSICAL_VIEWER
        if (mode != "--view" && (mode != "--sequence" || argc != 3))
          throw std::invalid_argument("Use --view, --sequence directory, or --export file.bvh");
        Viewer viewer;
        viewer.add_motion(edited, "Edited motion");
        viewer.add_motion(fixed.motion, "Foot plants restored");
        viewer.set_color(0, {.48f, .55f, .62f});
        viewer.set_color(1, {.30f, .46f, .64f});
        viewer.set_environment(viewer_style(ViewerStyle::Studio));
        viewer.add_plane(200, 200);
        viewer.set_root_trails_visible(false);
        viewer.set_camera({{0, .85f, 0}, .6f, .18f, 3.2f});
        viewer.set_follow_target({0, -1, {0, .85f, 0}});
        viewer.set_follow(true);
        viewer.set_playing(true);
        ViewerOptions view;
        view.title = "libanima | Footskate cleanup";
        view.width = 1280;
        view.height = 720;
        if (mode == "--sequence") {
          view.visible = false;
          view.frame_limit = int(edited.frames());
          view.fixed_step = edited.interval;
          view.sequence = argv[2];
          view.show_controls = false;
          view.throw_on_render_error = true;
        }
        viewer.launch(view);
#else
        throw std::invalid_argument("Build the viewer to display the example");
#endif
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
