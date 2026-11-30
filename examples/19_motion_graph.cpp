// SPDX-License-Identifier: MPL-2.0
#include "classical_view.h"
#include "procedural.h"
#include <iostream>
int main(int argc, char **argv) {
  try {
    using namespace anima;
    auto first = examples::locomotion("humanoid", .35, 2.2, 30);
    auto second = examples::locomotion("humanoid", .5, 2.2, 30);
    Transform offset;
    offset.rotation = Eigen::AngleAxisd(.8, Eigen::Vector3d::UnitY());
    offset.translation = {2, 0, 1};
    second.motion = transform_motion(second.motion, offset);
    MotionGraphOptions options;
    options.window = 8;
    options.stride = 2;
    options.max_rms = .065;
    options.same_clip_separation = 25;
    options.keep_largest_cycle = true;
    auto graph =
        build_motion_graph(std::vector<SampledMotion>{first.motion, second.motion}, options);
    std::size_t transitions = 0;
    for (const auto &e : graph.edges)
      transitions += e.transition;
    if (!transitions)
      throw std::runtime_error("No automatic transitions found");
    int since_jump = 0;
    MotionGraphSelector selector = [&](const MotionGraphState &,
                                       const std::vector<std::size_t> &edges) {
      ++since_jump;
      if (since_jump > 16)
        for (auto e : edges)
          if (graph.edges[e].transition) {
            since_jump = 0;
            return std::optional<std::size_t>(e);
          }
      return std::optional<std::size_t>(edges.front());
    };
    MotionGraphState initial;
    while (initial.node < graph.nodes.size() && !graph.nodes[initial.node].enabled)
      ++initial.node;
    auto walk = walk_motion_graph(graph, initial, 80, selector);
    // Propagate stance only when both contributing samples agree during a blend.
    ContactTrack contacts;
    contacts.skeleton = walk.motion.skeleton;
    contacts.start = walk.motion.start;
    contacts.end = walk.motion.end();
    const auto calibration = rest_pose(first.motion.skeleton);
    auto setup =
        setup_foot_landmarks(calibration, examples::stick_sole_hints(calibration, first.feet));
    for (const auto &foot : setup.feet)
      for (const auto &message : foot.messages)
        std::cout << first.motion.skeleton->joints()[foot.chain[2]].name << ": " << message << '\n';
    auto limbs = setup.limbs();
    for (std::size_t l = 0; l < limbs.size(); ++l) {
      const auto &limb = limbs[l];
      const auto name = first.motion.skeleton->joints()[limb.chain[2]].name + " stance";
      auto planted = [&](std::size_t c, std::size_t f) {
        const auto &clip = graph.clips[c];
        double time = clip.start + f * clip.interval;
        for (const auto &event : clip.events)
          if (event.name == name && time + 1e-10 >= event.begin && time - 1e-10 <= event.end)
            return true;
        return false;
      };
      std::optional<std::size_t> begin;
      for (std::size_t f = 0; f <= walk.sources.size(); ++f) {
        bool active = false;
        if (f < walk.sources.size()) {
          auto s = walk.sources[f];
          bool a = planted(s.first_clip, s.first_frame), b = planted(s.second_clip, s.second_frame);
          active = s.second_weight == 0 ? a : s.second_weight == 1 ? b : a && b;
        }
        if (active && !begin)
          begin = f;
        if (!active && begin) {
          if (f > *begin + 1)
            contacts.contacts.push_back({limb.chain[2],
                                         *begin * walk.motion.interval,
                                         (f - 1) * walk.motion.interval,
                                         {},
                                         {}});
          begin.reset();
        }
      }
    }
    auto plants = footplants(walk.motion, limbs, contacts);
    FootskateOptions cleanup;
    cleanup.max_stretch = 1;
    cleanup.ground_height = 0;
    auto corrected = cleanup_footskate(walk.motion, limbs, plants, cleanup);
    if (!corrected.satisfied)
      throw std::runtime_error("Graph walk has unresolved foot constraints");
    walk.motion = corrected.motion;
    std::size_t jumps = 0;
    double max_step = 0, penetration = 0, support_gap = 0;
    for (auto e : walk.edges)
      jumps += graph.edges[e].transition;
    for (std::size_t f = 0; f < walk.motion.frames(); ++f) {
      const double time = f * walk.motion.interval;
      const auto pose = sample(walk.motion, time);
      for (int foot : first.feet) {
        const double bottom = examples::stick_foot_bottom(pose, foot);
        penetration = std::max(penetration, -bottom);
        for (const auto &contact : contacts.contacts)
          if (contact.joint == foot && time >= contact.begin - 1e-10 && time <= contact.end + 1e-10)
            support_gap = std::max(support_gap, std::abs(bottom));
      }
    }
    for (std::size_t f = 1; f < walk.motion.frames(); ++f) {
      auto a = joint_positions(sample(walk.motion, (f - 1) * walk.motion.interval)),
           b = joint_positions(sample(walk.motion, f * walk.motion.interval));
      for (std::size_t j = 0; j < a.size(); ++j)
        max_step = std::max(max_step, (b[j] - a[j]).norm());
    }
    std::cout << graph.nodes.size() << " nodes; " << transitions << " automatic transitions; "
              << jumps << " jumps in " << walk.motion.frames()
              << " generated frames; max joint step " << max_step << " m; foot penetration "
              << penetration << " m; planted surface gap " << support_gap << " m\n";
    if (!jumps || max_step > .15 || penetration > 1e-4 || support_gap > 1e-4)
      throw std::runtime_error("Graph example traversal, continuity, or foot support failed");
    if (argc > 1) {
      std::string mode = argv[1];
      if (mode == "--export" && argc == 3)
        save_bvh(argv[2], walk.motion);
      else {
#ifdef ANIMA_CLASSICAL_VIEWER
        if (mode != "--view" && (mode != "--sequence" || argc != 3))
          throw std::invalid_argument("Use --view, --sequence directory, or --export file.bvh");
        examples::classical_view({walk.motion}, {"Automatic graph walk"}, "libanima | Motion graph",
                                 mode == "--sequence" ? argv[2] : "");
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
