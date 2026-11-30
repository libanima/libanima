// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/procedural_controller.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
int main() {
  try {
    for (auto kind : {"quadruped", "trex"})
      for (auto mode : {GaitIdleMode::Plant, GaitIdleMode::StepInPlace}) {
        auto f = examples::locomotion(kind, 0, 1, 30);
        auto rig = setup_gait(sample(f.motion, 0), f.feet);
        bool quad = std::string(kind) == "quadruped";
        auto walk = quad ? quadruped_gait(QuadrupedGait::Walk) : biped_gait(BipedGait::Walk);
        auto fast = quad ? quadruped_gait(QuadrupedGait::Gallop) : biped_gait(BipedGait::Run);
        GaitControllerOptions options;
        options.idle = mode;
        ProceduralGaitController c(rig, walk, options);
        GaitControl input;
        input.speed = .18;
        input.foot_lift = .06;
        if (quad && mode == GaitIdleMode::Plant) {
          auto walker = c;
          const auto origin = rig.calibration.local[rig.root].translation;
          std::vector<Eigen::Vector3d> points{origin, origin + .1 * rig.forward,
                                              origin + .2 * rig.forward, origin + rig.up};
          auto route = gait_route(points, {{0, 1}, {1, 2}, {0, 3}, {3, 2}}, 0, 2);
          check(route == std::vector<std::size_t>({0, 1, 2}) &&
                    gait_route(points, {}, 2, 0).empty(),
                "Navigation graph route or unreachable goal");
          points.resize(3);
          std::size_t cursor = 0;
          for (int f = 0; f < 600 && cursor < points.size(); ++f)
            check(walker.follow_route(points, cursor, input, 1. / 120).accepted,
                  "Waypoint update rejected");
          check(cursor == points.size(), "Gait did not arrive at the goal");
        }
        auto before = c.update(input, 0);
        check(before.accepted, "initial gait rejected");
        for (int i = 1; i <= 1200; ++i) {
          if (i == 87 || i == 540) {
            auto phase = c.phase();
            c.transition_gait(i == 87 ? fast : walk, .8);
            auto unchanged = c.update(input, 0);
            check(c.phase() == phase, "transition reset phase");
            for (size_t k = 0; k < before.foot_targets.size(); ++k)
              check((unchanged.foot_targets[k] - before.foot_targets[k]).norm() < 1e-10,
                    "transition teleported foot");
          }
          auto checkpoint = c;
          auto frame = c.update(input, 1. / 120);
          auto replay = checkpoint.update(input, 1. / 120);
          check(frame.accepted, "transition unreachable");
          for (size_t k = 0; k < frame.foot_targets.size(); ++k) {
            check((frame.foot_targets[k] - replay.foot_targets[k]).norm() < 1e-12,
                  "transition replay differs");
            if (before.stance[k] && frame.stance[k])
              check((frame.foot_targets[k] - before.foot_targets[k]).norm() < 1e-8,
                    "transition slid planted foot");
            check((frame.foot_targets[k] - before.foot_targets[k]).norm() < .035,
                  "transition discontinuity");
          }
          before = frame;
        }
        check(!c.transitioning(), "gait never settled");
        check(std::abs(c.pattern().duty_factor[0] - walk.duty_factor[0]) < 1e-10,
              "target pattern lost");
        c.reset();
        check(!c.transitioning() && c.time() == 0, "reset retained transition");
        auto invalid = walk;
        invalid.duty_factor[0] = 1;
        bool rejected = false;
        try {
          c.transition_gait(invalid);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        check(rejected && !c.transitioning(), "invalid request changed state");
      }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << "Gait transition checks passed\n";
}
