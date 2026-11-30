// SPDX-License-Identifier: MPL-2.0
#include "gait_demo.h"
int main(int argc, char **argv) {
  try {
    // The original rig is calibrated with stationary, bent legs.
    auto character = examples::locomotion("quadruped", 0, 1, 30);
    auto rig = anima::setup_gait(anima::sample(character.motion, 0), character.feet);
    auto pattern = anima::quadruped_gait(anima::QuadrupedGait::Gallop);
    anima::GaitOptions timing;
    timing.period = .8;
    timing.speed = .75;
    timing.foot_lift = .12;
    timing.body_bounce = .015;
    // Headless by default. --view adds editable gait and timing controls.
    return gait_demo::run(rig, pattern, timing, true, argc, argv);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
