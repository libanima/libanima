// SPDX-License-Identifier: MPL-2.0
#include "gait_demo.h"
int main(int argc, char **argv) {
  try {
    auto character = examples::locomotion("trex", 0, 1, 30);
    auto rig = anima::setup_gait(anima::sample(character.motion, 0), character.feet);
    auto pattern = anima::biped_gait(anima::BipedGait::Run);
    anima::GaitOptions timing;
    timing.period = .7;
    timing.speed = .8;
    timing.foot_lift = .14;
    timing.body_bounce = .015;
    return gait_demo::run(rig, pattern, timing, false, argc, argv);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
