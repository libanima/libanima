// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <cmath>
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    auto motion = anima::load_bvh(argv[1]);
    const auto initial = anima::joint_positions(anima::sample(motion, 0));
    const int left = motion.skeleton->find_joint("LeftAnkle"),
              right = motion.skeleton->find_joint("RightAnkle");
    std::vector<anima::Mat4<double>> global;
    double drift = 0, minimum_height = 1e10, length_error = 0;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      anima::forward_kinematics(*motion.skeleton, motion.frame(f), global);
      for (std::size_t j = 0; j < motion.skeleton->size(); ++j) {
        minimum_height = std::min(minimum_height, global[j](1, 3));
        const auto &joint = motion.skeleton->joints()[j];
        if (joint.parent >= 0)
          length_error = std::max(
              length_error,
              std::abs(
                  (global[j].block<3, 1>(0, 3) - global[joint.parent].block<3, 1>(0, 3)).norm() -
                  joint.rest.translation.norm()));
      }
      drift = std::max({drift, (global[left].block<3, 1>(0, 3) - initial[left]).norm(),
                        (global[right].block<3, 1>(0, 3) - initial[right]).norm()});
    }
    if (drift > 1e-10 || minimum_height < -1e-10 || length_error > 1e-10)
      throw std::runtime_error("Fixture foot, ground, or bone-length invariant failed");
    std::cout << motion.frames() << " frames: max foot drift=" << drift
              << " m, minimum joint height=" << minimum_height
              << " m, max bone-length error=" << length_error << " m\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
