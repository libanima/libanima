// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc != 3) {
      std::cerr << "Usage: anima_example input.bvh output.bvh\n";
      return 2;
    }
    auto motion = anima::load_bvh(argv[1]);
    auto edited = anima::smooth(anima::resample(motion, 60.0));
    anima::save_bvh(argv[2], edited);
    std::cout << edited.frames() << " frames, " << edited.skeleton->size() << " joints\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
