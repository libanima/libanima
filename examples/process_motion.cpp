// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <cmath>
#include <iostream>
#include <string>
int main(int argc, char **argv) {
  try {
    if (argc < 3) {
      std::cerr
          << "Usage: anima_process inspect input.bvh [unit_scale]\n"
             "       anima_process resample|smooth|retime|repeat|loop input.bvh output.bvh value "
             "[unit_scale]\n"
             "       anima_process warp input.bvh output.bvh mapping.csv [unit_scale]\n"
             "       anima_process reverse input.bvh output.bvh [unit_scale]\n";
      return 2;
    }
    const std::string command = argv[1];
    auto number = [](const char *text) {
      std::size_t end = 0;
      double x = std::stod(text, &end);
      if (end != std::string(text).size() || !std::isfinite(x))
        throw std::invalid_argument("Invalid numeric argument");
      return x;
    };
    anima::BvhOptions options;
    if (command == "inspect") {
      if (argc != 3 && argc != 4)
        throw std::invalid_argument("inspect expects a path and optional unit scale");
      if (argc == 4)
        options.unit_scale = number(argv[3]);
      const auto m = anima::load_bvh(argv[2], options);
      std::cout << "joints=" << m.skeleton->size() << " frames=" << m.frames()
                << " fps=" << 1 / m.interval << " duration_seconds=" << m.duration() << '\n';
      return 0;
    }
    if (command == "reverse") {
      if (argc != 4 && argc != 5)
        throw std::invalid_argument("reverse expects input, output, and optional unit scale");
      if (argc == 5)
        options.unit_scale = number(argv[4]);
      anima::save_bvh(argv[3], anima::reverse(anima::load_bvh(argv[2], options)));
      return 0;
    }
    if (argc != 5 && argc != 6)
      throw std::invalid_argument(
          "Processing requires input, output, value, and optional unit scale");
    if (argc == 6)
      options.unit_scale = number(argv[5]);
    const auto m = anima::load_bvh(argv[2], options);
    const double value = command == "warp" ? 0 : number(argv[4]);
    auto out = m;
    if (command == "resample")
      out = anima::resample(m, value);
    else if (command == "retime")
      out = anima::retime(m, value);
    else if (command == "smooth") {
      if (value < 0 || value > 100000 || std::floor(value) != value)
        throw std::invalid_argument("Smoothing radius must be an integer in [0,100000]");
      out = anima::smooth(m, static_cast<int>(value));
    } else if (command == "repeat" || command == "loop") {
      if (value < 1 || value > 100000 || std::floor(value) != value)
        throw std::invalid_argument("Count must be an integer in [1,100000]");
      out = command == "repeat" ? anima::repeat(m, static_cast<std::size_t>(value))
                                : anima::make_loop(m, static_cast<std::size_t>(value));
    } else if (command == "warp")
      out = anima::time_warp(m, anima::load_time_map(argv[4]), 1 / m.interval);
    else
      throw std::invalid_argument("Unknown operation: " + command);
    anima::save_bvh(argv[3], out);
    std::cout << "Saved " << out.frames() << " frames\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
