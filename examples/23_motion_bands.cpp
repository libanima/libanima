// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto motion = examples::locomotion("humanoid", .25, 2, 60).motion;
    int joint = motion.skeleton->find_joint("LeftElbow");
    for (size_t f = 0; f < motion.frames(); ++f) {
      double t = f * motion.interval;
      motion.frame(f)[joint].rotation =
          rotation_exp<double>({0, -.35 - .08 * std::sin(2 * std::acos(-1.) * 12 * t), 0});
    }
    auto bands = decompose_motion(motion, 3);
    auto rebuilt = reconstruct_motion(bands);
    // Only replace the elbow channel. The original lower body remains untouched.
    auto coarse = reconstruct_motion(bands, std::vector<double>{0, 0, 1});
    auto result = motion;
    for (size_t f = 0; f < motion.frames(); ++f)
      result.frame(f)[joint] = coarse.frame(f)[joint];
    double error = 0;
    for (size_t i = 0; i < motion.local.size(); ++i)
      error =
          std::max(error, angular_distance(motion.local[i].rotation, rebuilt.local[i].rotation));
    std::cout << "Rotation reconstruction error: " << error << " rad\n";
    if (error > 1e-10)
      return 1;
    if (argc == 3 && std::string(argv[1]) == "--csv") {
      std::ofstream file(argv[2]);
      if (!file)
        throw std::runtime_error("Cannot open CSV");
      file << "time,input,edited,coarse\n";
      for (size_t f = 0; f < motion.frames(); ++f)
        file << f * motion.interval << ',' << rotation_log(motion.frame(f)[joint].rotation).y()
             << ',' << rotation_log(result.frame(f)[joint].rotation).y() << ','
             << rotation_log(bands.coarse.frame(f)[joint].rotation).y() << '\n';
    } else if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      viewer.add_motion(motion, "Input elbow oscillation");
      viewer.add_motion(result, "Two fine bands removed");
      method_view(viewer, argc, argv);
#else
      throw std::invalid_argument("Build with ANIMA_BUILD_VIEWER for preview");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
