// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto base = examples::locomotion("humanoid", .25, 2, 30).motion;
    Eigen::MatrixXd parameters(4, 2);
    parameters << 0, 0, 1, 0, 0, 1, 1, 1;
    std::vector<SampledMotion> samples(4, base);
    int shoulder = base.skeleton->find_joint("LeftShoulder"),
        elbow = base.skeleton->find_joint("LeftElbow");
    for (int k = 0; k < 4; ++k)
      for (size_t f = 0; f < base.frames(); ++f) {
        samples[k].frame(f)[shoulder].rotation =
            normalized<double>(samples[k].frame(f)[shoulder].rotation *
                               rotation_exp<double>({0, 0, .65 * parameters(k, 0)}));
        samples[k].frame(f)[elbow].rotation =
            normalized<double>(samples[k].frame(f)[elbow].rotation *
                               rotation_exp<double>({0, -.65 * parameters(k, 1), 0}));
      }
    auto model = fit_rbf(parameters);
    auto result = base;
    Eigen::Vector2d query(.55, .7);
    for (size_t f = 0; f < result.frames(); ++f) {
      auto pose = interpolate_motion(model, samples, query, result.start + f * result.interval);
      std::copy(pose.local.begin(), pose.local.end(), result.frame(f).begin());
    }
    std::cout << "Sample residual: " << model.sample_residual
              << "; weights: " << rbf_weights(model, query).transpose() << '\n';
    if (model.sample_residual > 1e-10)
      return 1;
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      viewer.add_motion(samples[0], "First sample");
      viewer.add_motion(result, "Interpolated");
      viewer.add_motion(samples[3], "Fourth sample");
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
