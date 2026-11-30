// SPDX-License-Identifier: MPL-2.0
#pragma once
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/kinematics.h>
#include <anima/motion.h>
#include <anima/viewer.h>
namespace examples {
inline void classical_view(std::vector<anima::SampledMotion> motions,
                           const std::vector<std::string> &labels, const std::string &title,
                           const std::string &sequence = {}) {
  anima::ViewerOptions options;
  options.width = 1440;
  options.height = 800;
  options.title = title;
  const auto count = motions.back().frames();
  if (!sequence.empty()) {
    options.visible = false;
    options.frame_limit = int(count);
    options.fixed_step = motions.back().interval;
    options.sequence = sequence;
    options.show_controls = false;
  }
  anima::Viewer viewer;
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e9), hi = -lo;
  for (std::size_t i = 0; i < motions.size(); ++i) {
    for (std::size_t f = 0; f < motions[i].frames(); ++f)
      for (const auto &p : anima::joint_positions(
               anima::sample(motions[i], motions[i].start + f * motions[i].interval))) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
      }
    if (!sequence.empty()) {
      std::vector<anima::Transform> last(motions[i].frame(motions[i].frames() - 1).begin(),
                                         motions[i].frame(motions[i].frames() - 1).end());
      motions[i].local.insert(motions[i].local.end(), last.begin(), last.end());
    }
    viewer.add_motion(motions[i], labels[i]);
    viewer.set_color(i, i + 1 == motions.size() ? Eigen::Vector3f(.26f, .43f, .63f)
                                                : Eigen::Vector3f(.49f, .53f, .59f));
  }
  viewer.fit_camera();
  auto camera = viewer.camera();
  camera.center = ((lo + hi) * .5).cast<float>();
  camera.distance = std::max(3.5, (hi - lo).norm() * 2);
  camera.yaw = .6;
  camera.pitch = .18;
  viewer.set_camera(camera);
  viewer.set_playing(true);
  viewer.launch(options);
}
} // namespace examples
#endif
