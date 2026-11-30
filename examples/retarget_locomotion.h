// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/retarget_setup.h>
#include <anima/root_motion.h>
#include <algorithm>

namespace examples {
struct TravelEstimate {
  anima::SampledMotion motion;
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  std::size_t supporting_samples = 0;
};
// Explicit straight in-place-cycle conversion for previews. Estimate forward
// speed from backward sole movement near the floor; retain poses and timing.
// This does not infer a route, turns, physical balance, or rolling contacts.
inline TravelEstimate add_cycle_travel(const anima::SampledMotion &source,
                                      const std::vector<anima::FootLimb> &feet,
                                      int root, double ground = 0, double height_band = .04) {
  using namespace anima;
  validate(source);
  if (source.frames() < 3 || feet.empty() || root < 0 ||
      root >= int(source.skeleton->size()) || !std::isfinite(ground) ||
      !std::isfinite(height_band) || height_band <= 0)
    throw std::invalid_argument("Travel estimation needs a sampled cycle, feet, and a height band");
  std::vector<Eigen::Vector3d> velocities;
  for (const auto &foot : feet) {
    if (foot.chain[2] < 0 || foot.chain[2] >= int(source.skeleton->size()) ||
        !foot.heel.allFinite() || !foot.toe.allFinite())
      throw std::invalid_argument("Invalid travel-estimation foot");
    std::vector<Eigen::Vector3d> points;
    for (std::size_t f = 0; f < source.frames(); ++f) {
      const auto g = forward_kinematics(sample(source, source.start + f*source.interval));
      points.push_back(g[foot.chain[2]].block<3, 3>(0, 0) * ((foot.heel+foot.toe)*.5) +
                       g[foot.chain[2]].block<3, 1>(0, 3));
    }
    for (std::size_t f = 1; f+1 < points.size(); ++f) {
      if (std::abs(points[f].y()-ground) > height_band)
        continue;
      Eigen::Vector3d velocity = -(points[f+1]-points[f-1])/(2*source.interval);
      velocity.y() = 0;
      velocities.push_back(velocity);
    }
  }
  if (velocities.size() < 4)
    throw std::invalid_argument("Too few near-ground foot samples to estimate travel");
  // A geometric median is insensitive to a few swing samples and commutes with
  // world yaw rotations. The initial pose can have a near-vertical airborne foot,
  // so its toe direction is not a reliable estimate of the travel heading.
  Eigen::Vector3d median = Eigen::Vector3d::Zero();
  for (const auto &v : velocities)
    median += v;
  median /= double(velocities.size());
  for (int iteration = 0; iteration < 100; ++iteration) {
    Eigen::Vector3d next = Eigen::Vector3d::Zero();
    double weights = 0;
    for (const auto &v : velocities) {
      const double weight = 1/std::max((v-median).norm(), 1e-9);
      next += weight*v;
      weights += weight;
    }
    next /= weights;
    const bool stable = (next-median).norm() < 1e-8;
    median = next;
    if (stable)
      break;
  }
  if (median.norm() < 1e-3)
    throw std::invalid_argument("No consistent travel in the near-ground foot samples");
  TravelEstimate result;
  result.velocity = median;
  result.supporting_samples = velocities.size();
  while (source.skeleton->joints()[root].parent >= 0)
    root = source.skeleton->joints()[root].parent;
  RootMotion travel;
  travel.joint = root; travel.all_roots = true;
  travel.start = source.start; travel.interval = source.interval;
  for (std::size_t f = 0; f < source.frames(); ++f) {
    Transform transform;
    transform.translation = result.velocity * (f*source.interval);
    travel.transforms.push_back(transform);
  }
  result.motion = apply_root_motion(source, travel);
  return result;
}
} // namespace examples
