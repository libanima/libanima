// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/hierarchy_reduction.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
namespace anima {
template <class S>
HierarchyReductionT<S> reduce_keys_hierarchy(const SampledMotionT<S> &m,
                                             const HierarchyReductionOptions &o) {
  validate(m);
  for (double t : {o.local.position_tolerance, o.local.angular_tolerance, o.local.scale_tolerance,
                   o.local.morph_tolerance})
    if (!std::isfinite(t) || t < 0)
      throw std::invalid_argument("Invalid local reduction tolerance");
  auto valid = [](const JointReductionOptions &j) {
    if (!std::isfinite(j.radius) || j.radius < 0 || !std::isfinite(j.position_tolerance) ||
        j.position_tolerance < 0)
      throw std::invalid_argument("Invalid world reduction options");
  };
  valid(o.world);
  std::vector<JointReductionOptions> settings(m.skeleton->size(), o.world);
  for (const auto &e : o.joints) {
    if (e.first < 0 || e.first >= int(settings.size()))
      throw std::out_of_range("Reduction joint");
    valid(e.second);
    settings[e.first] = e.second;
  }
  std::vector<PoseT<S>> poses;
  std::vector<std::vector<Mat4<S>>> globals;
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto pose = sample(m, m.start + f * m.interval);
    pose.local.assign(m.frame(f).begin(), m.frame(f).end());
    poses.push_back(pose);
    globals.push_back(forward_kinematics(pose));
  }
  auto ratio = [](double error, double tolerance) {
    return error == 0       ? 0.
           : tolerance == 0 ? std::numeric_limits<double>::infinity()
                            : error / tolerance;
  };
  auto compare = [&](const PoseT<S> &candidate, std::size_t f, double &world_error) {
    double worst = 0;
    const auto &ref = poses[f];
    auto g = forward_kinematics(candidate);
    for (std::size_t j = 0; j < settings.size(); ++j) {
      worst = std::max(
          {worst,
           ratio((candidate.local[j].translation - ref.local[j].translation).norm(),
                 o.local.position_tolerance),
           ratio(candidate.local[j].rotation.angularDistance(ref.local[j].rotation),
                 o.local.angular_tolerance),
           ratio((candidate.local[j].scale - ref.local[j].scale).norm(), o.local.scale_tolerance)});
      for (int axis = -1; axis < 3; ++axis) {
        Vec3<S> p = Vec3<S>::Zero();
        if (axis >= 0)
          p[axis] = S(settings[j].radius);
        Vec3<S> a = g[j].template block<3, 3>(0, 0) * p + g[j].template block<3, 1>(0, 3),
                b = globals[f][j].template block<3, 3>(0, 0) * p +
                    globals[f][j].template block<3, 1>(0, 3);
        double error = (a - b).norm();
        world_error = std::max(world_error, error);
        worst = std::max(worst, ratio(error, settings[j].position_tolerance));
      }
    }
    for (const auto &e : ref.morph_weights) {
      double error = 0;
      for (std::size_t k = 0; k < e.second.size(); ++k)
        error =
            std::hypot(error, double(candidate.morph_weights.at(e.first)[k]) - double(e.second[k]));
      worst = std::max(worst, ratio(error, o.local.morph_tolerance));
    }
    return worst;
  };
  std::vector<bool> keep(m.frames(), false);
  keep.front() = keep.back() = true;
  std::vector<std::pair<std::size_t, std::size_t>> stack;
  if (m.frames() > 2)
    stack.push_back({0, m.frames() - 1});
  while (!stack.empty()) {
    auto [a, b] = stack.back();
    stack.pop_back();
    double worst = 1;
    std::size_t index = b;
    for (std::size_t f = a + 1; f < b; ++f) {
      double error = 0;
      auto candidate = blend(poses[a], poses[b], S(double(f - a) / double(b - a)));
      double violation = compare(candidate, f, error);
      if (violation > worst) {
        worst = violation;
        index = f;
      }
    }
    if (index != b) {
      keep[index] = true;
      if (index > a + 1)
        stack.push_back({a, index});
      if (b > index + 1)
        stack.push_back({index, b});
    }
  }
  HierarchyReductionT<S> out;
  out.clip = to_clip(m);
  for (std::size_t f = 0; f < m.frames(); ++f)
    if (keep[f])
      out.retained_frames.push_back(f);
  for (auto &channel : out.clip.channels) {
    out.source_keys += channel.times.size();
    Matrix<S> values(out.retained_frames.size(), channel.values.cols());
    std::vector<double> times;
    for (std::size_t k = 0; k < out.retained_frames.size(); ++k) {
      auto f = out.retained_frames[k];
      times.push_back(channel.times[f]);
      values.row(k) = channel.values.row(f);
    }
    channel.times = std::move(times);
    channel.values = std::move(values);
    out.retained_keys += channel.times.size();
  }
  for (std::size_t f = 0; f < m.frames(); ++f)
    out.within_tolerance &=
        compare(sample(out.clip, m.start + f * m.interval), f, out.max_world_error) <= 1;
  return out;
}
template HierarchyReductionT<float> reduce_keys_hierarchy(const SampledMotionT<float> &,
                                                          const HierarchyReductionOptions &);
template HierarchyReductionT<double> reduce_keys_hierarchy(const SampledMotionT<double> &,
                                                           const HierarchyReductionOptions &);
} // namespace anima
