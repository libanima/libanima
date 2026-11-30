// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "clip_samples.h"
#include "sampling_grid.h"
#include <algorithm>
#include <anima/clip.h>
#include <anima/rotations.h>
#include <cmath>
#include <set>
namespace anima {
template <class S> void validate(const MotionClipT<S> &c) {
  if (!c.skeleton || !std::isfinite(c.start) || !std::isfinite(c.end) || c.end < c.start ||
      !std::isfinite(c.end - c.start))
    throw std::invalid_argument("Invalid clip timeline/skeleton");
  auto p = rest_pose(c.skeleton);
  p.morph_weights = c.morph_defaults;
  validate(p);
  std::set<std::pair<int, ChannelProperty>> used;
  for (const auto &a : c.channels) {
    if (a.joint < 0 || a.joint >= int(c.skeleton->size()) ||
        !used.emplace(a.joint, a.property).second || a.times.empty() ||
        a.values.rows() != Eigen::Index(a.times.size()) || !a.values.allFinite())
      throw std::invalid_argument("Invalid or duplicate animation channel");
    if (a.property != ChannelProperty::Translation && a.property != ChannelProperty::Rotation &&
        a.property != ChannelProperty::Scale && a.property != ChannelProperty::MorphWeights)
      throw std::invalid_argument("Invalid channel property");
    int dim = a.property == ChannelProperty::Rotation ? 4 : 3;
    if (a.property == ChannelProperty::MorphWeights) {
      auto it = c.morph_defaults.find(a.joint);
      if (it == c.morph_defaults.end())
        throw std::invalid_argument("Morph channel needs defaults");
      dim = int(it->second.size());
    }
    if (a.values.cols() != dim || dim < 1)
      throw std::invalid_argument("Channel dimension mismatch");
    if (a.interpolation != Interpolation::Step && a.interpolation != Interpolation::Linear &&
        a.interpolation != Interpolation::CubicSpline)
      throw std::invalid_argument("Invalid interpolation");
    for (size_t k = 0; k < a.times.size(); ++k) {
      if (!std::isfinite(a.times[k]) || a.times[k] < c.start || a.times[k] > c.end ||
          (k && a.times[k] <= a.times[k - 1]))
        throw std::invalid_argument("Invalid channel key times");
      if (a.property == ChannelProperty::Rotation &&
          std::abs(a.values.row(k).squaredNorm() - S(1)) > S(1e-4))
        throw std::invalid_argument("Nonunit rotation key");
    }
    if (a.interpolation == Interpolation::CubicSpline &&
        (a.in_tangents.rows() != a.values.rows() || a.out_tangents.rows() != a.values.rows() ||
         a.in_tangents.cols() != dim || a.out_tangents.cols() != dim ||
         !a.in_tangents.allFinite() || !a.out_tangents.allFinite()))
      throw std::invalid_argument("Invalid cubic tangents");
  }
  for (const auto &e : c.events)
    if (e.name.empty() || !std::isfinite(e.begin) || !std::isfinite(e.end) || e.begin < c.start ||
        e.end > c.end || e.end < e.begin)
      throw std::invalid_argument("Invalid clip event");
}
namespace {
template <class S>
PoseT<S> evaluate(const MotionClipT<S> &c, double t, Boundary boundary,
                  const detail::SamplingGrid *grid = nullptr, std::size_t frame = 0) {
  if (!std::isfinite(t))
    throw std::invalid_argument("Nonfinite sample time");
  if (boundary == Boundary::Loop && c.end > c.start) {
    if (!std::isfinite(t - c.start))
      throw std::invalid_argument("Clip time overflow");
    t = std::fmod(t - c.start, c.end - c.start);
    if (t < 0)
      t += c.end - c.start;
    t += c.start;
  } else
    t = std::clamp(t, c.start, c.end);
  auto p = rest_pose(c.skeleton);
  p.morph_weights = c.morph_defaults;
  for (const auto &a : c.channels) {
    auto upper = std::upper_bound(a.times.begin(), a.times.end(), t);
    double channel_time = t;
    if (grid) {
      if (upper != a.times.begin() && grid->matches(upper[-1], frame))
        channel_time = upper[-1];
      else if (upper != a.times.end() && grid->matches(*upper, frame)) {
        channel_time = *upper;
        ++upper;
      }
    }
    const size_t i = upper == a.times.begin() ? 0 : size_t(upper - a.times.begin() - 1),
                 j = std::min(i + 1, a.times.size() - 1);
    const double interval = a.times[j] - a.times[i];
    const S dt = S(interval),
            u = i == j ? S(0) : S(std::clamp((channel_time - a.times[i]) / interval, 0., 1.));
    Eigen::Matrix<S, 1, Eigen::Dynamic> v = a.values.row(i);
    if (i != j && a.interpolation == Interpolation::Linear) {
      if (a.property == ChannelProperty::Rotation) {
        Quat<S> qa(a.values(i, 3), a.values(i, 0), a.values(i, 1), a.values(i, 2)),
            qb(a.values(j, 3), a.values(j, 0), a.values(j, 1), a.values(j, 2));
        v = slerp(qa, qb, u).coeffs().transpose();
      } else
        v = (1 - u) * a.values.row(i) + u * a.values.row(j);
    } else if (i != j && a.interpolation == Interpolation::CubicSpline) {
      const S u2 = u * u, u3 = u2 * u;
      v = (2 * u3 - 3 * u2 + 1) * a.values.row(i) + (u3 - 2 * u2 + u) * dt * a.out_tangents.row(i) +
          (-2 * u3 + 3 * u2) * a.values.row(j) + (u3 - u2) * dt * a.in_tangents.row(j);
    }
    if (!v.allFinite())
      throw std::domain_error("Animation interpolation overflow");
    auto &x = p.local[a.joint];
    switch (a.property) {
    case ChannelProperty::Translation:
      x.translation = v.transpose();
      break;
    case ChannelProperty::Scale:
      x.scale = v.transpose();
      break;
    case ChannelProperty::Rotation:
      x.rotation = normalized(Quat<S>(v(3), v(0), v(1), v(2)));
      break;
    case ChannelProperty::MorphWeights:
      p.morph_weights[a.joint] = std::vector<S>(v.data(), v.data() + v.size());
      break;
    default:
      throw std::invalid_argument("Unknown channel property");
    }
  }
  return p;
}
} // namespace
template <class S> PoseT<S> detail::sample_validated(const MotionClipT<S> &clip, double t) {
  return evaluate(clip, t, Boundary::Clamp);
}
template Pose detail::sample_validated(const MotionClip &, double);
template Posef detail::sample_validated(const MotionClipf &, double);
template <class S>
bool detail::matches_sampled_motion(const MotionClipT<S> &clip, const SampledMotionT<S> &motion) {
  validate(clip);
  validate(motion);
  const SamplingGrid grid{motion.start, motion.interval};
  const double eps = 64 * std::numeric_limits<S>::epsilon();
  if (clip.start != motion.start || grid.frames_through(clip.end) != double(motion.frames()) ||
      !compatible(*clip.skeleton, *motion.skeleton))
    return false;
  std::size_t n = 0;
  for (auto e : clip.events) {
    if (!detail::clip_event(e, grid, motion.frames(), motion.end()))
      continue;
    if (n == motion.events.size())
      return false;
    const auto &m = motion.events[n++];
    if (e.name != m.name || std::abs(e.begin - m.begin) > eps * std::max(1., std::abs(m.begin)) ||
        std::abs(e.end - m.end) > eps * std::max(1., std::abs(m.end)))
      return false;
  }
  if (n != motion.events.size())
    return false;
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    auto p = evaluate(clip, grid.matches(clip.end, f) ? clip.end : grid.time(f), Boundary::Clamp,
                      &grid, f);
    const auto frame = motion.frame(f);
    for (std::size_t j = 0; j < frame.size(); ++j) {
      const auto &a = p.local[j], &b = frame[j];
      auto near = [eps](const auto &x, const auto &y) {
        return (x - y).norm() <= eps * std::max({1., double(x.norm()), double(y.norm())});
      };
      if (!near(a.translation, b.translation) || !near(a.scale, b.scale) ||
          std::min((a.rotation.coeffs() - b.rotation.coeffs()).norm(),
                   (a.rotation.coeffs() + b.rotation.coeffs()).norm()) > eps)
        return false;
    }
    if (p.morph_weights.size() != motion.morph_weights.size())
      return false;
    for (const auto &[j, weights] : p.morph_weights) {
      auto it = motion.morph_weights.find(j);
      if (it == motion.morph_weights.end() || Eigen::Index(weights.size()) != it->second.cols())
        return false;
      for (std::size_t k = 0; k < weights.size(); ++k)
        if (std::abs(weights[k] - it->second(f, k)) >
            eps * std::max(1., double(std::abs(weights[k]))))
          return false;
    }
  }
  return true;
}
template bool detail::matches_sampled_motion(const MotionClip &, const SampledMotion &);
template bool detail::matches_sampled_motion(const MotionClipf &, const SampledMotionf &);
template <class S> PoseT<S> sample(const MotionClipT<S> &c, double t, Boundary b) {
  validate(c);
  return evaluate(c, t, b);
}
template <class S> SampledMotionT<S> resample(const MotionClipT<S> &c, double fps) {
  return resample(c, fps, 100000000, SamplingEndpoint::KeepRate);
}
template <class S>
SampledMotionT<S> resample(const MotionClipT<S> &c, double fps, std::size_t budget,
                           SamplingEndpoint endpoint) {
  validate(c);
  const auto grid = detail::sampling_grid(c.start, c.end, fps, endpoint);
  const auto count = detail::clip_frame_count(grid, c.end, c.skeleton->size(), budget);
  SampledMotionT<S> m;
  m.skeleton = c.skeleton;
  m.name = c.name;
  m.start = c.start;
  m.interval = grid.interval;
  m.events = c.events;
  for (const auto &entry : c.morph_defaults)
    m.morph_weights[entry.first].resize(Eigen::Index(count), entry.second.size());
  m.local.reserve(count * c.skeleton->size());
  for (size_t f = 0; f < count; ++f) {
    const double t = grid.matches(c.end, f) ? c.end : grid.time(f);
    auto p = evaluate(c, t, Boundary::Clamp, &grid, f);
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
    for (const auto &entry : p.morph_weights)
      for (size_t k = 0; k < entry.second.size(); ++k)
        m.morph_weights[entry.first](f, k) = entry.second[k];
  }
  detail::crop_events_to_grid(m);
  validate(m);
  return m;
}
#define I(S)                                                                                       \
  template void validate(const MotionClipT<S> &);                                                  \
  template PoseT<S> sample(const MotionClipT<S> &, double, Boundary);                              \
  template SampledMotionT<S> resample(const MotionClipT<S> &, double, std::size_t,                 \
                                      SamplingEndpoint);                                           \
  template SampledMotionT<S> resample(const MotionClipT<S> &, double);
I(float) I(double)
#undef I
} // namespace anima
