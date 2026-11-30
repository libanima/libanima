// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "split_events.h"
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/motion.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>

namespace anima {
namespace {
template <class S> TransformT<S> interpolate(const TransformT<S> &a, const TransformT<S> &b, S w) {
  TransformT<S> t;
  t.translation = (1 - w) * a.translation + w * b.translation;
  t.scale = (1 - w) * a.scale + w * b.scale;
  t.rotation = slerp(a.rotation, b.rotation, w);
  return t;
}
template <class S> void check_motion_shape(const SampledMotionT<S> &m) {
  if (!m.skeleton || !m.frames() || m.local.size() % m.skeleton->size() ||
      !std::isfinite(m.start) || !std::isfinite(m.interval) || m.interval <= 0 ||
      !std::isfinite(m.end()))
    throw std::invalid_argument("Invalid motion structure or time base");
}
} // namespace
template <class S>
void sample(const SampledMotionT<S> &m, double time, PoseT<S> &out, Boundary boundary) {
  check_motion_shape(m);
  if (!std::isfinite(time))
    throw std::invalid_argument("Nonfinite sample time");
  double relative = time - m.start;
  if (!std::isfinite(relative))
    throw std::invalid_argument("Sample time overflow");
  if (boundary == Boundary::Loop && m.duration() > 0) {
    relative = std::fmod(relative, m.duration());
    if (relative < 0)
      relative += m.duration();
  } else
    relative = std::clamp(relative, 0.0, m.duration());
  const double x = boundary == Boundary::Clamp && time >= m.end()
                       ? static_cast<double>(m.frames() - 1)
                       : relative / m.interval;
  const auto a = std::min(static_cast<std::size_t>(std::floor(x)), m.frames() - 1),
             b = std::min(a + 1, m.frames() - 1);
  const S w = static_cast<S>(x - a);
  for (auto it = out.morph_weights.begin(); it != out.morph_weights.end();) {
    if (!m.morph_weights.count(it->first))
      it = out.morph_weights.erase(it);
    else
      ++it;
  }
  for (const auto &entry : m.morph_weights) {
    if (entry.second.rows() != Eigen::Index(m.frames()) || entry.second.cols() < 1 ||
        entry.first < 0 || entry.first >= int(m.skeleton->size()))
      throw std::invalid_argument("Invalid morph track shape");
    auto &v = out.morph_weights[entry.first];
    v.resize(entry.second.cols());
    for (Eigen::Index k = 0; k < entry.second.cols(); ++k)
      v[k] = (1 - w) * entry.second(a, k) + w * entry.second(b, k);
  }
  out.skeleton = m.skeleton;
  out.local.resize(m.skeleton->size());
  const auto fa = m.frame(a), fb = m.frame(b);
  for (std::size_t j = 0; j < out.local.size(); ++j)
    out.local[j] = interpolate(fa[j], fb[j], w);
}
template <class S> PoseT<S> sample(const SampledMotionT<S> &m, double time, Boundary boundary) {
  PoseT<S> p;
  sample(m, time, p, boundary);
  return p;
}
template <class S> SampledMotionT<S> resample(const SampledMotionT<S> &m, double fps) {
  return resample(m, fps, SamplingEndpoint::KeepRate);
}
template <class S>
SampledMotionT<S> resample(const SampledMotionT<S> &m, double fps, SamplingEndpoint endpoint) {
  validate(m);
  const auto grid = detail::sampling_grid(m.start, m.end(), fps, endpoint);
  if (grid.interval == m.interval) {
    auto out = m;
    detail::crop_events_to_grid(out);
    return out;
  }
  const double count = grid.frames_through(m.end());
  if (!std::isfinite(count) || count < 1 ||
      count > static_cast<double>(m.local.max_size() / m.skeleton->size()))
    throw std::length_error("Requested sampling rate exceeds representable storage");
  SampledMotionT<S> out;
  out.skeleton = m.skeleton;
  out.start = m.start;
  out.interval = grid.interval;
  out.name = m.name;
  out.events = m.events;
  out.local.reserve(static_cast<std::size_t>(count) * m.skeleton->size());
  for (const auto &entry : m.morph_weights)
    out.morph_weights[entry.first].resize(Eigen::Index(count), entry.second.cols());
  PoseT<S> p;
  for (std::size_t f = 0; f < static_cast<std::size_t>(count); ++f) {
    sample(m, grid.matches(m.end(), f) ? m.end() : grid.time(f), p);
    out.local.insert(out.local.end(), p.local.begin(), p.local.end());
    for (const auto &entry : p.morph_weights)
      for (size_t k = 0; k < entry.second.size(); ++k)
        out.morph_weights[entry.first](f, k) = entry.second[k];
  }
  detail::crop_events_to_grid(out);
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> crop(const SampledMotionT<S> &m, std::size_t first, std::size_t last) {
  validate(m);
  if (first >= last || last > m.frames())
    throw std::out_of_range("Crop requires 0 <= first < last <= frames");
  auto out = m;
  const auto n = m.skeleton->size();
  out.local.assign(m.local.begin() + first * n, m.local.begin() + last * n);
  out.start = m.start + first * m.interval;
  if ((first != 0 || last != m.frames()) && out.split_events) {
    auto r = detail::current_range(m);
    out.split_events = r ? std::make_shared<detail::SplitEventRange>(detail::SplitEventRange{
                               r->source, r->first + first, last - first, out.start})
                         : nullptr;
  }
  for (const auto &entry : m.morph_weights)
    out.morph_weights[entry.first] = entry.second.middleRows(first, last - first);
  detail::crop_events_to_grid(out);
  return out;
}
template <class S> SampledMotionT<S> retime(const SampledMotionT<S> &m, double speed) {
  validate(m);
  if (!std::isfinite(speed) || speed <= 0)
    throw std::invalid_argument("Speed must be finite and positive");
  if (speed == 1)
    return m;
  auto out = m;
  out.interval /= speed;
  detail::set_event_tracks<S>(out, {{m}});
  validate(out);
  return out;
}
template <class S> SampledMotionT<S> reverse(const SampledMotionT<S> &m) {
  validate(m);
  auto out = m;
  for (std::size_t f = 0; f < m.frames(); ++f)
    std::copy(m.frame(f).begin(), m.frame(f).end(), out.frame(m.frames() - 1 - f).begin());
  for (const auto &entry : m.morph_weights)
    for (size_t f = 0; f < m.frames(); ++f)
      out.morph_weights[entry.first].row(m.frames() - 1 - f) = entry.second.row(f);
  detail::set_event_tracks<S>(out, {{m, 0, true}}, true);
  return out;
}
template <class S> SampledMotionT<S> smooth(const SampledMotionT<S> &m, int radius, S sigma) {
  validate(m);
  if (radius < 0 || !std::isfinite(sigma) || sigma <= 0)
    throw std::invalid_argument("Invalid smoothing parameters");
  auto out = m;
  const auto n = m.frames();
  for (std::size_t f = 0; f < n; ++f) {
    const auto a = f > static_cast<std::size_t>(radius) ? f - radius : 0;
    const auto b = f + std::min(static_cast<std::size_t>(radius), n - 1 - f);
    for (const auto &entry : m.morph_weights) {
      auto &target = out.morph_weights[entry.first];
      target.row(f).setZero();
      S total = 0;
      for (size_t k = a; k <= b; ++k) {
        const S d = (S(k) - S(f)) / sigma, w = std::exp(-S(.5) * d * d);
        target.row(f) += w * entry.second.row(k);
        total += w;
      }
      target.row(f) /= total;
    }
    for (std::size_t j = 0; j < m.skeleton->size(); ++j) {
      Vec3<S> t = Vec3<S>::Zero(), scale = Vec3<S>::Zero(), r = Vec3<S>::Zero();
      S total = 0;
      const auto reference = m.frame(f)[j].rotation;
      for (std::size_t k = a; k <= b; ++k) {
        const S d = (static_cast<S>(k) - static_cast<S>(f)) / sigma, w = std::exp(-S(.5) * d * d);
        const auto &source = m.frame(k)[j];
        total += w;
        t += w * source.translation;
        scale += w * source.scale;
        r += w * rotation_log<S>(reference.conjugate() * source.rotation);
      }
      auto &target = out.frame(f)[j];
      target.translation = t / total;
      target.scale = scale / total;
      target.rotation = normalized<S>(reference * rotation_exp<S>(Vec3<S>(r / total)));
    }
  }
  quaternion_continuity(out);
  return out;
}
template <class S>
PoseT<S> blend(const PoseT<S> &a, const PoseT<S> &b, S w, const std::vector<S> &mask) {
  validate(a);
  validate(b);
  if (!compatible(*a.skeleton, *b.skeleton))
    throw std::invalid_argument("Blend requires compatible skeletons");
  if (!std::isfinite(w) || w < 0 || w > 1 || (!mask.empty() && mask.size() != a.local.size()))
    throw std::invalid_argument("Invalid blend weight or mask size");
  auto out = a;
  if (a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Morph channels must match for blending");
  for (const auto &entry : a.morph_weights) {
    auto it = b.morph_weights.find(entry.first);
    if (it == b.morph_weights.end() || it->second.size() != entry.second.size())
      throw std::invalid_argument("Morph channels must match for blending");
    const S weight = w * (mask.empty() ? S(1) : mask[entry.first]);
    for (size_t k = 0; k < entry.second.size(); ++k)
      out.morph_weights[entry.first][k] = (1 - weight) * entry.second[k] + weight * it->second[k];
  }
  for (std::size_t j = 0; j < a.local.size(); ++j) {
    const S m = mask.empty() ? S(1) : mask[j];
    if (!std::isfinite(m) || m < 0 || m > 1)
      throw std::invalid_argument("Mask weights must be in [0,1]");
    out.local[j] = interpolate(a.local[j], b.local[j], w * m);
  }
  return out;
}
template <class S>
SampledMotionT<S> blend(const SampledMotionT<S> &a, const SampledMotionT<S> &b, S w,
                        EventPolicy policy, const std::vector<S> &mask) {
  validate(a);
  validate(b);
  if (!detail::aligned_sample_grids(a, b))
    throw std::invalid_argument("Blend requires aligned time grids; resample/retime explicitly");
  auto out = a;
  for (std::size_t f = 0; f < a.frames(); ++f) {
    PoseT<S> pa{a.skeleton, {a.frame(f).begin(), a.frame(f).end()}, {}},
        pb{b.skeleton, {b.frame(f).begin(), b.frame(f).end()}, {}};
    for (const auto &entry : a.morph_weights)
      pa.morph_weights[entry.first] = std::vector<S>(
          entry.second.row(f).data(), entry.second.row(f).data() + entry.second.cols());
    for (const auto &entry : b.morph_weights)
      pb.morph_weights[entry.first] = std::vector<S>(
          entry.second.row(f).data(), entry.second.row(f).data() + entry.second.cols());
    const auto p = blend(pa, pb, w, mask);
    for (const auto &entry : p.morph_weights)
      for (size_t k = 0; k < entry.second.size(); ++k)
        out.morph_weights[entry.first](f, k) = entry.second[k];
    std::copy(p.local.begin(), p.local.end(), out.frame(f).begin());
  }
  detail::select_event_tracks(out, a, b, policy, true);
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> offset_joint(const SampledMotionT<S> &m, int joint, const Vec3<S> &t,
                               const Quat<S> &r, std::size_t first, std::size_t last) {
  validate(m);
  if (joint < 0 || joint >= int(m.skeleton->size()))
    throw std::out_of_range("Invalid joint index");
  if (!t.allFinite())
    throw std::invalid_argument("Nonfinite translation offset");
  const auto rotation = normalized(r);
  if (last == static_cast<std::size_t>(-1))
    last = m.frames();
  if (first >= last || last > m.frames())
    throw std::out_of_range("Invalid edit interval");
  auto out = m;
  for (std::size_t f = first; f < last; ++f) {
    auto &x = out.frame(f)[joint];
    x.translation += t;
    x.rotation = normalized<S>(x.rotation * rotation);
  }
  validate(out);
  return out;
}
template <class S> std::vector<Vec3<S>> joint_velocities(const SampledMotionT<S> &m, int joint) {
  validate(m);
  if (joint < 0 || joint >= int(m.skeleton->size()))
    throw std::out_of_range("Invalid joint index");
  std::vector<Vec3<S>> p(m.frames()), v(m.frames(), Vec3<S>::Zero());
  std::vector<Mat4<S>> g;
  for (std::size_t f = 0; f < m.frames(); ++f) {
    forward_kinematics(*m.skeleton, m.frame(f), g);
    p[f] = g[joint].template block<3, 1>(0, 3);
  }
  for (std::size_t f = 0; f < m.frames(); ++f) {
    const auto a = f ? f - 1 : 0, b = std::min(f + 1, m.frames() - 1);
    if (a != b)
      v[f] = (p[b] - p[a]) / static_cast<S>((b - a) * m.interval);
  }
  return v;
}
template <class S> void quaternion_continuity(SampledMotionT<S> &m) {
  validate(m);
  for (std::size_t f = 1; f < m.frames(); ++f)
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      if (m.frame(f - 1)[j].rotation.dot(m.frame(f)[j].rotation) < 0)
        m.frame(f)[j].rotation.coeffs() *= -1;
}
#define INSTANTIATE(S)                                                                             \
  template PoseT<S> sample(const SampledMotionT<S> &, double, Boundary);                           \
  template void sample(const SampledMotionT<S> &, double, PoseT<S> &, Boundary);                   \
  template SampledMotionT<S> resample(const SampledMotionT<S> &, double, SamplingEndpoint);        \
  template SampledMotionT<S> resample(const SampledMotionT<S> &, double);                          \
  template SampledMotionT<S> crop(const SampledMotionT<S> &, std::size_t, std::size_t);            \
  template SampledMotionT<S> retime(const SampledMotionT<S> &, double);                            \
  template SampledMotionT<S> reverse(const SampledMotionT<S> &);                                   \
  template SampledMotionT<S> smooth(const SampledMotionT<S> &, int, S);                            \
  template PoseT<S> blend(const PoseT<S> &, const PoseT<S> &, S, const std::vector<S> &);          \
  template SampledMotionT<S> blend(const SampledMotionT<S> &, const SampledMotionT<S> &, S,        \
                                   EventPolicy, const std::vector<S> &);                           \
  template SampledMotionT<S> offset_joint(const SampledMotionT<S> &, int, const Vec3<S> &,         \
                                          const Quat<S> &, std::size_t, std::size_t);              \
  template std::vector<Vec3<S>> joint_velocities(const SampledMotionT<S> &, int);                  \
  template void quaternion_continuity(SampledMotionT<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
