// SPDX-License-Identifier: MPL-2.0
#include "clip_samples.h"
#include <algorithm>
#include <anima/clip_edit.h>
#include <anima/motion_warping.h>
#include <anima/runtime.h>
#include <cmath>
#include <functional>
#include <set>

namespace anima {
namespace {
double ease(double u) {
  u = std::clamp(u, 0., 1.);
  return u * u * u * (10 + u * (-15 + 6 * u));
}
template <class S> double end_of(const MotionClipT<S> &c) {
  return c.end;
}
template <class S> double end_of(const SampledMotionT<S> &m) {
  return m.end();
}
template <class S> PoseT<S> evaluate_source(const MotionClipT<S> &c, double t) {
  return detail::sample_validated(c, t);
}
template <class S> PoseT<S> evaluate_source(const SampledMotionT<S> &m, double t) {
  return sample(m, t);
}
template <class M> void check_time(const M &m, double t) {
  if (!std::isfinite(t) || t < m.start || t > end_of(m))
    throw std::invalid_argument("Motion edit time is outside the source interval");
}
template <class M, class S> TransformT<S> warp_endpoint(const M &m, const RootWarpT<S> &w) {
  validate(m);
  check_time(m, w.begin);
  check_time(m, w.end);
  if (w.begin >= w.end || w.root < 0 || std::size_t(w.root) >= m.skeleton->size() ||
      m.skeleton->joints()[w.root].parent >= 0)
    throw std::invalid_argument("Root warp needs a nonempty window and a top-level root");
  (void)inverse_rigid(w.target);
  return evaluate_source(m, w.end).local[w.root];
}
template <class M, class S>
PoseT<S> warped(const M &m, double t, const RootWarpT<S> &w, const TransformT<S> &endpoint) {
  auto pose = evaluate_source(m, t);
  if (t <= w.begin)
    return pose;
  S a = S(ease((t - w.begin) / (w.end - w.begin)));
  TransformT<S> delta;
  if (w.rotation)
    delta.rotation =
        slerp(Quat<S>::Identity(),
              normalized(Quat<S>(w.target.rotation * endpoint.rotation.conjugate())), a);
  delta.translation = endpoint.translation - delta.rotation * endpoint.translation;
  if (w.translation)
    delta.translation += a * (w.target.translation - endpoint.translation);
  return place_pose(pose, delta);
}
template <class S> struct Correction {
  double time;
  std::vector<TransformT<S>> local; // scale stores a difference, not an absolute scale.
  std::map<int, std::vector<S>> morph;
};
template <class M, class S>
std::vector<Correction<S>> corrections(const M &m,
                                       const std::vector<MotionDeformationKeyT<S>> &keys,
                                       const std::vector<S> &mask) {
  validate(m);
  if (!mask.empty() && mask.size() != m.skeleton->size())
    throw std::invalid_argument("Deformation mask must match the skeleton");
  for (S w : mask)
    if (!std::isfinite(w) || w < 0 || w > 1)
      throw std::invalid_argument("Deformation weights must be in [0,1]");
  std::vector<Correction<S>> result;
  auto add = [&](double time, const PoseT<S> &edited) {
    validate(edited);
    check_time(m, time);
    if (!compatible(*m.skeleton, *edited.skeleton))
      throw std::invalid_argument("Deformation key skeleton differs from motion");
    auto original = evaluate_source(m, time);
    if (original.morph_weights.size() != edited.morph_weights.size())
      throw std::invalid_argument("Deformation key morph layout differs from motion");
    Correction<S> c;
    c.time = time;
    for (std::size_t j = 0; j < original.local.size(); ++j) {
      TransformT<S> d;
      d.translation = edited.local[j].translation - original.local[j].translation;
      d.scale = edited.local[j].scale - original.local[j].scale;
      d.rotation =
          normalized(Quat<S>(original.local[j].rotation.conjugate() * edited.local[j].rotation));
      c.local.push_back(d);
    }
    for (const auto &entry : original.morph_weights) {
      auto it = edited.morph_weights.find(entry.first);
      if (it == edited.morph_weights.end() || it->second.size() != entry.second.size())
        throw std::invalid_argument("Deformation key morph layout differs from motion");
      auto &d = c.morph[entry.first];
      for (std::size_t i = 0; i < entry.second.size(); ++i)
        d.push_back(it->second[i] - entry.second[i]);
    }
    result.push_back(std::move(c));
  };
  if (keys.empty())
    return result;
  if (keys.front().time > m.start)
    add(m.start, evaluate_source(m, m.start));
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (i && keys[i].time <= keys[i - 1].time)
      throw std::invalid_argument("Deformation key times must strictly increase");
    add(keys[i].time, keys[i].pose);
  }
  if (keys.back().time < end_of(m))
    add(end_of(m), evaluate_source(m, end_of(m)));
  return result;
}
template <class M, class S>
PoseT<S> deformed(const M &m, const std::vector<Correction<S>> &keys, double time,
                  const std::vector<S> &mask) {
  auto pose = evaluate_source(m, time);
  if (keys.empty())
    return pose;
  auto it = std::upper_bound(keys.begin(), keys.end(), time,
                             [](double t, const Correction<S> &k) { return t < k.time; });
  std::size_t hi = std::min(std::size_t(it - keys.begin()), keys.size() - 1);
  std::size_t lo = hi ? hi - 1 : 0;
  const auto &a = keys[lo], &b = keys[hi];
  S u = hi == lo ? S(0) : S(ease((time - a.time) / (b.time - a.time)));
  for (std::size_t j = 0; j < pose.local.size(); ++j) {
    S w = mask.empty() ? S(1) : mask[j];
    if (w == S(0))
      continue;
    pose.local[j].translation +=
        w * ((S(1) - u) * a.local[j].translation + u * b.local[j].translation);
    pose.local[j].scale += w * ((S(1) - u) * a.local[j].scale + u * b.local[j].scale);
    Quat<S> delta = slerp(a.local[j].rotation, b.local[j].rotation, u);
    pose.local[j].rotation =
        normalized(Quat<S>(pose.local[j].rotation * slerp(Quat<S>::Identity(), delta, w)));
  }
  for (auto &entry : pose.morph_weights) {
    S w = mask.empty() ? S(1) : mask[entry.first];
    for (std::size_t i = 0; i < entry.second.size(); ++i)
      entry.second[i] +=
          w * ((S(1) - u) * a.morph.at(entry.first)[i] + u * b.morph.at(entry.first)[i]);
  }
  validate(pose);
  return pose;
}
template <class S> void store(SampledMotionT<S> &out, std::size_t f, const PoseT<S> &p) {
  std::copy(p.local.begin(), p.local.end(), out.frame(f).begin());
  for (const auto &entry : p.morph_weights)
    for (std::size_t i = 0; i < entry.second.size(); ++i)
      out.morph_weights.at(entry.first)(f, i) = entry.second[i];
}
} // namespace
template <class S>
PoseT<S> sample_root_warp(const SampledMotionT<S> &m, double time, const RootWarpT<S> &w) {
  auto endpoint = warp_endpoint(m, w);
  check_time(m, time);
  return warped(m, time, w, endpoint);
}
template <class S> SampledMotionT<S> warp_root(const SampledMotionT<S> &m, const RootWarpT<S> &w) {
  auto endpoint = warp_endpoint(m, w);
  auto out = m;
  for (std::size_t f = 0; f < m.frames(); ++f)
    store(out, f, warped(m, m.start + f * m.interval, w, endpoint));
  validate(out);
  return out;
}
template <class S>
PoseT<S> sample_deformed(const SampledMotionT<S> &m,
                         const std::vector<MotionDeformationKeyT<S>> &keys, double time,
                         const std::vector<S> &mask) {
  auto c = corrections(m, keys, mask);
  check_time(m, time);
  return deformed(m, c, time, mask);
}
template <class S>
SampledMotionT<S> deform_motion(const SampledMotionT<S> &m,
                                const std::vector<MotionDeformationKeyT<S>> &keys,
                                const std::vector<S> &mask) {
  auto c = corrections(m, keys, mask);
  auto out = m;
  for (std::size_t f = 0; f < m.frames(); ++f)
    store(out, f, deformed(m, c, m.start + f * m.interval, mask));
  validate(out);
  return out;
}
namespace {
template <class S, class Sampler>
MotionClipT<S> edit_clip(const SampledMotionT<S> &m, std::vector<double> keys,
                         std::size_t subdivisions, std::size_t budget, Sampler evaluate) {
  if (!subdivisions || m.frames() > budget / m.skeleton->size())
    throw std::length_error("Keyed edit exceeds transform budget");
  for (std::size_t i = 0; i < m.frames(); ++i)
    keys.push_back(m.start + i * m.interval);
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  const auto limit = budget / m.skeleton->size();
  if (keys.size() - 1 > (limit - 1) / subdivisions)
    throw std::length_error("Keyed edit exceeds transform budget");
  std::vector<double> times{keys.front()};
  for (std::size_t i = 1; i < keys.size(); ++i) {
    for (std::size_t j = 1; j < subdivisions; ++j) {
      const double t = keys[i - 1] + (keys[i] - keys[i - 1]) * (double(j) / subdivisions);
      if (t > times.back() && t < keys[i])
        times.push_back(t);
    }
    times.push_back(keys[i]);
  }
  SampledMotionT<S> samples;
  samples.skeleton = m.skeleton;
  samples.name = m.name;
  samples.interval = 1;
  samples.local.reserve(times.size() * m.skeleton->size());
  for (const auto &v : m.morph_weights)
    samples.morph_weights[v.first].resize(times.size(), v.second.cols());
  for (std::size_t i = 0; i < times.size(); ++i) {
    const auto p = evaluate(times[i]);
    samples.local.insert(samples.local.end(), p.local.begin(), p.local.end());
    for (const auto &morph : p.morph_weights)
      for (std::size_t j = 0; j < morph.second.size(); ++j)
        samples.morph_weights.at(morph.first)(i, j) = morph.second[j];
  }
  auto out = to_clip(samples);
  out.start = m.start;
  out.end = m.end();
  out.events = m.events;
  for (auto &c : out.channels)
    c.times = times;
  validate(out);
  return out;
}
} // namespace
template <class S>
MotionClipT<S> warp_root_clip(const SampledMotionT<S> &m, const RootWarpT<S> &w,
                              std::size_t subdivisions, std::size_t budget) {
  auto end = warp_endpoint(m, w);
  return edit_clip(m, {w.begin, w.end}, subdivisions, budget,
                   [&](double t) { return warped(m, t, w, end); });
}
template <class S>
MotionClipT<S>
deform_motion_clip(const SampledMotionT<S> &m, const std::vector<MotionDeformationKeyT<S>> &keys,
                   const std::vector<S> &mask, std::size_t subdivisions, std::size_t budget) {
  auto c = corrections(m, keys, mask);
  std::vector<double> times;
  for (const auto &key : keys)
    times.push_back(key.time);
  return edit_clip(m, std::move(times), subdivisions, budget,
                   [&](double t) { return deformed(m, c, t, mask); });
}
template <class S>
PoseT<S> sample_root_warp(const MotionClipT<S> &c, double t, const RootWarpT<S> &w) {
  auto endpoint = warp_endpoint(c, w);
  check_time(c, t);
  return warped(c, t, w, endpoint);
}
template <class S>
PoseT<S> sample_deformed(const MotionClipT<S> &c,
                         const std::vector<MotionDeformationKeyT<S>> &edits, double t,
                         const std::vector<S> &mask) {
  auto correction = corrections(c, edits, mask);
  check_time(c, t);
  return deformed(c, correction, t, mask);
}
namespace {
using Property = std::pair<int, ChannelProperty>;
template <class S>
Eigen::Matrix<S, 1, Eigen::Dynamic> channel_value(const PoseT<S> &p, Property key) {
  const auto &tr = p.local[key.first];
  switch (key.second) {
  case ChannelProperty::Rotation:
    return tr.rotation.coeffs().transpose();
  case ChannelProperty::Translation:
    return tr.translation.transpose();
  case ChannelProperty::Scale:
    return tr.scale.transpose();
  default: {
    const auto &v = p.morph_weights.at(key.first);
    return Eigen::Map<const Eigen::Matrix<S, 1, Eigen::Dynamic>>(v.data(), v.size());
  }
  }
}
template <class S, class F>
MotionClipT<S> bake_channels(const MotionClipT<S> &source, const std::set<Property> &changed,
                             std::set<double> times, F evaluate, double tolerance,
                             std::size_t budget) {
  if (!std::isfinite(tolerance) || tolerance <= 0 || !budget)
    throw std::invalid_argument("Invalid edit tolerance or budget");
  if (changed.empty())
    return source;
  auto out = source;
  out.channels.clear();
  times.insert(source.start);
  times.insert(source.end);
  for (const auto &ch : source.channels) {
    if (!changed.count({ch.joint, ch.property})) {
      out.channels.push_back(ch);
      continue;
    }
    for (double t : ch.times) {
      times.insert(t);
      if (ch.interpolation == Interpolation::Step && t > source.start)
        times.insert(std::nextafter(t, source.start));
    }
  }
  const auto cap = budget / source.skeleton->size();
  if (times.size() > cap)
    throw std::length_error("Authored edit exceeds transform budget");
  std::map<double, PoseT<S>> samples;
  auto at = [&](double t) -> const PoseT<S> & {
    if (auto i = samples.find(t); i != samples.end())
      return i->second;
    if (samples.size() >= cap)
      throw std::length_error("Authored edit exceeds transform budget");
    return samples.emplace(t, evaluate(t)).first->second;
  };
  std::vector<std::pair<double, double>> spans;
  for (auto i = times.begin(); i != times.end();) {
    auto lo = i++;
    if (i != times.end())
      spans.emplace_back(*lo, *i);
  }
  while (!spans.empty()) {
    auto [lo, hi] = spans.back();
    spans.pop_back();
    const auto &left = at(lo), &right = at(hi);
    bool refine = false;
    for (double f : {.25, .5, .75}) {
      const double t = lo + f * (hi - lo);
      if (t <= lo || t >= hi)
        continue;
      const auto &actual = at(t);
      for (auto key : changed) {
        double error;
        if (key.second == ChannelProperty::Rotation)
          error = angular_distance(
              actual.local[key.first].rotation,
              slerp(left.local[key.first].rotation, right.local[key.first].rotation, S(f)));
        else
          error = (channel_value(actual, key) -
                   (S(1 - f) * channel_value(left, key) + S(f) * channel_value(right, key)))
                      .norm();
        if (error > tolerance) {
          refine = true;
          break;
        }
      }
      if (refine)
        break;
    }
    if (refine) {
      const double mid = lo + (hi - lo) * .5;
      if (!(lo < mid && mid < hi))
        throw std::range_error("Edited curve exceeds clock precision");
      times.insert(mid);
      spans.emplace_back(lo, mid);
      spans.emplace_back(mid, hi);
    }
  }
  for (auto key : changed) {
    AnimationChannelT<S> ch;
    ch.joint = key.first;
    ch.property = key.second;
    ch.times.assign(times.begin(), times.end());
    ch.values.resize(times.size(), channel_value(at(*times.begin()), key).cols());
    std::size_t k = 0;
    for (double t : times)
      ch.values.row(k++) = channel_value(at(t), key);
    out.channels.push_back(std::move(ch));
  }
  validate(out);
  return out;
}
} // namespace
template <class S>
MotionClipT<S> warp_root_clip(const MotionClipT<S> &c, const RootWarpT<S> &w, double tol,
                              std::size_t budget) {
  auto endpoint = warp_endpoint(c, w);
  std::set<Property> changed;
  for (std::size_t j = 0; j < c.skeleton->size(); ++j)
    if (c.skeleton->joints()[j].parent < 0) {
      if (w.translation || w.rotation)
        changed.emplace(j, ChannelProperty::Translation);
      if (w.rotation)
        changed.emplace(j, ChannelProperty::Rotation);
    }
  return bake_channels(
      c, changed, {w.begin, w.end}, [&](double t) { return warped(c, t, w, endpoint); }, tol,
      budget);
}
template <class S>
MotionClipT<S> deform_motion_clip(const MotionClipT<S> &c,
                                  const std::vector<MotionDeformationKeyT<S>> &keys,
                                  const std::vector<S> &mask, double tol, std::size_t budget) {
  auto corr = corrections(c, keys, mask);
  std::set<Property> changed;
  std::set<double> times;
  for (const auto &k : corr) {
    times.insert(k.time);
    for (std::size_t j = 0; j < k.local.size(); ++j)
      if (mask.empty() || mask[j] > 0) {
        if (!k.local[j].translation.isZero(0))
          changed.emplace(j, ChannelProperty::Translation);
        if (!k.local[j].scale.isZero(0))
          changed.emplace(j, ChannelProperty::Scale);
        if (k.local[j].rotation.vec().norm() > S(8) * std::numeric_limits<S>::epsilon())
          changed.emplace(j, ChannelProperty::Rotation);
      }
    for (const auto &[j, v] : k.morph)
      if ((mask.empty() || mask[j] > 0) &&
          std::any_of(v.begin(), v.end(), [](S x) { return x != 0; }))
        changed.emplace(j, ChannelProperty::MorphWeights);
  }
  return bake_channels(
      c, changed, times, [&](double t) { return deformed(c, corr, t, mask); }, tol, budget);
}
template <class S>
MotionClipT<S> smooth(const MotionClipT<S> &c, int radius, double interval, S sigma,
                      double tolerance, std::size_t budget) {
  validate(c);
  if (radius < 0 || !std::isfinite(interval) || interval <= 0 || !std::isfinite(sigma) ||
      sigma <= 0 || !std::isfinite(tolerance) || tolerance <= 0 || !budget)
    throw std::invalid_argument("Invalid authored smoothing parameters");
  if (radius == 0 || c.start == c.end)
    return c;
  const double support = std::ceil((c.end - c.start) / interval);
  radius = int(std::min(double(radius), support));
  if (std::size_t(radius) > budget / c.skeleton->size())
    throw std::length_error("Smoothing kernel exceeds budget");
  std::set<Property> changed;
  std::set<double> times;
  auto include_shifts = [&](double t, bool step) {
    for (std::int64_t k = -std::int64_t(radius); k <= radius; ++k) {
      double u = t + k * interval;
      if (u < c.start || u > c.end)
        continue;
      times.insert(u);
      if (step && u > c.start)
        times.insert(std::nextafter(u, c.start));
      if (times.size() > budget / c.skeleton->size())
        throw std::length_error("Filtered keys exceed budget");
    }
  };
  for (const auto &ch : c.channels) {
    bool constant = (ch.values.rowwise() - ch.values.row(0)).isZero(0) &&
                    (ch.interpolation != Interpolation::CubicSpline ||
                     (ch.in_tangents.isZero(0) && ch.out_tangents.isZero(0)));
    if (constant)
      continue;
    changed.emplace(ch.joint, ch.property);
    for (double t : ch.times)
      include_shifts(t, ch.interpolation == Interpolation::Step);
  }
  include_shifts(c.start, false);
  include_shifts(c.end, false);
  auto filtered = [&](double t) {
    const auto reference = evaluate_source(c, t);
    auto pose = reference;
    std::vector<Vec3<S>> logs(pose.local.size(), Vec3<S>::Zero());
    for (auto &x : pose.local) {
      x.translation.setZero();
      x.scale.setZero();
    }
    for (auto &[j, w] : pose.morph_weights)
      std::fill(w.begin(), w.end(), S(0));
    S total = 0;
    for (std::int64_t k = -std::int64_t(radius); k <= radius; ++k) {
      const double time = t + k * interval, bounded = std::clamp(time, c.start, c.end);
      const double edge = std::max(0., 1 - std::abs(time - bounded) / interval);
      const S d = S(k) / sigma, w = S(edge) * std::exp(-S(.5) * d * d);
      if (w == S(0))
        continue;
      const auto neighbor = evaluate_source(c, bounded);
      total += w;
      for (std::size_t j = 0; j < pose.local.size(); ++j) {
        pose.local[j].translation += w * neighbor.local[j].translation;
        pose.local[j].scale += w * neighbor.local[j].scale;
        logs[j] += w * rotation_log<S>(reference.local[j].rotation.conjugate() *
                                       neighbor.local[j].rotation);
      }
      for (const auto &[j, v] : neighbor.morph_weights)
        for (size_t i = 0; i < v.size(); ++i)
          pose.morph_weights.at(j)[i] += w * v[i];
    }
    for (size_t j = 0; j < pose.local.size(); ++j) {
      pose.local[j].translation /= total;
      pose.local[j].scale /= total;
      pose.local[j].rotation =
          normalized<S>(reference.local[j].rotation * rotation_exp<S>(Vec3<S>(logs[j] / total)));
    }
    for (auto &[j, v] : pose.morph_weights)
      for (S &w : v)
        w /= total;
    return pose;
  };
  return bake_channels(c, changed, std::move(times), filtered, tolerance, budget);
}
template <class S>
MotionClipT<S> make_loop(const MotionClipT<S> &c, double blend_start, double tolerance,
                         std::size_t budget) {
  validate(c);
  if (!std::isfinite(blend_start) || blend_start < c.start || blend_start >= c.end)
    throw std::invalid_argument("Loop correction needs a nonempty interval at the end of the clip");
  const auto first = evaluate_source(c, c.start), last = evaluate_source(c, c.end);
  std::set<Property> changed;
  for (size_t j = 0; j < first.local.size(); ++j) {
    if (first.local[j].translation != last.local[j].translation)
      changed.emplace(j, ChannelProperty::Translation);
    if (first.local[j].scale != last.local[j].scale)
      changed.emplace(j, ChannelProperty::Scale);
    if ((last.local[j].rotation.conjugate() * first.local[j].rotation).vec().norm() >
        8 * std::numeric_limits<S>::epsilon())
      changed.emplace(j, ChannelProperty::Rotation);
  }
  for (const auto &[j, v] : first.morph_weights)
    if (v != last.morph_weights.at(j))
      changed.emplace(j, ChannelProperty::MorphWeights);
  auto corrected = [&](double t) {
    auto p = evaluate_source(c, t);
    if (t <= blend_start)
      return p;
    const S u = S((t - blend_start) / (c.end - blend_start)), w = u * u * (S(3) - S(2) * u);
    for (const auto &[j, property] : changed) {
      if (property == ChannelProperty::Translation)
        p.local[j].translation += w * (first.local[j].translation - last.local[j].translation);
      else if (property == ChannelProperty::Scale)
        p.local[j].scale += w * (first.local[j].scale - last.local[j].scale);
      else if (property == ChannelProperty::Rotation)
        p.local[j].rotation = normalized<S>(
            p.local[j].rotation *
            slerp(Quat<S>::Identity(),
                  Quat<S>(last.local[j].rotation.conjugate() * first.local[j].rotation), w));
      else
        for (size_t i = 0; i < p.morph_weights.at(j).size(); ++i)
          p.morph_weights.at(j)[i] +=
              w * (first.morph_weights.at(j)[i] - last.morph_weights.at(j)[i]);
    }
    return p;
  };
  return bake_channels(c, changed, {blend_start}, corrected, tolerance, budget);
}
template MotionClip smooth(const MotionClip &, int, double, double, double, std::size_t);
template MotionClipf smooth(const MotionClipf &, int, double, float, double, std::size_t);
template MotionClip make_loop(const MotionClip &, double, double, std::size_t);
template MotionClipf make_loop(const MotionClipf &, double, double, std::size_t);
#define KEYED(S)                                                                                   \
  template PoseT<S> sample_root_warp(const MotionClipT<S> &, double, const RootWarpT<S> &);        \
  template PoseT<S> sample_deformed(const MotionClipT<S> &,                                        \
                                    const std::vector<MotionDeformationKeyT<S>> &, double,         \
                                    const std::vector<S> &);                                       \
  template MotionClipT<S> warp_root_clip(const MotionClipT<S> &, const RootWarpT<S> &, double,     \
                                         std::size_t);                                             \
  template MotionClipT<S> deform_motion_clip(const MotionClipT<S> &,                               \
                                             const std::vector<MotionDeformationKeyT<S>> &,        \
                                             const std::vector<S> &, double, std::size_t);
KEYED(float)
KEYED(double)
#define ANIMA_WARP(S)                                                                              \
  template MotionClipT<S> warp_root_clip(const SampledMotionT<S> &, const RootWarpT<S> &,          \
                                         std::size_t, std::size_t);                                \
  template MotionClipT<S> deform_motion_clip(const SampledMotionT<S> &,                            \
                                             const std::vector<MotionDeformationKeyT<S>> &,        \
                                             const std::vector<S> &, std::size_t, std::size_t);    \
  template PoseT<S> sample_root_warp(const SampledMotionT<S> &, double, const RootWarpT<S> &);     \
  template SampledMotionT<S> warp_root(const SampledMotionT<S> &, const RootWarpT<S> &);           \
  template PoseT<S> sample_deformed(const SampledMotionT<S> &,                                     \
                                    const std::vector<MotionDeformationKeyT<S>> &, double,         \
                                    const std::vector<S> &);                                       \
  template SampledMotionT<S> deform_motion(const SampledMotionT<S> &,                              \
                                           const std::vector<MotionDeformationKeyT<S>> &,          \
                                           const std::vector<S> &);
ANIMA_WARP(float)
ANIMA_WARP(double)
#undef ANIMA_WARP
} // namespace anima
