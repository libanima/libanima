// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/clip_edit.h>
#include <anima/rotations.h>
#include <cmath>
namespace anima {
namespace {
template <class S> CurveT<S> curve_of(const AnimationChannelT<S> &c) {
  return {c.times, c.values, c.in_tangents, c.out_tangents, c.interpolation};
}
template <class S> void assign(AnimationChannelT<S> &c, const CurveT<S> &v) {
  c.times = v.times;
  c.values = v.values;
  c.in_tangents = v.in_tangents;
  c.out_tangents = v.out_tangents;
}
template <class S> void channel_check(const MotionClipT<S> &c, size_t k) {
  validate(c);
  if (k >= c.channels.size())
    throw std::out_of_range("Channel index");
}
} // namespace
template <class S> MotionClipT<S> to_clip(const SampledMotionT<S> &m) {
  validate(m);
  MotionClipT<S> out;
  out.skeleton = m.skeleton;
  out.name = m.name;
  out.start = m.start;
  out.end = m.end();
  out.events = m.events;
  // Sampled-motion validation admits endpoint roundoff. Keyed clips require
  // exact bounds, so snap only the already-validated boundary excess.
  for (auto &event : out.events) {
    event.begin = std::clamp(event.begin, out.start, out.end);
    event.end = std::clamp(event.end, out.start, out.end);
  }
  std::vector<double> times(m.frames());
  for (size_t f = 0; f < m.frames(); ++f)
    times[f] = m.start + f * m.interval;
  // A fused multiply-add here can round differently from SampledMotion::end().
  // Both endpoint keys belong exactly to the declared clip bounds.
  times.front() = out.start;
  times.back() = out.end;
  for (size_t j = 0; j < m.skeleton->size(); ++j)
    for (auto prop :
         {ChannelProperty::Translation, ChannelProperty::Rotation, ChannelProperty::Scale}) {
      AnimationChannelT<S> c;
      c.joint = int(j);
      c.property = prop;
      c.times = times;
      c.values.resize(m.frames(), prop == ChannelProperty::Rotation ? 4 : 3);
      for (size_t f = 0; f < m.frames(); ++f) {
        const auto &t = m.frame(f)[j];
        if (prop == ChannelProperty::Translation)
          c.values.row(f) = t.translation.transpose();
        else if (prop == ChannelProperty::Scale)
          c.values.row(f) = t.scale.transpose();
        else
          c.values.row(f) = t.rotation.coeffs().transpose();
      }
      out.channels.push_back(std::move(c));
    }
  for (const auto &p : m.morph_weights) {
    out.morph_defaults[p.first] =
        std::vector<S>(p.second.row(0).data(), p.second.row(0).data() + p.second.cols());
    AnimationChannelT<S> c;
    c.joint = p.first;
    c.property = ChannelProperty::MorphWeights;
    c.times = times;
    c.values = p.second;
    out.channels.push_back(std::move(c));
  }
  validate(out);
  return out;
}
template <class S>
MotionClipT<S> insert_key(const MotionClipT<S> &c, size_t k, double t, const std::vector<S> &v,
                          const std::vector<S> &a, const std::vector<S> &b) {
  channel_check(c, k);
  if (t < c.start || t > c.end)
    throw std::invalid_argument("Key lies outside clip timeline");
  auto out = c;
  assign(out.channels[k], insert_key(curve_of(c.channels[k]), t, v, a, b));
  validate(out);
  return out;
}
template <class S> MotionClipT<S> erase_key(const MotionClipT<S> &c, size_t k, size_t key) {
  channel_check(c, k);
  auto out = c;
  assign(out.channels[k], erase_key(curve_of(c.channels[k]), key));
  validate(out);
  return out;
}
template <class S>
MotionClipT<S> set_tangents(const MotionClipT<S> &c, size_t k, size_t key, const std::vector<S> &a,
                            const std::vector<S> &b) {
  channel_check(c, k);
  auto out = c;
  assign(out.channels[k], set_tangents(curve_of(c.channels[k]), key, a, b));
  validate(out);
  return out;
}
template <class S>
MotionClipT<S> reduce_keys(const SampledMotionT<S> &m, const KeyReductionOptions &o) {
  for (double x : {o.position_tolerance, o.angular_tolerance, o.scale_tolerance, o.morph_tolerance})
    if (!std::isfinite(x) || x < 0)
      throw std::invalid_argument("Invalid reduction tolerance");
  auto out = to_clip(m);
  for (auto &c : out.channels) {
    const bool rotation = c.property == ChannelProperty::Rotation;
    const S tolerance = S(rotation                                     ? o.angular_tolerance
                          : c.property == ChannelProperty::Translation ? o.position_tolerance
                          : c.property == ChannelProperty::Scale       ? o.scale_tolerance
                                                                       : o.morph_tolerance);
    std::vector<bool> keep(c.times.size(), false);
    keep.front() = keep.back() = true;
    std::vector<std::pair<size_t, size_t>> stack;
    if (c.times.size() > 2)
      stack.emplace_back(0, c.times.size() - 1);
    while (!stack.empty()) {
      auto range = stack.back();
      stack.pop_back();
      const auto a = range.first, b = range.second;
      S worst = tolerance;
      size_t index = b;
      for (size_t k = a + 1; k < b; ++k) {
        S u = S((c.times[k] - c.times[a]) / (c.times[b] - c.times[a])), error;
        if (rotation) {
          Quat<S> qa, qb, q;
          qa.coeffs() = c.values.row(a).transpose();
          qb.coeffs() = c.values.row(b).transpose();
          q.coeffs() = c.values.row(k).transpose();
          error = angular_distance(q, slerp(qa, qb, u));
        } else
          error = (c.values.row(k) - ((1 - u) * c.values.row(a) + u * c.values.row(b))).norm();
        if (error > worst) {
          worst = error;
          index = k;
        }
      }
      if (index != b) {
        keep[index] = true;
        if (index > a + 1)
          stack.emplace_back(a, index);
        if (b > index + 1)
          stack.emplace_back(index, b);
      }
    }
    const size_t n = std::count(keep.begin(), keep.end(), true);
    Matrix<S> values(n, c.values.cols());
    std::vector<double> times;
    times.reserve(n);
    size_t k = 0;
    for (size_t f = 0; f < keep.size(); ++f)
      if (keep[f]) {
        values.row(k++) = c.values.row(f);
        times.push_back(c.times[f]);
      }
    c.times = std::move(times);
    c.values = std::move(values);
  }
  validate(out);
  return out;
}
#define I(S)                                                                                       \
  template MotionClipT<S> to_clip(const SampledMotionT<S> &);                                      \
  template MotionClipT<S> insert_key(const MotionClipT<S> &, size_t, double,                       \
                                     const std::vector<S> &, const std::vector<S> &,               \
                                     const std::vector<S> &);                                      \
  template MotionClipT<S> erase_key(const MotionClipT<S> &, size_t, size_t);                       \
  template MotionClipT<S> set_tangents(const MotionClipT<S> &, size_t, size_t,                     \
                                       const std::vector<S> &, const std::vector<S> &);            \
  template MotionClipT<S> reduce_keys(const SampledMotionT<S> &, const KeyReductionOptions &);
I(float) I(double)
#undef I
} // namespace anima
