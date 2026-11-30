// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/clip_edit.h>
#include <anima/rotations.h>
#include <limits>

namespace anima {
namespace {
using Row = Eigen::RowVectorXd;
struct Knot {
  double time;
  Row value, incoming, outgoing;
};
template <class S> struct KeyBuilder {
  const AnimationChannelT<S> &channel;
  std::vector<Knot> keys;
  void append(double time, const Row &v, const Row &incoming, const Row &outgoing) {
    if (!keys.empty() && time <= keys.back().time)
      throw std::range_error("Distinct animation times collapse on the edited clock");
    keys.push_back({time, v, incoming, outgoing});
  }
  AnimationChannelT<S> make() const {
    AnimationChannelT<S> out;
    out.property = channel.property;
    out.joint = channel.joint;
    out.interpolation = channel.interpolation;
    out.values.resize(keys.size(), channel.values.cols());
    const bool cubic = out.interpolation == Interpolation::CubicSpline;
    if (cubic) {
      out.in_tangents.resizeLike(out.values);
      out.out_tangents.resizeLike(out.values);
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
      out.times.push_back(keys[i].time);
      out.values.row(i) = keys[i].value.template cast<S>();
      if (cubic) {
        out.in_tangents.row(i) = keys[i].incoming.template cast<S>();
        out.out_tangents.row(i) = keys[i].outgoing.template cast<S>();
      }
    }
    return out;
  }
};
// Hermite endpoint derivatives below are with respect to the unit segment.
Row cubic(const Row &a, const Row &b, const Row &da, const Row &db, double t) {
  double u = 1 - t;
  return u * u * (1 + 2 * t) * a + t * t * (3 - 2 * t) * b + t * u * (u * da - t * db);
}
Row derivative(const Row &a, const Row &b, const Row &da, const Row &db, double t) {
  return 6 * t * (1 - t) * (b - a) + (1 - t) * (1 - 3 * t) * da + t * (3 * t - 2) * db;
}
template <class S>
void spline_piece(KeyBuilder<S> &out, double begin, double end, const Row &a, const Row &b,
                  const Row &da, const Row &db, unsigned depth = 0) {
  const bool rotation = out.channel.property == ChannelProperty::Rotation;
  double fa = 1, fb = 1;
  if (rotation) {
    fa = 1 / a.norm();
    fb = 1 / b.norm();
    if (!std::isfinite(fa) || !std::isfinite(fb))
      throw std::domain_error("Cubic rotation passes through zero");
  }
  const Row va = fa * a, vb = fb * b, ta = fa * da + (fb - fa) * a, tb = fb * db + (fb - fa) * b;
  if (rotation && std::abs(fa - fb) > 2e-13) {
    // (linear scale) * (original cubic) is quartic. Its cubic Hermite fit agrees
    // in value and derivative at both ends, so the largest vector residual is at 1/2.
    const Row mid = cubic(a, b, da, db, .5);
    const double residual = (cubic(va, vb, ta, tb, .5) - .5 * (fa + fb) * mid).norm();
    const double lower =
        std::min(fa, fb) * std::min({va.dot(a), va.dot(a + da / 3), va.dot(b - db / 3), va.dot(b)});
    if (lower <= 0 || residual > 1e-7 * lower) {
      const double half = begin + (end - begin) * .5;
      if (depth == 32 || half == begin || half == end)
        throw std::range_error("Cubic rotation cannot meet the angular tolerance on this clock");
      const Row dm = .5 * derivative(a, b, da, db, .5);
      spline_piece(out, begin, half, a, mid, .5 * da, dm, depth + 1);
      spline_piece(out, half, end, mid, b, dm, .5 * db, depth + 1);
      return;
    }
  }
  if (out.keys.empty())
    out.append(begin, va, Row::Zero(va.size()), Row::Zero(va.size()));
  out.keys.back().outgoing = ta / (end - begin);
  out.append(end, vb, tb / (end - begin), Row::Zero(vb.size()));
}
// Assign adjacent keys distinct representable instants while preserving both bounds.
void fit_clock(std::vector<double> &times, double lower, double upper) {
  if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
    throw std::range_error("Invalid target clock bounds");
  double ceiling = upper;
  for (auto it = times.rbegin(); it != times.rend(); ++it) {
    if (!std::isfinite(*it))
      throw std::range_error("Unrepresentable animation time");
    *it = std::min(*it, ceiling);
    ceiling = std::nextafter(*it, -std::numeric_limits<double>::infinity());
  }
  double floor = lower;
  for (double &t : times) {
    t = std::max(t, floor);
    if (t > upper)
      throw std::range_error("Too few representable instants for distinct animation keys");
    floor = std::nextafter(t, std::numeric_limits<double>::infinity());
  }
}
template <class S> AnimationChannelT<S> remap(const AnimationChannelT<S> &ch, const TimeMap &map) {
  KeyBuilder<S> out{ch, {}};
  const Row zero = Row::Zero(ch.values.cols());
  for (std::size_t k = 1; k < map.source_times.size(); ++k) {
    const double s0 = map.source_times[k - 1], s1 = map.source_times[k];
    const double t0 = map.output_times[k - 1], t1 = map.output_times[k];
    auto time = [&](double s) {
      return s == s0 ? t0 : s == s1 ? t1 : t0 + (s - s0) / (s1 - s0) * (t1 - t0);
    };
    double from = s0;
    auto next = std::upper_bound(ch.times.begin(), ch.times.end(), from);
    auto past = std::lower_bound(next, ch.times.end(), s1);
    std::vector<double> clocks{t0};
    for (auto it = next; it != past; ++it)
      clocks.push_back(time(*it));
    clocks.push_back(t1);
    fit_clock(clocks, t0, t1);
    std::size_t segment = 0;
    while (from < s1) {
      double to = next == ch.times.end() ? s1 : std::min(s1, *next);
      const double begin = clocks[segment];
      const double end = clocks[segment + 1];
      ++segment;
      if (!(end > begin))
        throw std::range_error("Animation segment exceeds clock precision");
      bool clamped = next == ch.times.begin() || next == ch.times.end();
      std::size_t i = next == ch.times.begin() ? 0 : std::size_t(next - ch.times.begin() - 1);
      Row a = ch.values.row(i).template cast<double>(), b = a;
      if (clamped) {
        if (out.keys.empty())
          out.append(begin, a, zero, zero);
        out.keys.back().outgoing = zero;
        out.append(end, a, zero, zero);
      } else {
        b = ch.values.row(i + 1).template cast<double>();
        const double dt = ch.times[i + 1] - ch.times[i], u = (from - ch.times[i]) / dt,
                     v = (to - ch.times[i]) / dt;
        if (ch.interpolation == Interpolation::CubicSpline) {
          Row da = dt * ch.out_tangents.row(i).template cast<double>();
          Row db = dt * ch.in_tangents.row(i + 1).template cast<double>();
          spline_piece(out, begin, end, cubic(a, b, da, db, u), cubic(a, b, da, db, v),
                       (v - u) * derivative(a, b, da, db, u),
                       (v - u) * derivative(a, b, da, db, v));
        } else {
          auto value = [&](double f) -> Row {
            if (f == 0 || (ch.interpolation == Interpolation::Step && f < 1))
              return a;
            if (f == 1)
              return b;
            if (ch.property != ChannelProperty::Rotation)
              return (1 - f) * a + f * b;
            Quat<double> qa, qb;
            qa.coeffs() = a.transpose();
            qb.coeffs() = b.transpose();
            return slerp(qa, qb, f).coeffs().transpose();
          };
          if (out.keys.empty())
            out.append(begin, value(u), zero, zero);
          out.append(end, value(v), zero, zero);
        }
      }
      from = to;
      if (next != ch.times.end() && to == *next)
        ++next;
    }
  }
  return out.make();
}
} // namespace
template <class S> MotionClipT<S> retime(MotionClipT<S> clip, double speed) {
  validate(clip);
  if (!std::isfinite(speed) || speed <= 0)
    throw std::invalid_argument("Invalid clip retiming speed");
  if (speed == 1)
    return clip;
  auto time = [&](double t) { return clip.start + (t - clip.start) / speed; };
  clip.end = time(clip.end);
  for (auto &ch : clip.channels) {
    for (double &t : ch.times)
      t = time(t);
    fit_clock(ch.times, clip.start, clip.end);
    if (ch.interpolation == Interpolation::CubicSpline) {
      ch.in_tangents *= S(speed);
      ch.out_tangents *= S(speed);
    }
  }
  for (auto &e : clip.events) {
    e.begin = time(e.begin);
    e.end = time(e.end);
  }
  validate(clip);
  return clip;
}
template <class S> MotionClipT<S> time_warp(const MotionClipT<S> &clip, const TimeMap &map) {
  validate(clip);
  validate(map);
  if (map.source_times.front() < clip.start || map.source_times.back() > clip.end)
    throw std::out_of_range("Time map exceeds authored animation");
  auto out = clip;
  out.start = map.output_times.front();
  out.end = map.output_times.back();
  for (auto &ch : out.channels)
    ch = remap(ch, map);
  out.events = remap_events(clip.events, map);
  validate(out);
  return out;
}
template <class S> MotionClipT<S> crop(const MotionClipT<S> &clip, double first, double last) {
  validate(clip);
  if (!(first >= clip.start && last <= clip.end && last >= first))
    throw std::out_of_range("Invalid authored crop range");
  if (first == clip.start && last == clip.end)
    return clip;
  if (first < last)
    return time_warp(clip, TimeMap{{first, last}, {first, last}});
  auto out = clip;
  auto pose = sample(clip, first);
  out.start = out.end = first;
  for (auto &ch : out.channels) {
    ch.times = {first};
    ch.values.conservativeResize(1, Eigen::NoChange);
    const auto &tr = pose.local[ch.joint];
    if (ch.property == ChannelProperty::Translation)
      ch.values.row(0) = tr.translation.transpose();
    else if (ch.property == ChannelProperty::Rotation)
      ch.values.row(0) = tr.rotation.coeffs().transpose();
    else if (ch.property == ChannelProperty::Scale)
      ch.values.row(0) = tr.scale.transpose();
    else {
      const auto &w = pose.morph_weights.at(ch.joint);
      for (size_t j = 0; j < w.size(); ++j)
        ch.values(0, j) = w[j];
    }
    if (ch.interpolation == Interpolation::CubicSpline)
      ch.in_tangents = ch.out_tangents = Matrix<S>::Zero(1, ch.values.cols());
  }
  out.events.clear();
  for (auto e : clip.events)
    if (e.begin <= first && e.end >= first)
      out.events.push_back({e.name, first, first});
  validate(out);
  return out;
}
template <class S> MotionClipT<S> reverse(const MotionClipT<S> &clip) {
  validate(clip);
  auto out = clip;
  auto reflect = [&](double t) {
    return t == clip.end ? clip.start : t == clip.start ? clip.end : clip.start + (clip.end - t);
  };
  for (auto &ch : out.channels) {
    const auto &c = ch;
    KeyBuilder<S> b{c, {}};
    const Row zero = Row::Zero(c.values.cols());
    if (c.interpolation == Interpolation::Step) {
      std::vector<double> clocks{clip.start};
      // A reflected step retains its previous value at the discontinuity itself.
      for (size_t k = c.times.size() - 1; k > 0; --k)
        clocks.push_back(std::nextafter(reflect(c.times[k]), clip.end));
      fit_clock(clocks, clip.start, clip.end);
      for (size_t i = 0; i < clocks.size(); ++i)
        b.append(clocks[i], c.values.row(c.times.size() - 1 - i).template cast<double>(), zero,
                 zero);
    } else {
      // Reflection about a large endpoint can round adjacent source instants to the same double.
      // Allocate distinct nearest representable times, keeping both clip bounds fixed.
      std::vector<double> clocks;
      for (auto it = c.times.rbegin(); it != c.times.rend(); ++it)
        clocks.push_back(reflect(*it));
      fit_clock(clocks, clip.start, clip.end);
      for (size_t k = c.times.size(); k-- > 0;) {
        const auto t = clocks[c.times.size() - 1 - k];
        if (c.interpolation == Interpolation::CubicSpline)
          b.append(t, c.values.row(k).template cast<double>(),
                   -c.out_tangents.row(k).template cast<double>(),
                   -c.in_tangents.row(k).template cast<double>());
        else
          b.append(t, c.values.row(k).template cast<double>(), zero, zero);
      }
    }
    ch = b.make();
  }
  for (auto &e : out.events) {
    double t = reflect(e.end);
    e.end = reflect(e.begin);
    e.begin = t;
  }
  std::stable_sort(out.events.begin(), out.events.end(),
                   [](const Event &a, const Event &b) { return a.begin < b.begin; });
  validate(out);
  return out;
}
template <class S>
MotionClipT<S> repeat(const MotionClipT<S> &clip, std::size_t count, double period) {
  validate(clip);
  if (!count || !std::isfinite(period) || period < 0 ||
      (count > 1 && !(period > clip.end - clip.start)))
    throw std::invalid_argument("Repeat needs a positive gap between successive clips");
  if (count == 1)
    return clip;
  auto out = clip;
  out.end = clip.end + (count - 1) * period;
  if (!std::isfinite(out.end))
    throw std::length_error("Repeated timeline is unrepresentable");
  for (auto &ch : out.channels) {
    const auto c = clip.start == clip.end
                       ? ch
                       : remap(ch, TimeMap{{clip.start, clip.end}, {clip.start, clip.end}});
    KeyBuilder<S> b{c, {}};
    if (count > b.keys.max_size() / c.times.size())
      throw std::length_error("Too many repeated keys");
    for (size_t n = 0; n < count; ++n) {
      const double start = clip.start + n * period, end = clip.end + n * period;
      const double lower =
          b.keys.empty() ? start : std::max(start, std::nextafter(b.keys.back().time, out.end));
      std::vector<double> clocks;
      clocks.reserve(c.times.size());
      for (double t : c.times)
        clocks.push_back(t + n * period);
      fit_clock(clocks, lower, end);
      for (size_t k = 0; k < c.times.size(); ++k) {
        Row a = Row::Zero(c.values.cols()), z = a;
        if (c.interpolation == Interpolation::CubicSpline) {
          if (k)
            a = c.in_tangents.row(k).template cast<double>();
          if (k + 1 < c.times.size())
            z = c.out_tangents.row(k).template cast<double>();
        }
        b.append(clocks[k], c.values.row(k).template cast<double>(), a, z);
      }
    }
    ch = b.make();
  }
  if (clip.events.size() && count > out.events.max_size() / clip.events.size())
    throw std::length_error("Too many events");
  for (size_t n = 1; n < count; ++n)
    for (auto e : clip.events) {
      e.begin += n * period;
      e.end += n * period;
      out.events.push_back(std::move(e));
    }
  validate(out);
  return out;
}
#define ANIMA_CLOCK(S)                                                                             \
  template MotionClipT<S> reverse(const MotionClipT<S> &);                                         \
  template MotionClipT<S> crop(const MotionClipT<S> &, double, double);                            \
  template MotionClipT<S> time_warp(const MotionClipT<S> &, const TimeMap &);                      \
  template MotionClipT<S> repeat(const MotionClipT<S> &, std::size_t, double);
template MotionClip retime(MotionClip, double);
template MotionClipf retime(MotionClipf, double);
ANIMA_CLOCK(float)
ANIMA_CLOCK(double)
} // namespace anima
