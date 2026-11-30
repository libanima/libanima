// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/properties.h>
#include <cmath>
#include <limits>
namespace anima {
template <class S> void validate(const PropertyTracksT<S> &p) {
  if (!std::isfinite(p.start) || !std::isfinite(p.end) || p.end < p.start ||
      !std::isfinite(p.end - p.start))
    throw std::invalid_argument("Invalid property timeline");
  for (const auto &e : p.tracks) {
    if (e.first.empty())
      throw std::invalid_argument("Empty property name");
    validate(e.second);
    if (e.second.times.front() < p.start || e.second.times.back() > p.end)
      throw std::invalid_argument("Property keys outside timeline");
  }
}
template <class S>
std::map<std::string, std::vector<S>> sample_properties(const PropertyTracksT<S> &p, double time,
                                                        Boundary boundary) {
  validate(p);
  if (!std::isfinite(time) || !std::isfinite(time - p.start))
    throw std::invalid_argument("Invalid property time");
  if (boundary != Boundary::Clamp && boundary != Boundary::Loop)
    throw std::invalid_argument("Invalid property boundary");
  if (boundary == Boundary::Loop && p.end > p.start) {
    double t = std::fmod(time - p.start, p.end - p.start);
    if (t < 0)
      t += p.end - p.start;
    time = p.start + t;
  } else
    time = std::clamp(time, p.start, p.end);
  std::map<std::string, std::vector<S>> out;
  for (const auto &e : p.tracks) {
    auto v = evaluate(e.second, time);
    out[e.first] = {v.data(), v.data() + v.size()};
  }
  return out;
}
template <class S>
std::vector<ThresholdCrossing> threshold_crossings(const CurveT<S> &c, S threshold,
                                                   std::size_t component) {
  return threshold_crossings(c, threshold, component, {});
}
template <class S>
std::vector<ThresholdCrossing> threshold_crossings(const CurveT<S> &c, S threshold,
                                                   std::size_t component,
                                                   const ThresholdOptions &o) {
  validate(c);
  if (!std::isfinite(threshold) || component >= std::size_t(c.values.cols()))
    throw std::invalid_argument("Invalid threshold component/value");
  std::vector<ThresholdCrossing> out;
  if (c.times.size() < 2)
    return out;
  if (c.interpolation == Interpolation::Step) {
    const auto count = c.times.size() - (o.include_loop_seam ? 1 : 0);
    if (o.include_loop_seam &&
        (c.values(count - 1, component) >= threshold) != (c.values(0, component) >= threshold))
      out.push_back({c.times.front(), c.values(0, component) >= threshold});
    for (std::size_t i = 1; i < count; ++i) {
      bool a = c.values(i - 1, component) >= threshold, b = c.values(i, component) >= threshold;
      if (a != b)
        out.push_back({c.times[i], b});
    }
    return out;
  }
  struct Segment {
    double time, length, a, b, c, d;
    double value(double u) const { return ((a * u + b) * u + c) * u + d; }
  };
  std::vector<Segment> segments;
  std::vector<double> roots;
  for (std::size_t i = 0; i + 1 < c.times.size(); ++i) {
    Segment s;
    s.time = c.times[i];
    s.length = c.times[i + 1] - c.times[i];
    double y0 = double(c.values(i, component)) - double(threshold),
           y1 = double(c.values(i + 1, component)) - double(threshold);
    if (c.interpolation == Interpolation::Linear) {
      s.a = s.b = 0;
      s.c = y1 - y0;
      s.d = y0;
    } else {
      double m0 = s.length * double(c.out_tangents(i, component)),
             m1 = s.length * double(c.in_tangents(i + 1, component));
      s.a = 2 * y0 - 2 * y1 + m0 + m1;
      s.b = -3 * y0 + 3 * y1 - 2 * m0 - m1;
      s.c = m0;
      s.d = y0;
    }
    for (double x : {s.a, s.b, s.c, s.d})
      if (!std::isfinite(x))
        throw std::overflow_error("Threshold polynomial exceeds numeric range");
    segments.push_back(s);
    std::vector<double> knots{0, 1};
    auto add = [&](double u) {
      if (u > 0 && u < 1 && std::isfinite(u))
        knots.push_back(u);
    };
    // Scale derivative coefficients before finding its critical points.
    double scale = std::max({std::abs(s.a), std::abs(s.b), std::abs(s.c), 1e-300});
    double a = 3 * (s.a / scale), b = 2 * (s.b / scale), cc = s.c / scale;
    if (a == 0) {
      if (b != 0)
        add(-cc / b);
    } else {
      double disc = b * b - 4 * a * cc;
      if (disc >= 0) {
        double q = -.5 * (b + std::copysign(std::sqrt(disc), b));
        if (q != 0) {
          add(q / a);
          add(cc / q);
        } else
          add(-b / (2 * a));
      }
    }
    std::sort(knots.begin(), knots.end());
    knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
    for (double u : knots)
      if (s.value(u) == 0)
        roots.push_back(s.time + u * s.length);
    for (std::size_t k = 0; k + 1 < knots.size(); ++k) {
      double lo = knots[k], hi = knots[k + 1], left = s.value(lo), right = s.value(hi);
      if (left == 0 || right == 0 || std::signbit(left) == std::signbit(right))
        continue;
      for (int iter = 0; iter < 80; ++iter) {
        double mid = lo + (hi - lo) * .5;
        if (mid == lo || mid == hi)
          break;
        double value = s.value(mid);
        if (value == 0) {
          lo = hi = mid;
          break;
        }
        if (std::signbit(value) == std::signbit(left)) {
          lo = mid;
          left = value;
        } else
          hi = mid;
      }
      roots.push_back(s.time + (lo + (hi - lo) * .5) * s.length);
    }
  }
  // Key values identify shared roots without relying on cancellation in a cubic.
  for (std::size_t i = 0; i < c.times.size(); ++i)
    if (c.values(i, component) == threshold)
      roots.push_back(c.times[i]);
  std::sort(roots.begin(), roots.end());
  roots.erase(std::unique(roots.begin(), roots.end(),
                          [](double a, double b) {
                            return std::abs(a - b) <= 8 * std::numeric_limits<double>::epsilon() *
                                                          std::max({1., std::abs(a), std::abs(b)});
                          }),
              roots.end());
  auto state = [&](double t) {
    if (t <= c.times.front())
      return c.values(0, component) >= threshold;
    if (t >= c.times.back())
      return c.values(c.values.rows() - 1, component) >= threshold;
    auto i = std::size_t(std::upper_bound(c.times.begin(), c.times.end(), t) - c.times.begin() - 1);
    const auto &s = segments[i];
    return s.value((t - s.time) / s.length) >= 0;
  };
  if (o.include_loop_seam) {
    const auto first = std::upper_bound(roots.begin(), roots.end(), c.times.front());
    const auto last = std::lower_bound(roots.begin(), roots.end(), c.times.back());
    const double a = last == roots.begin() ? c.times.front() : *std::prev(last);
    const double b = first == roots.end() ? c.times.back() : *first;
    const bool before = state(a + (c.times.back() - a) * .5);
    const bool after = state(c.times.front() + (b - c.times.front()) * .5);
    if (before != after)
      out.push_back({c.times.front(), after});
  }
  for (std::size_t i = 0; i < roots.size(); ++i) {
    double root = roots[i], before = i ? roots[i - 1] : c.times.front(),
           after = i + 1 < roots.size() ? roots[i + 1] : c.times.back();
    bool a = state(before + (root - before) * .5), b = state(root + (after - root) * .5);
    if (o.include_loop_seam && (root == c.times.front() || root == c.times.back()))
      continue;
    if (a != b)
      out.push_back({root, b});
    else if (o.report_touches && root > c.times.front() && root < c.times.back() &&
             (evaluate(c, before + (root - before) * .5)[component] != threshold &&
              evaluate(c, root + (after - root) * .5)[component] != threshold))
      out.push_back({root, !a, true});
  }
  return out;
}
std::vector<Event> crossing_events(const std::vector<ThresholdCrossing> &crossings,
                                   const std::string &rise, const std::string &fall) {
  return crossing_events(crossings, rise, fall, "");
}
std::vector<Event> crossing_events(const std::vector<ThresholdCrossing> &crossings,
                                   const std::string &rise, const std::string &fall,
                                   const std::string &touch) {
  std::vector<Event> out;
  double previous = -std::numeric_limits<double>::infinity();
  for (const auto &c : crossings) {
    if (!std::isfinite(c.time) || c.time < previous)
      throw std::invalid_argument("Invalid crossing order/time");
    previous = c.time;
    const auto &name = c.touch ? touch : (c.rising ? rise : fall);
    if (!name.empty())
      out.push_back({name, c.time, c.time});
  }
  return out;
}
#define I(S)                                                                                       \
  template void validate(const PropertyTracksT<S> &);                                              \
  template std::map<std::string, std::vector<S>> sample_properties(const PropertyTracksT<S> &,     \
                                                                   double, Boundary);              \
  template std::vector<ThresholdCrossing> threshold_crossings(const CurveT<S> &, S, std::size_t,   \
                                                              const ThresholdOptions &);           \
  template std::vector<ThresholdCrossing> threshold_crossings(const CurveT<S> &, S, std::size_t);
I(float)
I(double)
#undef I
} // namespace anima
