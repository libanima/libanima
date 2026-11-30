// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "sampling_grid.h"
#include <algorithm>
#include <anima/time_map.h>
#include <cmath>
#include <limits>
#include <set>
namespace anima {
namespace {
void increasing(const std::vector<double> &t) {
  if (t.size() < 2)
    throw std::invalid_argument("Time map needs at least two knots");
  if (!std::isfinite(t.back() - t.front()))
    throw std::invalid_argument("Time map duration is not representable");
  for (size_t i = 0; i < t.size(); ++i)
    if (!std::isfinite(t[i]) || (i && (t[i] <= t[i - 1] || !std::isfinite(t[i] - t[i - 1]))))
      throw std::invalid_argument("Time map must be finite and strictly increasing");
}
double interp(const std::vector<double> &a, const std::vector<double> &b, double t) {
  if (!std::isfinite(t) || t < a.front() || t > a.back())
    throw std::out_of_range("Time outside mapping range");
  auto it = std::upper_bound(a.begin(), a.end(), t);
  if (it == a.end())
    return b.back();
  size_t k = it - a.begin();
  double u = (t - a[k - 1]) / (a[k] - a[k - 1]);
  return (1 - u) * b[k - 1] + u * b[k];
}
void range_check(double a, double b, const TimeMap &map) {
  validate(map);
  const auto &times = map.source_times;
  if ((times.front() < a && detail::snap_map_endpoint(a, times) != times.front()) ||
      (times.back() > b && detail::snap_map_endpoint(b, times) != times.back()))
    throw std::invalid_argument("Time map exceeds source timeline");
}
bool remap_interval(double &a, double &b, const TimeMap &map) {
  a = detail::snap_map_endpoint(a, map.source_times);
  b = detail::snap_map_endpoint(b, map.source_times);
  if (b < map.source_times.front() || a > map.source_times.back())
    return false;
  a = interp(map.source_times, map.output_times, std::max(a, map.source_times.front()));
  b = interp(map.source_times, map.output_times, std::min(b, map.source_times.back()));
  return true;
}
} // namespace
void validate(const TimeMap &m) {
  if (m.source_times.size() != m.output_times.size())
    throw std::invalid_argument("Mismatched time-map knots");
  increasing(m.source_times);
  increasing(m.output_times);
}
double source_time(const TimeMap &m, double t) {
  validate(m);
  return interp(m.output_times, m.source_times, t);
}
double output_time(const TimeMap &m, double t) {
  validate(m);
  return interp(m.source_times, m.output_times, t);
}
std::vector<Event> remap_events(const std::vector<Event> &events, const TimeMap &map) {
  validate(map);
  std::vector<Event> out;
  for (auto e : events) {
    if (e.name.empty() || !std::isfinite(e.begin) || !std::isfinite(e.end) || e.begin > e.end)
      throw std::invalid_argument("Invalid event");
    if (remap_interval(e.begin, e.end, map))
      out.push_back(e);
  }
  return out;
}
TimeMap align_events(const std::vector<Event> &src, double sa, double sb,
                     const std::vector<Event> &ref, double ra, double rb,
                     const std::vector<std::string> &names) {
  TimeMap out{{ra, rb}, {sa, sb}};
  validate(out);
  auto find = [](const std::vector<Event> &ev, const std::string &name, double a, double b) {
    size_t count = 0;
    double t = 0;
    for (const auto &e : ev)
      if (e.name == name) {
        ++count;
        t = e.begin;
      }
    if (count != 1 || !std::isfinite(t) || t < a || t > b)
      throw std::invalid_argument("Synchronization marker missing, ambiguous, or out of range");
    return t;
  };
  std::vector<std::pair<double, double>> knots{{ra, sa}, {rb, sb}};
  std::set<std::string> seen;
  for (const auto &name : names) {
    if (name.empty() || !seen.insert(name).second)
      throw std::invalid_argument("Duplicate/empty synchronization name");
    knots.emplace_back(find(ref, name, ra, rb), find(src, name, sa, sb));
  }
  std::sort(knots.begin(), knots.end());
  knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
  out = {};
  for (auto p : knots) {
    out.output_times.push_back(p.first);
    out.source_times.push_back(p.second);
  }
  validate(out);
  return out;
}
void validate(const PlaybackTimeMap &m) {
  increasing(m.output_times);
  if (m.output_times.size() != m.source_times.size())
    throw std::invalid_argument("Mismatched playback knots");
  for (std::size_t i = 0; i < m.source_times.size(); ++i)
    if (!std::isfinite(m.source_times[i]) ||
        (i && !std::isfinite(m.source_times[i] - m.source_times[i - 1])))
      throw std::invalid_argument("Invalid playback source time");
}
namespace {
void playback_range(double lo, double hi, const PlaybackTimeMap &map) {
  validate(map);
  for (auto t : map.source_times)
    if (t < lo || t > hi)
      throw std::invalid_argument("Playback map exceeds the source timeline");
}
template <class T> std::vector<T> revisit(const std::vector<T> &source, const PlaybackTimeMap &m) {
  std::vector<T> out;
  for (const auto &item : source) {
    if (!std::isfinite(item.begin) || !std::isfinite(item.end) || item.end < item.begin)
      throw std::invalid_argument("Invalid source interval");
    const auto first = out.size();
    for (std::size_t i = 1; i < m.output_times.size(); ++i) {
      const double a = m.source_times[i - 1], b = m.source_times[i], x = m.output_times[i - 1],
                   y = m.output_times[i];
      const double lo = std::max(item.begin, std::min(a, b)),
                   hi = std::min(item.end, std::max(a, b));
      if (hi < lo)
        continue;
      auto t = [&](double v) {
        return v == a ? x : v == b ? y : std::clamp(x + (y - x) * ((v - a) / (b - a)), x, y);
      };
      const double start = a == b ? x : t(a < b ? lo : hi), end = a == b ? y : t(a < b ? hi : lo);
      if (out.size() > first && out.back().end == start)
        out.back().end = end;
      else {
        auto next = item;
        next.begin = start;
        next.end = end;
        out.push_back(std::move(next));
      }
    }
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const auto &a, const auto &b) { return a.begin < b.begin; });
  return out;
}
template <class S, class Map>
SampledMotionT<S> bake_time_map(const SampledMotionT<S> &m, const Map &map, double fps,
                                SamplingEndpoint endpoint, std::vector<Event> events) {
  const auto grid =
      detail::sampling_grid(map.output_times.front(), map.output_times.back(), fps, endpoint);
  const detail::SamplingGrid source_grid{m.start, m.interval};
  const double end = map.output_times.back();
  const double count = grid.frames_through(end);
  if (!std::isfinite(count) || count < 1 || count > double(m.local.max_size() / m.skeleton->size()))
    throw std::length_error("Warp output exceeds storage");
  SampledMotionT<S> out;
  out.skeleton = m.skeleton;
  out.name = m.name;
  out.start = map.output_times.front();
  out.interval = grid.interval;
  out.local.reserve(size_t(count) * m.skeleton->size());
  for (const auto &v : m.morph_weights)
    out.morph_weights[v.first].resize(Eigen::Index(count), v.second.cols());
  PoseT<S> p;
  for (size_t f = 0; f < size_t(count); ++f) {
    const bool at_end = grid.matches(end, f);
    const double t = at_end ? end : std::min(end, grid.time(f));
    const double source = interp(map.output_times, map.source_times, t);
    sample(m, at_end && source_grid.matches(source, m.frames() - 1) ? m.end() : source, p);
    out.local.insert(out.local.end(), p.local.begin(), p.local.end());
    for (const auto &v : p.morph_weights)
      for (size_t j = 0; j < v.second.size(); ++j)
        out.morph_weights[v.first](f, j) = v.second[j];
  }
  out.events = std::move(events);
  if (out.start == m.start && out.interval == m.interval && out.frames() == m.frames() &&
      map.source_times == map.output_times) {
    out.events = m.events;
    out.split_events = m.split_events;
  }
  detail::crop_events_to_grid(out);
  validate(out);
  return out;
}
} // namespace
std::vector<Event> playback_events(const std::vector<Event> &events, const PlaybackTimeMap &map) {
  validate(map);
  for (const auto &e : events)
    if (e.name.empty())
      throw std::invalid_argument("Empty event name");
  return revisit(events, map);
}
template <class S>
SampledMotionT<S> time_warp(const SampledMotionT<S> &m, const TimeMap &map, double fps) {
  validate(m);
  range_check(m.start, m.end(), map);
  return bake_time_map(m, map, fps, SamplingEndpoint::KeepRate, remap_events(m.events, map));
}
template <class S>
SampledMotionT<S> playback_warp(const SampledMotionT<S> &m, const PlaybackTimeMap &map, double fps,
                                SamplingEndpoint endpoint) {
  validate(m);
  playback_range(m.start, m.end(), map);
  return bake_time_map(m, map, fps, endpoint, playback_events(m.events, map));
}
template <class S>
ContactTrackT<S> playback_warp(const ContactTrackT<S> &c, const PlaybackTimeMap &map) {
  validate(c);
  playback_range(c.start, c.end, map);
  auto out = c;
  out.start = map.output_times.front();
  out.end = map.output_times.back();
  detail::set_contact_windows(out, revisit(contact_windows(c), map));
  out.contacts = revisit(c.contacts, map);
  if (out.detection)
    out.detection_valid = false;
  validate(out);
  return out;
}
template <class S>
ConstraintSetT<S> playback_warp(const ConstraintSetT<S> &c, const PlaybackTimeMap &map) {
  validate(c);
  playback_range(c.start, c.end, map);
  auto out = c;
  out.start = map.output_times.front();
  out.end = map.output_times.back();
  out.targets = revisit(c.targets, map);
  validate(out);
  return out;
}
template <class S> ContactTrackT<S> time_warp(const ContactTrackT<S> &c, const TimeMap &map) {
  validate(c);
  range_check(c.start, c.end, map);
  auto out = c;
  out.start = map.output_times.front();
  out.end = map.output_times.back();
  if (out.detection)
    out.detection_valid = false;
  std::vector<ContactWindow> windows;
  for (auto w : contact_windows(c))
    if (remap_interval(w.begin, w.end, map))
      windows.push_back(w);
  detail::set_contact_windows(out, std::move(windows));
  out.contacts.clear();
  for (auto e : c.contacts)
    if (remap_interval(e.begin, e.end, map))
      out.contacts.push_back(e);
  validate(out);
  return out;
}
template <class S> ConstraintSetT<S> time_warp(const ConstraintSetT<S> &c, const TimeMap &map) {
  validate(c);
  range_check(c.start, c.end, map);
  auto out = c;
  out.start = map.output_times.front();
  out.end = map.output_times.back();
  out.targets.clear();
  for (auto e : c.targets)
    if (remap_interval(e.begin, e.end, map))
      out.targets.push_back(e);
  validate(out);
  return out;
}
template <class S>
DTWResult dynamic_time_warp(const Matrix<S> &a, const Matrix<S> &b, const std::vector<S> &weights,
                            const DTWOptions &o, const FeatureDistance<S> &distance) {
  if (a.rows() < 1 || b.rows() < 1 || a.cols() < 1 || a.cols() != b.cols() || !a.allFinite() ||
      !b.allFinite() || o.band < -1 || !std::isfinite(o.step_penalty) || o.step_penalty < 0 ||
      (!weights.empty() && weights.size() != size_t(a.cols())) || (distance && !weights.empty()))
    throw std::invalid_argument("Invalid DTW inputs");
  for (S w : weights)
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("Invalid feature weight");
  size_t n = a.rows(), m = b.rows();
  if (n > o.max_cells / m)
    throw std::length_error("DTW exceeds configured cell budget");
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> costs(n * m, inf);
  std::vector<unsigned char> prev(n * m, 3);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j) {
      if (o.band >= 0 && std::abs(double(i) - double(j)) > o.band)
        continue;
      double d = 0;
      if (distance)
        d = distance({a.row(i).data(), size_t(a.cols())}, {b.row(j).data(), size_t(b.cols())});
      else
        for (Eigen::Index k = 0; k < a.cols(); ++k) {
          double x = double(a(i, k)) - double(b(j, k));
          d += (weights.empty() ? 1 : double(weights[k])) * x * x;
        }
      if (!std::isfinite(d) || d < 0)
        throw std::invalid_argument("DTW distance must be finite and nonnegative");
      size_t k = i * m + j;
      if (!i && !j) {
        costs[k] = d;
        continue;
      }
      double best = inf;
      unsigned char step = 3;
      if (i && j) {
        best = costs[(i - 1) * m + j - 1];
        step = 0;
      }
      if (i && costs[(i - 1) * m + j] + o.step_penalty < best) {
        best = costs[(i - 1) * m + j] + o.step_penalty;
        step = 1;
      }
      if (j && costs[i * m + j - 1] + o.step_penalty < best) {
        best = costs[i * m + j - 1] + o.step_penalty;
        step = 2;
      }
      if (std::isfinite(best)) {
        costs[k] = best + d;
        if (!std::isfinite(costs[k]))
          throw std::overflow_error("DTW accumulated cost overflow");
        prev[k] = step;
      }
    }
  DTWResult out;
  out.cost = costs.back();
  out.reachable = std::isfinite(out.cost);
  if (!out.reachable)
    return out;
  size_t i = n - 1, j = m - 1;
  for (;;) {
    out.path.emplace_back(i, j);
    if (!i && !j)
      break;
    auto step = prev[i * m + j];
    if (step == 0) {
      --i;
      --j;
    } else if (step == 1)
      --i;
    else if (step == 2)
      --j;
    else
      throw std::logic_error("Broken DTW predecessor");
  }
  std::reverse(out.path.begin(), out.path.end());
  return out;
}
PlaybackTimeMap playback_time_map(const DTWResult &r, double sa, double si, size_t sn, double ra,
                                  double ri, size_t rn) {
  if (!r.reachable || r.path.empty() || sn < 2 || rn < 2 || !std::isfinite(si) ||
      !std::isfinite(ri) || si <= 0 || ri <= 0 ||
      r.path.front() != std::make_pair(size_t(0), size_t(0)) ||
      r.path.back() != std::make_pair(sn - 1, rn - 1))
    throw std::invalid_argument("Invalid DTW path/timelines");
  std::vector<double> sum(rn, 0);
  std::vector<size_t> count(rn, 0);
  for (size_t k = 0; k < r.path.size(); ++k) {
    auto p = r.path[k];
    if (p.first >= sn || p.second >= rn)
      throw std::invalid_argument("DTW path outside timeline");
    if (k) {
      auto q = r.path[k - 1];
      if (p.first < q.first || p.second < q.second || p.first - q.first > 1 ||
          p.second - q.second > 1 || p == q)
        throw std::invalid_argument("Invalid DTW path step");
    }
    sum[p.second] += double(p.first);
    ++count[p.second];
  }
  PlaybackTimeMap out{{ra}, {sa}};
  for (size_t j = 1; j + 1 < rn; ++j) {
    if (!count[j])
      throw std::invalid_argument("Incomplete DTW path");
    double t = sa + si * sum[j] / count[j];
    {
      out.output_times.push_back(ra + ri * j);
      out.source_times.push_back(t);
    }
  }
  out.output_times.push_back(ra + ri * (rn - 1));
  out.source_times.push_back(sa + si * (sn - 1));
  validate(out);
  return out;
}
TimeMap time_map(const DTWResult &r, double sa, double si, std::size_t sn, double ra, double ri,
                 std::size_t rn) {
  const auto path = playback_time_map(r, sa, si, sn, ra, ri, rn);
  TimeMap result{{ra}, {sa}};
  for (std::size_t j = 1; j + 1 < path.source_times.size(); ++j) {
    if (path.source_times[j] > result.source_times.back() &&
        path.source_times[j] < path.source_times.back()) {
      result.output_times.push_back(path.output_times[j]);
      result.source_times.push_back(path.source_times[j]);
    }
  }
  result.output_times.push_back(path.output_times.back());
  result.source_times.push_back(path.source_times.back());
  validate(result);
  return result;
}
#define I(S)                                                                                       \
  template SampledMotionT<S> playback_warp(const SampledMotionT<S> &, const PlaybackTimeMap &,     \
                                           double, SamplingEndpoint);                              \
  template ContactTrackT<S> playback_warp(const ContactTrackT<S> &, const PlaybackTimeMap &);      \
  template ConstraintSetT<S> playback_warp(const ConstraintSetT<S> &, const PlaybackTimeMap &);    \
  template SampledMotionT<S> time_warp(const SampledMotionT<S> &, const TimeMap &, double);        \
  template ContactTrackT<S> time_warp(const ContactTrackT<S> &, const TimeMap &);                  \
  template ConstraintSetT<S> time_warp(const ConstraintSetT<S> &, const TimeMap &);                \
  template DTWResult dynamic_time_warp(const Matrix<S> &, const Matrix<S> &,                       \
                                       const std::vector<S> &, const DTWOptions &,                 \
                                       const FeatureDistance<S> &);
I(float) I(double)
#undef I
} // namespace anima
