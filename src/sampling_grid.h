// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <algorithm>
#include <anima/motion.h>
#include <cmath>
#include <limits>

namespace anima::detail {
inline double roundoff_tolerance(double span) {
  return 4 * std::numeric_limits<double>::epsilon() * std::abs(span);
}

inline double snap_map_endpoint(double t, const std::vector<double> &times) {
  const double first = times.front(), last = times.back();
  const double tolerance = roundoff_tolerance(last - first);
  auto matches = [&](double edge, double gap) {
    const double distance = std::abs(t - edge);
    // A short subrange can still inherit one rounding step from its time origin.
    // The adjacent knot keeps its own time even when it is that close to the edge.
    return distance <= gap / 2 && (distance <= tolerance || std::nextafter(t, edge) == edge);
  };
  if (matches(first, times[1] - first))
    return first;
  if (matches(last, last - times[times.size() - 2]))
    return last;
  return t;
}
struct SamplingGrid {
  double start, interval;

  double time(double frame) const { return std::fma(frame, interval, start); }

  bool matches(double t, double frame) const {
    // Equivalent rates can round to opposite sides of a key. Compare in frame
    // units so a large time origin does not widen the tolerance.
    return t == time(frame) || std::abs((t - start) / interval - frame) <= roundoff_tolerance(frame);
  }

  double frames_through(double end) const {
    const double x = (end - start) / interval, nearest = std::round(x);
    return (matches(end, nearest) ? nearest : std::floor(x)) + 1;
  }
};

inline SamplingGrid sampling_grid(double start, double end, double fps, SamplingEndpoint endpoint) {
  if (!std::isfinite(fps) || fps <= 0 || !std::isfinite(1 / fps))
    throw std::invalid_argument("Sample rate must be finite and positive");
  SamplingGrid grid{start, 1 / fps};
  if (endpoint == SamplingEndpoint::KeepRate || end == start)
    return grid;
  if (endpoint != SamplingEndpoint::IncludeEnd)
    throw std::invalid_argument("Unknown sampling endpoint policy");
  const double spans = (end - start) / grid.interval;
  const double nearest = std::round(spans);
  const double count = nearest >= 1 && grid.matches(end, nearest) ? nearest : std::ceil(spans);
  if (!std::isfinite(count) || count < 1)
    throw std::length_error("Requested sample count is not representable");
  grid.interval = (end - start) / count;
  return grid;
}
inline std::size_t clip_frame_count(SamplingGrid grid, double end, std::size_t joints,
                                    std::size_t max_transforms = 100000000) {
  const double count = grid.frames_through(end);
  if (!joints || !std::isfinite(count) || count < 1 ||
      count >= std::ldexp(1.0, std::numeric_limits<std::size_t>::digits) ||
      static_cast<std::size_t>(count) > max_transforms / joints)
    throw std::length_error("Decoded motion transform budget exceeded");
  return static_cast<std::size_t>(count);
}

inline double period_tolerance(double a, double b) {
  return std::min(1e-9, 1e-6 * std::min(a, b));
}

template <class S>
bool aligned_sample_grids(const SampledMotionT<S> &a, const SampledMotionT<S> &b) {
  // Accommodate rounded frame periods, keeping the allowance small even at very high rates.
  const auto tolerance = period_tolerance(a.interval, b.interval);
  return a.frames() == b.frames() && std::abs(a.start - b.start) <= tolerance &&
         std::abs(a.interval - b.interval) <= tolerance;
}

inline void append_grid_events(std::vector<Event> &out, const std::vector<Event> &events,
                               SamplingGrid from, double from_end, SamplingGrid to, double to_end) {
  if (from.start == to.start && from.interval == to.interval && from_end == to_end) {
    out.insert(out.end(), events.begin(), events.end());
    return;
  }
  auto map_time = [&](double t) {
    if (t <= from.start)
      return to.start;
    if (t >= from_end)
      return to_end;
    const double mapped = from.interval == to.interval
                              ? (from.start == to.start ? t : to.start + (t - from.start))
                              : to.time((t - from.start) / from.interval);
    return std::clamp(mapped, to.start, to_end);
  };
  for (const auto &event : events)
    out.push_back({event.name, map_time(event.begin), map_time(event.end)});
}

template <class S>
void append_aligned_events(SampledMotionT<S> &out, const SampledMotionT<S> &from) {
  append_grid_events(out.events, from.events, {from.start, from.interval}, from.end(),
                     {out.start, out.interval}, out.end());
}

inline bool clip_event(Event &event, SamplingGrid grid, std::size_t frames, double end) {
  const double last = static_cast<double>(frames - 1);
  if (grid.matches(event.begin, last))
    event.begin = end;
  if (grid.matches(event.end, last))
    event.end = end;
  if (event.end < grid.start || event.begin > end)
    return false;
  event.begin = std::max(event.begin, grid.start);
  event.end = std::min(event.end, end);
  return true;
}

template <class S> void crop_events_to_grid(SampledMotionT<S> &motion) {
  auto &events = motion.events;
  const auto frames = motion.frames();
  const auto end = motion.end();
  auto kept = events.begin();
  for (auto it = events.begin(); it != events.end(); ++it)
    if (clip_event(*it, {motion.start, motion.interval}, frames, end)) {
      if (kept != it)
        *kept = std::move(*it);
      ++kept;
    }
  events.erase(kept, events.end());
}
} // namespace anima::detail
