// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "sampling_grid.h"
#include <anima/motion.h>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <tuple>

namespace anima::detail {
struct EventPart;
struct SplitEventSource {
  std::vector<Event> events;
  std::size_t frames;
  double start, interval;
  std::shared_ptr<const SplitEventRange> parent;
  std::array<std::uint32_t, 4> id;
  std::vector<EventPart> parts{};
};
struct SplitEventRange {
  std::shared_ptr<const SplitEventSource> source;
  std::size_t first, frames;
  double start;
};
using EventRange = std::shared_ptr<const SplitEventRange>;

// Determine membership on the original sample grid. Computing the last time from
// a cut's new origin can differ by one ULP when cuts are joined in another order.
inline bool project_cut_event(Event &event, const SplitEventRange &r) {
  const auto &s = *r.source;
  const double begin = s.start + r.first * s.interval;
  const double end = s.start + (r.first + r.frames - 1) * s.interval;
  if (!clip_event(event, {begin, s.interval}, r.frames, end))
    return false;
  const double local_end = r.start + (r.frames - 1) * s.interval;
  auto local_time = [&](double t) {
    if (t == begin)
      return r.start;
    return t == end ? local_end : std::clamp(t, r.start, local_end);
  };
  event.begin = local_time(event.begin);
  event.end = local_time(event.end);
  return true;
}

template <class S> EventRange current_range(const SampledMotionT<S> &motion) {
  const auto &r = motion.split_events;
  if (r && r->frames == motion.frames() && r->start == motion.start &&
      r->source->interval == motion.interval)
    return r;
  return {};
}

inline bool same_event(const Event &a, const Event &b) {
  return a.name == b.name && a.begin == b.begin && a.end == b.end;
}

inline std::array<std::uint32_t, 4> new_split_id() {
  std::random_device random;
  std::uniform_int_distribution<std::uint32_t> word;
  return {word(random), word(random), word(random), word(random)};
}

inline bool same_source(std::shared_ptr<const SplitEventSource> a,
                        std::shared_ptr<const SplitEventSource> b);

// Reuse the original time domain across nested cuts. If the author has edited the
// markers, snapshot that edit as well, so a new cut can safely pass through it.
template <class S> EventRange range_for_split(const SampledMotionT<S> &motion) {
  auto parent = current_range(motion);
  if (parent) {
    std::size_t i = 0;
    bool matches = true;
    for (auto event : parent->source->events) {
      if (project_cut_event(event, *parent) &&
          (i == motion.events.size() || !same_event(event, motion.events[i++]))) {
        matches = false;
        break;
      }
    }
    if (matches && i == motion.events.size())
      return parent;
  }
  if (motion.events.empty() && !parent)
    return {};
  auto source = std::make_shared<SplitEventSource>(SplitEventSource{
      motion.events, motion.frames(), motion.start, motion.interval, parent, new_split_id()});
  return std::make_shared<SplitEventRange>(
      SplitEventRange{source, 0, motion.frames(), motion.start});
}

template <class S>
void attach_cut(SampledMotionT<S> &part, const SplitEventRange &parent, std::size_t offset) {
  part.split_events = std::make_shared<SplitEventRange>(
      SplitEventRange{parent.source, parent.first + offset, part.frames(), part.start});
  part.events.clear();
  for (auto event : parent.source->events)
    if (project_cut_event(event, *part.split_events))
      part.events.push_back(std::move(event));
}

struct EventPart {
  std::vector<Event> events;
  EventRange range;
  double start, interval;
  std::size_t frames;
  std::size_t offset = 0; // Frame in the containing motion, also for overlapping tracks.
  bool reversed = false, chronological = false;
  // Visible endpoints as published on the containing clock, before sorting.
  // Their exact values distinguish later manual edits from rounded clock conversions.
  std::vector<std::array<double, 2>> published{};
  void remember_projection(const std::vector<Event> &out, std::size_t first) {
    published.clear();
    published.reserve(out.size() - first);
    for (; first < out.size(); ++first)
      published.push_back({out[first].begin, out[first].end});
  }
  double end() const { return start + (frames - 1) * interval; }
  bool project(Event &event) const { return project_cut_event(event, *range); }
  bool adjacent_to(const EventPart &next) const {
    return range && next.range && range->first + frames == next.range->first &&
           same_source(range->source, next.range->source);
  }
};

inline bool same_source(std::shared_ptr<const SplitEventSource> a,
                        std::shared_ptr<const SplitEventSource> b) {
  while (a != b) {
    if (a->id != b->id || a->frames != b->frames || a->start != b->start ||
        a->interval != b->interval || a->parts.size() != b->parts.size() ||
        !std::equal(a->events.begin(), a->events.end(), b->events.begin(), b->events.end(),
                    same_event))
      return false;
    for (std::size_t i = 0; i < a->parts.size(); ++i) {
      const auto &x = a->parts[i], &y = b->parts[i];
      if (x.frames != y.frames || x.start != y.start || x.interval != y.interval ||
          x.offset != y.offset || x.reversed != y.reversed || x.chronological != y.chronological ||
          x.published != y.published ||
          !std::equal(x.events.begin(), x.events.end(), y.events.begin(), y.events.end(),
                      same_event) ||
          bool(x.range) != bool(y.range) ||
          (x.range &&
           (x.range->first != y.range->first || !same_source(x.range->source, y.range->source))))
        return false;
    }
    if (!a->parent || !b->parent)
      return !a->parent && !b->parent;
    if (a->parent->first != b->parent->first || a->parent->frames != b->parent->frames ||
        a->parent->start != b->parent->start)
      return false;
    a = a->parent->source;
    b = b->parent->source;
  }
  return true;
}

// Count equal markers separately. Restore a crossing interval only if its visible
// fragments survive editing. A marker wholly between samples has no visible fragment.
using EventKey = std::tuple<std::string, double, double>;
inline EventKey event_key(const Event &e) {
  return {e.name, e.begin, e.end};
}
class EventCounts {
public:
  explicit EventCounts(const std::vector<Event> &events) {
    for (const auto &event : events)
      ++counts_[event_key(event)];
  }
  bool has(const Event &event) const {
    const auto it = counts_.find(event_key(event));
    return it != counts_.end() && it->second;
  }
  void take(const Event &event) { --counts_.at(event_key(event)); }
  void append_remaining(std::vector<Event> &out, const std::vector<Event> &events) {
    for (const auto &event : events)
      if (has(event)) {
        out.push_back(event);
        take(event);
      }
  }

private:
  std::map<EventKey, std::size_t> counts_;
};

inline EventPart join_event_parts(const EventPart &left, const EventPart &right) {
  const auto &source = left.range->source;
  EventPart joined{{}, {}, left.start, left.interval, left.frames + right.frames};
  const bool original = left.range->first == 0 && joined.frames == source->frames;
  joined.range = original && source->parts.empty()
                     ? source->parent
                     : std::make_shared<SplitEventRange>(
                           SplitEventRange{source, left.range->first, joined.frames, joined.start});
  EventCounts l(left.events), r(right.events);
  for (const auto &event : source->events) {
    Event restored = event, a = event, b = event;
    if (!original && !joined.project(restored))
      continue;
    const bool in_left = left.project(a), in_right = right.project(b);
    if ((in_left && !l.has(a)) || (in_right && !r.has(b)))
      continue;
    if (in_left)
      l.take(a);
    if (in_right)
      r.take(b);
    joined.events.push_back(std::move(restored));
  }
  l.append_remaining(joined.events, left.events);
  r.append_remaining(joined.events, right.events);
  return joined;
}

inline bool earlier_event(const Event &a, const Event &b) {
  return a.begin < b.begin;
}

inline void project_events(std::vector<Event> &out, const std::vector<Event> &events,
                           SamplingGrid source, double end, SamplingGrid target, double last,
                           bool reversed) {
  if (!reversed) {
    append_grid_events(out, events, source, end, target, last);
    return;
  }
  auto time = [&](double t) {
    if (t <= source.start)
      return last;
    if (t >= end)
      return target.start;
    const double delta = end - t;
    return std::clamp(source.interval == target.interval ? target.start + delta
                                                         : target.time(delta / source.interval),
                      target.start, last);
  };
  for (const auto &event : events)
    out.push_back({event.name, time(event.end), time(event.begin)});
}

inline void project_part(std::vector<Event> &out, const EventPart &p, SamplingGrid grid) {
  project_events(out, p.events, {p.start, p.interval}, p.end(),
                 {grid.start + p.offset * grid.interval, grid.interval},
                 grid.start + (p.offset + p.frames - 1) * grid.interval, p.reversed);
}

template <class S>
EventRange track_history(const SampledMotionT<S> &out, std::vector<EventPart> parts) {
  if (std::none_of(parts.begin(), parts.end(), [](const EventPart &p) { return bool(p.range); }))
    return {};
  if (parts.size() == 1) {
    const auto &p = parts.front();
    if (!p.reversed && !p.chronological && !p.offset && p.frames == out.frames() &&
        p.start == out.start && p.interval == out.interval)
      return p.range;
  }
  auto source = std::make_shared<SplitEventSource>(SplitEventSource{
      out.events, out.frames(), out.start, out.interval, {}, new_split_id(), std::move(parts)});
  return std::make_shared<SplitEventRange>(SplitEventRange{source, 0, out.frames(), out.start});
}

// Each selected track keeps its own source clock and sample placement. Two
// clips can contribute at the same frame without sharing identities or events.
template <class S> struct EventInput {
  const SampledMotionT<S> &motion;
  std::size_t offset = 0;
  bool reversed = false;
};
template <class S>
void set_event_tracks(SampledMotionT<S> &out, const std::vector<EventInput<S>> &inputs,
                      bool chronological = false) {
  const bool tracked = std::any_of(inputs.begin(), inputs.end(), [](const EventInput<S> &input) {
    return bool(current_range(input.motion));
  });
  std::vector<EventPart> parts;
  out.events.clear();
  for (const auto &input : inputs) {
    const auto &m = input.motion;
    const auto first_event = out.events.size();
    const auto last = input.offset + m.frames() - 1;
    const double start = input.offset ? out.start + input.offset * out.interval : out.start;
    const double end = last == out.frames() - 1 ? out.end() : out.start + last * out.interval;
    project_events(out.events, m.events, {m.start, m.interval}, m.end(), {start, out.interval}, end,
                   input.reversed);
    if (tracked) {
      parts.push_back({m.events, current_range(m), m.start, m.interval, m.frames(), input.offset,
                       input.reversed, chronological});
      parts.back().remember_projection(out.events, first_event);
    }
  }
  if (chronological)
    std::stable_sort(out.events.begin(), out.events.end(), earlier_event);
  out.split_events = track_history(out, std::move(parts));
}
template <class S>
void select_event_tracks(SampledMotionT<S> &out, const SampledMotionT<S> &a,
                         const SampledMotionT<S> &b, EventPolicy policy, bool chronological,
                         std::size_t donor_offset = 0) {
  switch (policy) {
  case EventPolicy::First:
    return set_event_tracks<S>(out, {{a}}, chronological);
  case EventPolicy::Second:
    return set_event_tracks<S>(out, {{b, donor_offset}}, chronological);
  case EventPolicy::Merge:
    return set_event_tracks<S>(out, {{a}, {b, donor_offset}}, chronological);
  case EventPolicy::Drop:
    return set_event_tracks<S>(out, {});
  default:
    throw std::invalid_argument("Unknown event policy");
  }
}

// Distinct tracks may overlap. Match only contiguous ranges of the same
// source, in their playback direction. Independent events keep their multiplicity.
class JoinedEvents {
public:
  void append(EventPart part) {
    if (part.range && part.frames == part.range->source->frames &&
        !part.range->source->parts.empty()) {
      expand(part);
      return;
    }
    std::size_t order = pieces_.size();
    while (part.range) {
      auto left_of = [](const EventPart &left, const EventPart &right) {
        return left.reversed == right.reversed &&
               (left.reversed ? right.adjacent_to(left) : left.adjacent_to(right));
      };
      auto neighbor = [&](const auto &index, std::size_t frame, bool before) {
        auto bucket = index.equal_range(frame);
        for (auto it = bucket.first; it != bucket.second; ++it) {
          const auto &p = pieces_[it->second].part;
          if (before ? left_of(p, part) : left_of(part, p))
            return it->second;
        }
        return pieces_.size();
      };
      auto slot = neighbor(ends_, part.offset, true);
      const bool before = slot != pieces_.size();
      if (!before)
        slot = neighbor(starts_, part.offset + part.frames, false);
      if (slot == pieces_.size())
        break;
      auto &entry = pieces_[slot];
      const auto &left = before ? entry.part : part;
      const auto &right = before ? part : entry.part;
      auto joined = left.reversed ? join_event_parts(right, left) : join_event_parts(left, right);
      joined.offset = left.offset;
      joined.reversed = left.reversed;
      joined.chronological = left.chronological || right.chronological;
      if (before)
        order = entry.order;
      remove_index(starts_, entry.part.offset, slot);
      remove_index(ends_, entry.part.offset + entry.part.frames, slot);
      entry.part = {};
      part = std::move(joined);
      if (part.range && part.frames == part.range->source->frames &&
          !part.range->source->parts.empty()) {
        expand(part);
        return;
      }
    }
    if (part.range) {
      starts_.emplace(part.offset, pieces_.size());
      ends_.emplace(part.offset + part.frames, pieces_.size());
    }
    pieces_.push_back({std::move(part), order});
  }

  template <class S> void apply(SampledMotionT<S> &out) {
    std::stable_sort(pieces_.begin(), pieces_.end(), [](const Entry &x, const Entry &y) {
      return std::tie(x.part.offset, x.order) < std::tie(y.part.offset, y.order);
    });
    std::vector<EventPart> retained;
    std::size_t group_begin = 0, group_end = 0;
    bool chronological = false;
    auto sort_group = [&] {
      if (chronological)
        std::stable_sort(out.events.begin() + group_begin, out.events.end(), earlier_event);
    };
    for (auto &entry : pieces_) {
      auto &p = entry.part;
      if (!p.frames)
        continue;
      if (p.offset >= group_end) {
        sort_group();
        group_begin = out.events.size();
        chronological = false;
      }
      group_end = std::max(group_end, p.offset + p.frames);
      chronological |= p.chronological;
      const auto first_event = out.events.size();
      project_part(out.events, p, {out.start, out.interval});
      p.remember_projection(out.events, first_event);
      retained.push_back(std::move(p));
    }
    sort_group();
    // A single full, forward piece is already expressed in this clock.
    // Propagate its authored range without wrapping an otherwise ordinary join.
    out.split_events = track_history(out, std::move(retained));
  }

private:
  struct Entry {
    EventPart part;
    std::size_t order;
  };
  using Index = std::multimap<std::size_t, std::size_t>;
  static void remove_index(Index &index, std::size_t key, std::size_t slot) {
    auto bucket = index.equal_range(key);
    for (auto it = bucket.first; it != bucket.second; ++it)
      if (it->second == slot) {
        index.erase(it);
        return;
      }
  }
  void expand(const EventPart &compound) {
    const auto &recorded = compound.range->source->events;
    const bool edited = !std::equal(recorded.begin(), recorded.end(), compound.events.begin(),
                                    compound.events.end(), same_event);
    std::optional<EventCounts> visible;
    if (edited)
      visible.emplace(compound.events);
    for (auto piece : compound.range->source->parts) {
      if (visible) {
        std::vector<Event> projected;
        if (piece.published.empty())
          project_part(projected, piece,
                       {compound.start, compound.interval}); // Older sampled files.
        else {
          projected.reserve(piece.events.size());
          for (std::size_t i = 0; i < piece.events.size(); ++i)
            projected.push_back(
                {piece.events[i].name, piece.published[i][0], piece.published[i][1]});
        }
        std::size_t kept = 0;
        for (std::size_t i = 0; i < projected.size(); ++i)
          if (visible->has(projected[i])) {
            visible->take(projected[i]);
            if (i != kept)
              piece.events[kept] = std::move(piece.events[i]);
            ++kept;
          }
        piece.events.resize(kept);
      }
      piece.published.clear();
      if (compound.reversed)
        piece.offset = compound.frames - piece.offset - piece.frames;
      piece.offset += compound.offset;
      piece.reversed ^= compound.reversed;
      piece.chronological |= compound.chronological;
      append(std::move(piece));
    }
    if (!visible)
      return;
    EventPart extra{{},
                    {},
                    compound.start,
                    compound.interval,
                    compound.frames,
                    compound.offset,
                    compound.reversed,
                    compound.chronological};
    visible->append_remaining(extra.events, compound.events);
    if (!extra.events.empty())
      append(std::move(extra));
  }
  std::vector<Entry> pieces_;
  Index starts_, ends_;
};
} // namespace anima::detail
