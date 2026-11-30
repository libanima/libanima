// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "features.h"
#include "processing.h"
#include <algorithm>
#include <tuple>

namespace anima {
/// Crop contacts on the motion clock, retaining point contacts at either endpoint.
template <class S>
ContactTrackT<S> crop_contacts(const ContactTrackT<S> &track, double begin, double end) {
  validate(track);
  if (!std::isfinite(begin) || !std::isfinite(end) || end < begin)
    throw std::invalid_argument("Invalid contact crop interval");
  auto result = track;
  result.start = std::clamp(track.start, begin, end);
  result.end = std::clamp(track.end, begin, end);
  if (result.detection && (begin > track.start || end < track.end))
    result.detection_valid = false;
  std::vector<ContactWindow> windows;
  for (auto w : contact_windows(track)) {
    w.begin = std::max(w.begin, begin);
    w.end = std::min(w.end, end);
    if (w.begin <= w.end)
      windows.push_back(w);
  }
  if (!windows.empty()) {
    result.start = windows.front().begin;
    result.end = windows.back().end;
  }
  detail::set_contact_windows(result, std::move(windows));
  result.contacts.clear();
  for (auto c : track.contacts) {
    c.begin = std::max(c.begin, begin);
    c.end = std::min(c.end, end);
    if (c.begin <= c.end)
      result.contacts.push_back(std::move(c));
  }
  validate(result);
  return result;
}
namespace detail {
template <class S>
void intersect_asset_contacts(std::optional<ContactTrackT<S>> &contacts, double begin, double end) {
  if (contacts) {
    contacts = crop_contacts(*contacts, begin, end);
    if (contacts->observation_windows && contacts->observation_windows->empty())
      contacts.reset();
  }
}
} // namespace detail
template <class S>
MotionAssetT<S> crop(MotionAssetT<S> asset, std::size_t first, std::size_t last) {
  asset.motion = crop(asset.motion, first, last);
  detail::intersect_asset_contacts(asset.contacts, asset.motion.start, asset.motion.end());
  return asset;
}
/// Resample poses and intersect any observation coverage with the resulting frame times.
template <class S> MotionAssetT<S> resample(MotionAssetT<S> asset, double fps) {
  asset.motion = resample(asset.motion, fps);
  detail::intersect_asset_contacts(asset.contacts, asset.motion.start, asset.motion.end());
  if (asset.contacts && asset.contacts->detection)
    asset.contacts->detection_valid = false;
  return asset;
}
template <class S> MotionAssetT<S> retime(MotionAssetT<S> asset, double speed) {
  if (asset.contacts)
    asset.contacts = retime(*asset.contacts, speed, asset.motion.start);
  asset.motion = retime(asset.motion, speed);
  return asset;
}
template <class S>
void reverse_contacts(std::optional<ContactTrackT<S>> &contacts, double begin, double end) {
  const auto reflect = [&](double t) { return begin + (end - t); };
  if (contacts) {
    auto &track = *contacts;
    validate(track);
    std::tie(track.start, track.end) = std::make_pair(reflect(track.end), reflect(track.start));
    if (track.observation_windows) {
      for (auto &w : *track.observation_windows)
        std::tie(w.begin, w.end) = std::make_pair(reflect(w.end), reflect(w.begin));
      std::reverse(track.observation_windows->begin(), track.observation_windows->end());
    }
    for (auto &c : track.contacts)
      std::tie(c.begin, c.end) = std::make_pair(reflect(c.end), reflect(c.begin));
    std::reverse(track.contacts.begin(), track.contacts.end());
    if (track.detection && begin < end)
      track.detection_valid = false;
    validate(track);
  }
}
template <class S> MotionAssetT<S> reverse(MotionAssetT<S> asset) {
  reverse_contacts(asset.contacts, asset.motion.start, asset.motion.end());
  asset.motion = reverse(asset.motion);
  return asset;
}
namespace detail {
template <class S>
void repeat_contacts(std::optional<ContactTrackT<S>> &contacts, std::size_t count, double period) {
  if (contacts && count > 1) {
    auto &track = *contacts;
    validate(track);
    const auto original = track.contacts;
    if (original.size() > track.contacts.max_size() / count)
      throw std::length_error("Too many repeated contacts");
    track.contacts.reserve(original.size() * count);
    const auto source_windows = contact_windows(track);
    std::vector<ContactWindow> windows;
    if (source_windows.size() > windows.max_size() / count)
      throw std::length_error("Too many repeated contact windows");
    windows.reserve(source_windows.size() * count);
    for (std::size_t k = 0; k < count; ++k)
      for (const auto &w : source_windows)
        windows.push_back({w.begin + k * period, w.end + k * period});
    track.end += (count - 1) * period;
    detail::set_contact_windows(track, std::move(windows));
    for (std::size_t k = 1; k < count; ++k)
      for (auto c : original) {
        c.begin += k * period;
        c.end += k * period;
        track.contacts.push_back(std::move(c));
      }
    if (track.detection)
      track.detection_valid = false;
    validate(track);
  }
}
} // namespace detail
/// Reset the root each cycle, matching repeat(motion,count) and its sample period.
template <class S> MotionAssetT<S> repeat(MotionAssetT<S> asset, std::size_t count) {
  const double period = asset.motion.frames() * asset.motion.interval;
  asset.motion = repeat(asset.motion, count);
  detail::repeat_contacts(asset.contacts, count, period);
  return asset;
}
template <class S>
void warp_contacts(std::optional<ContactTrackT<S>> &contacts, const TimeMap &map, double begin,
                   double end) {
  if (contacts) {
    auto &track = *contacts;
    validate(track);
    const bool preserve =
        track.detection_valid && (!track.detection || map.source_times == map.output_times);
    // Pad only the mapping domain. Preserve the smaller set of source observations.
    track.observation_windows = contact_windows(track);
    track.start = std::min(track.start, map.source_times.front());
    track.end = std::max(track.end, map.source_times.back());
    track = time_warp(track, map);
    track.detection_valid = preserve;
    detail::intersect_asset_contacts(contacts, begin, end);
  }
}
template <class S>
MotionAssetT<S> time_warp(MotionAssetT<S> asset, const TimeMap &map, double fps) {
  auto motion = time_warp(asset.motion, map, fps);
  warp_contacts(asset.contacts, map, motion.start, motion.end());
  asset.motion = std::move(motion);
  return asset;
}
} // namespace anima
