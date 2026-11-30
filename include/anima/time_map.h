// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "contacts.h"
#include <functional>
namespace anima {
/// Piecewise linear, strictly increasing output-to-source map. No ambiguous
/// holds or reverse segments. Source and output knot arrays have equal size >=2.
struct TimeMap {
  std::vector<double> output_times, source_times;
};
void validate(const TimeMap &map);
double source_time(const TimeMap &map, double output_time);
double output_time(const TimeMap &map, double source_time);
std::vector<Event> remap_events(const std::vector<Event> &events, const TimeMap &map);
/// Matches unique named event beginnings, plus endpoints. Reordered/ambiguous
/// markers are rejected. Output timeline is the reference timeline.
TimeMap align_events(const std::vector<Event> &source, double source_start, double source_end,
                     const std::vector<Event> &reference, double reference_start,
                     double reference_end, const std::vector<std::string> &names);
/// Uniform output grid; an off-grid last instant is omitted. Events are clipped
/// to the realized output range. Source input is not changed.
template <class S>
SampledMotionT<S> time_warp(const SampledMotionT<S> &motion, const TimeMap &map, double fps);
/// Remap and crop intervals. Observed contacts are marked for reclassification.
template <class S> ContactTrackT<S> time_warp(const ContactTrackT<S> &contacts, const TimeMap &map);
template <class S>
ConstraintSetT<S> time_warp(const ConstraintSetT<S> &constraints, const TimeMap &map);
/// A playback map has a strictly increasing output clock. Its source knots may
/// hold or reverse. An annotation follows every visit to its source interval.
struct PlaybackTimeMap {
  std::vector<double> output_times, source_times;
};
void validate(const PlaybackTimeMap &map);
std::vector<Event> playback_events(const std::vector<Event> &events, const PlaybackTimeMap &map);
template <class S>
SampledMotionT<S> playback_warp(const SampledMotionT<S> &motion, const PlaybackTimeMap &map,
                                double fps, SamplingEndpoint endpoint = SamplingEndpoint::KeepRate);
template <class S>
ContactTrackT<S> playback_warp(const ContactTrackT<S> &track, const PlaybackTimeMap &map);
template <class S>
ConstraintSetT<S> playback_warp(const ConstraintSetT<S> &requests, const PlaybackTimeMap &map);
struct DTWOptions {
  int band = -1;
  double step_penalty = 0;
  std::size_t max_cells = 10000000;
};
struct DTWResult {
  std::vector<std::pair<std::size_t, std::size_t>> path;
  double cost = 0;
  bool reachable = false;
};
template <class S> using FeatureDistance = std::function<double(Span<const S>, Span<const S>)>;
/// Rows are frames. Default is sum(weights * squared component differences).
/// Custom distance replaces that metric; weights must then be empty. Ties prefer
/// diagonal, source-only, then reference-only steps. Band is |i-j| <= band.
template <class S>
DTWResult dynamic_time_warp(const Matrix<S> &source, const Matrix<S> &reference,
                            const std::vector<S> &weights = {}, const DTWOptions &options = {},
                            const FeatureDistance<S> &distance = {});
/// Approximate a raw path by a strict map: average source indices per reference
/// frame, retain endpoints, and omit interior plateaus. The original path remains
/// accessible in DTWResult. Both timelines must contain at least two samples.
TimeMap time_map(const DTWResult &result, double source_start, double source_interval,
                 std::size_t source_frames, double reference_start, double reference_interval,
                 std::size_t reference_frames);
/// Preserve repeated source times in the correspondence as playback holds.
PlaybackTimeMap playback_time_map(const DTWResult &result, double source_start,
                                  double source_interval, std::size_t source_frames,
                                  double reference_start, double reference_interval,
                                  std::size_t reference_frames);
} // namespace anima
