// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "curves.h"
namespace anima {
template <class S> struct PropertyTracksT {
  double start = 0, end = 0;
  std::map<std::string, CurveT<S>> tracks; // Scalar or vector, interpreted by the application.
};
template <class S> void validate(const PropertyTracksT<S> &tracks);
/// Wrap once on the shared timeline, then clamp each named curve to its own keys.
template <class S>
std::map<std::string, std::vector<S>> sample_properties(const PropertyTracksT<S> &tracks,
                                                        double time,
                                                        Boundary boundary = Boundary::Clamp);
struct ThresholdCrossing {
  double time = 0;
  bool rising = true; // Predicate value >= threshold becomes true.
  bool touch = false; // Isolated contact with the threshold.
};
/// Find transitions of value >= threshold for one component. STEP uses key jumps;
/// linear/cubic curves solve segment roots, including multiple crossings between
/// keys. Cubic roots use derivative intervals and bounded bisection. Isolated
/// tangencies do not dispatch; entering/leaving a threshold plateau does.
/// Outside the key range the curve is clamped. Loop-seam transitions are not
/// invented: add those explicitly if the application's property jumps at wrap.
template <class S>
std::vector<ThresholdCrossing> threshold_crossings(const CurveT<S> &curve, S threshold,
                                                   std::size_t component = 0);
struct ThresholdOptions {
  bool report_touches = false, include_loop_seam = false;
};
template <class S>
std::vector<ThresholdCrossing> threshold_crossings(const CurveT<S> &curve, S threshold,
                                                   std::size_t component,
                                                   const ThresholdOptions &options);
/// Convert crossings to point events for the existing forward/reverse/loop player.
/// Event names are supplied by the application; an empty name omits that direction.
std::vector<Event> crossing_events(const std::vector<ThresholdCrossing> &crossings,
                                   const std::string &rising_name, const std::string &falling_name);
std::vector<Event> crossing_events(const std::vector<ThresholdCrossing> &crossings,
                                   const std::string &rising_name, const std::string &falling_name,
                                   const std::string &touch_name);
using PropertyTracks = PropertyTracksT<double>;
} // namespace anima
