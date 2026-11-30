// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/blending.h>
#include <anima/editing.h>
#include <anima/motion_assembly.h>
#include <anima/processing.h>
#include <anima/registration.h>
#include <anima/retarget.h>
#include <anima/splicing.h>
#include <iomanip>
#include <iostream>

using namespace anima;
namespace {
void check(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class S> SampledMotionT<S> motion(std::size_t frames) {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "hand";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>::UnitX();
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  for (std::size_t i = 0; i < frames; ++i) {
    auto pose = rest_pose(m.skeleton);
    pose.local.front().translation.x() = S(i);
    m.local.insert(m.local.end(), pose.local.begin(), pose.local.end());
  }
  return m;
}
bool equal_events(const std::vector<Event> &a, const std::vector<Event> &b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Event &x, const Event &y) {
    return x.name == y.name && x.begin == y.begin && x.end == y.end;
  });
}
template <class S> void check_edits_after_splitting() {
  auto take = motion<S>(8);
  take.interval = 1. / 60;
  take.events = {{"cut", 3.5 / 60, 3.5 / 60}, {"ending", take.end(), take.end()}};
  DTWResult path;
  path.reachable = true;
  path.path = {{0, 0}, {0, 1}, {1, 2}, {2, 3}};
  const auto dtw_hold = playback_time_map(path, 1., .1, 3, 2., .1, 4);
  check(dtw_hold.source_times[0] == dtw_hold.source_times[1], "DTW registration discarded a hold");
  PlaybackTimeMap clock{{0., .5, 1., 1.5}, {0., take.end(), take.end(), 0.}};
  ContactTrackT<S> annotations;
  annotations.skeleton = take.skeleton;
  annotations.start = 0;
  annotations.end = take.end();
  annotations.observation_windows =
      std::vector<ContactWindow>{{0, take.end() / 4}, {take.end() * .75, take.end()}};
  auto revisited = playback_warp(annotations, clock);
  check(contact_time_observed(revisited, .05) && !contact_time_observed(revisited, .25) &&
            contact_time_observed(revisited, .75) && !contact_time_observed(revisited, 1.25) &&
            contact_time_observed(revisited, 1.5),
        "Playback reversal and holds retain observation gaps");
  auto played = playback_warp(take, clock, 60, SamplingEndpoint::IncludeEnd);
  check(played.events.size() == 3 && played.events[1].name == "ending" &&
            played.events[1].begin == .5 && played.events[1].end == 1. &&
            played.events[2].name == "cut",
        "Hold and reverse marker transport");
  auto parts = split(take, 4);
  for (auto policy : {SamplingEndpoint::KeepRate, SamplingEndpoint::IncludeEnd}) {
    auto joint = resample<S>({parts.first, parts.second}, 30, policy);
    auto direct = resample(take, 30, policy);
    check(joint.frames() == direct.frames() && equal_events(joint.events, direct.events) &&
              joint.events.front().begin == 3.5 / 60,
          "Shared sample clock lost cut marker");
    if (policy == SamplingEndpoint::IncludeEnd)
      check(joint.end() == take.end() && joint.events.size() == 2 &&
                joint.local.back().matrix().isApprox(take.local.back().matrix()),
            "Off-grid ending lost");
  }
  for (double start : {0., -3.75}) {
    auto base = motion<S>(4), donor = base;
    base.start = donor.start = start;
    base.interval = donor.interval = 1. / 30.;
    base.events = {{"grip", start + .05, start + .05}, {"hold", start + .02, start + .08}};
    donor.events = {{"tap", start + .055, start + .055}, {"land", donor.end(), donor.end()}};
    auto a = split(base, 2), b = split(donor, 2);
    auto verify = [](const auto &actual, const auto &expected) {
      check(actual.local.size() == expected.local.size() &&
                actual.events.size() == expected.events.size(),
            "piecewise edit changed the number of transforms or markers");
      for (std::size_t i = 0; i < actual.local.size(); ++i)
        check(actual.local[i].matrix().isApprox(expected.local[i].matrix()),
              "piecewise edit changed a pose");
      for (std::size_t i = 0; i < actual.events.size(); ++i) {
        const auto &x = actual.events[i], &y = expected.events[i];
        check(x.name == y.name && std::abs(x.begin - y.begin) < 1e-13 &&
                  std::abs(x.end - y.end) < 1e-13,
              "piecewise edit changed marker identity, order, or time");
      }
    };
    auto compare = [&](auto edit) {
      verify(concatenate<S>({edit(a.first, b.first), edit(a.second, b.second)}), edit(base, donor));
    };
    for (auto policy :
         {EventPolicy::First, EventPolicy::Second, EventPolicy::Merge, EventPolicy::Drop}) {
      compare([&](const auto &x, const auto &y) { return blend(x, y, S(.5), policy); });
      compare([&](const auto &x, const auto &y) { return stitch(x, y, x.frames(), policy); });
    }
    compare([](const auto &x, const auto &y) { return crossfade(x, y, EventPolicy::Merge); });
    compare([](const auto &x, const auto &y) {
      return additive_blend(x, y, rest_pose(x.skeleton), S(.5), EventPolicy::Merge);
    });
    compare([](const auto &x, const auto &y) {
      return weighted_blend<S>({x, y, x}, {S(.25), S(.5), S(.25)}, {TrackSelection::Merge, 0});
    });
    compare([](const auto &x, const auto &y) {
      SpliceOptionsT<S> o;
      o.mask = {S(0), S(1)};
      o.events = EventPolicy::Merge;
      return splice_motion(x, y, o).motion;
    });
    compare([](const auto &x, const auto &) { return reverse(reverse(x)); });
    compare([](const auto &x, const auto &) { return retime(x, 2.); });
    auto reversed = concatenate<S>({reverse(a.second), reverse(a.first)});
    auto expected_reverse = reverse(base);
    for (auto &e : expected_reverse.events) {
      e.begin += a.second.start - start;
      e.end += a.second.start - start;
    }
    verify(reversed, expected_reverse);
    auto independent = split(donor, 2);
    auto mix = [&](const auto &x, const auto &y) { return blend(x, y, S(.5), EventPolicy::Merge); };
    auto partial = concatenate<S>({mix(a.first, b.first), mix(a.second, independent.second)});
    check(std::count_if(partial.events.begin(), partial.events.end(),
                        [](const Event &e) { return e.name == "grip"; }) == 1 &&
              std::none_of(partial.events.begin(), partial.events.end(),
                           [](const Event &e) { return e.name == "tap"; }),
          "mixing unrelated donor cuts lost base history or invented donor history");
    auto edited = mix(a.first, b.first);
    edited.events.clear();
    auto joined = concatenate<S>({edited, mix(a.second, b.second)});
    const auto hold = std::find_if(joined.events.begin(), joined.events.end(),
                                   [](const Event &e) { return e.name == "hold"; });
    check(hold != joined.events.end() && hold->begin == a.second.start,
          "a deleted interval fragment was restored");
  }
}
template <class S> void check_blends() {
  auto a = motion<S>(301), b = a;
  for (double start : {0., -3.75}) {
    a.start = start;
    b.start = start == 0 ? start : start + 5e-10;
    a.interval = .033333333;
    b.interval = 1. / 30.;
    a.events = {{"first", a.start, a.start}, {"first_end", a.end(), a.end()}};
    b.events = {{"begin", b.start, b.start},
                {"reach", b.start + 60.25 * b.interval, b.start + 120.5 * b.interval},
                {"land", b.end(), b.end()}};
    auto verify = [&](const SampledMotionT<S> &out, bool merged) {
      validate(out);
      validate(resample(out, 1 / out.interval));
      const auto cut = split(out, 61);
      check(equal_events(concatenate<S>({cut.first, cut.second}).events, out.events),
            "splitting a blended motion changed its selected annotations");
      check(out.events.size() == (merged ? 5u : 3u), "wrong selected marker count");
      const auto &reach = out.events[merged ? 2 : 1];
      check(out.events[merged ? 1 : 0].name == "begin" && out.events.front().begin == out.start &&
                reach.name == "reach" &&
                std::abs(reach.begin - (a.start + 60.25 * a.interval)) < 1e-13 &&
                std::abs(reach.end - (a.start + 120.5 * a.interval)) < 1e-13 &&
                out.events.back().name == "land" && out.events.back().begin == out.end() &&
                out.events.back().end == out.end(),
            "marker moved off its fractional sample position");
    };
    for (const auto policy : {EventPolicy::Second, EventPolicy::Merge}) {
      const bool merge = policy == EventPolicy::Merge;
      verify(blend(a, b, S(.5), policy), merge);
      verify(crossfade(a, b, policy), merge);
      verify(additive_blend(a, b, rest_pose(a.skeleton), S(.5), policy), merge);
      verify(weighted_blend<S>({a, b}, {S(.5), S(.5)},
                               {merge ? TrackSelection::Merge : TrackSelection::Source, 1}),
             merge);
      SpliceOptionsT<S> options;
      options.events = policy;
      options.mask = {S(0), S(1)};
      verify(splice_motion(a, b, options).motion, merge);
    }
    check(equal_events(blend(a, b, S(.5), EventPolicy::First).events, a.events) &&
              blend(a, b, S(.5), EventPolicy::Drop).events.empty(),
          "First and Drop policies changed");
  }
  a = motion<S>(1);
  b = a;
  b.start = 5e-10;
  b.events = {{"only", b.start, b.start}};
  check(equal_events(blend(a, b, S(1), EventPolicy::Second).events, {{"only", 0., 0.}}),
        "single-sample event missed the output origin");
  a = motion<S>(2);
  b = a;
  a.interval = 1e-9;
  b.interval = 1.9e-9;
  bool rejected = false;
  try {
    (void)blend(a, b, S(.5), EventPolicy::Merge);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "incompatible sample periods were accepted");
}

template <class S> void check_stitches() {
  for (auto periods : {std::pair<double, double>{1. / 30, 1. / 30 + 2.5e-12},
                       {0.033333333, 1. / 30},
                       {1. / 30, 0.033333333}}) {
    for (std::size_t overlap : {8u, 301u}) {
      auto a = motion<S>(overlap == 8 ? 601 : 301), b = a;
      a.start = -3.75;
      b.start = 7.25;
      a.interval = periods.first;
      b.interval = periods.second;
      a.events = {{"launch", a.start, a.start}};
      b.events = {{"begin", b.start, b.start},
                  {"hold", b.start + 2.25 * b.interval, b.start + 5.5 * b.interval},
                  {"land", b.end(), b.end()}};
      const auto seam = a.frames() - overlap;
      const double t = a.start + seam * a.interval;
      for (auto policy :
           {EventPolicy::Second, EventPolicy::Merge, EventPolicy::Drop, EventPolicy::First}) {
        const auto out = stitch(a, b, overlap, policy);
        check(out.frames() == seam + b.frames() && out.start == a.start &&
                  out.interval == a.interval,
              "stitch changed the sample grid");
        if (policy == EventPolicy::First || policy == EventPolicy::Drop) {
          check(policy == EventPolicy::First ? equal_events(a.events, out.events)
                                             : out.events.empty(),
                "stitch selected the wrong track");
          continue;
        }
        auto i = policy == EventPolicy::Merge ? 1u : 0u;
        check(out.events.size() == i + 3 && out.events[i].begin == t &&
                  std::abs(out.events[i + 1].begin - (t + 2.25 * a.interval)) < 1e-13 &&
                  std::abs(out.events[i + 1].end - (t + 5.5 * a.interval)) < 1e-13 &&
                  out.events.back().begin == out.end() && out.events.back().end == out.end(),
              "stitch lost the landing or displaced a fractional annotation");
        auto halves = split(out, seam + 4);
        check(equal_events(concatenate<S>({halves.first, halves.second}).events, out.events),
              "split after stitching changed events");
        check(out.frame(out.frames() - 1)[0].translation.x() ==
                  b.frame(b.frames() - 1)[0].translation.x(),
              "stitch lost the last donor pose");
      }
    }
  }
  auto a = motion<S>(301), b = a;
  b.interval += 5e-11;
  b.events = {{"land", b.end(), b.end()}};
  CharacterT<S> c;
  c.skeleton = a.skeleton;
  const auto combined = assemble_motions<S>({c, c}, {a, b}, {"first", "second"});
  check(equal_events(combined.motion.events, {{"second::land", a.end(), a.end()}}) &&
            equal_events(extract_motion(combined, 1, combined.motion).events,
                         {{"land", a.end(), a.end()}}),
        "assembly/extraction lost the donor endpoint");
  b.interval *= 2;
  bool rejected = false;
  try {
    (void)stitch(a, b, 8, EventPolicy::Merge);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "stitch accepted incompatible rates");
  for (int rate : {24, 30}) {
    auto timed = motion<S>(1 + rate * 5 / 6);
    timed.interval = 1. / rate;
    timed.events = {{"land", timed.end(), timed.end()}};
    const int other = rate == 24 ? 30 : 24;
    RegistrationCurveT<S> curve;
    curve.time = {{0., 1.}, {0., (other * 5 / 6) * (1. / other)}};
    curve.alignment_times = curve.time.output_times;
    curve.alignment = Matrix<S>::Zero(2, 3);
    auto reg = apply_registration(timed, curve, 30.);
    check(equal_events(reg.events, {{"land", 1., 1.}}), "registered landing missed its endpoint");
    curve.time.source_times.back() = timed.end() - .001;
    check(apply_registration(timed, curve, 30.).events.empty(),
          "registration restored an excluded landing");
  }
}

template <class S> void check_cuts() {
  {
    auto prefix = motion<S>(3), annotated = motion<S>(4);
    annotated.events = {{"grip", .05, .05}, {"hold", .02, .08}};
    auto h = split(annotated, 2);
    const auto one = concatenate<S>({prefix, h.first, h.second});
    const auto incremental = concatenate<S>({concatenate<S>({prefix, h.first}), h.second});
    const auto siblings = concatenate<S>({prefix, concatenate<S>({h.first, h.second})});
    check(one.frames() == 7 && equal_events(one.events, incremental.events) &&
              equal_events(one.events, siblings.events) && one.events.size() == 2 &&
              one.events[0].name == "grip" && std::abs(one.events[0].begin - .15) < 1e-15 &&
              one.events[0].end == one.events[0].begin && one.events[1].name == "hold" &&
              std::abs(one.events[1].begin - .12) < 1e-15 &&
              std::abs(one.events[1].end - .18) < 1e-15,
          "the seven-frame incremental edit changed grip or hold");
  }
  auto m = motion<S>(4);
  m.morph_weights[1].resize(4, 1);
  m.morph_weights[1] << S(0), S(.25), S(.75), S(1);
  for (double start : {0., -2.25}) {
    m.start = start;
    const double left = start + m.interval, right = start + 2 * m.interval;
    m.events = {{"before", start + .01, start + .01},
                {"grip", start + .05, start + .05},
                {"after", start + .09, start + .09},
                {"boundary", left, left},
                {"boundary", right, right},
                {"across", start + .01, start + .09},
                {"gap_interval", start + .045, start + .055},
                {"same", start + .02, start + .08},
                {"same", start + .02, start + .08},
                {"same", start + .05, start + .05}};
    auto [a, b] = split(m, 2);
    validate(a);
    validate(b);
    auto verify = [&](const SampledMotionT<S> &out, const char *cut) {
      validate(out);
      if (!equal_events(out.events, m.events)) {
        std::cerr << cut << " at " << start << ", got " << out.events.size() << " markers:\n";
        for (const auto &e : out.events)
          std::cerr << std::setprecision(17) << e.name << " " << e.begin << " " << e.end << '\n';
      }
      check(out.start == m.start && out.interval == m.interval && out.frames() == m.frames() &&
                equal_events(out.events, m.events),
            "split/rejoin changed marker order, identity, or time");
      check(out.morph_weights.at(1) == m.morph_weights.at(1), "split/rejoin changed morph samples");
      for (std::size_t i = 0; i < m.local.size(); ++i)
        check(out.local[i].matrix() == m.local[i].matrix(), "split/rejoin changed a joint pose");
    };
    verify(concatenate<S>({a, b}), "two halves");
    MirrorMap mirrored;
    mirrored.target_to_source = {0, 1};
    mirrored.event_names = {{"grip", "right_grip"}, {"across", "right_hold"}};
    check(equal_events(concatenate<S>({mirror(a, mirrored), mirror(b, mirrored)}).events,
                       mirror(m, mirrored).events),
          "mirroring lost a hidden or crossing event");
    auto al = a, br = b, grid = m;
    al.interval = br.interval = grid.interval = .033333333;
    br.start = grid.start + 2 * grid.interval;
    al.events.clear();
    br.events.clear();
    grid.events.clear();
    auto donor = concatenate<S>(
        {blend(al, a, S(1), EventPolicy::Second), blend(br, b, S(1), EventPolicy::Second)});
    // A full blend sorts by onset; a rejoin restores authored order.
    std::stable_sort(donor.events.begin(), donor.events.end(),
                     [](const Event &x, const Event &y) { return x.begin < y.begin; });
    const auto merged_grid = blend(grid, m, S(1), EventPolicy::Second);
    check(equal_events(donor.events, merged_grid.events),
          "donor selection on a rounded grid lost its cut");
    {
      auto pre = motion<S>(3), post = motion<S>(2);
      pre.start = -4.75;
      post.start = 2.75;
      pre.morph_weights[1] = Matrix<S>::Zero(3, 1);
      post.morph_weights[1] = Matrix<S>::Ones(2, 1);
      pre.events = {{"prefix", pre.end(), pre.end()}};
      post.events = {{"suffix", post.start, post.end()}};
      auto left = concatenate<S>({pre, a}), right = concatenate<S>({b, post});
      auto reference = concatenate<S>({pre, m, post});
      const auto same_join = [&](const SampledMotionT<S> &joined) {
        check(equal_events(joined.events, reference.events) && joined.start == reference.start &&
                  joined.interval == reference.interval && joined.frames() == reference.frames() &&
                  joined.morph_weights.at(1) == reference.morph_weights.at(1),
              "grouped markers or morphs changed");
        for (std::size_t i = 0; i < joined.local.size(); ++i)
          check(joined.local[i].matrix() == reference.local[i].matrix(), "grouped pose changed");
      };
      same_join(concatenate<S>({left, b, post}));
      same_join(concatenate<S>({pre, a, right}));
      same_join(concatenate<S>({left, right}));
      check(equal_events(concatenate<S>({mirror(left, mirrored), mirror(right, mirrored)}).events,
                         mirror(reference, mirrored).events),
            "mirroring a grouped cut lost a renamed annotation");
      const auto recut = split(left, 2);
      same_join(concatenate<S>({recut.first, recut.second, right}));
      same_join(concatenate<S>({left, crop(right, 0, right.frames())}));
      same_join(concatenate<S>({resample(left, 1 / left.interval), retime(right, 1.)}));
      SkeletonMap mapping;
      mapping.target_to_source = {0, 1};
      RetargetOptions options;
      options.source_root = options.target_root = 0;
      same_join(concatenate<S>({retarget(left, left.skeleton, mapping, options).motion, right}));
      auto edited_left = left;
      edited_left.events.erase(std::remove_if(edited_left.events.begin(), edited_left.events.end(),
                                              [](const Event &e) { return e.name == "across"; }),
                               edited_left.events.end());
      edited_left.events.push_back({"authored", left.start, left.end()});
      const auto amended = concatenate<S>({edited_left, right});
      const auto find = [&](const char *name) -> const Event & {
        auto it = std::find_if(amended.events.begin(), amended.events.end(),
                               [&](const Event &e) { return e.name == name; });
        if (it == amended.events.end())
          throw std::runtime_error(name);
        return *it;
      };
      check(find("authored").begin == left.start && find("authored").end == left.end(),
            "grouped join changed a newly authored interval");
      check(std::abs(find("across").begin - (pre.start + (pre.frames() + 2) * pre.interval)) <
                    1e-14 &&
                find("grip").begin == reference.events[2].begin,
            "grouped join overwrote edited markers");
    }
    auto dropped = concatenate<S>(
        {blend(a, a, S(.5), EventPolicy::Drop), blend(b, b, S(.5), EventPolicy::Drop)});
    check(dropped.events.empty(), "a dropped annotation track reappeared at the cut");
    auto [a0, a1] = split(a, 1);
    auto [b0, b1] = split(b, 1);
    verify(concatenate<S>({a0, a1, b0, b1}), "four pieces");
    verify(concatenate<S>({a0, concatenate<S>({a1, b0}), b1}), "middle pair first");
    auto independent = split(m, 2);
    auto unrelated = concatenate<S>({a, independent.second});
    check(std::none_of(unrelated.events.begin(), unrelated.events.end(),
                       [](const Event &e) { return e.name == "grip"; }),
          "unrelated cuts connected");
    a.events.erase(std::remove_if(a.events.begin(), a.events.end(),
                                  [](const Event &e) { return e.name == "across"; }),
                   a.events.end());
    a.events.push_back({"new", start + .015, start + .015});
    const auto edited = concatenate<S>({a, b});
    const auto across = std::find_if(edited.events.begin(), edited.events.end(),
                                     [](const Event &e) { return e.name == "across"; });
    check(across != edited.events.end() && across->begin == right && across->end == start + .09 &&
              std::any_of(edited.events.begin(), edited.events.end(),
                          [](const Event &e) { return e.name == "new"; }),
          "joining overwrote an annotation edit");
    auto outer = split(m, 3);
    outer.first.events.push_back({"new_grip", start + .055, start + .055});
    auto inner = split(outer.first, 2);
    auto nested = concatenate<S>({inner.first, inner.second, outer.second});
    auto expected = m.events;
    expected.push_back({"new_grip", start + .055, start + .055});
    check(equal_events(nested.events, expected), "nested cut lost an edited marker");
  }
}
} // namespace
int main() {
  try {
    check_edits_after_splitting<float>();
    check_edits_after_splitting<double>();
    check_blends<float>();
    check_blends<double>();
    check_cuts<float>();
    check_cuts<double>();
    check_stitches<float>();
    check_stitches<double>();
    std::cout << "Blend grid and split/rejoin marker checks passed for float and double\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
