// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/matching.h>
#include <cmath>
#include <limits>
namespace anima {
namespace {
double boundary_tolerance(double start, double old, double now, double phase) {
  return 4 * std::numeric_limits<double>::epsilon() *
         std::max({1., std::abs(old), std::abs(now), std::abs(start), std::abs(phase)});
}
template <class S> TransformT<S> root_frame(const PoseT<S> &p, int root) {
  validate(p);
  if (root < 0 || root >= int(p.local.size()) || p.skeleton->joints()[root].parent >= 0)
    throw std::invalid_argument("Matching root must be top-level");
  const Vec3<S> f = p.local[root].rotation * Vec3<S>::UnitZ();
  if (std::hypot(f.x(), f.z()) < S(1e-8))
    throw std::domain_error("Undefined matching heading");
  TransformT<S> r;
  r.translation = Vec3<S>(p.local[root].translation.x(), 0, p.local[root].translation.z());
  r.rotation = Quat<S>(Eigen::AngleAxis<S>(std::atan2(f.x(), f.z()), Vec3<S>::UnitY()));
  return r;
}
template <class S>
FrameReference reference_at(const FeatureDatabaseT<S> &db, std::size_t clip, double t) {
  const auto &a = db.sources.at(clip);
  FrameReference r;
  r.clip = clip;
  r.source_id = a.id;
  r.time = t;
  r.remaining = a.motion.end() - t;
  r.metadata = a.metadata;
  r.frame = std::min(a.motion.frames() - 1,
                     std::size_t(std::llround((t - a.motion.start) / a.motion.interval)));
  for (const auto &e : a.motion.events)
    if (t >= e.begin && t <= e.end)
      r.events.push_back(e.name);
  detail::observe_frame_contacts(r, a.contacts);
  return r;
}
template <class S>
std::vector<MotionMatchingEvent> crossed_events(const MotionAssetT<S> &asset, std::size_t clip,
                                                double from, double to, double elapsed,
                                                std::size_t budget) {
  std::vector<MotionMatchingEvent> result;
  if (from == to)
    return result;
  const double old = from - asset.motion.start, now = to - asset.motion.start;
  for (std::size_t i = 0; i < asset.motion.events.size(); ++i) {
    const auto &event = asset.motion.events[i];
    for (int end = 0; end < (event.begin == event.end ? 1 : 2); ++end) {
      const double time = end ? event.end : event.begin, phase = time - asset.motion.start;
      const double tolerance = boundary_tolerance(asset.motion.start, old, now, phase);
      if (phase > old + tolerance && phase <= now + tolerance) {
        if (result.size() >= budget)
          throw std::length_error("Motion-matching event crossing budget exceeded");
        const double clock = elapsed + std::clamp(phase - old, 0., now - old);
        result.push_back(
            {{i, event.name, end ? EventBoundary::End : EventBoundary::Begin, clock, 0, false},
             clip,
             asset.id,
             time});
      }
    }
  }
  std::stable_sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
    return a.event.playback_time < b.event.playback_time;
  });
  return result;
}
template <class S>
PriorityIKResultT<S> constrain(const PoseT<S> &pose, double time,
                              const MotionMatchingConstraintsT<S> &constraints,
                              const ContactScheduleT<S> *contacts) {
  auto options = constraints.refinement.temporal.solver;
  auto variables = options.variables.value_or(whole_body_variables(*pose.skeleton));
  if (constraints.refinement.preserve_root_motion) {
    auto root = [&](int j) {
      if (j < 0 || j >= int(pose.skeleton->size()))
        throw std::invalid_argument("Invalid matching transition variable");
      return pose.skeleton->joints()[j].parent < 0;
    };
    variables.rotations.erase(std::remove_if(variables.rotations.begin(), variables.rotations.end(),
                                             root), variables.rotations.end());
    variables.translations.erase(std::remove_if(variables.translations.begin(),
                                                variables.translations.end(), root),
                                  variables.translations.end());
  }
  options.variables = variables;
  std::vector<IKPriorityT<S>> levels;
  if (contacts && time >= contacts->start - 1e-9 && time <= contacts->end + 1e-9) {
    IKPriorityT<S> held;
    const auto targets = contact_targets(pose, *contacts, time);
    for (std::size_t k = 0; k < targets.effective.size(); ++k)
      if (contacts->attachments[targets.indices[k]].transition == ContactTransition::FadeInside ||
          targets.strengths[k] >= 1 - 16 * std::numeric_limits<double>::epsilon())
        held.targets.push_back(targets.effective[k]);
    if (!held.targets.empty())
      levels.push_back(std::move(held));
    options.limits.insert(options.limits.end(), contacts->limits.begin(), contacts->limits.end());
  }
  if (!constraints.clearances.empty()) {
    IKPriorityT<S> floor;
    floor.separations = constraints.clearances;
    levels.push_back(std::move(floor));
  }
  return solve_whole_body(pose, levels, options);
}
template <class S>
SampledMotionT<S> transition_window(const MotionMatchingStateT<S> &state,
                                  const SampledMotionT<S> &source, const PoseT<S> &current,
                                  const PoseVelocityT<S> &velocity, double step,
                                  std::size_t budget) {
  const double intervals = std::ceil(state.transition->duration / step) + 2;
  if (!std::isfinite(intervals) || intervals + 1 > double(budget))
    throw std::length_error("Matching transition sample budget exceeded");
  SampledMotionT<S> window;
  window.skeleton = current.skeleton;
  window.interval = step;
  window.start = state.elapsed - step;
  const std::size_t count = std::size_t(intervals) + 1;
  for (const auto &entry : current.morph_weights)
    window.morph_weights[entry.first].resize(count, entry.second.size());
  for (std::size_t f = 0; f < count; ++f) {
    auto p = current;
    if (f == 0) {
      // A guard sample preserves the supplied entry velocity on this time grid.
      for (std::size_t j = 0; j < p.local.size(); ++j) {
        p.local[j].translation -= S(step) * velocity.translation[j];
        p.local[j].rotation = normalized<S>(rotation_exp<S>(-S(step) * velocity.rotation[j]) *
                                             p.local[j].rotation);
        p.local[j].scale -= S(step) * velocity.scale[j];
      }
      for (auto &entry : p.morph_weights)
        for (std::size_t k = 0; k < entry.second.size(); ++k)
          entry.second[k] -= S(step) * velocity.morph.at(entry.first)[k];
    } else if (f > 1) {
      const double elapsed = double(f - 1) * step;
      const auto target = place_pose(sample(source, state.time + elapsed), state.placement);
      p = inertialize(*state.transition, target, elapsed);
    }
    window.local.insert(window.local.end(), p.local.begin(), p.local.end());
    for (const auto &entry : p.morph_weights)
      for (std::size_t k = 0; k < entry.second.size(); ++k)
        window.morph_weights[entry.first](f, k) = entry.second[k];
  }
  return window;
}
} // namespace
template <class S>
MotionMatchingResultT<S>
update_motion_matching(const FeatureDatabaseT<S> &db, const FeatureVectorT<S> &query,
                       MotionMatchingStateT<S> &state, double dt, const MotionMatchingOptions &o,
                       const SearchFilter &filter, const FeatureIndexT<S> *index,
                       FeatureDistanceT<S> metric, const ContactScheduleT<S> *contacts,
                       const IKOptions &ik_options,
                       const MotionMatchingConstraintsT<S> *transition_constraints) {
  if (!std::isfinite(dt) || dt < 0 || db.sources.empty() || !db.extractor || !o.candidates ||
      !std::isfinite(o.search_interval) || o.search_interval < 0 ||
      !std::isfinite(o.transition_duration) || o.transition_duration < 0 ||
      !std::isfinite(o.min_remaining) || o.min_remaining < 0 || !std::isfinite(o.switch_cost) ||
      o.switch_cost < 0 || o.max_event_crossings == 0)
    throw std::invalid_argument("Invalid motion-matching inputs");
  if (transition_constraints &&
      (!std::isfinite(transition_constraints->fallback_interval) ||
       transition_constraints->fallback_interval <= 0 ||
       transition_constraints->max_transition_samples < 4))
    throw std::invalid_argument("Invalid constrained matching time grid");
  if (index && metric)
    throw std::invalid_argument("Custom distance requires exact search");
  for (const auto &a : db.sources) {
    validate(a.motion);
    if (db.options.contacts && a.contacts && !a.contacts->detection_valid)
      throw std::invalid_argument("Stale matching contact observations");
    if (!compatible(*a.motion.skeleton, *db.sources[0].motion.skeleton))
      throw std::invalid_argument("Motion-matching sources need compatible skeletons");
  }
  const auto normalized_query = normalize_features(query, db.normalization);
  auto cost = [&](const FeatureVectorT<S> &value) {
    const auto f = normalize_features(value, db.normalization);
    const S d = metric ? metric(normalized_query, f) : (normalized_query - f).squaredNorm();
    if (!std::isfinite(d) || d < 0)
      throw std::domain_error("Invalid matching distance");
    return d;
  };
  auto next = state;
  MotionMatchingResultT<S> out;
  SearchFilter accepted = filter;
  accepted.min_remaining = std::max(accepted.min_remaining, o.min_remaining);
  std::optional<PoseT<S>> continuation;
  std::optional<NeighborT<S>> continued;
  if (next.initialized) {
    if (next.clip >= db.sources.size() || !next.output || !std::isfinite(next.time) ||
        !std::isfinite(next.elapsed) || next.elapsed < 0 || !std::isfinite(next.since_search) ||
        next.since_search < 0 || !std::isfinite(next.transition_elapsed) ||
        next.transition_elapsed < 0 || !std::isfinite(next.time_compensation))
      throw std::invalid_argument("Invalid matching state");
    const auto &a = db.sources[next.clip];
    if (next.time < a.motion.start || next.time > a.motion.end())
      throw std::invalid_argument("Matching source time is outside the clip");
    if (dt > 0) {
      const double increment = dt - next.time_compensation;
      const double advanced = next.time + increment;
      next.time_compensation = (advanced - next.time) - increment;
      next.time = std::min(a.motion.end(), advanced);
      if (advanced >= a.motion.end())
        next.time_compensation = 0;
    }
    continuation = place_pose(sample(a.motion, next.time), next.placement);
    next.transition_elapsed += dt;
    if (next.transition)
      continuation = inertialize(*next.transition, *continuation, next.transition_elapsed);
    if (next.refined_transition && state.elapsed + dt <= next.refined_transition->end())
      continuation = sample(*next.refined_transition, state.elapsed + dt);
    else
      next.refined_transition.reset();
    if (transition_constraints)
      continuation = constrain(*continuation, state.elapsed + dt, *transition_constraints, contacts).pose;
    auto ref = reference_at(db, next.clip, next.time);
    if (accepted.accepts(ref)) {
      std::size_t row = 0;
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < db.frames.size(); ++i)
        if (db.frames[i].clip == next.clip && std::abs(db.frames[i].time - next.time) < best) {
          best = std::abs(db.frames[i].time - next.time);
          row = i;
        }
      continued = NeighborT<S>{row, ref, cost(db.extractor(a, next.time))};
    }
  }
  next.since_search += dt;
  next.elapsed += dt;
  if (!std::isfinite(next.elapsed) || !std::isfinite(next.since_search) ||
      !std::isfinite(next.transition_elapsed))
    throw std::overflow_error("Motion-matching clock overflow");
  const bool due = !next.initialized || !continued || next.since_search >= o.search_interval;
  if (due) {
    next.candidates = index ? index->search(query, o.candidates, accepted)
                            : search(db, query, o.candidates, accepted, metric);
    next.since_search = 0;
  }
  out.candidates = next.candidates;
  bool switch_clip = false;
  if (continued)
    out.selected = *continued;
  if (due && !next.candidates.neighbors.empty() &&
      (!continued ||
       next.candidates.neighbors[0].distance + S(o.switch_cost) +
               S(16) * std::numeric_limits<S>::epsilon() * std::max(S(1), continued->distance) <
           continued->distance)) {
    out.selected = next.candidates.neighbors[0];
    switch_clip = true;
  }
  if (!continued && !switch_clip)
    return out;
  if (state.initialized)
    out.source_events = crossed_events(db.sources[state.clip], state.clip, state.time, next.time,
                                       state.elapsed, o.max_event_crossings);
  if (switch_clip) {
    const auto &selected = out.selected.source;
    const auto raw = sample(db.sources.at(selected.clip).motion, selected.time);
    const TransformT<S> desired =
        continuation ? root_frame(*continuation, o.root) : root_frame(raw, o.root);
    next.placement = compose_rigid(desired, inverse_rigid(root_frame(raw, o.root)));
    next.clip = selected.clip;
    next.time = selected.time;
    next.time_compensation = 0;
    auto target = place_pose(raw, next.placement);
    next.transition.reset();
    next.refined_transition.reset();
    next.transition_elapsed = 0;
    if (continuation && o.transition_duration > 0) {
      const auto source_velocity =
          dt > 0 ? pose_velocity(*state.output, *continuation, dt) : zero_velocity(*continuation);
      const double future = std::min(db.sources[next.clip].motion.end(),
                                     next.time + db.sources[next.clip].motion.interval);
      const auto future_pose =
          place_pose(sample(db.sources[next.clip].motion, future), next.placement);
      const auto target_velocity = future > next.time
                                       ? pose_velocity(target, future_pose, future - next.time)
                                       : zero_velocity(target);
      if (o.limit_transition_overshoot) {
        Vec3<S> shift = S(.5 * o.transition_duration) *
                        (source_velocity.translation[o.root] - target_velocity.translation[o.root]);
        shift.y() = 0; // Matching uses a Y-up planar placement; retain authored root height.
        next.placement.translation += shift;
        target = place_pose(raw, next.placement);
      }
      InertializationOptions transition_options;
      transition_options.limit_overshoot = o.limit_transition_overshoot && !transition_constraints;
      next.transition =
          begin_inertialization(*continuation, source_velocity, target, target_velocity,
                                o.transition_duration, transition_options);
      if (transition_constraints) {
        auto window = transition_window(next, db.sources[next.clip].motion, *continuation,
                                         source_velocity, dt > 0 ? dt : transition_constraints->fallback_interval,
                                         transition_constraints->max_transition_samples);
        // The destination boundary is the constrained destination, matching the
        // controller output after the transition, rather than an uncorrected clip.
        for (std::size_t f = window.frames() - 2; f < window.frames(); ++f) {
          const double time = window.start + f * window.interval;
          const auto pose = constrain(sample(window, time), time, *transition_constraints, contacts).pose;
          std::copy(pose.local.begin(), pose.local.end(), window.frame(f).begin());
        }
        TransitionConstraintsT<S> constraints;
        constraints.clearances = transition_constraints->clearances;
        if (contacts)
          constraints.contacts = *contacts;
        out.transition_refinement =
            refine_transition(window, constraints, transition_constraints->refinement);
        next.refined_transition = out.transition_refinement->trajectory.motion;
      }
    }
    next.initialized = true;
    out.status = MatchingStatus::Matched;
  } else
    out.status = MatchingStatus::Continued;
  ControllerFrameT<S> frame;
  for (const auto &event : out.source_events)
    frame.events.push_back(event.event);
  const auto &selected = db.sources[next.clip];
  for (std::size_t i = 0; i < selected.motion.events.size(); ++i) {
    const auto &event = selected.motion.events[i];
    const double start = selected.motion.start, phase = next.time - start;
    const double begin_tolerance = boundary_tolerance(start, phase, phase, event.begin - start);
    const double end_tolerance = boundary_tolerance(start, phase, phase, event.end - start);
    if (event.begin < event.end && phase >= event.begin - start - begin_tolerance &&
        phase < event.end - start - end_tolerance)
      out.active_events.push_back({i, next.clip, event.name, selected.id, event.begin, event.end});
  }
  frame.pose = place_pose(sample(db.sources[next.clip].motion, next.time), next.placement);
  if (next.transition) {
    frame.pose = inertialize(*next.transition, frame.pose, next.transition_elapsed);
    if (next.transition_elapsed >= next.transition->duration)
      next.transition.reset();
  }
  if (next.refined_transition && next.elapsed <= next.refined_transition->end())
    frame.pose = sample(*next.refined_transition, next.elapsed);
  if (transition_constraints && state.initialized && !out.transition_refinement &&
      (!next.refined_transition ||
       next.elapsed >= next.refined_transition->end() - 2 * next.refined_transition->interval - 1e-9)) {
    // Continue planning across contact entry/release even when retrieval keeps
    // the same source. Otherwise a contact ending after the switch window would
    // fall back abruptly to the uncorrected clip.
    frame.pose = constrain(frame.pose, next.elapsed, *transition_constraints, contacts).pose;
    const auto velocity = dt > 0 ? pose_velocity(*state.output, frame.pose, dt)
                                 : zero_velocity(frame.pose);
    const auto target = place_pose(sample(selected.motion, next.time), next.placement);
    const double future = std::min(selected.motion.end(), next.time + selected.motion.interval);
    const auto target_velocity = future > next.time
        ? pose_velocity(target, place_pose(sample(selected.motion, future), next.placement), future - next.time)
        : zero_velocity(target);
    auto planner = next;
    const double step = dt > 0 ? dt : transition_constraints->fallback_interval;
    const double duration = std::max(o.transition_duration, 4 * step);
    planner.transition = begin_inertialization(frame.pose, velocity, target, target_velocity, duration);
    auto window = transition_window(planner, selected.motion, frame.pose, velocity,
                                     step,
                                     transition_constraints->max_transition_samples);
    // Smoothing a continuation must not extend or retime its existing root
    // transition. Reuse that root path exactly while refining body motion.
    for (std::size_t f = 2; f < window.frames(); ++f) {
      const double ahead = (f - 1) * window.interval;
      auto root_pose = place_pose(sample(selected.motion, next.time + ahead), next.placement);
      if (next.transition)
        root_pose = inertialize(*next.transition, root_pose, next.transition_elapsed + ahead);
      for (std::size_t j = 0; j < window.skeleton->size(); ++j)
        if (window.skeleton->joints()[j].parent < 0)
          window.frame(f)[j] = root_pose.local[j];
    }
    for (std::size_t f = window.frames() - 2; f < window.frames(); ++f) {
      const double time = window.start + f * window.interval;
      const auto pose = constrain(sample(window, time), time, *transition_constraints, contacts).pose;
      std::copy(pose.local.begin(), pose.local.end(), window.frame(f).begin());
    }
    TransitionConstraintsT<S> requests;
    requests.clearances = transition_constraints->clearances;
    if (contacts) requests.contacts = *contacts;
    out.transition_refinement = refine_transition(window, requests, transition_constraints->refinement);
    next.refined_transition = out.transition_refinement->trajectory.motion;
    frame.pose = sample(*next.refined_transition, next.elapsed);
  }
  if (transition_constraints) {
    out.constraint_result = constrain(frame.pose, next.elapsed, *transition_constraints, contacts);
    frame.pose = out.constraint_result->pose;
  } else if (contacts) {
    const auto targets = contact_targets(frame.pose, *contacts, next.elapsed);
    auto settings = ik_options;
    if (!contacts->limits.empty())
      settings.limits = contacts->limits;
    out.contact_result = solve_ik(frame.pose, targets.effective, settings);
    frame.pose = out.contact_result->pose;
  }
  next.output = frame.pose;
  out.frame = std::move(frame);
  state = std::move(next);
  return out;
}
#define I(S)                                                                                       \
  template MotionMatchingResultT<S> update_motion_matching(                                        \
      const FeatureDatabaseT<S> &, const FeatureVectorT<S> &, MotionMatchingStateT<S> &, double,   \
      const MotionMatchingOptions &, const SearchFilter &, const FeatureIndexT<S> *,               \
      FeatureDistanceT<S>, const ContactScheduleT<S> *, const IKOptions &,                         \
      const MotionMatchingConstraintsT<S> *);
I(float) I(double)
#undef I
} // namespace anima
