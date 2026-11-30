// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/transition.h>
#include <cmath>
#include <set>

namespace anima {
namespace {
template <class S> SampledMotionT<S> subdivide_transition(const SampledMotionT<S> &input) {
  auto out = input;
  out.interval *= .5;
  out.local.clear();
  const auto count = 2 * input.frames() - 1;
  for (auto &[key, track] : out.morph_weights)
    track.resize(count, track.cols());
  for (std::size_t f = 0; f < count; ++f) {
    if (f % 2 == 0) {
      const auto values = input.frame(f / 2);
      out.local.insert(out.local.end(), values.begin(), values.end());
    } else {
      const auto pose = sample(input, input.start + f * out.interval);
      out.local.insert(out.local.end(), pose.local.begin(), pose.local.end());
    }
    for (auto &[key, track] : out.morph_weights) {
      const auto &original = input.morph_weights.at(key);
      if (f % 2 == 0)
        track.row(f) = original.row(f / 2);
      else
        track.row(f) = (original.row(f / 2) + original.row(f / 2 + 1)) * S(.5);
    }
  }
  return out;
}
} // namespace
template <class S>
std::vector<PointSeparationT<S>> foot_clearances(const std::vector<FootLimbT<S>> &feet,
                                                 S ground_height) {
  if (!std::isfinite(ground_height))
    throw std::invalid_argument("Nonfinite transition ground height");
  std::vector<PointSeparationT<S>> result;
  const GeometryT<S> ground = PlaneT<S>{Vec3<S>::UnitY(), ground_height};
  for (const auto &foot : feet) {
    if (foot.chain[2] < 0 || !foot.heel.allFinite() || !foot.toe.allFinite())
      throw std::invalid_argument("Invalid transition foot landmarks");
    result.push_back({joint_point<S>(foot.chain[2], foot.heel), ground, S(0), S(1)});
    result.push_back({joint_point<S>(foot.chain[2], foot.toe), ground, S(0), S(1)});
  }
  return result;
}
template <class S>
TransitionRefinementT<S> refine_transition(const SampledMotionT<S> &motion,
                                           const TransitionConstraintsT<S> &constraints,
                                           const TransitionRefinementOptions &options) {
  validate(motion);
  if (motion.frames() < 3 || options.boundary_frames > motion.frames() ||
      options.max_refinements < 0 || options.max_frames < motion.frames() ||
      (!constraints.frames.empty() && constraints.frames.size() != motion.frames()))
    throw std::invalid_argument("Invalid transition trajectory layout");
  if (constraints.contacts) {
    validate(*constraints.contacts);
    if (!compatible(*constraints.contacts->skeleton, *motion.skeleton))
      throw std::invalid_argument("Transition contact skeleton mismatch");
  }
  auto settings = options.temporal;
  auto variables = settings.solver.variables.value_or(whole_body_variables(*motion.skeleton));
  if (options.preserve_root_motion) {
    auto root = [&](int j) {
      if (j < 0 || j >= int(motion.skeleton->size()))
        throw std::invalid_argument("Invalid transition variable");
      return motion.skeleton->joints()[j].parent < 0;
    };
    variables.rotations.erase(
        std::remove_if(variables.rotations.begin(), variables.rotations.end(), root),
        variables.rotations.end());
    variables.translations.erase(
        std::remove_if(variables.translations.begin(), variables.translations.end(), root),
        variables.translations.end());
  }
  settings.solver.variables = variables;
  if (constraints.contacts && !constraints.contacts->limits.empty()) {
    // A joint may have only one limit. Conflicting caller definitions are
    // rejected by the existing solver instead of silently choosing one.
    settings.solver.limits.insert(settings.solver.limits.end(),
                                  constraints.contacts->limits.begin(),
                                  constraints.contacts->limits.end());
  }
  std::set<std::size_t> fixed(settings.fixed_frames.begin(), settings.fixed_frames.end());
  if (fixed.size() != settings.fixed_frames.size())
    throw std::invalid_argument("Duplicate fixed transition frame");
  for (std::size_t f = 0; f < options.boundary_frames; ++f) {
    fixed.insert(f);
    fixed.insert(motion.frames() - 1 - f);
  }
  settings.fixed_frames.assign(fixed.begin(), fixed.end());
  TransitionRefinementT<S> result;
  auto working = motion;
  auto additional = constraints.frames;
  WholeBodyTemporalMeasures initial_measures;
  for (;;) {
    FrameConstraintsT<S> frames(working.frames());
    result.conflicts.assign(working.frames(), {});
    for (std::size_t f = 0; f < working.frames(); ++f) {
      IKPriorityT<S> held, floor;
      const double time = working.start + f * working.interval;
      if (constraints.contacts && time >= constraints.contacts->start - 1e-9 &&
          time <= constraints.contacts->end + 1e-9) {
        const auto targets = contact_targets(sample(working, time), *constraints.contacts, time);
        result.conflicts[f] = targets.conflicts;
        for (std::size_t k = 0; k < targets.effective.size(); ++k) {
          const auto &attachment = constraints.contacts->attachments[targets.indices[k]];
          if (attachment.transition == ContactTransition::FadeInside ||
              targets.strengths[k] >= 1 - 16 * std::numeric_limits<double>::epsilon())
            held.targets.push_back(targets.effective[k]);
        }
      }
      if (!held.targets.empty())
        frames[f].push_back(std::move(held));
      floor.separations = constraints.clearances;
      if (!floor.separations.empty())
        frames[f].push_back(std::move(floor));
      if (!additional.empty())
        frames[f].insert(frames[f].end(), additional[f].begin(), additional[f].end());
      if (constraints.at_time) {
        const auto extra = constraints.at_time(time);
        frames[f].insert(frames[f].end(), extra.begin(), extra.end());
      }
    }
    result.trajectory = refine_whole_body(working, frames, settings);
    if (!result.refinements)
      initial_measures = result.trajectory.before;
    if (!options.check_intervals)
      break;
    result.clearance =
        motion_clearance(result.trajectory.motion, constraints.clearances, options.clearance);
    result.intervals_checked = true;
    if (result.clearance.clear() || result.refinements >= options.max_refinements ||
        working.frames() > (options.max_frames + 1) / 2 ||
        result.clearance.queries >= options.clearance.max_queries)
      break;
    // A violated locked pose cannot be corrected by inserting more samples.
    bool locked_violation = false;
    for (const auto &interval : result.clearance.intervals)
      if (interval.witness_time) {
        const double frame = (*interval.witness_time - working.start) / working.interval;
        const auto nearest = std::size_t(std::llround(frame));
        if (std::abs(frame - double(nearest)) < 1e-7 &&
            (fixed.count(nearest) ||
             (settings.pin_endpoints && (nearest == 0 || nearest + 1 == working.frames()))))
          locked_violation = true;
      }
    if (locked_violation)
      break;
    auto next = subdivide_transition(result.trajectory.motion);
    if (!additional.empty()) {
      FrameConstraintsT<S> refined(next.frames());
      for (std::size_t f = 0; f < additional.size(); ++f)
        refined[2 * f] = additional[f];
      additional = std::move(refined);
    }
    std::set<std::size_t> refined_fixed;
    for (const auto f : fixed)
      refined_fixed.insert(2 * f);
    // Preserve original boundary samples and their finite-difference velocities.
    // New samples between them must remain adjustable: their interpolated poses
    // may be the very collision that subdivision was requested to repair.
    fixed = std::move(refined_fixed);
    settings.fixed_frames.assign(fixed.begin(), fixed.end());
    working = std::move(next);
    ++result.refinements;
  }
  result.trajectory.before = initial_measures;
  if (constraints.contacts)
    result.contacts = contact_diagnostics(result.trajectory.motion, *constraints.contacts);
  return result;
}
#define I(S)                                                                                       \
  template std::vector<PointSeparationT<S>> foot_clearances(const std::vector<FootLimbT<S>> &, S); \
  template TransitionRefinementT<S> refine_transition(const SampledMotionT<S> &,                   \
                                                      const TransitionConstraintsT<S> &,           \
                                                      const TransitionRefinementOptions &);
I(float) I(double)
#undef I
} // namespace anima
