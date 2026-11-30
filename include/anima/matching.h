// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "features.h"
#include "runtime.h"
#include "transition.h"
#include <atomic>
namespace anima {
struct MotionMatchingOptions {
  int root = 0;
  std::size_t candidates = 8;
  double search_interval = .1, transition_duration = .2, min_remaining = .1, switch_cost = .1;
  std::size_t max_event_crossings = 10000;
  // Limit local transition offsets and reanchor planar root placement for a
  // smooth velocity change. Constant destination root velocities interpolate
  // without overshoot; time-varying source motion is not globally speed-bounded.
  bool limit_transition_overshoot = false;
};
enum class MatchingStatus { Matched, Continued, NoCandidate };
template <class S> struct MotionMatchingConstraintsT {
  std::vector<PointSeparationT<S>> clearances;
  TransitionRefinementOptions refinement;
  // Positive updates use dt as the planning grid so the history guard is the
  // actual preceding output. Used for a source switch at zero elapsed time.
  double fallback_interval = 1. / 60;
  std::size_t max_transition_samples = 4096;
};
/// Source provenance for the corresponding ControllerFrame event. playback_time
/// is on the matching controller's elapsed clock; source_time is the authored
/// clip timestamp. A switching update can dispatch events from its outgoing clip.
struct MotionMatchingEvent {
  DispatchedEvent event;
  std::size_t clip = 0;
  std::string source_id;
  double source_time = 0;
};
/// Interval held by the selected destination at its current source time. Point
/// events are excluded; intervals use [begin,end) with the crossing tolerance.
/// This snapshot also exposes
/// intervals entered or left through a jump without fabricating crossed events.
struct MotionMatchingActiveEvent {
  std::size_t index = 0, clip = 0;
  std::string name, source_id;
  double begin = 0, end = 0;
};
template <class S> struct MotionMatchingStateT {
  bool initialized = false;
  std::size_t clip = 0;
  double time = 0, elapsed = 0, since_search = 0, transition_elapsed = 0;
  TransformT<S> placement;
  std::optional<PoseT<S>> output;
  std::optional<InertialTransitionT<S>> transition;
  std::optional<SampledMotionT<S>> refined_transition; // Controller-clock timestamps.
  SearchResultT<S> candidates;
  // Compensated source-time summation prevents event drift for small updates
  // on clips whose authored timestamps have a large nonzero offset.
  double time_compensation = 0;
  void reset() { *this = {}; }
};
template <class S> struct MotionMatchingResultT {
  MatchingStatus status = MatchingStatus::NoCandidate;
  std::optional<ControllerFrameT<S>> frame;
  NeighborT<S> selected;
  SearchResultT<S> candidates;
  std::optional<IKResultT<S>> contact_result;
  std::vector<MotionMatchingEvent> source_events;
  std::vector<MotionMatchingActiveEvent> active_events;
  std::optional<TransitionRefinementT<S>> transition_refinement;
  std::optional<PriorityIKResultT<S>> constraint_result;
};
/// Classical nearest-neighbor selection with a switch cost, continuation option,
/// root-position/heading alignment, and finite-duration inertial transitions.
/// Raw query uses database normalization. Indexed search is optional; custom
/// distances use exact search. Sources must share a skeleton and morph layout.
/// The optional index must be built from this database and rebuilt after edits.
/// Forward events cross (old,new] with the player's four-epsilon tolerance.
/// Each successful initialized update traverses the previous source up to its
/// clamped continuation time, then selects/continues the destination. A jump
/// dispatches no skipped source times; initial selection/reset dispatches none.
/// During inertial transitions only the selected source advances. source_events
/// matches frame.events in order and supplies provenance; active_events reports
/// the destination's held intervals even after a jump. cycle is zero and reverse
/// is false. Event-budget exhaustion throws without committing state.
/// Output owns its world root in the pose. NoCandidate leaves state unchanged
/// and produces neither events nor an active-interval snapshot.
/// Optional world-space contact schedules use the same public IK implementation.
/// With transition_constraints, switches use coupled trajectory refinement:
/// joint velocity clamps are disabled, while limit_transition_overshoot still
/// controls planar root placement. Contacts and clearances are protected during
/// smoothing and checked at the returned time, including between stored samples.
/// Inspect transition_refinement and constraint_result for unresolved targets.
/// Refinement runs when switching and refreshes overlapping continuation windows
/// so that contact entry/release also works without a source switch. Include
/// these updates when measuring controller cost.
template <class S>
MotionMatchingResultT<S>
update_motion_matching(const FeatureDatabaseT<S> &database, const FeatureVectorT<S> &query,
                       MotionMatchingStateT<S> &state, double dt,
                       const MotionMatchingOptions &options = {}, const SearchFilter &filter = {},
                       const FeatureIndexT<S> *index = nullptr, FeatureDistanceT<S> distance = {},
                       const ContactScheduleT<S> *contacts = nullptr,
                       const IKOptions &ik_options = {},
                       const MotionMatchingConstraintsT<S> *transition_constraints = nullptr);
/// Each reader holds one immutable database and its matching search index.
template <class S> class IndexedMotionLibraryT {
public:
  struct Snapshot {
    explicit Snapshot(FeatureDatabaseT<S> input) : database(std::move(input)), index(database) {}
    const FeatureDatabaseT<S> database;
    const FeatureIndexT<S> index;
  };
  explicit IndexedMotionLibraryT(FeatureDatabaseT<S> database) { replace(std::move(database)); }
  IndexedMotionLibraryT(const IndexedMotionLibraryT &) = delete;
  IndexedMotionLibraryT &operator=(const IndexedMotionLibraryT &) = delete;
  void replace(FeatureDatabaseT<S> database) {
    auto replacement = std::make_shared<const Snapshot>(std::move(database));
    std::atomic_store(&current_, std::move(replacement));
  }
  std::shared_ptr<const Snapshot> snapshot() const { return std::atomic_load(&current_); }
  struct Playback {
    std::shared_ptr<const Snapshot> source;
    MotionMatchingStateT<S> state;
  };
  /// A successful first match on a replacement starts a fresh controller clock.
  /// Running readers can also retain a snapshot for the duration of an existing shot.
  MotionMatchingResultT<S> update(Playback &player, const FeatureVectorT<S> &query, double dt,
                                  const MotionMatchingOptions &options = {},
                                  const SearchFilter &filter = {}) const {
    auto source = snapshot();
    if (source == player.source)
      return update_motion_matching(source->database, query, player.state, dt, options, filter,
                                    &source->index);
    MotionMatchingStateT<S> fresh;
    auto result =
        update_motion_matching(source->database, query, fresh, dt, options, filter, &source->index);
    if (result.frame) {
      player.source = std::move(source);
      player.state = std::move(fresh);
    }
    return result;
  }

private:
  std::shared_ptr<const Snapshot> current_;
};
using IndexedMotionLibrary = IndexedMotionLibraryT<double>;
using MotionMatchingState = MotionMatchingStateT<double>;
using MotionMatchingResult = MotionMatchingResultT<double>;
using MotionMatchingConstraints = MotionMatchingConstraintsT<double>;
} // namespace anima
