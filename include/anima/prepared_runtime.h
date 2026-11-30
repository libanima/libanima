// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "runtime.h"
#include <string_view>
namespace anima {
template <class S> class RuntimeInstanceT;
namespace detail {
template <class S> struct PreparedRuntimeData;
template <class S> struct RuntimeInstanceData;
struct PreparedRuntimeAccess;
} // namespace detail
struct RuntimePreparationOptions {
  /// Positive maximum event observations stored at any evaluated node in one step.
  /// Exceeding this bound throws before pose/playback state commits; never truncates.
  /// Event-free nodes do not reserve event storage.
  std::size_t event_capacity = 256;
};
struct RuntimeEventView {
  std::size_t index = 0; // Original clip-local event index, as in DispatchedEvent.
  std::string_view name; // Borrowed from immutable prepared clip storage.
  EventBoundary boundary = EventBoundary::Begin;
  double playback_time = 0;
  std::int64_t cycle = 0;
  bool reverse = false;
  double step_time = 0;
  std::optional<std::size_t> source_state{};
};
template <class S> struct PreparedFrameT {
  PoseT<S> pose;
  TransformT<S> root_delta;
  RootOwnership root_owner = RootOwnership::Pose;
  std::vector<RuntimeEventView> events;
};
struct RuntimeMemoryStatistics {
  /// Logical shared clip/graph payload bytes, including fixed scalar settings,
  /// cached statistics, and event names. Excludes allocator/container overhead,
  /// unused shared capacity, shared skeletons, and callable objects/captures.
  /// Compressed tracks count encoded bytes and descriptor fields explicitly.
  /// This is not process resident memory.
  std::size_t shared_bytes = 0;
  /// Reserved instance numerical/event payload and scalar state, including both
  /// commit buffers and unused reserved numerical/event slots. Excludes container/
  /// allocator overhead, callable objects/captures, and application input/output copies.
  std::size_t instance_bytes = 0;
  std::size_t pose_buffers = 0;
  /// Aggregate reserved event slots across both commit buffers, not the per-node option.
  std::size_t event_capacity = 0, prepared_nodes = 0;
};
/// Immutable snapshot of validated clips, graph structure, settings, and masks.
/// Separate instances share this storage. Mutable predicate captures are copied
/// into each state-machine instance rather than invoked on the shared snapshot.
template <class S> class PreparedRuntimeT {
public:
  PreparedRuntimeT() = default;
  const std::shared_ptr<const SkeletonT<S>> &skeleton() const;
  RootOwnership root_owner() const;
  RuntimeMemoryStatistics memory_statistics() const;

private:
  std::shared_ptr<const detail::PreparedRuntimeData<S>> data_;
  friend struct detail::PreparedRuntimeAccess;
  friend class RuntimeInstanceT<S>;
};
/// Reusable instance with per-node poses and two playback/pose commit buffers.
/// Copying creates an independent checkpoint. reset() restores construction state.
/// update() returns a reference valid until the next successful update/reset or
/// destruction. Copy a pose explicitly when a longer-lived result is required.
/// Event name views require the prepared snapshot (or an instance) to stay alive.
///
/// Pose/player state remains unchanged when update throws. Predicates execute
/// normally: mutations inside their captures or external resources are not rolled
/// back. Use pure predicates for transactional application behavior. Callbacks may
/// allocate; the prepared implementation cannot guarantee their allocation behavior.
template <class S> class RuntimeInstanceT {
public:
  explicit RuntimeInstanceT(const PreparedRuntimeT<S> &prepared);
  ~RuntimeInstanceT();
  RuntimeInstanceT(const RuntimeInstanceT &);
  RuntimeInstanceT &operator=(const RuntimeInstanceT &);
  RuntimeInstanceT(RuntimeInstanceT &&) noexcept;
  RuntimeInstanceT &operator=(RuntimeInstanceT &&) noexcept;
  const PreparedFrameT<S> &update(const RuntimeInput &input, double dt);
  const PreparedFrameT<S> &output() const; // Throws until the first successful update.
  void reset();
  RuntimeMemoryStatistics memory_statistics() const;

private:
  std::unique_ptr<detail::RuntimeInstanceData<S>> data_;
};
template <class S>
PreparedRuntimeT<S> prepare_player(const SampledMotionT<S> &motion,
                                   const PlaybackOptions &playback = {},
                                   const RuntimePreparationOptions &options = {});
template <class S>
PreparedRuntimeT<S> prepare_player(const CompressedMotionT<S> &motion,
                                   const PlaybackOptions &playback = {},
                                   const RuntimePreparationOptions &options = {});
template <class S>
PreparedRuntimeT<S> prepare_blend_tree(const BlendTreeT<S> &tree,
                                       const RuntimePreparationOptions &options = {});
template <class S>
PreparedRuntimeT<S> prepare_state_machine(const StateMachineT<S> &machine,
                                          const RuntimePreparationOptions &options = {});
using PreparedRuntime = PreparedRuntimeT<double>;
using RuntimeInstance = RuntimeInstanceT<double>;
using PreparedFrame = PreparedFrameT<double>;
} // namespace anima
