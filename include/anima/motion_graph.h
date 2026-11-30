// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "editing.h"
#include "features.h"
#include "runtime.h"
#include <functional>
namespace anima {
enum class RegistrationSpace { GroundPlane, Rigid3D };
template <class S> struct PlanarRegistrationT {
  TransformT<S> transform; // Maps source coordinates into the target frame.
  S rms = 0;
  bool yaw_determined = true;
  bool rotation_determined = true;
};
/// Weighted least-squares planar registration; retains vertical differences in
/// RMS. Degenerate horizontal covariance uses zero yaw and reports that choice.
template <class S>
PlanarRegistrationT<S> register_planar(const Matrix<S> &source, const Matrix<S> &target,
                                       const std::vector<S> &weights = {});
/// Weighted least squares using a proper 3D rigid transform or the ground-plane restriction.
template <class S>
PlanarRegistrationT<S> register_points(const Matrix<S> &, const Matrix<S> &, RegistrationSpace,
                                       const std::vector<S> &weights = {});
template <class S> struct GraphLandmarkT {
  int joint = -1;
  Vec3<S> offset = Vec3<S>::Zero();
  S weight = 1;
};
struct MotionGraphOptions {
  std::size_t window = 10, stride = 1, local_minimum_radius = 1;
  std::size_t same_clip_separation = 30, max_transitions_per_node = 4;
  std::size_t max_comparisons = 2000000;
  double max_rms = .06; // Metres after registration in the selected space.
  bool keep_largest_cycle = false;
  // Discard windows whose height difference alone exceeds the RMS threshold.
  // The same transitions survive. The budget then counts admitted window pairs.
  bool index_window_heights = false;
  RegistrationSpace space = RegistrationSpace::GroundPlane;
};
struct MotionGraphNode {
  std::size_t clip = 0, frame = 0;
  bool enabled = true;
};
template <class S> struct MotionGraphEdgeT {
  std::size_t from = 0, to = 0, window = 2;
  bool transition = false;
  TransformT<S> placement; // Destination clip into source clip coordinates.
  S rms = 0;
};
template <class S> struct MotionGraphT {
  std::vector<SampledMotionT<S>> clips;
  std::vector<MotionGraphNode> nodes;
  std::vector<MotionGraphEdgeT<S>> edges;
  std::vector<std::vector<std::size_t>> outgoing;
  std::vector<int> component;
  std::size_t comparisons = 0;
  EventPolicy annotations = EventPolicy::Drop;
  std::vector<std::optional<ContactTrackT<S>>>
      contact_tracks; // Optional entries indexed by source clip.
};
/// Kovar, Gleicher, and Pighin (2002) motion-graph construction: registered
/// point-cloud windows, thresholded local minima, and original sequential edges.
/// Landmark points follow joint transforms; empty landmarks use joint centers.
/// Requires compatible skeletons, sample intervals, and morph layouts. Affine scales are retained.
/// Search is quadratic in the worst case. Window-height indexing skips provably distant pairs. Each
/// transition connects source window start to destination window end; frame nodes remain explicit
/// instead of collapsing each source segment into one edge.
template <class S>
MotionGraphT<S> build_motion_graph(const std::vector<SampledMotionT<S>> &clips,
                                   const MotionGraphOptions &options = {},
                                   const std::vector<GraphLandmarkT<S>> &landmarks = {});
/// Build a graph with source events and contact observations. The policy selects
/// tracks during transitions. Continuations retain their source annotations.
template <class S>
MotionGraphT<S> build_annotated_motion_graph(const std::vector<MotionAssetT<S>> &assets,
                                             const MotionGraphOptions &options = {},
                                             const std::vector<GraphLandmarkT<S>> &landmarks = {},
                                             EventPolicy annotations = EventPolicy::Merge);
template <class S> struct GraphContactT {
  std::size_t clip = 0, source_contact = 0;
  ContactT<S> contact; // Anchor in walk coordinates. Concurrent observations retain their identity.
};
/// Strongly connected components, numbered deterministically by graph traversal.
/// Disabled nodes have component -1. No recursion on the process stack.
template <class S> std::vector<int> motion_graph_components(const MotionGraphT<S> &graph);
template <class S> struct MotionGraphStateT {
  std::size_t node = 0;
  TransformT<S> placement;
  double time = 0;
};
struct GraphSampleSource {
  std::size_t first_clip = 0, first_frame = 0, second_clip = 0, second_frame = 0;
  double second_weight = 0;
  bool synthesized = false; // Procedural interior with no retrieved source frame.
};
template <class S> struct GraphSegmentT {
  SampledMotionT<S> motion;
  std::vector<GraphSampleSource> sources;
  std::vector<GraphContactT<S>> contacts;
};
/// Advance along one outgoing edge. Returns both boundary samples; the next
/// segment shares the last sample. Transition uses endpoint-exact smoothstep
/// local TRS/morph blending and composes the selected rigid placements on successive jumps.
/// Graph annotations follow the selected policy. Coincident observations from
/// different sources remain distinguishable by their source clip and contact index.
/// Updates state only after successful generation. Reassign state to reset/replay.
template <class S>
GraphSegmentT<S> advance_motion_graph(const MotionGraphT<S> &graph, MotionGraphStateT<S> &state,
                                      std::size_t edge);
template <class S>
using MotionGraphSelectorT = std::function<std::optional<std::size_t>(
    const MotionGraphStateT<S> &, const std::vector<std::size_t> &)>;
template <class S> struct GraphWalkT {
  SampledMotionT<S> motion;
  MotionGraphStateT<S> state;
  std::vector<std::size_t> edges;
  std::vector<GraphSampleSource> sources;
  bool dead_end = false, stopped = false;
  std::vector<GraphContactT<S>> contacts;
};
/// Bake a bounded graph walk without duplicate boundary samples. An empty
/// selector follows the first outgoing edge (original continuation when present).
/// A selector can choose transitions, apply labels, or implement path costs.
template <class S>
GraphWalkT<S> walk_motion_graph(const MotionGraphT<S> &graph, MotionGraphStateT<S> initial,
                                std::size_t max_edges, const MotionGraphSelectorT<S> &selector = {},
                                std::size_t max_output_frames = 1000000);
/// Route to an enabled target using the fewest output frames. If no route fits the budget,
/// generate a velocity-matched segment between the supplied endpoint poses in the
/// current placement. bridge_intervals is its duration in source sample intervals.
/// Endpoints retain their observed annotations. Synthesized interiors have explicit provenance.
template <class S>
GraphWalkT<S> route_motion_graph(const MotionGraphT<S> &graph, MotionGraphStateT<S> initial,
                                 std::size_t target, std::size_t bridge_intervals,
                                 std::size_t max_output_frames = 1000000);
using MotionGraph = MotionGraphT<double>;
using MotionGraphState = MotionGraphStateT<double>;
using GraphLandmark = GraphLandmarkT<double>;
using MotionGraphSelector = MotionGraphSelectorT<double>;
} // namespace anima
