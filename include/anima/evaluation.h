// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "contact_schedule.h"
#include "features.h"
#include "geometry.h"
#include <chrono>
namespace anima {
struct MetricSample {
  std::size_t frame = 0;
  double time = 0;
  int element = -1; // Joint, attachment, collider, or vertex; declared by element_kind.
  double value = 0;
};
struct MetricSeries {
  std::string name, unit, element_kind, input_id, reference_id;
  std::vector<MetricSample> samples;
  std::map<std::string, std::string> settings;
};
struct MetricSummary {
  std::size_t count = 0;
  std::optional<double> mean, rms, minimum, maximum;
};
MetricSummary summarize(const MetricSeries &series);
std::map<std::size_t, MetricSummary> summarize_frames(const MetricSeries &series);
enum class AggregationWeight { Samples, Clips };
/// Every input series must have identical name, unit, element kind, and settings.
/// Samples weights all observations equally; Clips weights each nonempty clip
/// equally, including its mean square for RMS. Empty clips contribute no values.
MetricSummary summarize_dataset(const std::vector<MetricSeries> &series, AggregationWeight weight);
enum class EvaluationAlignment { None, FirstRootPlanar };
struct EvaluationOptions {
  std::vector<int> joints; // Empty selects all joints.
  int root = 0;
  EvaluationAlignment alignment = EvaluationAlignment::None;
  bool rotation_errors = true, derivatives = true;
  double length_scale = 1;       // Divide length quantities by this positive scale.
  std::string length_unit = "m"; // Unit after scaling; set explicitly for normalized measurements.
  std::vector<std::size_t> transition_frames; // Compare frame f with f-1; f > 0.
  std::vector<JointLimit> limits;
};
template <class S> struct EvaluationContextT {
  const SampledMotionT<S> *motion = nullptr, *reference = nullptr;
  const ContactScheduleT<S> *contacts = nullptr;
  std::vector<JointCollider> colliders;
  std::vector<GeometryT<S>> obstacles;
  EvaluationOptions options;
  std::string input_id, reference_id;
};
struct EvaluationResult {
  std::vector<MetricSeries> metrics;
  std::vector<std::string> warnings;
};
/// Matching skeletons and identical sample grids required for reference errors.
/// No implicit temporal or per-frame spatial alignment. FirstRootPlanar applies
/// one rigid XZ/yaw transform to the whole candidate sequence. Contact targets
/// and obstacles remain in the reference world frame. Rotation errors require
/// proper rigid world rotations. Derivatives use a local polynomial stencil.
template <class S> EvaluationResult evaluate_motion(const EvaluationContextT<S> &context);
/// Unweighted world target errors, one sample per supplied positional/orientation target.
template <class S>
std::vector<MetricSeries> target_residuals(const PoseT<S> &pose,
                                           const std::vector<IKTargetT<S>> &targets,
                                           double length_scale = 1, const std::string &unit = "m");
struct DetectionReport {
  std::size_t true_positive = 0, false_positive = 0, false_negative = 0, true_negative = 0;
  std::optional<double> precision, recall; // Undefined denominators remain absent.
};
/// Sampled contact occupancy at explicit times/joints, not interval-event matching.
/// Both tracks must cover the complete time range and contain current observations.
template <class S>
DetectionReport evaluate_contacts(const ContactTrackT<S> &predicted,
                                  const ContactTrackT<S> &reference,
                                  const std::vector<double> &times, const std::vector<int> &joints);
struct ContactBoundaryMatch {
  int joint;
  std::size_t predicted, reference;  // Original interval indices.
  double onset_error, release_error; // Predicted minus reference in seconds.
};
struct ContactBoundaryReport {
  std::vector<ContactBoundaryMatch> matches;
  std::vector<std::size_t> missed, extra;
};
/// Match ordered contact intervals separately on each joint within a tolerance
/// on both boundaries. Maximize matched count, then minimize absolute timing error.
template <class S>
ContactBoundaryReport contact_boundary_errors(const ContactTrackT<S> &predicted,
                                              const ContactTrackT<S> &reference, double tolerance,
                                              std::size_t max_cells = 1000000);
template <class S>
MetricSeries skinning_displacement(const Matrix<S> &positions, const Matrix<S> &reference,
                                   double length_scale = 1, const std::string &unit = "m");
template <class S>
MetricSeries trajectory_error(const Matrix<S> &positions, const Matrix<S> &reference,
                              const std::vector<double> &times, double length_scale = 1,
                              const std::string &unit = "m");
struct RetrievalReport {
  std::size_t returned = 0, relevant = 0;
  std::optional<double> precision, recall, reciprocal_rank;
};
template <class S>
RetrievalReport evaluate_retrieval(const SearchResultT<S> &result,
                                   const std::set<std::size_t> &relevant_rows);
template <class S>
using MetricFunctionT = std::function<std::vector<MetricSeries>(const EvaluationContextT<S> &)>;
template <class S> class MetricRegistryT {
public:
  void add(const std::string &name, MetricFunctionT<S> function);
  std::vector<std::string> names() const;
  EvaluationResult evaluate(const EvaluationContextT<S> &context,
                            const std::vector<std::string> &names) const;

private:
  std::map<std::string, MetricFunctionT<S>> functions_;
};
struct StageProfile {
  std::string name;
  std::vector<double> seconds;
  std::size_t numeric_payload_bytes = 0; // Caller-specified numerical storage, not process RSS.
};
/// Measures complete calls using steady_clock; warmups excluded. Exceptions propagate.
/// Stateful operations must reset inside the callable if repetitions should match.
StageProfile profile_stage(const std::string &name, const std::function<void()> &operation,
                           std::size_t repetitions = 1, std::size_t warmups = 0,
                           std::size_t numeric_payload_bytes = 0);
using EvaluationContext = EvaluationContextT<double>;
using MetricRegistry = MetricRegistryT<double>;
} // namespace anima
