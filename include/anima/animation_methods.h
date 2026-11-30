// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "blending.h"
#include "delta_mush.h"
#include "methods.h"
namespace anima {
/// Both built-in blend adapters normalize nonnegative weights per joint after
/// multiplication by per-input masks. A zero-total joint keeps the first pose.
/// Empty masks (including an empty mask for an input) mean weight one.
template <class S> struct BlendRequestT {
  std::vector<PoseT<S>> poses;
  std::vector<S> weights;
  std::vector<std::vector<S>> masks;
};
enum class NormalOutput { PreserveInput, Geometric };
struct DeformationOptions {
  /// PreserveInput transports source normals; native fallback generates source
  /// normals if absent. Geometric recomputes normals from output triangles.
  NormalOutput normals = NormalOutput::Geometric;
  /// Preserve available tangent directions/handedness. False explicitly omits
  /// them. Prepared Delta Mush cannot preserve tangents when they are present.
  bool tangents = true;
};
template <class S> struct DeformationRequestT {
  const SkinnedMeshT<S> *mesh = nullptr; // Borrowed for the synchronous call.
  PoseT<S> pose;
  DeformationOptions options;
};
template <class S> struct DeformationResultT {
  DeformedMeshT<S> mesh;
  std::vector<int> rank_deficient_vertices; // Prepared Delta Mush diagnostics.
  bool rank_diagnostics_available = false;  // Distinguishes unmeasured from measured zero.
};
/// Each scalar channel has a stable name, physical unit, and coordinate frame.
/// Frame strings also identify the query root/heading convention. Equality is
/// ordered and exact; equal vector length does not establish comparability.
struct FeatureChannel {
  std::string name, unit, frame;
};
bool operator==(const FeatureChannel &, const FeatureChannel &);
bool operator!=(const FeatureChannel &, const FeatureChannel &);
template <class S> struct FeatureRequestT {
  const MotionAssetT<S> *asset = nullptr;
  double time = 0;
  FeatureOptions options;
  std::string length_unit = "m"; // Labels existing coordinates, does not rescale.
  /// Empty selects motion_feature_layout. Custom extractors may supply their
  /// own ordered schema; returned values and schema must match it exactly.
  std::vector<FeatureChannel> expected_layout;
};
template <class S> struct FeatureResultT {
  FeatureVectorT<S> values;
  std::vector<FeatureChannel> layout;
};
/// Matches motion_features exactly, including empty joint lists, window order,
/// query-centered heading coordinates, world root height, and trajectory order.
template <class S>
std::vector<FeatureChannel> motion_feature_layout(const MotionAssetT<S> &asset,
                                                  const FeatureOptions &options = {},
                                                  const std::string &length_unit = "m");
struct MetricLocation {
  std::size_t frame = 0;
  int element = -1;
};
bool operator==(const MetricLocation &, const MetricLocation &);
struct MetricDefinition {
  std::string name, unit, element_kind;
  std::map<std::string, std::string> settings;
  /// Exact expected observation locations, in order. Empty means no observed
  /// values, not an observed zero. Times are determined by the motion grid.
  std::vector<MetricLocation> samples;
};
bool operator==(const MetricDefinition &, const MetricDefinition &);
template <class S> struct MeasurementRequestT {
  EvaluationContextT<S> context;
  /// Absent selects motion_metric_layout. A present, empty vector explicitly
  /// requests no metrics. Custom schemas may use joint, attachment, collider,
  /// or frame element kinds (frame uses element -1).
  std::optional<std::vector<MetricDefinition>> expected_metrics;
};
/// Describes the metrics evaluate_motion will emit without computing values.
/// Missing high-order derivatives are omitted; unsupported contact observations
/// remain empty series. Native settings and observation ordering are preserved.
/// The adapter rejects obstacle data without colliders and contact annotations
/// on a different timeline rather than silently ignoring supplied inputs.
template <class S>
std::vector<MetricDefinition> motion_metric_layout(const EvaluationContextT<S> &context);

// Declared before adapter aliases. AnimationMethod finds these overloads by ADL.
template <class S> std::set<std::string> method_requirements(const BlendRequestT<S> &);
template <class S> std::set<std::string> method_requirements(const DeformationRequestT<S> &);
template <class S> std::set<std::string> method_requirements(const FeatureRequestT<S> &);
template <class S> std::set<std::string> method_requirements(const MeasurementRequestT<S> &);
template <class S> void check_method_result(const BlendRequestT<S> &, PoseT<S> &);
template <class S>
void check_method_result(const DeformationRequestT<S> &, DeformationResultT<S> &);
template <class S> void check_method_result(const FeatureRequestT<S> &, FeatureResultT<S> &);
template <class S> void check_method_result(const MeasurementRequestT<S> &, EvaluationResult &);
template <class S> MethodDiagnostics method_diagnostics(const BlendRequestT<S> &, const PoseT<S> &);
template <class S>
MethodDiagnostics method_diagnostics(const DeformationRequestT<S> &, const DeformationResultT<S> &);
template <class S>
MethodDiagnostics method_diagnostics(const FeatureRequestT<S> &, const FeatureResultT<S> &);
template <class S>
MethodDiagnostics method_diagnostics(const MeasurementRequestT<S> &, const EvaluationResult &);
template <class S> using BlendMethodAdapterT = AnimationMethod<BlendRequestT<S>, PoseT<S>>;
template <class S>
using DeformationMethodAdapterT = AnimationMethod<DeformationRequestT<S>, DeformationResultT<S>>;
template <class S>
using FeatureMethodAdapterT = AnimationMethod<FeatureRequestT<S>, FeatureResultT<S>>;
template <class S>
using MeasurementMethodAdapterT = AnimationMethod<MeasurementRequestT<S>, EvaluationResult>;
template <class S = double> BlendMethodAdapterT<S> make_weighted_blend_method();
/// Exactly two inputs. Shortest-arc SLERP differs from weighted quaternion averaging.
template <class S = double> BlendMethodAdapterT<S> make_pairwise_blend_method();
template <class S = double>
DeformationMethodAdapterT<S> make_deformation_method(SkinningMethod method);
/// Captures a copy of precomputed data. Geometry, topology, binding, and morph
/// shape must match the request. Requires geometric normals and rigid skin maps.
template <class S = double>
DeformationMethodAdapterT<S> make_delta_mush_method(const DeltaMushModelT<S> &model);
template <class S = double> FeatureMethodAdapterT<S> make_feature_method();
template <class S = double> MeasurementMethodAdapterT<S> make_measurement_method();
using BlendRequest = BlendRequestT<double>;
using BlendMethodAdapter = BlendMethodAdapterT<double>;
using DeformationRequest = DeformationRequestT<double>;
using DeformationResult = DeformationResultT<double>;
using DeformationMethodAdapter = DeformationMethodAdapterT<double>;
using FeatureRequest = FeatureRequestT<double>;
using FeatureResult = FeatureResultT<double>;
using FeatureMethodAdapter = FeatureMethodAdapterT<double>;
using MeasurementRequest = MeasurementRequestT<double>;
using MeasurementMethodAdapter = MeasurementMethodAdapterT<double>;
} // namespace anima
