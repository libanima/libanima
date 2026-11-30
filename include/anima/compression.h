// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include "motion.h"
#include <functional>
namespace anima {
namespace detail {
template <class S> struct CompressedData;
struct CompressionAccess;
} // namespace detail
struct CompressionOptions {
  double position_tolerance = 1e-4, angular_tolerance = 1e-3, scale_tolerance = 1e-4,
         morph_tolerance = 1e-4;
};
struct CompressionStats {
  std::size_t source_value_bytes = 0, encoded_value_bytes = 0, descriptor_bytes = 0;
  std::size_t constant_tracks = 0, quantized_tracks = 0, raw_tracks = 0;
  double max_position_error = 0, max_angular_error = 0, max_scale_error = 0, max_morph_error = 0;
};
/// Immutable uniform-time runtime clip. Constant tracks are stored once; dynamic
/// vectors use per-track 16-bit ranges, rotations use smallest-three 16-bit values.
/// Tracks that exceed the requested error at source samples retain raw values.
/// Storage counts exclude the shared skeleton, event/name metadata, allocator
/// overhead, and unused vector capacity. A short clip may be larger than its source.
template <class S> class CompressedMotionT {
public:
  CompressedMotionT() = default;
  const std::shared_ptr<const SkeletonT<S>> &skeleton() const;
  const std::vector<Event> &events() const;
  const std::string &name() const;
  double start() const;
  double interval() const;
  double duration() const;
  double end() const;
  std::size_t frames() const;
  const CompressionStats &statistics() const;

private:
  std::shared_ptr<const detail::CompressedData<S>> data_;
  friend struct detail::CompressionAccess;
};
/// Source samples are checked against decoded local TRS/morph values. This is
/// not a bound on world-space/skinned error or interpolated rotation error near
/// a 180-degree branch. Inspect application-relevant intermediate samples too.
template <class S>
CompressedMotionT<S> compress_motion(const SampledMotionT<S> &motion,
                                     const CompressionOptions &options = {});
/// A selected deformed surface, in the output coordinates of deform_mesh().
/// Empty vertices selects every vertex of this mesh. Duplicate mesh selections
/// or vertex indices are errors. Methods may differ between selected meshes.
struct CompressionSurface {
  std::size_t mesh = 0;
  std::vector<int> vertices;
  SkinningMethod method = SkinningMethod::LinearBlend;
};
struct CompressionQualityOptions {
  /// Empty selects every joint when check_joints is true. Positions include
  /// root placement; these are output/world coordinates, not local transforms.
  std::vector<int> joints;
  bool check_joints = true;
  std::vector<CompressionSurface> surfaces;
  double joint_tolerance = 1e-3, surface_tolerance = 1e-3;
  /// Split each source interval into this many equal pieces (at least two).
  /// Every source sample and the intermediate times are checked. Extra times
  /// must lie on the clip timeline. This is sampled validation, not a bound
  /// over the continuous interval. Increase density for fast or nonlinear motion.
  std::size_t subdivisions = 8;
  std::vector<double> extra_times;
  std::size_t max_validation_samples = 1000000, max_point_evaluations = 50000000;
};
struct CompressionQualityErrors {
  double max_joint_error = 0, max_surface_error = 0;
  double joint_time = 0, surface_time = 0;
  int joint = -1;
  /// Row in the selected surface-point output, in selection then vertex order.
  std::size_t surface_point = 0;
};
struct CompressionQualityReport {
  CompressionQualityErrors initial, final;
  std::size_t validation_samples = 0, selected_joints = 0, surface_points = 0;
  /// Previously quantized tracks replaced by source-valued raw tracks. Related
  /// constant/raw channels also regain their source values, but are not counted
  /// here. The encoded native format remains version one.
  std::size_t restored_tracks = 0;
  bool passed = false;
  /// Counts both original and decoded selected points over all validation passes.
  /// It excludes work inside custom evaluators and unselected mesh vertices.
  std::size_t point_evaluations = 0, validation_passes = 0;
};
template <class S> struct QualityCompressedMotionT {
  CompressedMotionT<S> motion;
  CompressionQualityReport report;
};
/// Optional N x 3 deformed point positions, with identical rows/order on every
/// call. The callable must be deterministic and must not mutate its inputs or
/// external state. It may use prepared Delta Mush or application deformation.
/// Callback computation and allocations are outside the numerical work budget.
template <class S> using CompressionPointEvaluatorT = std::function<Matrix<S>(const PoseT<S> &)>;
/// Start with ordinary local-space compression, then restore source tracks
/// that affect failing selected joints or surfaces. The returned report passes
/// both requested tolerances at the full validation grid, or the call throws.
/// Numerical roundoff can make an arbitrarily small tolerance unattainable.
/// With a custom evaluator, all tracks are conservatively restored on a surface
/// failure because its dependencies are unknown. surfaces must be empty here;
/// use the Character overload for built-in mesh selection. At least one joint
/// or surface point must be selected. No quality metadata is embedded in files;
/// retain this report with the source/selection when recording quality evidence.
template <class S>
QualityCompressedMotionT<S> compress_motion_quality(const SampledMotionT<S> &motion,
                                                    const CompressionQualityOptions &quality = {},
                                                    const CompressionOptions &local = {},
                                                    CompressionPointEvaluatorT<S> points = {});
/// Mesh selections use each requested LBS/DQS deformation, including morphs.
/// Selected skin influences, their ancestors, and morph tracks are restored
/// together when necessary. The source character and motion must be compatible.
template <class S>
QualityCompressedMotionT<S> compress_motion_quality(const CharacterT<S> &character,
                                                    const SampledMotionT<S> &motion,
                                                    const CompressionQualityOptions &quality = {},
                                                    const CompressionOptions &local = {});
/// Decode only the two bracketing frames, directly into the caller-owned pose.
/// No mutable cache is shared. Sampling the same clip concurrently is supported
/// with separate output poses. Clamp/loop and morph semantics match sample().
template <class S>
void sample(const CompressedMotionT<S> &motion, double time, PoseT<S> &output,
            Boundary boundary = Boundary::Clamp);
template <class S>
PoseT<S> sample(const CompressedMotionT<S> &motion, double time,
                Boundary boundary = Boundary::Clamp);
template <class S> class DeformationGeometryT;
enum class CompressionBoundStatus { WithinTolerance, ExceedsTolerance, Unresolved };
struct CompressionBoundReport {
  CompressionBoundStatus status = CompressionBoundStatus::Unresolved;
  double measured_max = 0, witness_time = 0;
  std::size_t witness_mesh = 0, witness_vertex = 0, intervals_checked = 0;
};
/// Compare every deformed vertex continuously on the editable source and its decoded
/// clock. A measured violation has a vertex/time witness. Exhausting the subdivision
/// budget or encountering a deformation ambiguity yields Unresolved.
template <class S>
CompressionBoundReport
certify_compression(const DeformationGeometryT<S> &geometry, const SampledMotionT<S> &source,
                    const CompressedMotionT<S> &packed, double tolerance,
                    std::size_t max_intervals = 100000, unsigned max_depth = 18);
using CompressedMotion = CompressedMotionT<double>;
using CompressedMotionf = CompressedMotionT<float>;
using QualityCompressedMotion = QualityCompressedMotionT<double>;
using QualityCompressedMotionf = QualityCompressedMotionT<float>;
} // namespace anima
