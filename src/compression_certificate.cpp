// SPDX-License-Identifier: MPL-2.0
#include <anima/compression.h>
#include <anima/deformation_geometry.h>
#include <anima/motion.h>
namespace anima {
template <class S>
CompressionBoundReport certify_compression(const DeformationGeometryT<S> &geometry,
                                           const SampledMotionT<S> &source,
                                           const CompressedMotionT<S> &packed, double tolerance,
                                           std::size_t budget, unsigned max_depth) {
  validate(source);
  const auto &character = geometry.character();
  if (!packed.skeleton() || !compatible(*source.skeleton, *packed.skeleton()) ||
      !compatible(*source.skeleton, *character.skeleton) || character.meshes.empty() ||
      source.start != packed.start() || source.interval != packed.interval() ||
      source.frames() != packed.frames() || !std::isfinite(tolerance) || tolerance < 0 ||
      max_depth > 64)
    throw std::invalid_argument("Invalid continuous compression comparison");
  CompressionBoundReport report;
  report.witness_time = source.start;
  auto measure = [&](double time, const PoseT<S> &a, const PoseT<S> &b) {
    double maximum = 0;
    for (std::size_t k = 0; k < character.meshes.size(); ++k) {
      const auto x = deform_geometry(geometry, a, k).positions;
      const auto y = deform_geometry(geometry, b, k).positions;
      for (Eigen::Index v = 0; v < x.rows(); ++v) {
        const double error =
            (x.row(v).template cast<double>() - y.row(v).template cast<double>()).norm();
        if (!std::isfinite(error))
          throw std::domain_error("Nonfinite deformed difference");
        maximum = std::max(maximum, error);
        if (error > report.measured_max) {
          report.measured_max = error;
          report.witness_time = time;
          report.witness_mesh = k;
          report.witness_vertex = static_cast<std::size_t>(v);
        }
      }
    }
    return maximum;
  };
  bool unresolved = false;
  auto inspect = [&](auto &&self, double lo, double hi, const PoseT<S> &x0, const PoseT<S> &x1,
                     const PoseT<S> &y0, const PoseT<S> &y1, unsigned depth) -> void {
    if (report.measured_max > tolerance)
      return;
    if (report.intervals_checked >= budget) {
      unresolved = true;
      return;
    }
    ++report.intervals_checked;
    const double mid = lo + (hi - lo) * .5;
    auto x = sample(source, mid), y = sample(packed, mid);
    const double error = measure(mid, x, y);
    if (error > tolerance)
      return;
    const auto dx = deformation_displacement_bound(geometry, x0, x1);
    const auto dy = deformation_displacement_bound(geometry, y0, y1);
    if (dx && dy && error + *dx + *dy <= tolerance)
      return;
    if (depth >= max_depth || mid <= lo || mid >= hi) {
      unresolved = true;
      return;
    }
    self(self, lo, mid, x0, x, y0, y, depth + 1);
    self(self, mid, hi, x, x1, y, y1, depth + 1);
  };
  auto x = sample(source, source.start), y = sample(packed, source.start);
  measure(source.start, x, y);
  double lo = source.start;
  for (std::size_t f = 1; f < source.frames() && report.measured_max <= tolerance; ++f) {
    const double hi =
        f + 1 == source.frames() ? source.end() : source.start + double(f) * source.interval;
    auto next_x = sample(source, hi), next_y = sample(packed, hi);
    measure(hi, next_x, next_y);
    inspect(inspect, lo, hi, x, next_x, y, next_y, 0);
    lo = hi;
    x = std::move(next_x);
    y = std::move(next_y);
  }
  report.status = report.measured_max > tolerance ? CompressionBoundStatus::ExceedsTolerance
                  : unresolved                    ? CompressionBoundStatus::Unresolved
                                                  : CompressionBoundStatus::WithinTolerance;
  return report;
}
template CompressionBoundReport certify_compression(const DeformationGeometryT<double> &,
                                                    const SampledMotionT<double> &,
                                                    const CompressedMotionT<double> &, double,
                                                    std::size_t, unsigned);
template CompressionBoundReport certify_compression(const DeformationGeometryT<float> &,
                                                    const SampledMotionT<float> &,
                                                    const CompressedMotionT<float> &, double,
                                                    std::size_t, unsigned);
} // namespace anima
