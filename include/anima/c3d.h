// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion_input.h"
#include <filesystem>
#include <functional>

namespace anima {
struct C3dOptions {
  std::optional<double> metres_per_unit;
  Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
  std::size_t max_file_bytes = 1024ull * 1024 * 1024, max_points_per_frame = 65535,
              max_samples = 10000000;
  std::size_t max_analog_values = 50000000;
};
struct C3dInfo {
  std::uint32_t first_frame = 0;
  std::size_t frames = 0;
  double interval = 0;
  std::vector<std::string> labels;
  std::vector<std::string> analog_labels, analog_units;
  std::size_t analog_samples_per_frame = 0;
  double analog_rate = 0;
};
struct C3dFrame {
  Matrix<double> positions;      // Marker rows in metres. Missing observations are NaN.
  std::vector<double> residuals; // Metres. Negative denotes a missing measurement.
  Matrix<double> analog;         // Subframe rows, channel columns, in calibrated units.
};
struct C3dCapture {
  C3dInfo info;
  std::vector<C3dFrame> frames;
};
/// Stream markers and calibrated analog subframes from integer or floating point C3D files.
/// The callback receives capture metadata and a zero-based point-frame index.
using C3dVisitor = std::function<void(const C3dInfo &, std::size_t, const C3dFrame &)>;
C3dInfo visit_c3d(const std::filesystem::path &, const C3dVisitor &,
                  const C3dOptions &options = {});
C3dCapture load_c3d(const std::filesystem::path &, const C3dOptions &options = {});
struct C3dBinding {
  std::string joint;
  Eigen::Vector3d offset = Eigen::Vector3d::Zero();
};
/// With no map, use exact marker/joint name matches. Explicit offsets are in
/// joint-local metres. Missing measurements are omitted from the fit.
template <class S>
JointObservationInputT<S> c3d_observations(const C3dCapture &capture,
                                           std::shared_ptr<const SkeletonT<S>> rig,
                                           const std::map<std::string, C3dBinding> &bindings = {});
} // namespace anima
