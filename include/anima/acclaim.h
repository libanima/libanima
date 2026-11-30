// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "export_group.h"
#include "types.h"
#include <filesystem>
#include <istream>
#include <optional>
namespace anima {
struct AsfOptions {
  // Acclaim/CMU convention: stored lengths / :units length are inches.
  double length_unit_meters = .0254;
  std::optional<double> unit_scale; // Override the complete source-to-metre scale.
  Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
  std::size_t max_file_bytes = 268435456, max_joints = 4096;
};
struct AmcOptions {
  double fps = 120; // AMC has frame numbers, not a declared sampling frequency.
  std::size_t max_file_bytes = 268435456, max_frames = 1000000, max_transforms = 10000000;
  bool fill_missing_frames = false; // Sample every original frame number, interpolating gaps.
};
template <class S> struct AcclaimBoneT {
  std::string name;
  std::vector<std::string> channels;
  std::vector<std::pair<double, double>> limits; // Source angular units; not imposed on motion.
  Quat<S> axis = Quat<S>::Identity();
  Vec3<S> direction = Vec3<S>::Zero(); // Neutral segment direction in library coordinates.
  double length = 0;                   // ASF source units.
};
template <class S> struct AcclaimRigT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<AcclaimBoneT<S>> bones; // Indexed like skeleton; end sites have no channels.
  double unit_scale = 1, angle_scale = 1, declared_length_scale = 1;
  Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
};
using AcclaimRig = AcclaimRigT<double>;
/// ASF 1.10 hierarchy, bone axes, DOF order, limits, and leaf endpoints.
/// Supports rotations, root translations, and absolute segment length channels.
/// Nonroot translation extensions use the bone DOF axes.
template <class S = double> AcclaimRigT<S> read_asf(std::istream &, const AsfOptions & = {});
template <class S = double>
AcclaimRigT<S> load_asf(const std::filesystem::path &, const AsfOptions & = {});
/// Fully specified frames require every animated bone; sparse frames carry the
/// preceding values. Missing frame numbers can be interpolated with AmcOptions. Source
/// timing starts at (first_frame-1)/fps. :DEGREES/:RADIANS override ASF angles.
template <class S = double>
SampledMotionT<S> read_amc(std::istream &, const AcclaimRigT<S> &, const AmcOptions & = {});
template <class S = double>
SampledMotionT<S> load_amc(const std::filesystem::path &, const AcclaimRigT<S> &,
                           const AmcOptions & = {});
template <class S = double>
SampledMotionT<S> load_asf_amc(const std::filesystem::path &asf, const std::filesystem::path &amc,
                               const AsfOptions &skeleton = {}, const AmcOptions &motion = {}) {
  auto read = [&] { return load_amc<S>(amc, load_asf<S>(asf, skeleton), motion); };
  if (std::filesystem::absolute(asf).lexically_normal().parent_path() !=
      std::filesystem::absolute(amc).lexically_normal().parent_path())
    return read();
  SampledMotionT<S> result;
  inspect_export_group(amc, ExportGroup::AcclaimPair, [&] { result = read(); });
  return result;
}
/// Write motion in the supplied ASF degrees of freedom. An omitted source rate
/// uses the motion's sampling rate. Rejects unrepresentable channels before replacement.
template <class S>
void save_amc(const std::filesystem::path &output, const AcclaimRigT<S> &rig,
              const SampledMotionT<S> &motion, double fps = 0);
/// Publish a same-stem ASF and AMC pair. The supplied ASF retains its original
/// calibration, channel order, limits, units, and documentation. An existing same-stem ASF
/// must match the supplied skeleton file byte-for-byte.
template <class S>
void save_asf_amc(const std::filesystem::path &output_amc, const std::filesystem::path &source_asf,
                  const SampledMotionT<S> &motion, const AsfOptions &options = {}, double fps = 0);
} // namespace anima
