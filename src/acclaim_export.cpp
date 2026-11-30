// SPDX-License-Identifier: MPL-2.0
#include "file_extension.h"
#include "file_set.h"
#include <algorithm>
#include <anima/acclaim.h>
#include <anima/kinematics.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>

namespace anima {
namespace {
using AxisList = std::vector<int>;
int axis_index(char a) {
  const auto i = std::string_view("xyz").find(a);
  if (i == std::string_view::npos)
    throw std::invalid_argument("Invalid Acclaim axis");
  return int(i);
}
Eigen::Vector3d angles_for(const Eigen::Quaterniond &q, const AxisList &axes) {
  Eigen::Vector3d angles = Eigen::Vector3d::Zero();
  if (axes.size() == 3) {
    const auto values = q.toRotationMatrix().eulerAngles(axes[2], axes[1], axes[0]);
    for (int i = 0; i < 3; ++i)
      angles[axes[2 - i]] = values[i];
  } else if (!axes.empty()) {
    auto first = q;
    if (axes.size() == 2) {
      const Eigen::Vector3d a = Eigen::Vector3d::Unit(axes[0]), b = Eigen::Vector3d::Unit(axes[1]);
      const Eigen::Vector3d v = q * a;
      angles[axes[1]] = std::atan2(b.cross(a).dot(v), a.dot(v));
      first = Eigen::AngleAxisd(-angles[axes[1]], b) * q;
    }
    angles[axes.front()] = 2 * std::atan2(first.vec()[axes.front()], first.w());
  }
  return angles;
}
long long grid_index(double time, double fps) {
  const double index = time * fps;
  if (!std::isfinite(index) || index < 0 ||
      index >= double(std::numeric_limits<long long>::max() - 1) ||
      std::abs(index - std::round(index)) > 1e-7)
    throw std::invalid_argument("AMC requires timings on the selected frame-number grid");
  return std::llround(index);
}
template <class S>
std::string encode_amc(const AcclaimRigT<S> &rig, const SampledMotionT<S> &motion, double fps) {
  validate(motion);
  if (!rig.skeleton || !compatible(*motion.skeleton, *rig.skeleton) ||
      rig.bones.size() != rig.skeleton->size() || !motion.events.empty() ||
      !motion.morph_weights.empty() || !std::isfinite(fps) || fps <= 0)
    throw std::invalid_argument("AMC requires an ASF-compatible skeletal motion and positive rate");
  const auto first = grid_index(motion.start, fps) + 1, stride = grid_index(motion.interval, fps);
  if (stride < 1 || (motion.frames() == 1 && stride != 1) ||
      motion.frames() - 1 > std::size_t((std::numeric_limits<long long>::max() - first) / stride))
    throw std::invalid_argument("Unrepresentable AMC frame numbers");
  const auto &joints = rig.skeleton->joints();
  std::vector<std::vector<std::size_t>> children(joints.size());
  std::vector<AxisList> rotation_axes(joints.size());
  std::vector<Eigen::Vector3d> free_translation(joints.size(), Eigen::Vector3d::Zero());
  for (std::size_t j = 0; j < joints.size(); ++j) {
    if (joints[j].parent >= 0)
      children[joints[j].parent].push_back(j);
    for (const auto &d : rig.bones[j].channels) {
      if (d.size() == 2 && d.front() == 'r')
        rotation_axes[j].push_back(axis_index(d[1]));
      if (d.size() == 2 && d.front() == 't')
        free_translation[j][axis_index(d[1])] = 1;
    }
  }
  const double eps = std::max(1e-10, 64 * double(std::numeric_limits<S>::epsilon()));
  std::ostringstream out;
  out << std::setprecision(17) << ":FULLY-SPECIFIED\n:RADIANS\n";
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const auto pose = motion.frame(f);
    out << first + static_cast<long long>(f) * stride << '\n';
    std::vector<double> lengths(joints.size(), -1.);
    for (int j : rig.skeleton->traversal()) {
      const auto &bone = rig.bones[j];
      if (std::find(bone.channels.begin(), bone.channels.end(), "l") != bone.channels.end()) {
        double num = 0, den = 0;
        for (auto child : children[j]) {
          const Eigen::Matrix3d inv =
              rig.bones[child].axis.template cast<double>().conjugate().toRotationMatrix() *
              rig.basis.transpose();
          const Eigen::Vector3d fixed = Eigen::Vector3d::Ones() - free_translation[child];
          const Eigen::Vector3d d =
              (inv * bone.direction.template cast<double>()).cwiseProduct(fixed);
          const Eigen::Vector3d t =
              (inv * pose[child].translation.template cast<double>()).cwiseProduct(fixed);
          den += d.squaredNorm();
          num += d.dot(t);
        }
        lengths[j] = den > eps * eps ? num / den : bone.length * rig.unit_scale;
        if (lengths[j] < -eps)
          throw std::invalid_argument("Negative ASF segment length");
        lengths[j] = std::max(0., lengths[j]);
      }
      const auto axis = bone.axis.template cast<double>();
      const Eigen::Matrix3d rotation = pose[j].rotation.template cast<double>().toRotationMatrix();
      const Eigen::Quaterniond q(axis.toRotationMatrix().transpose() * rig.basis.transpose() *
                                 rotation * rig.basis * axis.toRotationMatrix());
      const Eigen::Vector3d angles = angles_for(q, rotation_axes[j]);
      Eigen::Vector3d base = joints[j].rest.translation.template cast<double>();
      const int parent = joints[j].parent;
      if (parent >= 0 && lengths[parent] >= 0)
        base = lengths[parent] * rig.bones[parent].direction.template cast<double>();
      Eigen::Vector3d delta =
          rig.basis.transpose() * (pose[j].translation.template cast<double>() - base);
      if (parent >= 0)
        delta = axis.conjugate() * delta;
      if (bone.channels.empty())
        continue;
      out << bone.name;
      for (const auto &d : bone.channels) {
        if (d == "l")
          out << ' ' << lengths[j] / rig.unit_scale;
        else if (d[0] == 'r')
          out << ' ' << angles[axis_index(d[1])];
        else
          out << ' ' << delta[axis_index(d[1])] / rig.unit_scale;
      }
      out << '\n';
    }
  }
  auto bytes = out.str();
  std::istringstream check(bytes);
  AmcOptions options;
  options.fps = fps;
  options.max_file_bytes = bytes.size() + 1;
  options.max_transforms = motion.local.size();
  options.max_frames = motion.frames();
  const auto decoded = read_amc<S>(check, rig, options);
  for (std::size_t i = 0; i < motion.local.size(); ++i) {
    const auto &a = motion.local[i], &b = decoded.local[i];
    if ((a.translation - b.translation).norm() > S(eps) * (1 + a.translation.norm()) ||
        a.rotation.angularDistance(b.rotation) > S(eps) || !a.scale.isApprox(b.scale, S(eps)))
      throw std::invalid_argument("Pose exceeds the ASF degrees of freedom at frame " +
                                  std::to_string(i / joints.size()) + " joint " +
                                  joints[i % joints.size()].name);
  }
  return bytes;
}
} // namespace
template <class S>
void save_amc(const std::filesystem::path &output, const AcclaimRigT<S> &rig,
              const SampledMotionT<S> &motion, double fps) {
  if (fps == 0)
    fps = 1 / motion.interval;
  const auto data = encode_amc(rig, motion, fps);
  detail::StagedOutput staged(output);
  detail::write_file(staged.path(), data.data(), data.size());
  staged.commit();
}
template <class S>
void save_asf_amc(const std::filesystem::path &output, const std::filesystem::path &source_asf,
                  const SampledMotionT<S> &motion, const AsfOptions &options, double fps) {
  if (detail::file_extension(output) != ".amc")
    throw std::invalid_argument("Expected an AMC output path");
  detail::protect_inputs({std::filesystem::weakly_canonical(std::filesystem::absolute(source_asf))},
                         output);
  if (std::filesystem::file_size(source_asf) > options.max_file_bytes)
    throw std::length_error("ASF exceeds byte budget");
  std::ifstream stream(source_asf, std::ios::binary);
  if (!stream)
    throw std::runtime_error("Cannot open source ASF");
  std::ostringstream copy;
  copy << stream.rdbuf();
  if (stream.bad() || !copy || copy.tellp() < 0 ||
      static_cast<std::uintmax_t>(copy.tellp()) > options.max_file_bytes)
    throw std::runtime_error("Cannot copy source ASF");
  const auto data = copy.str();
  std::istringstream parser(data);
  const auto rig = read_asf<S>(parser, options);
  const auto encoded = encode_amc(rig, motion, fps == 0 ? 1 / motion.interval : fps);
  auto asf = output;
  asf.replace_extension(".asf");
  detail::OutputSet pair;
  const bool new_skeleton = !std::filesystem::exists(std::filesystem::symlink_status(asf));
  if (new_skeleton)
    detail::write_file(pair.add(asf), data.data(), data.size());
  const auto staged_amc = pair.add(output);
  detail::write_file(staged_amc, encoded.data(), encoded.size());
  auto lock = output;
  lock += ".libanima-lock";
  pair.commit(lock, [&] {
    detail::protect_inputs(
        {std::filesystem::weakly_canonical(std::filesystem::absolute(source_asf))}, output);
    if (new_skeleton) {
      if (std::filesystem::exists(std::filesystem::symlink_status(asf)))
        throw std::runtime_error("ASF destination became occupied during export");
    } else {
      if (!std::filesystem::is_regular_file(asf))
        throw std::invalid_argument("ASF companion must be a regular file");
      std::ifstream existing(asf, std::ios::binary);
      if (!existing ||
          !std::equal(data.begin(), data.end(), std::istreambuf_iterator<char>(existing),
                      std::istreambuf_iterator<char>()) ||
          existing.bad())
        throw std::invalid_argument("A different ASF occupies the companion path");
    }
  });
}
#define INSTANTIATE(S)                                                                             \
  template void save_amc(const std::filesystem::path &, const AcclaimRigT<S> &,                    \
                         const SampledMotionT<S> &, double);                                       \
  template void save_asf_amc(const std::filesystem::path &, const std::filesystem::path &,         \
                             const SampledMotionT<S> &, const AsfOptions &, double);
INSTANTIATE(float)
INSTANTIATE(double)
} // namespace anima
