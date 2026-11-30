// SPDX-License-Identifier: MPL-2.0
#include "compression_internal.h"
#include <algorithm>
#include <anima/compression.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
namespace anima {

namespace {
using detail::PackedMode;
template <class S> S read_raw(const std::uint8_t *bytes, std::size_t offset) {
  S value;
  std::memcpy(&value, bytes + offset, sizeof(S));
  return value;
}
template <class S> void append_raw(std::vector<std::uint8_t> &bytes, S value) {
  const auto offset = bytes.size();
  bytes.resize(offset + sizeof(S));
  std::memcpy(bytes.data() + offset, &value, sizeof(S));
}
void append16(std::vector<std::uint8_t> &bytes, std::uint16_t value) {
  bytes.push_back(std::uint8_t(value));
  bytes.push_back(std::uint8_t(value >> 8));
}
std::uint16_t read16(const std::uint8_t *bytes, std::size_t offset) {
  return std::uint16_t(bytes[offset]) | (std::uint16_t(bytes[offset + 1]) << 8);
}
template <class S>
S scalar(const detail::CompressedData<S> &d, const detail::PackedTrack<S> &t, std::size_t frame,
         std::size_t k) {
  if (t.mode == PackedMode::Constant)
    return t.low[k];
  if (t.mode == PackedMode::Raw)
    return read_raw<S>(d.values(), t.offset + (frame * t.width + k) * sizeof(S));
  return S(double(t.low[k]) + double(t.range[k]) *
                                  double(read16(d.values(), t.offset + 2 * (frame * t.width + k))) /
                                  65535.);
}
template <PackedMode Mode, class S>
void interpolate_values(const detail::CompressedData<S> &d, const detail::PackedTrack<S> &t,
                        std::size_t a, std::size_t b, S weight, S *out) {
  constexpr std::size_t stride = Mode == PackedMode::Raw ? sizeof(S) : 2;
  const auto first = t.offset + a * t.width * stride;
  const auto second = t.offset + b * t.width * stride;
  for (std::size_t k = 0; k < t.width; ++k) {
    S x, y;
    if constexpr (Mode == PackedMode::Raw) {
      x = read_raw<S>(d.values(), first + k * stride);
      y = read_raw<S>(d.values(), second + k * stride);
    } else {
      x = S(double(t.low[k]) +
            double(t.range[k]) * double(read16(d.values(), first + k * stride)) / 65535.);
      y = S(double(t.low[k]) +
            double(t.range[k]) * double(read16(d.values(), second + k * stride)) / 65535.);
    }
    out[k] = (1 - weight) * x + weight * y;
  }
}
template <class S>
void sample_values(const detail::CompressedData<S> &d, const detail::PackedTrack<S> &t,
                   std::size_t a, std::size_t b, S weight, S *out) {
  // Dispatch once for a vector/morph track, not once per component and endpoint.
  switch (t.mode) {
  case PackedMode::Constant:
    std::copy(t.low.begin(), t.low.end(), out);
    break;
  case PackedMode::Raw:
    interpolate_values<PackedMode::Raw>(d, t, a, b, weight, out);
    break;
  case PackedMode::Quantized:
    interpolate_values<PackedMode::Quantized>(d, t, a, b, weight, out);
    break;
  default:
    throw std::invalid_argument("Invalid packed scalar track mode");
  }
}
template <class S>
Quat<S> rotation(const detail::CompressedData<S> &d, const detail::PackedTrack<S> &t,
                 std::size_t frame) {
  Quat<S> q;
  if (t.mode != PackedMode::Quaternion) {
    for (int k = 0; k < 4; ++k)
      q.coeffs()[k] = scalar(d, t, frame, k);
    // sample() passes this through the same normalized SLERP as SampledMotion.
    // Avoid extra normalization of restored source quaternions before SLERP.
    return q;
  }
  const auto offset = t.offset + 7 * frame;
  const int largest = d.values()[offset];
  double sum = 0;
  int stored = 0;
  for (int k = 0; k < 4; ++k)
    if (k != largest) {
      double v =
          (double(read16(d.values(), offset + 1 + 2 * stored++)) / 65535. * 2 - 1) / std::sqrt(2.);
      q.coeffs()[k] = S(v);
      sum += v * v;
    }
  q.coeffs()[largest] = S(std::sqrt(std::max(0., 1 - sum)));
  return normalized(q);
}
template <class S> struct SampleFrames {
  std::size_t first, second;
  S weight;
};
template <class S>
SampleFrames<S> sample_frames(const detail::CompressedData<S> &d, double time, Boundary boundary) {
  if (!std::isfinite(time) || !std::isfinite(time - d.start))
    throw std::invalid_argument("Nonfinite compressed sample time");
  if (boundary != Boundary::Clamp && boundary != Boundary::Loop)
    throw std::invalid_argument("Invalid sample boundary");
  double t = time - d.start, duration = (d.frames - 1) * d.interval;
  if (boundary == Boundary::Loop && duration > 0) {
    t = std::fmod(t, duration);
    if (t < 0)
      t += duration;
  } else
    t = std::clamp(t, 0., duration);
  const double x = t / d.interval;
  const auto a = std::min(std::size_t(std::floor(x)), d.frames - 1),
             b = std::min(a + 1, d.frames - 1);
  return {a, b, S(x - a)};
}
template <class S>
TransformT<S> sample_joint(const detail::CompressedData<S> &d, std::size_t joint,
                           const SampleFrames<S> &frames) {
  TransformT<S> out;
  sample_values(d, d.tracks[3 * joint], frames.first, frames.second, frames.weight,
                out.translation.data());
  sample_values(d, d.tracks[3 * joint + 2], frames.first, frames.second, frames.weight,
                out.scale.data());
  const auto &r = d.tracks[3 * joint + 1];
  // A constant track represents one orientation at every time. Normalize it
  // once, including restored source coefficients that are only nearly unit.
  out.rotation = r.mode == PackedMode::Constant
                     ? normalized(rotation(d, r, 0))
                     : slerp(rotation(d, r, frames.first), rotation(d, r, frames.second),
                             frames.weight);
  return out;
}
template <class S>
detail::PackedTrack<S> encode(detail::CompressedData<S> &d, const Matrix<S> &values,
                              double tolerance, bool quaternion, bool force_raw = false) {
  detail::PackedTrack<S> t;
  t.offset = d.bytes.size();
  t.width = std::size_t(values.cols());
  bool constant = true;
  for (Eigen::Index f = 1; f < values.rows(); ++f) {
    if (quaternion) {
      Quat<S> a, b;
      a.coeffs() = values.row(0).transpose();
      b.coeffs() = values.row(f).transpose();
      if (a.angularDistance(b) > S(0))
        constant = false;
    } else if (!(values.row(f).array() == values.row(0).array()).all())
      constant = false;
  }
  if (constant) {
    for (Eigen::Index k = 0; k < values.cols(); ++k)
      t.low.push_back(values(0, k));
    ++d.stats.constant_tracks;
  } else {
    t.mode = quaternion ? PackedMode::Quaternion : PackedMode::Quantized;
    bool valid = !force_raw;
    if (quaternion && !force_raw) {
      for (Eigen::Index f = 0; f < values.rows(); ++f) {
        Quat<S> q;
        q.coeffs() = values.row(f).transpose();
        q = normalized(q);
        Eigen::Index largest;
        q.coeffs().cwiseAbs().maxCoeff(&largest);
        if (q.coeffs()[largest] < 0)
          q.coeffs() *= S(-1);
        d.bytes.push_back(std::uint8_t(largest));
        for (int k = 0; k < 4; ++k)
          if (k != largest) {
            double x = (double(q.coeffs()[k]) * std::sqrt(2.) + 1) * .5;
            append16(d.bytes, std::uint16_t(std::llround(std::clamp(x, 0., 1.) * 65535.)));
          }
      }
    } else if (!force_raw) {
      for (Eigen::Index k = 0; k < values.cols(); ++k) {
        S lo = values.col(k).minCoeff(), hi = values.col(k).maxCoeff();
        t.low.push_back(lo);
        t.range.push_back(hi - lo);
        valid &= std::isfinite(t.range.back());
      }
      if (valid)
        for (Eigen::Index f = 0; f < values.rows(); ++f)
          for (Eigen::Index k = 0; k < values.cols(); ++k) {
            double x = t.range[k] == 0
                           ? 0
                           : (double(values(f, k)) - double(t.low[k])) / double(t.range[k]);
            append16(d.bytes, std::uint16_t(std::llround(std::clamp(x, 0., 1.) * 65535.)));
          }
    }
    if (valid)
      for (Eigen::Index f = 0; f < values.rows(); ++f) {
        double error = 0;
        if (quaternion) {
          Quat<S> q;
          q.coeffs() = values.row(f).transpose();
          error = q.angularDistance(rotation(d, t, f));
        } else
          for (Eigen::Index k = 0; k < values.cols(); ++k)
            error = std::hypot(error, double(scalar(d, t, f, k)) - double(values(f, k)));
        if (error > tolerance) {
          valid = false;
          break;
        }
      }
    if (!valid) {
      d.bytes.resize(t.offset);
      t.mode = PackedMode::Raw;
      t.low.clear();
      t.range.clear();
      for (Eigen::Index f = 0; f < values.rows(); ++f)
        for (Eigen::Index k = 0; k < values.cols(); ++k)
          append_raw(d.bytes, values(f, k));
      ++d.stats.raw_tracks;
    } else
      ++d.stats.quantized_tracks;
  }
  d.stats.descriptor_bytes += sizeof(t) + sizeof(S) * (t.low.size() + t.range.size());
  return t;
}
} // namespace
template <class S>
const std::shared_ptr<const SkeletonT<S>> &CompressedMotionT<S>::skeleton() const {
  return detail::CompressionAccess::get(*this).skeleton;
}
template <class S> const std::vector<Event> &CompressedMotionT<S>::events() const {
  return detail::CompressionAccess::get(*this).events;
}
template <class S> const std::string &CompressedMotionT<S>::name() const {
  return detail::CompressionAccess::get(*this).name;
}
template <class S> double CompressedMotionT<S>::start() const {
  return detail::CompressionAccess::get(*this).start;
}
template <class S> double CompressedMotionT<S>::interval() const {
  return detail::CompressionAccess::get(*this).interval;
}
template <class S> double CompressedMotionT<S>::duration() const {
  return (frames() - 1) * interval();
}
template <class S> double CompressedMotionT<S>::end() const {
  return start() + duration();
}
template <class S> std::size_t CompressedMotionT<S>::frames() const {
  return detail::CompressionAccess::get(*this).frames;
}
template <class S> const CompressionStats &CompressedMotionT<S>::statistics() const {
  return detail::CompressionAccess::get(*this).stats;
}
namespace {
template <class S>
CompressedMotionT<S> compress_impl(const SampledMotionT<S> &m, const CompressionOptions &o,
                                   const std::vector<bool> &restore = {}) {
  validate(m);
  for (double t : {o.position_tolerance, o.angular_tolerance, o.scale_tolerance, o.morph_tolerance})
    if (!std::isfinite(t) || t < 0)
      throw std::invalid_argument("Invalid compression tolerance");
  auto d = std::make_shared<detail::CompressedData<S>>();
  d->skeleton = m.skeleton;
  d->events = m.events;
  d->name = m.name;
  d->start = m.start;
  d->interval = m.interval;
  d->frames = m.frames();
  d->stats.source_value_bytes = m.frames() * m.skeleton->size() * 10 * sizeof(S);
  for (std::size_t j = 0; j < m.skeleton->size(); ++j)
    for (int property = 0; property < 3; ++property) {
      Matrix<S> values(m.frames(), property == 1 ? 4 : 3);
      for (std::size_t f = 0; f < m.frames(); ++f) {
        const auto &t = m.frame(f)[j];
        if (property == 0)
          values.row(f) = t.translation.transpose();
        else if (property == 1)
          values.row(f) = (!restore.empty() && restore[3 * j + property])
                              ? t.rotation.coeffs().transpose().eval()
                              : normalized(t.rotation).coeffs().transpose().eval();
        else
          values.row(f) = t.scale.transpose();
      }
      d->tracks.push_back(encode(*d, values,
                                 property == 0   ? o.position_tolerance
                                 : property == 1 ? o.angular_tolerance
                                                 : o.scale_tolerance,
                                 property == 1, !restore.empty() && restore[3 * j + property]));
    }
  for (const auto &entry : m.morph_weights) {
    d->morph_nodes.push_back(entry.first);
    const bool raw = !restore.empty() && restore[d->tracks.size()];
    d->tracks.push_back(encode(*d, entry.second, o.morph_tolerance, false, raw));
    d->stats.source_value_bytes += std::size_t(entry.second.size()) * sizeof(S);
  }
  d->stats.encoded_value_bytes = d->bytes.size();
  auto result = detail::CompressionAccess::make(d);
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto pose = sample(result, m.start + f * m.interval);
    for (std::size_t j = 0; j < m.skeleton->size(); ++j) {
      d->stats.max_position_error =
          std::max(d->stats.max_position_error,
                   double((pose.local[j].translation - m.frame(f)[j].translation).norm()));
      d->stats.max_angular_error =
          std::max(d->stats.max_angular_error,
                   double(pose.local[j].rotation.angularDistance(m.frame(f)[j].rotation)));
      d->stats.max_scale_error = std::max(
          d->stats.max_scale_error, double((pose.local[j].scale - m.frame(f)[j].scale).norm()));
    }
    for (const auto &entry : m.morph_weights) {
      double error = 0;
      for (Eigen::Index k = 0; k < entry.second.cols(); ++k)
        error = std::hypot(error, double(pose.morph_weights.at(entry.first)[k]) -
                                      double(entry.second(f, k)));
      d->stats.max_morph_error = std::max(d->stats.max_morph_error, error);
    }
  }
  return result;
}
} // namespace
template <class S>
CompressedMotionT<S> compress_motion(const SampledMotionT<S> &m, const CompressionOptions &o) {
  return compress_impl(m, o);
}
template <class S>
void sample(const CompressedMotionT<S> &clip, double time, PoseT<S> &out, Boundary boundary) {
  const auto &d = detail::CompressionAccess::get(clip);
  const auto frames = sample_frames(d, time, boundary);
  out.skeleton = d.skeleton;
  out.local.resize(d.skeleton->size());
  for (auto it = out.morph_weights.begin(); it != out.morph_weights.end();) {
    if (std::find(d.morph_nodes.begin(), d.morph_nodes.end(), it->first) == d.morph_nodes.end())
      it = out.morph_weights.erase(it);
    else
      ++it;
  }
  for (std::size_t j = 0; j < out.local.size(); ++j)
    out.local[j] = sample_joint(d, j, frames);
  for (std::size_t i = 0; i < d.morph_nodes.size(); ++i) {
    const auto &track = d.tracks[3 * out.local.size() + i];
    auto &v = out.morph_weights[d.morph_nodes[i]];
    v.resize(track.width);
    sample_values(d, track, frames.first, frames.second, frames.weight, v.data());
  }
}
template <class S> PoseT<S> sample(const CompressedMotionT<S> &m, double time, Boundary boundary) {
  PoseT<S> out;
  sample(m, time, out, boundary);
  return out;
}
namespace {
template <class S>
void restore_ancestors(const SkeletonT<S> &s, int joint, std::vector<bool> &restore) {
  while (joint >= 0) {
    for (int k = 0; k < 3; ++k)
      restore[3 * std::size_t(joint) + k] = true;
    joint = s.joints()[std::size_t(joint)].parent;
  }
}
template <class S>
QualityCompressedMotionT<S>
quality_impl(const SampledMotionT<S> &m, const CompressionQualityOptions &o,
             const CompressionOptions &local, CompressionPointEvaluatorT<S> points,
             const std::vector<bool> &surface_dependencies) {
  validate(m);
  for (double tolerance : {o.joint_tolerance, o.surface_tolerance})
    if (!std::isfinite(tolerance) || tolerance < 0)
      throw std::invalid_argument(
          "Character compression tolerances must be finite and nonnegative");
  if (o.subdivisions < 2 || !o.max_validation_samples || !o.max_point_evaluations ||
      (!o.check_joints && !o.joints.empty()))
    throw std::invalid_argument("Invalid character compression sampling/selection settings");
  if (m.frames() - 1 > (o.max_validation_samples - 1) / o.subdivisions)
    throw std::length_error("Character compression validation sample budget exceeded");
  const auto regular_count = (m.frames() - 1) * o.subdivisions + 1;
  if (o.extra_times.size() > o.max_validation_samples - regular_count)
    throw std::length_error("Character compression validation sample budget exceeded");
  std::vector<double> times;
  times.reserve(regular_count + o.extra_times.size());
  for (std::size_t f = 0; f + 1 < m.frames(); ++f)
    for (std::size_t k = 0; k < o.subdivisions; ++k) {
      const double t = m.start + (double(f) + double(k) / double(o.subdivisions)) * m.interval;
      if (!std::isfinite(t) || (!times.empty() && t <= times.back()))
        throw std::invalid_argument(
            "Character compression time subdivisions are not representable");
      times.push_back(t);
    }
  if (!times.empty() && m.end() <= times.back())
    throw std::invalid_argument("Character compression time subdivisions are not representable");
  times.push_back(m.end());
  for (double time : o.extra_times) {
    if (!std::isfinite(time) || time < m.start || time > m.end())
      throw std::invalid_argument("Character compression extra time is outside the source clip");
    times.push_back(time);
  }
  std::sort(times.begin(), times.end());
  times.erase(std::unique(times.begin(), times.end()), times.end());
  std::vector<int> joints = o.joints;
  if (o.check_joints && joints.empty()) {
    joints.resize(m.skeleton->size());
    std::iota(joints.begin(), joints.end(), 0);
  }
  std::set<int> unique;
  for (int joint : joints)
    if (joint < 0 || std::size_t(joint) >= m.skeleton->size() || !unique.insert(joint).second)
      throw std::invalid_argument("Invalid or duplicate character compression joint selection");
  if (joints.empty() && !points)
    throw std::invalid_argument("Character compression requires joints or surface points");
  auto clip = compress_impl(m, local);
  const auto &data = detail::CompressionAccess::get(clip);
  std::vector<PackedMode> initial_modes;
  for (const auto &track : data.tracks)
    initial_modes.push_back(track.mode);
  std::vector<bool> restore(data.tracks.size(), false);
  CompressionQualityReport report;
  report.validation_samples = times.size();
  report.selected_joints = joints.size();
  std::size_t remaining = o.max_point_evaluations;
  std::optional<Eigen::Index> point_count;
  auto consume = [&](std::size_t count) {
    if (count > remaining / 2)
      throw std::length_error("Character compression point evaluation budget exceeded");
    remaining -= 2 * count;
  };
  auto measure = [&](const CompressedMotionT<S> &candidate) {
    ++report.validation_passes;
    CompressionQualityErrors errors;
    errors.joint_time = errors.surface_time = m.start;
    PoseT<S> original, decoded;
    for (double time : times) {
      consume(joints.size());
      sample(m, time, original);
      sample(candidate, time, decoded);
      if (!joints.empty()) {
        const auto a = joint_positions(original), b = joint_positions(decoded);
        for (int joint : joints) {
          const double error =
              (a[std::size_t(joint)] - b[std::size_t(joint)]).template cast<double>().norm();
          if (!std::isfinite(error))
            throw std::runtime_error("Character compression produced nonfinite joint positions");
          if (error > errors.max_joint_error) {
            errors.max_joint_error = error;
            errors.joint_time = time;
            errors.joint = joint;
          }
          if (error > o.joint_tolerance)
            restore_ancestors(*m.skeleton, joint, restore);
        }
      }
      if (points) {
        const Matrix<S> a = points(original), b = points(decoded);
        if (a.cols() != 3 || b.cols() != 3 || a.rows() != b.rows() || !a.allFinite() ||
            !b.allFinite() || (point_count && a.rows() != *point_count))
          throw std::invalid_argument(
              "Character compression evaluator must return stable finite N x 3 points");
        point_count = a.rows();
        report.surface_points = std::size_t(a.rows());
        if (a.rows() == 0 && joints.empty())
          throw std::invalid_argument("Character compression requires at least one selected point");
        consume(std::size_t(a.rows()));
        for (Eigen::Index row = 0; row < a.rows(); ++row) {
          const double error = (a.row(row) - b.row(row)).template cast<double>().norm();
          if (!std::isfinite(error))
            throw std::runtime_error("Character compression produced nonfinite surface error");
          if (error > errors.max_surface_error) {
            errors.max_surface_error = error;
            errors.surface_time = time;
            errors.surface_point = std::size_t(row);
          }
          if (error > o.surface_tolerance) {
            if (surface_dependencies.empty())
              std::fill(restore.begin(), restore.end(), true);
            else
              for (std::size_t track = 0; track < restore.size(); ++track)
                restore[track] = restore[track] || surface_dependencies[track];
          }
        }
      }
    }
    return errors;
  };
  report.initial = report.final = measure(clip);
  auto passed = [&](const CompressionQualityErrors &e) {
    return e.max_joint_error <= o.joint_tolerance && e.max_surface_error <= o.surface_tolerance;
  };
  while (!passed(report.final)) {
    const auto previous = restore;
    clip = compress_impl(m, local, restore);
    report.final = measure(clip);
    if (!passed(report.final) && previous == restore)
      throw std::runtime_error(
          "Character compression tolerance is below the restored-source numerical error");
  }
  for (std::size_t track = 0; track < restore.size(); ++track)
    if (restore[track] && (initial_modes[track] == PackedMode::Quantized ||
                           initial_modes[track] == PackedMode::Quaternion))
      ++report.restored_tracks;
  report.passed = passed(report.final);
  report.point_evaluations = o.max_point_evaluations - remaining;
  if (!report.passed)
    throw std::runtime_error(
        "Character compression tolerance is below the restored-source numerical error");
  return {std::move(clip), report};
}
} // namespace
template <class S>
QualityCompressedMotionT<S>
compress_motion_quality(const SampledMotionT<S> &m, const CompressionQualityOptions &o,
                        const CompressionOptions &local, CompressionPointEvaluatorT<S> points) {
  if (!o.surfaces.empty())
    throw std::invalid_argument("Mesh selections require the character compression overload");
  return quality_impl(m, o, local, std::move(points), {});
}
template <class S>
QualityCompressedMotionT<S>
compress_motion_quality(const CharacterT<S> &character, const SampledMotionT<S> &m,
                        const CompressionQualityOptions &o, const CompressionOptions &local) {
  validate(character);
  validate(m);
  if (!compatible(*character.skeleton, *m.skeleton))
    throw std::invalid_argument(
        "Character compression requires compatible character and motion skeletons");
  std::vector<CompressionSurface> selections = o.surfaces;
  std::set<std::size_t> meshes;
  std::vector<bool> dependencies(3 * m.skeleton->size() + m.morph_weights.size(), false);
  std::size_t count = 0;
  for (auto &selection : selections) {
    if (selection.mesh >= character.meshes.size() || !meshes.insert(selection.mesh).second ||
        (selection.method != SkinningMethod::LinearBlend &&
         selection.method != SkinningMethod::DualQuaternion))
      throw std::invalid_argument("Invalid or duplicate character compression mesh selection");
    const auto &mesh = character.meshes[selection.mesh];
    if (selection.vertices.empty()) {
      selection.vertices.resize(std::size_t(mesh.positions.rows()));
      std::iota(selection.vertices.begin(), selection.vertices.end(), 0);
    }
    std::set<int> vertices;
    for (int vertex : selection.vertices) {
      if (vertex < 0 || vertex >= mesh.positions.rows() || !vertices.insert(vertex).second)
        throw std::invalid_argument("Invalid or duplicate character compression vertex selection");
      if (mesh.joint_nodes.empty()) {
        if (mesh.mesh_node >= 0)
          restore_ancestors(*m.skeleton, mesh.mesh_node, dependencies);
      } else {
        for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
          if (mesh.weights(vertex, Eigen::Index(j)) > 0)
            restore_ancestors(*m.skeleton, mesh.joint_nodes[j], dependencies);
      }
    }
    std::size_t track = 3 * m.skeleton->size();
    for (const auto &morph : m.morph_weights) {
      if (morph.first == mesh.mesh_node)
        dependencies[track] = true;
      ++track;
    }
    if (count > o.max_point_evaluations ||
        selection.vertices.size() > o.max_point_evaluations - count)
      throw std::length_error("Character compression surface selection exceeds point budget");
    count += selection.vertices.size();
  }
  CompressionPointEvaluatorT<S> evaluator;
  if (!selections.empty())
    evaluator = [&character, selections, count](const PoseT<S> &pose) {
      Matrix<S> positions(Eigen::Index(count), 3);
      Eigen::Index row = 0;
      for (const auto &selection : selections) {
        const auto output = deform_mesh(character.meshes[selection.mesh], pose, selection.method);
        for (int vertex : selection.vertices)
          positions.row(row++) = output.positions.row(vertex);
      }
      return positions;
    };
  return quality_impl(m, o, local, std::move(evaluator), dependencies);
}
namespace detail {
template <class S>
TransformT<S> sample_compressed_joint(const CompressedMotionT<S> &clip, std::size_t joint,
                                     double time, Boundary boundary) {
  const auto &d = CompressionAccess::get(clip);
  if (joint >= d.skeleton->size())
    throw std::out_of_range("Compressed sample joint is outside the skeleton");
  return sample_joint(d, joint, sample_frames(d, time, boundary));
}
template TransformT<float> sample_compressed_joint(const CompressedMotionT<float> &, std::size_t,
                                                    double, Boundary);
template TransformT<double> sample_compressed_joint(const CompressedMotionT<double> &, std::size_t,
                                                     double, Boundary);
template <class S>
CompressedMotionT<S> restore_compressed_data(std::shared_ptr<CompressedData<S>> d) {
  auto fail = [] { throw std::invalid_argument("Invalid packed motion data"); };
  auto product = [](std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
      throw std::length_error("Packed motion size overflow");
    return a * b;
  };
  if (!d->skeleton || !d->frames || !std::isfinite(d->start) || !std::isfinite(d->interval) ||
      d->interval <= 0)
    fail();
  const double duration = double(d->frames - 1) * d->interval, end = d->start + duration;
  if (!std::isfinite(duration) || !std::isfinite(end) ||
      (d->frames > 1 && (d->start + d->interval <= d->start || end - d->interval >= end)))
    fail();
  for (double e : {d->stats.max_position_error, d->stats.max_angular_error,
                   d->stats.max_scale_error, d->stats.max_morph_error})
    if (!std::isfinite(e) || e < 0)
      fail();
  for (const auto &e : d->events)
    if (e.name.empty() || !std::isfinite(e.begin) || !std::isfinite(e.end) || e.begin > e.end ||
        e.begin < d->start - 1e-9 || e.end > end + 1e-9)
      fail();
  const auto bones = d->skeleton->size();
  if (d->tracks.size() != product(3, bones) + d->morph_nodes.size())
    fail();
  int previous = -1;
  for (int n : d->morph_nodes) {
    if (n <= previous || n < 0 || std::size_t(n) >= bones)
      fail();
    previous = n;
  }
  std::size_t offset = 0, values = 0;
  for (std::size_t i = 0; i < d->tracks.size(); ++i) {
    const auto &t = d->tracks[i];
    bool quat = i < 3 * bones && i % 3 == 1;
    if (!t.width || (i < 3 * bones && t.width != (quat ? 4u : 3u)) || t.offset != offset)
      fail();
    if (t.width > std::numeric_limits<std::size_t>::max() - values)
      fail();
    values += t.width;
    if (t.mode == PackedMode::Constant) {
      if (t.low.size() != t.width || !t.range.empty())
        fail();
      ++d->stats.constant_tracks;
    } else if (t.mode == PackedMode::Quantized) {
      if (quat || t.low.size() != t.width || t.range.size() != t.width)
        fail();
      ++d->stats.quantized_tracks;
    } else if (t.mode == PackedMode::Raw || t.mode == PackedMode::Quaternion) {
      if (!t.low.empty() || !t.range.empty() || (t.mode == PackedMode::Quaternion && !quat))
        fail();
      if (t.mode == PackedMode::Raw)
        ++d->stats.raw_tracks;
      else
        ++d->stats.quantized_tracks;
    } else
      fail();
    for (auto v : t.low)
      if (!std::isfinite(v))
        fail();
    for (std::size_t k = 0; k < t.range.size(); ++k)
      if (!std::isfinite(t.range[k]) || t.range[k] < 0 ||
          !std::isfinite(double(t.low[k]) + double(t.range[k])) ||
          std::abs(double(t.low[k]) + double(t.range[k])) > std::numeric_limits<S>::max())
        fail();
    const auto size =
        t.mode == PackedMode::Constant
            ? 0
            : product(d->frames, t.mode == PackedMode::Quaternion
                                     ? 7
                                     : product(t.width, t.mode == PackedMode::Raw ? sizeof(S) : 2));
    if (offset > d->byte_size() || size > d->byte_size() - offset)
      fail();
    offset += size;
    const auto frames = t.mode == PackedMode::Constant ? 1 : d->frames;
    if (t.mode == PackedMode::Quaternion) {
      for (std::size_t f = 0; f < frames; ++f)
        if (d->values()[t.offset + 7 * f] > 3)
          fail();
    } else if (t.mode == PackedMode::Raw || t.mode == PackedMode::Constant) {
      for (std::size_t f = 0; f < frames; ++f) {
        double norm = 0;
        for (std::size_t k = 0; k < t.width; ++k) {
          const S v = scalar(*d, t, f, k);
          if (!std::isfinite(v))
            fail();
          if (quat)
            norm += double(v) * double(v);
        }
        if (quat && std::abs(norm - 1) > 1e-4)
          fail();
      }
    }
    d->stats.descriptor_bytes += sizeof(t) + sizeof(S) * (t.low.size() + t.range.size());
  }
  if (offset != d->byte_size())
    fail();
  d->stats.source_value_bytes = product(product(values, d->frames), sizeof(S));
  d->stats.encoded_value_bytes = offset;
  return CompressionAccess::make(std::move(d));
}
template CompressedMotionT<float> restore_compressed_data(std::shared_ptr<CompressedData<float>>);
template CompressedMotionT<double> restore_compressed_data(std::shared_ptr<CompressedData<double>>);
} // namespace detail
#define I(S)                                                                                       \
  template class CompressedMotionT<S>;                                                             \
  template CompressedMotionT<S> compress_motion(const SampledMotionT<S> &,                         \
                                                const CompressionOptions &);                       \
  template QualityCompressedMotionT<S> compress_motion_quality(                                    \
      const SampledMotionT<S> &, const CompressionQualityOptions &, const CompressionOptions &,    \
      CompressionPointEvaluatorT<S>);                                                              \
  template QualityCompressedMotionT<S> compress_motion_quality(                                    \
      const CharacterT<S> &, const SampledMotionT<S> &, const CompressionQualityOptions &,         \
      const CompressionOptions &);                                                                 \
  template void sample(const CompressedMotionT<S> &, double, PoseT<S> &, Boundary);                \
  template PoseT<S> sample(const CompressedMotionT<S> &, double, Boundary);
I(float)
I(double)
#undef I
} // namespace anima
