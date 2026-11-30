// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace anima {
template <class S> using Vec3 = Eigen::Matrix<S, 3, 1>;
template <class S> using Mat3 = Eigen::Matrix<S, 3, 3>;
template <class S> using Mat4 = Eigen::Matrix<S, 4, 4>;
template <class S> using Quat = Eigen::Quaternion<S>;
template <class S> using Matrix = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// Non-owning contiguous view. The caller owns the referenced storage.
template <class T> class Span {
public:
  Span() = default;
  Span(T *data, std::size_t count) : data_(data), count_(count) {}
  template <class U, typename std::enable_if<std::is_convertible<U *, T *>::value, int>::type = 0>
  Span(const Span<U> &other) : data_(other.data()), count_(other.size()) {}
  T &operator[](std::size_t i) const { return data_[i]; }
  T *data() const { return data_; }
  std::size_t size() const { return count_; }
  T *begin() const { return data_; }
  T *end() const { return count_ ? data_ + count_ : data_; }

private:
  T *data_ = nullptr;
  std::size_t count_ = 0;
};

/// Local-to-parent transform: T * R * S, column vectors, metres/radians.
/// Quaternion construction uses (w,x,y,z); Eigen coeffs() storage is (x,y,z,w).
template <class S> struct TransformT {
  Vec3<S> translation = Vec3<S>::Zero();
  Quat<S> rotation = Quat<S>::Identity();
  Vec3<S> scale = Vec3<S>::Ones();
  Mat4<S> matrix() const {
    Mat4<S> m = Mat4<S>::Identity();
    m.template block<3, 3>(0, 0) = rotation.toRotationMatrix() * scale.asDiagonal();
    m.template block<3, 1>(0, 3) = translation;
    return m;
  }
};

template <class S> struct JointT {
  std::string name;
  int parent = -1;
  TransformT<S> rest;
  bool end_site = false;
  std::vector<std::string> labels; // Optional semantic labels, unique within this joint.
};

/// Immutable hierarchy, shared by poses and motions. Arbitrary joint order is
/// supported; traversal() is a validated parent-before-child permutation.
template <class S> class SkeletonT {
public:
  explicit SkeletonT(std::vector<JointT<S>> joints);
  const std::vector<JointT<S>> &joints() const { return joints_; }
  const std::vector<int> &traversal() const { return traversal_; }
  std::size_t size() const { return joints_.size(); }
  int find_joint(const std::string &name) const;

private:
  std::vector<JointT<S>> joints_;
  std::vector<int> traversal_;
};

template <class S> struct PoseT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<TransformT<S>> local;
  std::map<int, std::vector<S>> morph_weights; // Node index -> target weights.
};

struct Event {
  std::string name;
  double begin = 0, end = 0;
};

namespace detail {
struct SplitEventRange;
}

/// Frame-major contiguous local transforms. End time is the last sample time,
/// start + (frames-1)*interval. Root motion is included in local root transforms.
template <class S> struct SampledMotionT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<TransformT<S>> local;
  double start = 0;
  double interval = 1.0 / 30.0;
  std::vector<Event> events;
  std::string name;
  std::map<int, Matrix<S>> morph_weights; // Node index -> frames by targets.
  /// Cut information retained by split, concatenate, and native sampled motion bundles.
  std::shared_ptr<const detail::SplitEventRange> split_events{};
  std::size_t frames() const {
    return skeleton && skeleton->size() ? local.size() / skeleton->size() : 0;
  }
  double duration() const { return frames() ? (frames() - 1) * interval : 0; }
  double end() const { return start + duration(); }
  Span<const TransformT<S>> frame(std::size_t i) const;
  Span<TransformT<S>> frame(std::size_t i);
};

template <class S> PoseT<S> rest_pose(std::shared_ptr<const SkeletonT<S>> skeleton);
template <class S> void validate(const PoseT<S> &pose);
template <class S> void validate(const SampledMotionT<S> &motion);
/// Includes names, parents, end-site flags, and rest transforms. Semantic labels
/// do not change numerical compatibility.
template <class S> bool compatible(const SkeletonT<S> &a, const SkeletonT<S> &b);

using Transform = TransformT<double>;
using Joint = JointT<double>;
using Skeleton = SkeletonT<double>;
using Pose = PoseT<double>;
using SampledMotion = SampledMotionT<double>;
using Transformf = TransformT<float>;
using Jointf = JointT<float>;
using Skeletonf = SkeletonT<float>;
using Posef = PoseT<float>;
using SampledMotionf = SampledMotionT<float>;
} // namespace anima
