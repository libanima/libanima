// SPDX-License-Identifier: MPL-2.0
#include <anima/motion_input.h>
#include <anima/rotations.h>
#include <limits>
#include <set>

namespace anima {
namespace {
template <class S>
std::vector<int> validate_layout(const std::shared_ptr<const SkeletonT<S>> &rig,
                                 const JointTrackLayoutT<S> &l, Eigen::Index frames) {
  if (!rig || rig->size() == 0 || l.joints.empty() || frames < 1 || !std::isfinite(l.start) ||
      !std::isfinite(l.interval) || l.interval <= 0 ||
      !std::isfinite(l.start + double(frames - 1) * l.interval) || !std::isfinite(l.unit_scale) ||
      l.unit_scale <= 0 || !l.basis.allFinite() ||
      !(l.basis.transpose() * l.basis).isApprox(Mat3<S>::Identity(), S(1e-5)))
    throw std::invalid_argument(
        "Joint tracks need a skeleton, names, finite timing, positive units, and orthogonal axes");
  std::set<int> used;
  std::vector<int> indices;
  for (const auto &name : l.joints) {
    int j = rig->find_joint(name);
    if (j < 0 || !used.insert(j).second)
      throw std::invalid_argument("Unknown or repeated joint track: " + name);
    indices.push_back(j);
  }
  return indices;
}
template <class S>
SampledMotionT<S> rest_recording(std::shared_ptr<const SkeletonT<S>> rig, std::size_t frames,
                                 double start, double dt) {
  SampledMotionT<S> m;
  m.skeleton = std::move(rig);
  if (frames > m.local.max_size() / m.skeleton->size())
    throw std::invalid_argument("Joint track size overflow");
  m.start = start;
  m.interval = dt;
  m.local.reserve(frames * m.skeleton->size());
  for (std::size_t f = 0; f < frames; ++f)
    for (const auto &j : m.skeleton->joints())
      m.local.push_back(j.rest);
  return m;
}
template <class S>
Quat<S> quaternion(const Matrix<S> &a, Eigen::Index f, Eigen::Index c, QuaternionOrder order) {
  Quat<S> q = order == QuaternionOrder::WXYZ
                  ? Quat<S>(a(f, c), a(f, c + 1), a(f, c + 2), a(f, c + 3))
                  : Quat<S>(a(f, c + 3), a(f, c), a(f, c + 1), a(f, c + 2));
  if (!q.coeffs().allFinite() || !std::isfinite(q.norm()) || std::abs(q.norm() - S(1)) > S(1e-4))
    throw std::invalid_argument("Joint rotation must be a finite unit quaternion");
  q.normalize();
  return q;
}
template <class S> SampledMotionT<S> convert(SampledMotionT<S> m, const JointTrackLayoutT<S> &l) {
  if (l.basis == Mat3<S>::Identity() && l.unit_scale == S(1))
    return m;
  return convert_coordinates(m, l.basis, l.unit_scale);
}
template <class S> void check_observation_input(const JointObservationInputT<S> &i) {
  if (!i.skeleton || i.frames == 0 || !std::isfinite(i.start) || !std::isfinite(i.interval) ||
      i.interval <= 0 || !std::isfinite(i.start + double(i.frames - 1) * i.interval))
    throw std::invalid_argument("Invalid observation time grid or skeleton");
}
} // namespace
template <class S>
SampledMotionT<S> motion_from_rotations(std::shared_ptr<const SkeletonT<S>> rig,
                                        const Matrix<S> &rotations, const JointTrackLayoutT<S> &l,
                                        QuaternionOrder order, RotationSpace space,
                                        const Matrix<S> &translations, bool allow_reference) {
  return motion_from_rotations(std::move(rig), rotations, l, order, space, translations,
                               Matrix<S>{}, allow_reference);
}
template <class S>
SampledMotionT<S> motion_from_rotations(std::shared_ptr<const SkeletonT<S>> rig,
                                        const Matrix<S> &rotations, const JointTrackLayoutT<S> &l,
                                        QuaternionOrder order, RotationSpace space,
                                        const Matrix<S> &translations, const Matrix<S> &scales,
                                        bool allow_reference) {
  auto indices = validate_layout(rig, l, rotations.rows());
  if ((order != QuaternionOrder::WXYZ && order != QuaternionOrder::XYZW) ||
      (space != RotationSpace::Local && space != RotationSpace::World) ||
      rotations.cols() != Eigen::Index(indices.size()) * 4 ||
      (!allow_reference && indices.size() != rig->size()) ||
      ((translations.rows() || translations.cols()) &&
       (translations.rows() != rotations.rows() ||
        translations.cols() != Eigen::Index(indices.size()) * 3)) ||
      !translations.allFinite() ||
      ((scales.rows() || scales.cols()) &&
       (scales.rows() != rotations.rows() || scales.cols() != Eigen::Index(indices.size()) * 3)) ||
      !scales.allFinite())
    throw std::invalid_argument(
        "Invalid rotation layout, space, translation/scale array, or missing joint policy");
  auto out = rest_recording(rig, std::size_t(rotations.rows()), l.start, l.interval);
  std::vector<int> columns(rig->size(), -1);
  for (std::size_t k = 0; k < indices.size(); ++k)
    columns[indices[k]] = int(k);
  for (Eigen::Index f = 0; f < rotations.rows(); ++f) {
    auto pose = out.frame(std::size_t(f));
    std::vector<Quat<S>> global(rig->size(), Quat<S>::Identity());
    for (int j : rig->traversal()) {
      const int k = columns[j], parent = rig->joints()[j].parent;
      Quat<S> p = parent < 0 ? Quat<S>::Identity() : global[parent];
      if (k >= 0) {
        const auto q = quaternion(rotations, f, 4 * k, order);
        pose[j].rotation = space == RotationSpace::Local ? q : (p.conjugate() * q).normalized();
        if (translations.size())
          pose[j].translation = translations.template block<1, 3>(f, 3 * k).transpose();
        if (scales.size())
          pose[j].scale = scales.template block<1, 3>(f, 3 * k).transpose();
      }
      global[j] = (p * pose[j].rotation).normalized();
    }
  }
  validate(out);
  return convert(std::move(out), l);
}
template <class S>
JointObservationInputT<S>
observations_from_positions(std::shared_ptr<const SkeletonT<S>> rig, const Matrix<S> &positions,
                            const JointTrackLayoutT<S> &l, const Matrix<S> &confidence) {
  auto indices = validate_layout(rig, l, positions.rows());
  if (positions.cols() != Eigen::Index(indices.size()) * 3 ||
      ((confidence.rows() || confidence.cols()) &&
       (confidence.rows() != positions.rows() ||
        confidence.cols() != Eigen::Index(indices.size()))))
    throw std::invalid_argument("Position/confidence array shape does not match joint names");
  JointObservationInputT<S> out;
  out.skeleton = convert(rest_recording(rig, 1, l.start, l.interval), l).skeleton;
  out.frames = std::size_t(positions.rows());
  out.start = l.start;
  out.interval = l.interval;
  for (Eigen::Index f = 0; f < positions.rows(); ++f)
    for (std::size_t k = 0; k < indices.size(); ++k) {
      double weight = confidence.size() ? double(confidence(f, Eigen::Index(k))) : 1.;
      if (!std::isfinite(weight) || weight < 0 || weight > 1)
        throw std::invalid_argument("Observation confidence must be in [0,1]");
      Vec3<S> p = positions.template block<1, 3>(f, Eigen::Index(3 * k)).transpose();
      if (weight > 0) {
        if (!p.allFinite())
          throw std::invalid_argument("Nonfinite position needs explicit zero confidence");
        p = (l.unit_scale * l.basis * p).eval();
        if (!p.allFinite())
          throw std::invalid_argument("Position coordinate conversion overflow");
      }
      out.observations.positions.push_back(
          {std::size_t(f), joint_point<S>(indices[k]), p, weight, l.joints[k]});
    }
  return out;
}
template <class S>
MotionFitResultT<S> fit_motion(const JointObservationInputT<S> &i, const MotionFitOptions &o) {
  check_observation_input(i);
  return fit_motion(i.skeleton, i.frames, i.interval, i.observations, o, i.start);
}
template <class S>
MotionFitResultT<S> fit_motion(const SampledMotionT<S> &initial, const JointObservationInputT<S> &i,
                               const MotionFitOptions &o) {
  check_observation_input(i);
  validate(initial);
  if (!compatible(*initial.skeleton, *i.skeleton) || initial.frames() != i.frames ||
      initial.start != i.start || initial.interval != i.interval)
    throw std::invalid_argument("Initial motion must match the observation skeleton and time grid");
  return fit_motion(initial, i.observations, o);
}
#define INSTANTIATE(S)                                                                             \
  template SampledMotionT<S> motion_from_rotations(                                                \
      std::shared_ptr<const SkeletonT<S>>, const Matrix<S> &, const JointTrackLayoutT<S> &,        \
      QuaternionOrder, RotationSpace, const Matrix<S> &, bool);                                    \
  template SampledMotionT<S> motion_from_rotations(                                                \
      std::shared_ptr<const SkeletonT<S>>, const Matrix<S> &, const JointTrackLayoutT<S> &,        \
      QuaternionOrder, RotationSpace, const Matrix<S> &, const Matrix<S> &, bool);                 \
  template JointObservationInputT<S> observations_from_positions(                                  \
      std::shared_ptr<const SkeletonT<S>>, const Matrix<S> &, const JointTrackLayoutT<S> &,        \
      const Matrix<S> &);                                                                          \
  template MotionFitResultT<S> fit_motion(const JointObservationInputT<S> &,                       \
                                          const MotionFitOptions &);                               \
  template MotionFitResultT<S> fit_motion(                                                         \
      const SampledMotionT<S> &, const JointObservationInputT<S> &, const MotionFitOptions &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
