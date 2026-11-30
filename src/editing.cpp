// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "split_events.h"
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <anima/blending.h>
#include <anima/editing.h>
#include <anima/kinematics.h>
#include <cmath>
#include <set>
namespace anima {
namespace {
void check_influence(const std::vector<double> &x, size_t frames) {
  if (x.size() != frames)
    throw std::invalid_argument("Influence length must match motion frames");
  for (double v : x)
    if (!std::isfinite(v) || v < 0 || v > 1)
      throw std::invalid_argument("Influence must be in [0,1]");
}
} // namespace
// Centered orthogonal Procrustes, with the proper-rotation SVD correction.
// API reference: libigl procrustes.h; implementation uses explicit weights.
template <class S>
RigidFitT<S> fit_rigid(const Matrix<S> &a, const Matrix<S> &b, const std::vector<S> &weights) {
  if (a.rows() < 3 || a.cols() != 3 || b.rows() != a.rows() || b.cols() != 3 || !a.allFinite() ||
      !b.allFinite() || (!weights.empty() && weights.size() != size_t(a.rows())))
    throw std::invalid_argument("Invalid rigid-fit inputs");
  Eigen::VectorXd w = Eigen::VectorXd::Ones(a.rows());
  if (!weights.empty())
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
      if (!std::isfinite(weights[i]) || weights[i] < 0)
        throw std::invalid_argument("Invalid rigid-fit weight");
      w[i] = weights[i];
    }
  double sum = w.sum();
  if (!std::isfinite(sum) || sum <= 0)
    throw std::invalid_argument("Rigid-fit weights have zero/invalid sum");
  w /= sum;
  Eigen::MatrixXd x = a.template cast<double>(), y = b.template cast<double>();
  Eigen::Vector3d ca = x.transpose() * w, cb = y.transpose() * w;
  x.rowwise() -= ca.transpose();
  y.rowwise() -= cb.transpose();
  Eigen::Matrix3d h = x.transpose() * w.asDiagonal() * y;
  if (!h.allFinite())
    throw std::overflow_error("Rigid-fit covariance overflow");
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(h, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if (svd.singularValues()[0] <= 0 || svd.singularValues()[1] <= 1e-10 * svd.singularValues()[0])
    throw std::invalid_argument("Rigid fit is underdetermined");
  Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
  d(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0 ? -1 : 1;
  Eigen::Matrix3d r = svd.matrixV() * d * svd.matrixU().transpose();
  RigidFitT<S> out;
  out.transform.rotation = from_rotation_matrix<S>(r.template cast<S>());
  out.transform.translation = (cb - r * ca).template cast<S>();
  (void)inverse_rigid(out.transform);
  double error = 0;
  for (Eigen::Index i = 0; i < a.rows(); ++i)
    if (w[i] > 0)
      error = std::hypot(error, std::sqrt(w[i]) *
                                    (r * x.row(i).transpose() - y.row(i).transpose()).stableNorm());
  out.rmse = S(error);
  if (!std::isfinite(out.rmse))
    throw std::overflow_error("Rigid-fit residual overflow");
  return out;
}
template <class S>
SpatialEditT<S> align_joints(const SampledMotionT<S> &m, double time, const PoseT<S> &target,
                             const std::vector<int> &source_joints,
                             const std::vector<int> &target_joints, const std::vector<S> &weights) {
  validate(m);
  validate(target);
  if (source_joints.size() != target_joints.size() || time < m.start || time > m.end())
    throw std::invalid_argument("Invalid alignment selection/time");
  auto a = forward_kinematics(sample(m, time)), b = forward_kinematics(target);
  Matrix<S> x(source_joints.size(), 3), y(target_joints.size(), 3);
  std::set<int> sa, sb;
  for (size_t k = 0; k < source_joints.size(); ++k) {
    int i = source_joints[k], j = target_joints[k];
    if (i < 0 || j < 0 || i >= int(a.size()) || j >= int(b.size()) || !sa.insert(i).second ||
        !sb.insert(j).second)
      throw std::invalid_argument("Invalid/duplicate alignment joint");
    x.row(k) = a[i].template block<3, 1>(0, 3).transpose();
    y.row(k) = b[j].template block<3, 1>(0, 3).transpose();
  }
  auto fit = fit_rigid(x, y, weights);
  return {transform_motion(m, fit.transform), fit.transform, fit.rmse};
}
template <class S>
SpatialEditT<S> align_root(const SampledMotionT<S> &m, double time, int root,
                           const PoseT<S> &target, int tr) {
  validate(m);
  validate(target);
  if (root < 0 || root >= int(m.skeleton->size()) || tr < 0 || tr >= int(target.local.size()) ||
      !std::isfinite(time) || time < m.start || time > m.end())
    throw std::invalid_argument("Invalid root alignment inputs");
  auto a = forward_kinematics(sample(m, time))[root], b = forward_kinematics(target)[tr];
  auto heading = [](const Mat4<S> &g) {
    Vec3<S> f = g.template block<3, 1>(0, 2);
    if (std::hypot(f.x(), f.z()) < S(1e-6))
      throw std::invalid_argument("Root heading is undefined");
    return std::atan2(f.x(), f.z());
  };
  TransformT<S> t;
  t.rotation = Quat<S>(Eigen::AngleAxis<S>(heading(b) - heading(a), Vec3<S>::UnitY()));
  t.translation = b.template block<3, 1>(0, 3) - t.rotation * a.template block<3, 1>(0, 3);
  return {transform_motion(m, t), t, 0};
}
std::vector<double> temporal_influence(double start, double dt, size_t frames, double center,
                                       double radius) {
  if (!std::isfinite(start) || !std::isfinite(dt) || dt <= 0 || !frames || !std::isfinite(center) ||
      !std::isfinite(radius) || radius <= 0 || !std::isfinite(start + (frames - 1) * dt))
    throw std::invalid_argument("Invalid temporal influence range");
  std::vector<double> out(frames);
  for (size_t f = 0; f < frames; ++f) {
    double u = std::clamp(1 - std::abs(start + f * dt - center) / radius, 0.0, 1.0);
    out[f] = u * u * (3 - 2 * u);
  }
  return out;
}
template <class S>
SampledMotionT<S> correct_pose(const SampledMotionT<S> &m, const PoseT<S> &ref,
                               const PoseT<S> &edit, const std::vector<double> &influence,
                               const std::vector<S> &mask) {
  validate(m);
  validate(ref);
  validate(edit);
  check_influence(influence, m.frames());
  if (!compatible(*m.skeleton, *ref.skeleton) || !compatible(*m.skeleton, *edit.skeleton) ||
      (!mask.empty() && mask.size() != m.skeleton->size()) ||
      ref.morph_weights.size() != edit.morph_weights.size())
    throw std::invalid_argument("Pose correction layouts differ");
  for (S w : mask)
    if (!std::isfinite(w) || w < 0 || w > 1)
      throw std::invalid_argument("Invalid correction mask");
  for (const auto &p : ref.morph_weights) {
    auto e = edit.morph_weights.find(p.first);
    auto v = m.morph_weights.find(p.first);
    if (e == edit.morph_weights.end() || v == m.morph_weights.end() ||
        e->second.size() != p.second.size() || size_t(v->second.cols()) != p.second.size())
      throw std::invalid_argument("Morph correction layouts differ");
  }
  auto out = m;
  for (size_t f = 0; f < m.frames(); ++f) {
    for (size_t j = 0; j < m.skeleton->size(); ++j) {
      S w = S(influence[f]) * (mask.empty() ? 1 : mask[j]);
      auto &t = out.frame(f)[j];
      t.translation += w * (edit.local[j].translation - ref.local[j].translation);
      t.scale += w * (edit.local[j].scale - ref.local[j].scale);
      Quat<S> delta = ref.local[j].rotation.conjugate() * edit.local[j].rotation;
      t.rotation = normalized<S>(t.rotation * slerp(Quat<S>::Identity(), delta, w));
    }
    for (const auto &p : ref.morph_weights) {
      S w = S(influence[f]) * (mask.empty() ? 1 : mask[p.first]);
      for (size_t k = 0; k < p.second.size(); ++k)
        out.morph_weights[p.first](f, k) += w * (edit.morph_weights.at(p.first)[k] - p.second[k]);
    }
  }
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> offset_subtree(const SampledMotionT<S> &m, int root, const TransformT<S> &offset,
                                 const std::vector<double> &influence) {
  validate(m);
  check_influence(influence, m.frames());
  (void)inverse_rigid(offset);
  if (root < 0 || root >= int(m.skeleton->size()))
    throw std::out_of_range("Subtree root");
  auto out = m;
  std::vector<Mat4<S>> g;
  for (size_t f = 0; f < m.frames(); ++f) {
    forward_kinematics(*m.skeleton, m.frame(f), g);
    TransformT<S> t;
    t.translation = S(influence[f]) * offset.translation;
    t.rotation = slerp(Quat<S>::Identity(), offset.rotation, S(influence[f]));
    Mat4<S> result = t.matrix() * g[root];
    int p = m.skeleton->joints()[root].parent;
    if (p >= 0) {
      Eigen::FullPivLU<Mat4<S>> lu(g[p]);
      if (!lu.isInvertible())
        throw std::invalid_argument("Singular subtree parent");
      result = lu.solve(result).eval();
    }
    out.frame(f)[root] = decompose_trs(result);
  }
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> offset_root_trajectory(const SampledMotionT<S> &m, int root,
                                         const CurveT<S> &offsets) {
  validate(m);
  validate(offsets);
  if (root < 0 || root >= int(m.skeleton->size()) || m.skeleton->joints()[root].parent >= 0 ||
      offsets.values.cols() != 3)
    throw std::invalid_argument("Trajectory offset needs a top-level root and 3D curve");
  auto out = m;
  for (size_t f = 0; f < m.frames(); ++f)
    out.frame(f)[root].translation += evaluate(offsets, m.start + f * m.interval);
  validate(out);
  return out;
}
template <class S>
TransitionWindowT<S> transition_window(const SampledMotionT<S> &a, const SampledMotionT<S> &b,
                                       size_t overlap) {
  validate(a);
  validate(b);
  if (overlap < 2 || overlap > a.frames() || overlap > b.frames())
    throw std::invalid_argument("Invalid overlap length");
  if (std::abs(a.interval - b.interval) > detail::period_tolerance(a.interval, b.interval))
    throw std::invalid_argument("Transition requires matching sample rates");
  auto first = crop(a, a.frames() - overlap, a.frames()), second = crop(b, 0, overlap);
  // Transfer only the cut metadata and visible events when aligning the donor clock.
  auto original_part = detail::EventPart{std::move(second.events), detail::current_range(second),
                                         second.start, second.interval, second.frames()};
  second.start = first.start;
  second.interval = first.interval;
  second.events.clear();
  detail::project_part(second.events, original_part, {second.start, second.interval});
  if (original_part.range)
    original_part.remember_projection(second.events, 0);
  second.split_events = detail::track_history(second, {std::move(original_part)});
  (void)blend(sample(first, first.start), sample(second, second.start), S(0));
  return {std::move(first), std::move(second), a.start + (a.frames() - overlap) * a.interval};
}
template <class S>
SampledMotionT<S> stitch(const SampledMotionT<S> &a, const SampledMotionT<S> &b, size_t overlap,
                         EventPolicy policy) {
  auto window = transition_window(a, b, overlap);
  auto transition =
      crossfade(window.first, window.second, EventPolicy::Drop, TransitionCurve::Smoothstep);
  std::vector<SampledMotionT<S>> parts;
  if (a.frames() > overlap)
    parts.push_back(crop(a, 0, a.frames() - overlap));
  parts.push_back(transition);
  if (b.frames() > overlap)
    parts.push_back(crop(b, overlap, b.frames()));
  auto out = concatenate(parts);
  detail::select_event_tracks(out, a, b, policy, false, a.frames() - overlap);
  validate(out);
  return out;
}
template <class S> SampledMotionT<S> make_loop(const SampledMotionT<S> &m, size_t window) {
  validate(m);
  if (window < 2 || window > m.frames())
    throw std::invalid_argument("Invalid loop window");
  std::vector<double> influence(m.frames(), 0);
  for (size_t f = m.frames() - window; f < m.frames(); ++f) {
    double u = double(f - (m.frames() - window)) / double(window - 1);
    influence[f] = u * u * (3 - 2 * u);
  }
  return correct_pose(m, sample(m, m.end()), sample(m, m.start), influence);
}
template <class S>
SampledMotionT<S> make_loop(const SampledMotionT<S> &m, const LoopSeamOptions &o) {
  validate(m);
  const auto frames = m.frames();
  if (frames < 4 || o.window < 3 || o.window > frames)
    throw std::invalid_argument(
        "Velocity matching needs four samples and at least a three-sample window");
  auto head = crop(m, 0, 2);
  if (o.travel_root) {
    const auto root = *o.travel_root;
    if (root < 0 || std::size_t(root) >= m.skeleton->size() ||
        m.skeleton->joints()[root].parent >= 0)
      throw std::invalid_argument("Loop travel needs a top-level joint");
    auto first = m.frame(0)[root], last = m.frame(frames - 1)[root];
    first.scale.setOnes();
    last.scale.setOnes();
    head = transform_motion(head, compose_rigid(last, inverse_rigid(first)));
  }
  const auto first = sample(head, head.start);
  const auto second = sample(head, head.end());
  const auto begin = std::max<std::size_t>(1, frames - o.window);
  auto influence = [&](std::size_t end) {
    std::vector<double> weights(frames, 0);
    for (std::size_t f = begin + 1; f <= end; ++f) {
      const double u = double(f - begin) / double(end - begin);
      weights[f] = u * u * (3 - 2 * u);
    }
    return weights;
  };
  auto out = correct_pose(m, sample(m, m.end()), first, influence(frames - 1));
  auto target = first;
  for (std::size_t j = 0; j < first.local.size(); ++j) {
    auto &t = target.local[j];
    t.translation += first.local[j].translation - second.local[j].translation;
    t.scale += first.local[j].scale - second.local[j].scale;
    t.rotation =
        (first.local[j].rotation * second.local[j].rotation.conjugate() * first.local[j].rotation)
            .normalized();
  }
  for (auto &item : target.morph_weights)
    for (std::size_t i = 0; i < item.second.size(); ++i)
      item.second[i] +=
          first.morph_weights.at(item.first)[i] - second.morph_weights.at(item.first)[i];
  return correct_pose(out, sample(out, out.start + (frames - 2) * out.interval), target,
                      influence(frames - 2));
}
template SampledMotionT<float> make_loop(const SampledMotionT<float> &, const LoopSeamOptions &);
template SampledMotionT<double> make_loop(const SampledMotionT<double> &, const LoopSeamOptions &);
#define I(S)                                                                                       \
  template RigidFitT<S> fit_rigid(const Matrix<S> &, const Matrix<S> &, const std::vector<S> &);   \
  template SpatialEditT<S> align_joints(const SampledMotionT<S> &, double, const PoseT<S> &,       \
                                        const std::vector<int> &, const std::vector<int> &,        \
                                        const std::vector<S> &);                                   \
  template SpatialEditT<S> align_root(const SampledMotionT<S> &, double, int, const PoseT<S> &,    \
                                      int);                                                        \
  template SampledMotionT<S> correct_pose(const SampledMotionT<S> &, const PoseT<S> &,             \
                                          const PoseT<S> &, const std::vector<double> &,           \
                                          const std::vector<S> &);                                 \
  template SampledMotionT<S> offset_subtree(const SampledMotionT<S> &, int, const TransformT<S> &, \
                                            const std::vector<double> &);                          \
  template SampledMotionT<S> offset_root_trajectory(const SampledMotionT<S> &, int,                \
                                                    const CurveT<S> &);                            \
  template TransitionWindowT<S> transition_window(const SampledMotionT<S> &,                       \
                                                  const SampledMotionT<S> &, size_t);              \
  template SampledMotionT<S> stitch(const SampledMotionT<S> &, const SampledMotionT<S> &, size_t,  \
                                    EventPolicy);                                                  \
  template SampledMotionT<S> make_loop(const SampledMotionT<S> &, size_t);
I(float) I(double)
#undef I
} // namespace anima
