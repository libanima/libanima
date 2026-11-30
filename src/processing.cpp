// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "split_events.h"
#include <Eigen/LU>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/processing.h>
#include <cmath>
#include <random>
namespace anima {
namespace {
void rename_events(std::vector<Event> &events, const MirrorMap &map) {
  for (auto &e : events)
    if (auto it = map.event_names.find(e.name); it != map.event_names.end()) {
      if (it->second.empty())
        throw std::invalid_argument("Mirrored event needs a name");
      e.name = it->second;
    }
}
detail::EventRange mirror_cut(const detail::EventRange &range, const MirrorMap &map) {
  if (!range)
    return {};
  auto source = std::make_shared<detail::SplitEventSource>(*range->source);
  rename_events(source->events, map);
  source->parent = mirror_cut(source->parent, map);
  for (auto &part : source->parts) {
    rename_events(part.events, map);
    part.range = mirror_cut(part.range, map);
  }
  return std::make_shared<detail::SplitEventRange>(
      detail::SplitEventRange{source, range->first, range->frames, range->start});
}
template <class S> void layouts(const SampledMotionT<S> &a, const SampledMotionT<S> &b) {
  validate(b);
  if (!compatible(*a.skeleton, *b.skeleton) ||
      std::abs(a.interval - b.interval) > std::max(detail::period_tolerance(a.interval, b.interval),
                                                   1e-10 * std::max(a.interval, b.interval)) ||
      a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Motion layouts/rates differ");
  for (const auto &p : a.morph_weights) {
    auto it = b.morph_weights.find(p.first);
    if (it == b.morph_weights.end() || it->second.cols() != p.second.cols())
      throw std::invalid_argument("Morph layouts differ");
  }
}
template <class S> void check_mirror(const SkeletonT<S> &s, const MirrorMap &m) {
  if (m.axis < 0 || m.axis > 2 || m.target_to_source.size() != s.size())
    throw std::invalid_argument("Invalid mirror map");
  for (size_t j = 0; j < s.size(); ++j) {
    int k = m.target_to_source[j];
    if (k < 0 || k >= int(s.size()) || m.target_to_source[k] != int(j))
      throw std::invalid_argument("Mirror map must be an involution");
    int p = s.joints()[j].parent, q = s.joints()[k].parent;
    if ((p < 0) != (q < 0) || (p >= 0 && m.target_to_source[p] != q))
      throw std::invalid_argument("Mirror map must preserve hierarchy");
  }
}
template <class S> Mat3<S> reflection(const MirrorMap &m) {
  Mat3<S> r = Mat3<S>::Identity();
  r(m.axis, m.axis) = -1;
  return r;
}
template <class S> TransformT<S> reflect(const TransformT<S> &t, const Mat3<S> &r) {
  auto out = t;
  out.translation = r * t.translation;
  out.rotation = from_rotation_matrix<S>(r * t.rotation.toRotationMatrix() * r);
  return out;
}
template <class S>
std::shared_ptr<const SkeletonT<S>> mirrored_skeleton(std::shared_ptr<const SkeletonT<S>> s,
                                                      const MirrorMap &m) {
  check_mirror(*s, m);
  auto joints = s->joints();
  const auto r = reflection<S>(m);
  for (size_t j = 0; j < s->size(); ++j) {
    const auto &source = s->joints()[m.target_to_source[j]];
    joints[j].rest = reflect(source.rest, r);
    joints[j].end_site = source.end_site;
  }
  auto out = std::make_shared<const SkeletonT<S>>(std::move(joints));
  return compatible(*s, *out) ? s : out;
}
template <class S>
std::vector<Vec3<S>> position_derivative(const SampledMotionT<S> &m, int joint, int order,
                                         int stencil) {
  validate(m);
  if (joint < 0 || joint >= int(m.skeleton->size()))
    throw std::out_of_range("Derivative joint");
  Matrix<S> p(m.frames(), 3);
  std::vector<Mat4<S>> g;
  for (size_t f = 0; f < m.frames(); ++f) {
    forward_kinematics(*m.skeleton, m.frame(f), g);
    p.row(f) = g[joint].template block<3, 1>(0, 3).transpose();
  }
  auto d = differentiate(p, m.interval, order, stencil);
  std::vector<Vec3<S>> out(m.frames());
  for (size_t f = 0; f < m.frames(); ++f)
    out[f] = d.row(f).transpose();
  return out;
}
} // namespace
template <class S>
std::pair<SampledMotionT<S>, SampledMotionT<S>> split(const SampledMotionT<S> &m, size_t k) {
  validate(m);
  if (k == 0 || k >= m.frames())
    throw std::out_of_range("Split requires two nonempty ranges");
  auto left = crop(m, 0, k), right = crop(m, k, m.frames());
  if (auto range = detail::range_for_split(m)) {
    detail::attach_cut(left, *range, 0);
    detail::attach_cut(right, *range, k);
  }
  return {std::move(left), std::move(right)};
}
template <class S> SampledMotionT<S> concatenate(const std::vector<SampledMotionT<S>> &clips) {
  if (clips.empty())
    throw std::invalid_argument("No clips to concatenate");
  validate(clips.front());
  auto out = clips.front();
  out.local.clear();
  out.events.clear();
  out.split_events.reset();
  size_t count = 0;
  bool has_cut_history = false;
  for (const auto &m : clips) {
    layouts(clips.front(), m);
    has_cut_history |= bool(detail::current_range(m));
    if (m.frames() > out.local.max_size() / out.skeleton->size() - count)
      throw std::length_error("Concatenation exceeds storage");
    count += m.frames();
  }
  out.local.reserve(count * out.skeleton->size());
  for (auto &p : out.morph_weights)
    p.second.resize(count, p.second.cols());
  size_t f = 0;
  detail::JoinedEvents events;
  for (const auto &m : clips) {
    out.local.insert(out.local.end(), m.local.begin(), m.local.end());
    for (const auto &p : m.morph_weights)
      out.morph_weights[p.first].middleRows(f, m.frames()) = p.second;
    if (has_cut_history)
      events.append({m.events, detail::current_range(m), m.start, m.interval, m.frames(), f});
    else
      detail::append_grid_events(out.events, m.events, {m.start, m.interval}, m.end(),
                                 {out.start + f * out.interval, out.interval}, out.end());
    f += m.frames();
  }
  if (has_cut_history)
    events.apply(out);
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> transform_motion(const SampledMotionT<S> &m, const TransformT<S> &placement) {
  validate(m);
  (void)inverse_rigid(placement);
  auto out = m;
  for (size_t f = 0; f < m.frames(); ++f)
    for (size_t j = 0; j < m.skeleton->size(); ++j)
      if (m.skeleton->joints()[j].parent < 0) {
        auto &t = out.frame(f)[j];
        t.translation = placement.translation + placement.rotation * t.translation;
        t.rotation = normalized<S>(placement.rotation * t.rotation);
      }
  validate(out);
  return out;
}
namespace {
template <class S>
TransformT<S> cycle_placement(const SampledMotionT<S> &m, RepeatRoot policy, int root) {
  if (policy != RepeatRoot::Reset && policy != RepeatRoot::Accumulate)
    throw std::invalid_argument("Invalid repeat root policy");
  TransformT<S> step;
  if (policy == RepeatRoot::Accumulate) {
    if (root < 0 || root >= int(m.skeleton->size()) || m.skeleton->joints()[root].parent >= 0)
      throw std::invalid_argument("Accumulation needs a top-level root");
    auto first = m.frame(0)[root], last = m.frame(m.frames() - 1)[root];
    first.scale.setOnes();
    last.scale.setOnes();
    step = compose_rigid(last, inverse_rigid(first));
  }
  return step;
}
} // namespace
template <class S>
SampledMotionT<S> repeat(const SampledMotionT<S> &m, size_t count, RepeatRoot policy, int root) {
  validate(m);
  if (!count || count > m.local.max_size() / m.local.size())
    throw std::invalid_argument("Invalid repeat count");
  const auto step = cycle_placement(m, policy, root);
  std::vector<SampledMotionT<S>> clips;
  clips.reserve(count);
  TransformT<S> placement;
  for (size_t k = 0; k < count; ++k) {
    clips.push_back(policy == RepeatRoot::Reset ? m : transform_motion(m, placement));
    if (k + 1 < count)
      placement = compose_rigid(step, placement);
  }
  return concatenate(clips);
}
template <class S>
SampledMotionT<S> repeat_cycle(const SampledMotionT<S> &m, std::size_t count, RepeatRoot policy,
                               int root) {
  validate(m);
  if (!count || m.frames() < 2 ||
      count > (m.local.max_size() / m.skeleton->size() - 1) / (m.frames() - 1))
    throw std::invalid_argument("Invalid shared-endpoint cycle size");
  const auto advance = cycle_placement(m, policy, root);
  if (count == 1)
    return m;
  auto begin = sample(m, m.start);
  const auto end = sample(m, m.end());
  for (std::size_t j = 0; j < m.skeleton->size(); ++j) {
    if (m.skeleton->joints()[j].parent < 0) {
      begin.local[j].translation =
          advance.translation + advance.rotation * begin.local[j].translation;
      begin.local[j].rotation = normalized<S>(advance.rotation * begin.local[j].rotation);
    }
    if (!begin.local[j].matrix().isApprox(end.local[j].matrix(), S(1e-5)))
      throw std::invalid_argument("Incompatible cycle endpoints; close the loop before repeating");
  }
  for (const auto &track : m.morph_weights)
    if (!track.second.row(0).isApprox(track.second.row(m.frames() - 1), S(1e-5)))
      throw std::invalid_argument("Incompatible morph weights at cycle seam");
  auto out = m;
  out.split_events.reset();
  const auto frames = 1 + count * (m.frames() - 1);
  out.local.resize(frames * m.skeleton->size());
  for (auto &track : out.morph_weights)
    track.second.conservativeResize(Eigen::Index(frames), Eigen::NoChange);
  TransformT<S> placement;
  for (std::size_t cycle = 1; cycle < count; ++cycle) {
    placement = compose_rigid(advance, placement);
    const auto offset = cycle * (m.frames() - 1);
    for (std::size_t f = 1; f < m.frames(); ++f) {
      auto pose = out.frame(offset + f);
      std::copy(m.frame(f).begin(), m.frame(f).end(), pose.begin());
      for (std::size_t j = 0; j < m.skeleton->size(); ++j)
        if (m.skeleton->joints()[j].parent < 0) {
          pose[j].translation = placement.translation + placement.rotation * pose[j].translation;
          pose[j].rotation = normalized<S>(placement.rotation * pose[j].rotation);
        }
    }
    for (const auto &track : m.morph_weights)
      out.morph_weights.at(track.first).middleRows(offset + 1, m.frames() - 1) =
          track.second.bottomRows(m.frames() - 1);
    const double start = out.start + double(offset) * out.interval;
    std::vector<Event> events;
    detail::append_grid_events(events, m.events, {m.start, m.interval}, m.end(),
                               {start, out.interval},
                               out.start + double(offset + m.frames() - 1) * out.interval);
    for (auto &event : events) {
      if (event.begin == start && event.end == start &&
          std::any_of(m.events.begin(), m.events.end(), [&](const Event &e) {
            return e.name == event.name && e.begin == m.end() && e.end == m.end();
          }))
        continue;
      out.events.push_back(std::move(event));
    }
  }
  std::stable_sort(out.events.begin(), out.events.end(),
                   [](const Event &a, const Event &b) { return a.begin < b.begin; });
  validate(out);
  return out;
}
template <class S>
MirrorMap suggest_mirror_map(std::shared_ptr<const SkeletonT<S>> rig, int axis, double tolerance) {
  if (!rig || axis < 0 || axis > 2 || !std::isfinite(tolerance) || tolerance < 0)
    throw std::invalid_argument("Invalid mirror axis, tolerance, or rig");
  const auto positions = joint_positions(rest_pose(rig));
  MirrorMap map;
  map.axis = axis;
  map.target_to_source.assign(rig->size(), -1);
  std::vector<std::vector<int>> children(rig->size() + 1);
  const auto parent_index = [](int p) { return std::size_t(p + 1); };
  for (int j : rig->traversal())
    children[parent_index(rig->joints()[j].parent)].push_back(j);
  auto candidate = [&](int j, const std::vector<int> &pool) {
    Vec3<S> reflected = positions[j];
    reflected[axis] *= -1;
    int match = -1;
    for (int k : pool)
      if (rig->joints()[k].end_site == rig->joints()[j].end_site &&
          (reflected - positions[k]).norm() <= tolerance) {
        if (match >= 0)
          return -1;
        match = k;
      }
    return match;
  };
  for (int j : rig->traversal()) {
    const int p = rig->joints()[j].parent;
    if (p >= 0 && map.target_to_source[p] < 0)
      continue;
    const auto &pool = children[parent_index(p < 0 ? -1 : map.target_to_source[p])];
    const int k = candidate(j, pool);
    if (k >= 0 && candidate(k, children[parent_index(p)]) == j) {
      map.target_to_source[j] = k;
      map.target_to_source[k] = j;
    }
  }
  return map;
}
template MirrorMap suggest_mirror_map(std::shared_ptr<const SkeletonT<float>>, int, double);
template MirrorMap suggest_mirror_map(std::shared_ptr<const SkeletonT<double>>, int, double);
template <class S> SampledMotionT<S> mirror(const SampledMotionT<S> &m, const MirrorMap &map) {
  validate(m);
  auto out = m;
  out.skeleton = mirrored_skeleton(m.skeleton, map);
  if (!map.event_names.empty())
    out.split_events = mirror_cut(detail::current_range(m), map);
  const auto r = reflection<S>(map);
  for (size_t f = 0; f < m.frames(); ++f)
    for (size_t j = 0; j < m.skeleton->size(); ++j)
      out.frame(f)[j] = reflect(m.frame(f)[map.target_to_source[j]], r);
  out.morph_weights.clear();
  for (const auto &p : m.morph_weights) {
    int target = map.target_to_source[p.first];
    auto it = map.morph_target_to_source.find(target);
    if (it == map.morph_target_to_source.end())
      out.morph_weights[target] = p.second;
    else {
      const auto &perm = it->second;
      if (perm.size() != size_t(p.second.cols()))
        throw std::invalid_argument("Morph mirror dimension mismatch");
      std::vector<bool> seen(perm.size(), false);
      auto &v = out.morph_weights[target];
      v.resize(p.second.rows(), p.second.cols());
      for (size_t k = 0; k < perm.size(); ++k) {
        int source = perm[k];
        if (source < 0 || source >= int(perm.size()) || seen[source])
          throw std::invalid_argument("Invalid morph mirror permutation");
        seen[source] = true;
        v.col(k) = p.second.col(source);
      }
    }
  }
  for (const auto &p : map.morph_target_to_source)
    if (out.morph_weights.find(p.first) == out.morph_weights.end())
      throw std::invalid_argument("Morph mirror references missing track");
  rename_events(out.events, map);
  validate(out);
  return out;
}
template <class S> ContactTrackT<S> mirror(const ContactTrackT<S> &c, const MirrorMap &map) {
  validate(c);
  auto out = c;
  out.skeleton = mirrored_skeleton(c.skeleton, map);
  const auto r = reflection<S>(map);
  if (c.observed_joints) {
    out.observed_joints.emplace();
    for (int j : *c.observed_joints)
      out.observed_joints->insert(map.target_to_source[j]);
  }
  for (auto &e : out.contacts) {
    e.joint = map.target_to_source[e.joint];
    e.position = r * e.position;
    if (e.orientation)
      e.orientation = from_rotation_matrix<S>(r * e.orientation->toRotationMatrix() * r);
  }
  out.detection_valid = false;
  validate(out);
  return out;
}
template <class S> ConstraintSetT<S> mirror(const ConstraintSetT<S> &c, const MirrorMap &map) {
  validate(c);
  auto out = c;
  out.skeleton = mirrored_skeleton(c.skeleton, map);
  const auto r = reflection<S>(map);
  for (auto &e : out.targets) {
    auto &t = e.target;
    t.joint = map.target_to_source[t.joint];
    if (t.position)
      t.position = r * (*t.position);
    if (t.orientation)
      t.orientation = from_rotation_matrix<S>(r * t.orientation->toRotationMatrix() * r);
  }
  for (auto &l : out.limits) {
    l.joint = map.target_to_source[l.joint];
    l.axis = -reflection<double>(map) * l.axis;
  }
  validate(out);
  return out;
}
template <class S>
SampledMotionT<S> convert_coordinates(const SampledMotionT<S> &m, const Mat3<S> &b, S units) {
  validate(m);
  if (!b.allFinite() || !(b.transpose() * b).isApprox(Mat3<S>::Identity(), S(1e-5)) ||
      !std::isfinite(units) || units <= 0)
    throw std::invalid_argument("Coordinate conversion needs orthogonal basis and positive scale");
  auto convert = [&](const TransformT<S> &t) {
    Mat4<S> matrix = Mat4<S>::Identity();
    matrix.template block<3, 3>(0, 0) = b * t.matrix().template block<3, 3>(0, 0) * b.transpose();
    matrix.template block<3, 1>(0, 3) = units * b * t.translation;
    return decompose_trs(matrix);
  };
  auto joints = m.skeleton->joints();
  for (auto &j : joints)
    j.rest = convert(j.rest);
  auto out = m;
  out.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  for (auto &t : out.local)
    t = convert(t);
  validate(out);
  return out;
}
template <class S> Matrix<S> differentiate(const Matrix<S> &x, double dt, int order, int stencil) {
  if (!x.allFinite() || x.cols() < 1 || order < 1 || order > 3 || x.rows() <= order ||
      !std::isfinite(dt) || dt <= 0 || stencil < 3 || stencil > 9)
    throw std::invalid_argument("Invalid finite-difference inputs");
  const int n = int(std::min<Eigen::Index>(stencil, x.rows()));
  if (n <= order)
    throw std::invalid_argument("Stencil too small for derivative");
  Matrix<S> out(x.rows(), x.cols());
  for (Eigen::Index i = 0; i < x.rows(); ++i) {
    Eigen::Index first = std::clamp<Eigen::Index>(i - n / 2, 0, x.rows() - n);
    Eigen::MatrixXd a(n, n);
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j)
        a(k, j) = std::pow(double(first + j - i), k);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
    rhs[order] = order == 3 ? 6 : order == 2 ? 2 : 1;
    Eigen::VectorXd w = a.fullPivLu().solve(rhs);
    Eigen::RowVectorXd value = Eigen::RowVectorXd::Zero(x.cols());
    for (int k = 0; k < n; ++k)
      value += (w[k] / std::pow(dt, order)) *
               (x.row(first + k).template cast<double>() - x.row(i).template cast<double>());
    out.row(i) = value.template cast<S>();
  }
  if (!out.allFinite())
    throw std::overflow_error("Derivative overflow");
  return out;
}
template <class S>
std::vector<Vec3<S>> joint_accelerations(const SampledMotionT<S> &m, int j, int stencil) {
  return position_derivative(m, j, 2, stencil);
}
template <class S>
std::vector<Vec3<S>> joint_jerks(const SampledMotionT<S> &m, int j, int stencil) {
  return position_derivative(m, j, 3, stencil);
}
template <class S> std::vector<Vec3<S>> angular_velocities(const SampledMotionT<S> &m, int j) {
  validate(m);
  if (j < 0 || j >= int(m.skeleton->size()) || m.frames() < 2)
    throw std::invalid_argument("Angular velocity needs a valid joint and two samples");
  std::vector<Quat<S>> q(m.frames()), rotations;
  for (size_t f = 0; f < m.frames(); ++f) {
    forward_rotations(*m.skeleton, m.frame(f), rotations);
    q[f] = rotations[j];
  }
  std::vector<Vec3<S>> edges(m.frames() - 1), out(m.frames());
  for (size_t f = 0; f < edges.size(); ++f)
    edges[f] = rotation_log<S>(q[f + 1] * q[f].conjugate()) / S(m.interval);
  out.front() = edges.front();
  out.back() = edges.back();
  for (size_t f = 1; f + 1 < m.frames(); ++f)
    out[f] = (edges[f - 1] + edges[f]) / S(2);
  return out;
}
template <class S>
AugmentationT<S> augment(const SampledMotionT<S> &m, const AugmentationOptions &o) {
  validate(m);
  for (double v :
       {o.translation_radius, o.min_yaw, o.max_yaw, o.min_speed, o.max_speed, o.mirror_probability})
    if (!std::isfinite(v))
      throw std::invalid_argument("Nonfinite augmentation range");
  if (m.duration() <= 0 || o.translation_radius < 0 || o.min_yaw > o.max_yaw || o.min_speed <= 0 ||
      o.min_speed > o.max_speed || o.mirror_probability < 0 || o.mirror_probability > 1)
    throw std::invalid_argument("Invalid augmentation range");
  std::mt19937 rng(o.seed);
  auto unit = [&]() { return double(rng()) / 4294967296.0; };
  AugmentationT<S> out;
  for (int j = 0; j < 3; ++j)
    out.placement.translation[j] = S((2 * unit() - 1) * o.translation_radius);
  double u = unit();
  out.placement.rotation =
      Quat<S>(Eigen::AngleAxis<S>(S((1 - u) * o.min_yaw + u * o.max_yaw), Vec3<S>::UnitY()));
  u = unit();
  out.speed = (1 - u) * o.min_speed + u * o.max_speed;
  out.mirrored = unit() < o.mirror_probability;
  out.motion = transform_motion(out.mirrored ? mirror(m, o.mirror_map) : m, out.placement);
  out.motion = retime(out.motion, out.speed);
  out.timing = {{out.motion.start, out.motion.end()}, {m.start, m.end()}};
  validate(out.timing);
  return out;
}
#define I(S)                                                                                       \
  template std::pair<SampledMotionT<S>, SampledMotionT<S>> split(const SampledMotionT<S> &,        \
                                                                 size_t);                          \
  template SampledMotionT<S> concatenate(const std::vector<SampledMotionT<S>> &);                  \
  template SampledMotionT<S> repeat_cycle(const SampledMotionT<S> &, size_t, RepeatRoot, int);     \
  template SampledMotionT<S> repeat(const SampledMotionT<S> &, size_t, RepeatRoot, int);           \
  template SampledMotionT<S> transform_motion(const SampledMotionT<S> &, const TransformT<S> &);   \
  template SampledMotionT<S> mirror(const SampledMotionT<S> &, const MirrorMap &);                 \
  template ContactTrackT<S> mirror(const ContactTrackT<S> &, const MirrorMap &);                   \
  template ConstraintSetT<S> mirror(const ConstraintSetT<S> &, const MirrorMap &);                 \
  template SampledMotionT<S> convert_coordinates(const SampledMotionT<S> &, const Mat3<S> &, S);   \
  template Matrix<S> differentiate(const Matrix<S> &, double, int, int);                           \
  template std::vector<Vec3<S>> joint_accelerations(const SampledMotionT<S> &, int, int);          \
  template std::vector<Vec3<S>> joint_jerks(const SampledMotionT<S> &, int, int);                  \
  template std::vector<Vec3<S>> angular_velocities(const SampledMotionT<S> &, int);                \
  template AugmentationT<S> augment(const SampledMotionT<S> &, const AugmentationOptions &);
I(float) I(double)
#undef I
} // namespace anima
