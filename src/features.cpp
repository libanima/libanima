// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/features.h>
#include <anima/kinematics.h>
#include <anima/rigid.h>
#include <cmath>
#include <numeric>
#include <queue>
namespace anima {
namespace {
template <class S> S yaw(const Quat<S> &g, const Eigen::Vector3d &forward) {
  Vec3<S> f = g * forward.template cast<S>();
  if (std::hypot(f.x(), f.z()) < S(1e-8))
    throw std::domain_error("Undefined projected feature heading");
  return std::atan2(f.x(), f.z());
}
template <class S> void normalization_valid(const FeatureNormalizationT<S> &n, Eigen::Index size) {
  if (size < 1 || n.mean.size() != size || n.scale.size() != size || n.weights.size() != size ||
      !n.mean.allFinite() || !n.scale.allFinite() || !n.weights.allFinite() ||
      (n.scale.array() <= 0).any() || (n.weights.array() < 0).any())
    throw std::invalid_argument("Invalid feature normalization");
}
template <class S> void database_valid(const FeatureDatabaseT<S> &d) {
  if (d.features.rows() < 1 || d.features.cols() < 1 || !d.features.allFinite() ||
      d.frames.size() != std::size_t(d.features.rows()))
    throw std::invalid_argument("Invalid feature database");
  normalization_valid(d.normalization, d.features.cols());
}
template <class S> bool before(const NeighborT<S> &a, const NeighborT<S> &b) {
  return a.distance < b.distance || (a.distance == b.distance && a.row < b.row);
}
} // namespace
template <class S>
FeatureVectorT<S> motion_features(const MotionAssetT<S> &a, double time, const FeatureOptions &o) {
  validate(a.motion);
  const auto &m = a.motion;
  if (!std::isfinite(time) || o.root < 0 || o.root >= int(m.skeleton->size()) ||
      o.windows.empty() || !o.forward.allFinite() || o.forward.norm() < 1e-8)
    throw std::invalid_argument("Invalid feature options/time");
  for (int j : o.joints)
    if (j < 0 || j >= int(m.skeleton->size()))
      throw std::out_of_range("Feature joint");
  if (o.contacts) {
    if (!a.contacts)
      throw std::invalid_argument("Contact features require annotations");
    validate(*a.contacts);
    if (!a.contacts->detection_valid)
      throw std::invalid_argument(
          "Stale contact observations; recompute or explicitly supply new annotations");
    if (!compatible(*m.skeleton, *a.contacts->skeleton))
      throw std::invalid_argument("Feature contact skeleton mismatch");
  }
  time = std::clamp(time, m.start, m.end());
  const auto center = forward_kinematics(sample(m, time));
  const Vec3<S> origin = center[o.root].template block<3, 1>(0, 3);
  const S angle = yaw(forward_rotations(sample(m, time))[o.root], o.forward);
  const Quat<S> inverse = Quat<S>(Eigen::AngleAxis<S>(-angle, Vec3<S>::UnitY()));
  std::vector<S> values;
  auto append = [&](const Vec3<S> &v) {
    for (int k = 0; k < 3; ++k)
      values.push_back(v[k]);
  };
  auto velocity = [&](int j, double t) -> Vec3<S> {
    double lo = std::max(m.start, t - m.interval), hi = std::min(m.end(), t + m.interval);
    if (hi <= lo)
      return Vec3<S>::Zero();
    const auto before = forward_kinematics(sample(m, lo)),
               after = forward_kinematics(sample(m, hi));
    return (after[j].template block<3, 1>(0, 3) - before[j].template block<3, 1>(0, 3)) /
           S(hi - lo);
  };
  for (double offset : o.windows) {
    if (!std::isfinite(offset))
      throw std::invalid_argument("Nonfinite feature window");
    const double t = std::clamp(time + offset, m.start, m.end());
    const auto pose = sample(m, t);
    const auto global = forward_kinematics(pose);
    const auto rotations = o.orientations ? forward_rotations(pose) : std::vector<Quat<S>>{};
    for (int j : o.joints) {
      Vec3<S> p = global[j].template block<3, 1>(0, 3);
      if (o.positions)
        append(o.root_relative ? Vec3<S>(inverse * (p - origin)) : p);
      if (o.velocities) {
        const auto v = velocity(j, t);
        append(o.root_relative ? Vec3<S>(inverse * v) : v);
      }
      if (o.orientations) {
        Mat3<S> r = rotations[j].toRotationMatrix();
        if (o.root_relative)
          r = inverse.toRotationMatrix() * r;
        append(r.col(0));
        append(r.col(1));
      }
      if (o.contacts) {
        if (!contact_time_observed(*a.contacts, t) || !contact_joint_observed(*a.contacts, j)) {
          values.push_back(S(-1)); // Unknown, outside the observed interval.
          continue;
        }
        bool active = false;
        for (const auto &c : a.contacts->contacts)
          if (c.joint == j && t >= c.begin && t <= c.end)
            active = true;
        values.push_back(active ? S(1) : S(0));
      }
    }
  }
  if (o.root_features) {
    auto v = velocity(o.root, time);
    append(o.root_relative ? Vec3<S>(inverse * v) : v);
    const double lo = std::max(m.start, time - m.interval),
                 hi = std::min(m.end(), time + m.interval);
    S angular = 0;
    if (hi > lo) {
      const auto before = forward_rotations(sample(m, lo)),
                 after = forward_rotations(sample(m, hi));
      S delta = yaw(after[o.root], o.forward) - yaw(before[o.root], o.forward);
      angular = std::atan2(std::sin(delta), std::cos(delta)) / S(hi - lo);
    }
    values.push_back(angular);
    values.push_back(origin.y());
  }
  for (double offset : o.trajectory_times) {
    if (!std::isfinite(offset))
      throw std::invalid_argument("Nonfinite trajectory time");
    const auto global = forward_kinematics(sample(m, time + offset));
    const Vec3<S> p = global[o.root].template block<3, 1>(0, 3);
    const S relative = yaw(forward_rotations(sample(m, time + offset))[o.root], o.forward) -
                       (o.root_relative ? angle : S(0));
    append(o.root_relative ? Vec3<S>(inverse * (p - origin)) : p);
    append(Vec3<S>(std::sin(relative), 0, std::cos(relative)));
  }
  if (values.empty())
    throw std::invalid_argument("Empty feature layout");
  FeatureVectorT<S> out(Eigen::Index(values.size()));
  for (std::size_t i = 0; i < values.size(); ++i)
    out[Eigen::Index(i)] = values[i];
  if (!out.allFinite())
    throw std::domain_error("Nonfinite feature result");
  return out;
}
template <class S>
FeatureNormalizationT<S> fit_normalization(const Matrix<S> &data,
                                           const std::vector<std::size_t> &selection,
                                           const FeatureVectorT<S> &weights) {
  if (data.rows() < 1 || data.cols() < 1 || !data.allFinite())
    throw std::invalid_argument("Invalid normalization data");
  std::vector<std::size_t> rows = selection;
  if (rows.empty()) {
    rows.resize(std::size_t(data.rows()));
    std::iota(rows.begin(), rows.end(), 0);
  }
  std::set<std::size_t> used;
  FeatureNormalizationT<S> n;
  n.mean = FeatureVectorT<S>::Zero(data.cols());
  n.scale = n.mean;
  n.weights = weights.size() ? weights : FeatureVectorT<S>::Ones(data.cols());
  for (auto row : rows) {
    if (row >= std::size_t(data.rows()) || !used.insert(row).second)
      throw std::invalid_argument("Invalid/duplicate normalization row");
    n.mean += data.row(Eigen::Index(row)).transpose() / S(rows.size());
  }
  for (auto row : rows)
    n.scale.array() +=
        (data.row(Eigen::Index(row)).transpose() - n.mean).array().square() / S(rows.size());
  n.scale = n.scale.array().sqrt().matrix();
  for (Eigen::Index j = 0; j < n.scale.size(); ++j) {
    S maximum = 1;
    for (auto row : rows)
      maximum = std::max(maximum, std::abs(data(Eigen::Index(row), j)));
    if (n.scale[j] < std::max(S(1e-8), S(64) * std::numeric_limits<S>::epsilon() * maximum))
      n.scale[j] = 1;
  }
  normalization_valid(n, data.cols());
  return n;
}
template <class S>
FeatureVectorT<S> normalize_features(const FeatureVectorT<S> &v,
                                     const FeatureNormalizationT<S> &n) {
  normalization_valid(n, v.size());
  if (!v.allFinite())
    throw std::invalid_argument("Nonfinite query");
  FeatureVectorT<S> result =
      ((v - n.mean).array() / n.scale.array() * n.weights.array().sqrt()).matrix();
  if (!result.allFinite())
    throw std::domain_error("Feature normalization overflow");
  return result;
}
template <class S>
FeatureVectorT<S> denormalize_features(const FeatureVectorT<S> &v,
                                       const FeatureNormalizationT<S> &n) {
  normalization_valid(n, v.size());
  if (!v.allFinite() || (n.weights.array() == 0).any())
    throw std::invalid_argument("Cannot invert zero-weight normalization");
  FeatureVectorT<S> result =
      (v.array() / n.weights.array().sqrt() * n.scale.array() + n.mean.array()).matrix();
  if (!result.allFinite())
    throw std::domain_error("Feature denormalization overflow");
  return result;
}
template <class S>
FeatureDatabaseT<S>
build_database(const std::vector<MotionAssetT<S>> &sources, const FeatureOptions &options,
               std::size_t stride, const std::vector<std::size_t> &fit_rows,
               const FeatureVectorT<S> &weights, FeatureExtractorT<S> extractor) {
  if (sources.empty() || !stride)
    throw std::invalid_argument("Empty sources or zero feature stride");
  FeatureDatabaseT<S> db;
  db.sources = sources;
  db.options = options;
  db.extractor = extractor ? extractor : FeatureExtractorT<S>([options](const auto &a, double t) {
    return motion_features(a, t, options);
  });
  std::vector<FeatureVectorT<S>> vectors;
  std::set<std::string> ids;
  for (std::size_t c = 0; c < sources.size(); ++c) {
    const auto &a = sources[c];
    validate(a.motion);
    if (a.id.empty() || !ids.insert(a.id).second)
      throw std::invalid_argument("Source identifiers must be unique and nonempty");
    if (a.contacts) {
      validate(*a.contacts);
      if (options.contacts && !a.contacts->detection_valid)
        throw std::invalid_argument(
            "Stale contact observations; recompute or explicitly supply new annotations");
      if (!compatible(*a.motion.skeleton, *a.contacts->skeleton))
        throw std::invalid_argument("Contact skeleton mismatch");
    }
    for (std::size_t f = 0; f < a.motion.frames(); f += stride) {
      const double t = a.motion.start + f * a.motion.interval;
      auto value = db.extractor(a, t);
      if (value.size() < 1 || !value.allFinite() ||
          (!vectors.empty() && value.size() != vectors[0].size()))
        throw std::invalid_argument("Inconsistent feature extractor output");
      vectors.push_back(std::move(value));
      FrameReference ref;
      ref.source_id = a.id;
      ref.clip = c;
      ref.frame = f;
      ref.time = t;
      ref.remaining = a.motion.end() - t;
      ref.metadata = a.metadata;
      for (const auto &e : a.motion.events)
        if (t >= e.begin && t <= e.end)
          ref.events.push_back(e.name);
      detail::observe_frame_contacts(ref, a.contacts);
      db.frames.push_back(std::move(ref));
    }
  }
  db.raw.resize(Eigen::Index(vectors.size()), vectors[0].size());
  for (std::size_t i = 0; i < vectors.size(); ++i)
    db.raw.row(Eigen::Index(i)) = vectors[i].transpose();
  db.normalization = fit_normalization(db.raw, fit_rows, weights);
  db.features.resizeLike(db.raw);
  for (Eigen::Index i = 0; i < db.raw.rows(); ++i)
    db.features.row(i) =
        normalize_features(FeatureVectorT<S>(db.raw.row(i).transpose()), db.normalization)
            .transpose();
  return db;
}
bool SearchFilter::accepts(const FrameReference &r) const {
  if (!std::isfinite(min_remaining) || min_remaining < 0)
    throw std::invalid_argument("Invalid remaining-time filter");
  if ((!sources.empty() && !sources.count(r.source_id)) || excluded_sources.count(r.source_id) ||
      r.remaining < min_remaining)
    return false;
  for (const auto &e : required_events)
    if (std::find(r.events.begin(), r.events.end(), e) == r.events.end())
      return false;
  for (int j : required_contacts)
    if (std::find(r.contacts.begin(), r.contacts.end(), j) == r.contacts.end())
      return false;
  for (const auto &v : metadata) {
    auto i = r.metadata.find(v.first);
    if (i == r.metadata.end() || i->second != v.second)
      return false;
  }
  return !predicate || predicate(r);
}
template <class S>
SearchResultT<S> search(const FeatureDatabaseT<S> &db, const FeatureVectorT<S> &raw,
                        std::size_t count, const SearchFilter &filter, FeatureDistanceT<S> metric) {
  database_valid(db);
  if (!count)
    throw std::invalid_argument("Zero neighbor count");
  const auto q = normalize_features(raw, db.normalization);
  SearchResultT<S> out;
  for (std::size_t row = 0; row < db.frames.size(); ++row) {
    if (!filter.accepts(db.frames[row]))
      continue;
    const FeatureVectorT<S> p = db.features.row(Eigen::Index(row)).transpose();
    const S d = metric ? metric(q, p) : (q - p).squaredNorm();
    ++out.visited;
    if (!std::isfinite(d) || d < 0)
      throw std::domain_error("Invalid feature distance");
    out.neighbors.push_back({row, db.frames[row], d});
  }
  std::sort(out.neighbors.begin(), out.neighbors.end(), before<S>);
  if (out.neighbors.size() > count)
    out.neighbors.resize(count);
  return out;
}
template <class S>
FeatureIndexT<S>::FeatureIndexT(const FeatureDatabaseT<S> &db)
    : data_(db.features), normalization_(db.normalization), frames_(db.frames) {
  database_valid(db);
  std::vector<std::size_t> order(frames_.size());
  std::iota(order.begin(), order.end(), 0);
  nodes_.reserve(order.size());
  build(order, 0, order.size());
}
template <class S>
int FeatureIndexT<S>::build(std::vector<std::size_t> &order, std::size_t first, std::size_t last) {
  if (first == last)
    return -1;
  Eigen::Index axis = 0;
  S largest = -1;
  for (Eigen::Index a = 0; a < data_.cols(); ++a) {
    S lo = data_(Eigen::Index(order[first]), a), hi = lo;
    for (auto i = first + 1; i < last; ++i) {
      lo = std::min(lo, data_(Eigen::Index(order[i]), a));
      hi = std::max(hi, data_(Eigen::Index(order[i]), a));
    }
    if (hi - lo > largest) {
      largest = hi - lo;
      axis = a;
    }
  }
  const auto mid = first + (last - first) / 2;
  std::nth_element(order.begin() + std::ptrdiff_t(first), order.begin() + std::ptrdiff_t(mid),
                   order.begin() + std::ptrdiff_t(last), [&](auto a, auto b) {
                     const S x = data_(Eigen::Index(a), axis), y = data_(Eigen::Index(b), axis);
                     return x < y || (x == y && a < b);
                   });
  const int index = int(nodes_.size());
  nodes_.push_back({order[mid], int(axis), -1, -1});
  const int left = build(order, first, mid), right = build(order, mid + 1, last);
  nodes_[std::size_t(index)].left = left;
  nodes_[std::size_t(index)].right = right;
  return index;
}
template <class S>
SearchResultT<S> FeatureIndexT<S>::search(const FeatureVectorT<S> &raw, std::size_t count,
                                          const SearchFilter &filter,
                                          std::size_t max_visits) const {
  if (!count)
    throw std::invalid_argument("Zero neighbor count");
  const auto q = normalize_features(raw, normalization_);
  SearchResultT<S> out;
  std::priority_queue<std::pair<S, std::size_t>> heap;
  std::function<void(int)> visit = [&](int index) {
    if (index < 0)
      return;
    if (max_visits && out.visited >= max_visits) {
      out.exact = false;
      return;
    }
    ++out.visited;
    const auto &n = nodes_[std::size_t(index)];
    const S delta = q[n.axis] - data_(Eigen::Index(n.row), n.axis);
    if (filter.accepts(frames_[n.row])) {
      const S d = (q - data_.row(Eigen::Index(n.row)).transpose()).squaredNorm();
      if (!std::isfinite(d))
        throw std::domain_error("Feature distance overflow");
      const auto item = std::make_pair(d, n.row);
      if (heap.size() < count)
        heap.push(item);
      else if (item < heap.top()) {
        heap.pop();
        heap.push(item);
      }
    }
    visit(delta < 0 ? n.left : n.right);
    if (heap.size() < count || delta * delta <= heap.top().first)
      visit(delta < 0 ? n.right : n.left);
  };
  visit(0);
  while (!heap.empty()) {
    auto p = heap.top();
    heap.pop();
    out.neighbors.push_back({p.second, frames_[p.second], p.first});
  }
  std::sort(out.neighbors.begin(), out.neighbors.end(), before<S>);
  return out;
}
template <class S> std::size_t FeatureIndexT<S>::memory_bytes() const {
  return std::size_t(data_.size()) * sizeof(S) + nodes_.size() * sizeof(Node) +
         std::size_t(normalization_.mean.size() * 3) * sizeof(S);
}
#define I(S)                                                                                       \
  template FeatureVectorT<S> motion_features(const MotionAssetT<S> &, double,                      \
                                             const FeatureOptions &);                              \
  template FeatureNormalizationT<S> fit_normalization(                                             \
      const Matrix<S> &, const std::vector<std::size_t> &, const FeatureVectorT<S> &);             \
  template FeatureVectorT<S> normalize_features(const FeatureVectorT<S> &,                         \
                                                const FeatureNormalizationT<S> &);                 \
  template FeatureVectorT<S> denormalize_features(const FeatureVectorT<S> &,                       \
                                                  const FeatureNormalizationT<S> &);               \
  template FeatureDatabaseT<S> build_database(                                                     \
      const std::vector<MotionAssetT<S>> &, const FeatureOptions &, std::size_t,                   \
      const std::vector<std::size_t> &, const FeatureVectorT<S> &, FeatureExtractorT<S>);          \
  template SearchResultT<S> search(const FeatureDatabaseT<S> &, const FeatureVectorT<S> &,         \
                                   std::size_t, const SearchFilter &, FeatureDistanceT<S>);        \
  template class FeatureIndexT<S>;
I(float) I(double)
#undef I
} // namespace anima
