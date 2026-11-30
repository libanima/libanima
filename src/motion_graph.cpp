// SPDX-License-Identifier: MPL-2.0
#include <Eigen/SVD>
#include <algorithm>
#include <anima/inertialization.h>
#include <anima/kinematics.h>
#include <anima/motion_graph.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
namespace anima {
template <class S>
PlanarRegistrationT<S> register_points(const Matrix<S> &a, const Matrix<S> &b,
                                       RegistrationSpace space, const std::vector<S> &weights) {
  if (a.rows() < 1 || a.cols() != 3 || a.rows() != b.rows() || b.cols() != 3 || !a.allFinite() ||
      !b.allFinite() || (!weights.empty() && weights.size() != std::size_t(a.rows())))
    throw std::invalid_argument("Invalid registration points");
  Eigen::VectorXd w = Eigen::VectorXd::Ones(a.rows());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (!std::isfinite(weights[i]) || weights[i] < 0)
      throw std::invalid_argument("Invalid registration weight");
    w[i] = weights[i];
  }
  double sum = w.sum();
  if (!std::isfinite(sum) || sum <= 0)
    throw std::invalid_argument("Invalid weight sum");
  w /= sum;
  Eigen::MatrixXd x = a.template cast<double>(), y = b.template cast<double>();
  Eigen::Vector3d ca = x.transpose() * w, cb = y.transpose() * w;
  PlanarRegistrationT<S> result;
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  double energy = 0;
  for (Eigen::Index i = 0; i < x.rows(); ++i) {
    const Eigen::Vector3d a = x.row(i).transpose() - ca, b = y.row(i).transpose() - cb;
    cov.noalias() += w[i] * a * b.transpose();
    energy += w[i] * (a.x() * a.x() + a.z() * a.z() + b.x() * b.x() + b.z() * b.z());
  }
  if (!cov.allFinite() || !std::isfinite(energy) || !ca.allFinite() || !cb.allFinite())
    throw std::overflow_error("Registration covariance overflow");
  if (space == RegistrationSpace::Rigid3D) {
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto values = svd.singularValues();
    const double eps = 64 * std::numeric_limits<double>::epsilon() * values[0];
    result.rotation_determined = values[1] > eps;
    if (result.rotation_determined) {
      Eigen::Matrix3d sign = Eigen::Matrix3d::Identity();
      if ((svd.matrixV() * svd.matrixU().transpose()).determinant() < 0)
        sign(2, 2) = -1;
      q = Eigen::Quaterniond(svd.matrixV() * sign * svd.matrixU().transpose()).normalized();
    } else if (values[0] > 0)
      q = Eigen::Quaterniond::FromTwoVectors(svd.matrixU().col(0), svd.matrixV().col(0));
    result.yaw_determined = result.rotation_determined;
  } else if (space == RegistrationSpace::GroundPlane) {
    const double c = cov(0, 0) + cov(2, 2), s = cov(2, 0) - cov(0, 2);
    result.rotation_determined = result.yaw_determined =
        std::hypot(c, s) > 1e-12 * std::max(1e-30, energy);
    q = Eigen::Quaterniond(
        Eigen::AngleAxisd(result.yaw_determined ? std::atan2(s, c) : 0., Eigen::Vector3d::UnitY()));
  } else
    throw std::invalid_argument("Unknown registration space");
  Eigen::Vector3d shift = cb - q * ca;
  if (space == RegistrationSpace::GroundPlane)
    shift.y() = 0;
  result.transform.rotation = q.template cast<S>();
  result.transform.translation = shift.template cast<S>();
  double error = 0;
  for (Eigen::Index i = 0; i < x.rows(); ++i)
    error = std::hypot(error,
                       std::sqrt(w[i]) *
                           (q * x.row(i).transpose() + shift - y.row(i).transpose()).stableNorm());
  result.rms = S(error);
  if (!std::isfinite(result.rms) || !result.transform.translation.allFinite())
    throw std::overflow_error("Registration output overflow");
  return result;
}
template <class S>
PlanarRegistrationT<S> register_planar(const Matrix<S> &a, const Matrix<S> &b,
                                       const std::vector<S> &weights) {
  return register_points(a, b, RegistrationSpace::GroundPlane, weights);
}
template PlanarRegistrationT<float> register_points(const Matrix<float> &, const Matrix<float> &,
                                                    RegistrationSpace, const std::vector<float> &);
template PlanarRegistrationT<double> register_points(const Matrix<double> &, const Matrix<double> &,
                                                     RegistrationSpace,
                                                     const std::vector<double> &);
namespace {
template <class S> void check_topology(const MotionGraphT<S> &g) {
  if (g.nodes.empty() || g.outgoing.size() != g.nodes.size())
    throw std::invalid_argument("Invalid graph node layout");
  std::vector<int> seen(g.edges.size(), 0);
  for (std::size_t n = 0; n < g.nodes.size(); ++n) {
    const auto &node = g.nodes[n];
    if (node.clip >= g.clips.size() || node.frame >= g.clips[node.clip].frames())
      throw std::invalid_argument("Graph node outside source clip");
    for (auto e : g.outgoing[n])
      if (e >= g.edges.size() || g.edges[e].from != n || g.edges[e].to >= g.nodes.size() ||
          ++seen[e] != 1)
        throw std::invalid_argument("Invalid graph edge adjacency");
  }
  for (int count : seen)
    if (count != 1)
      throw std::invalid_argument("Graph edge missing adjacency");
}
template <class S> PoseT<S> frame_pose(const SampledMotionT<S> &m, std::size_t f) {
  PoseT<S> p;
  p.skeleton = m.skeleton;
  p.local.assign(m.frame(f).begin(), m.frame(f).end());
  for (const auto &x : m.morph_weights) {
    std::vector<S> v(x.second.cols());
    for (Eigen::Index j = 0; j < x.second.cols(); ++j)
      v[j] = x.second(f, j);
    p.morph_weights[x.first] = v;
  }
  return p;
}
template <class S> void append_pose(SampledMotionT<S> &m, const PoseT<S> &p) {
  auto f = m.frames();
  m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  for (const auto &x : p.morph_weights) {
    auto &a = m.morph_weights[x.first];
    a.conservativeResize(f + 1, x.second.size());
    for (std::size_t j = 0; j < x.second.size(); ++j)
      a(f, j) = x.second[j];
  }
}
} // namespace
template <class S> std::vector<int> motion_graph_components(const MotionGraphT<S> &g) {
  check_topology(g);
  const auto n = g.nodes.size();
  std::vector<bool> seen(n, false);
  std::vector<std::size_t> finish;
  std::vector<std::vector<std::size_t>> reverse(n);
  for (const auto &e : g.edges)
    if (g.nodes[e.from].enabled && g.nodes[e.to].enabled)
      reverse[e.to].push_back(e.from);
  for (std::size_t start = 0; start < n; ++start)
    if (g.nodes[start].enabled && !seen[start]) {
      std::vector<std::pair<std::size_t, std::size_t>> stack{{start, 0}};
      seen[start] = true;
      while (!stack.empty()) {
        auto &p = stack.back();
        if (p.second == g.outgoing[p.first].size()) {
          finish.push_back(p.first);
          stack.pop_back();
          continue;
        }
        auto to = g.edges[g.outgoing[p.first][p.second++]].to;
        if (g.nodes[to].enabled && !seen[to]) {
          seen[to] = true;
          stack.push_back({to, 0});
        }
      }
    }
  std::vector<int> component(n, -1);
  int id = 0;
  for (auto it = finish.rbegin(); it != finish.rend(); ++it)
    if (component[*it] < 0) {
      std::vector<std::size_t> stack{*it};
      component[*it] = id;
      while (!stack.empty()) {
        auto at = stack.back();
        stack.pop_back();
        for (auto from : reverse[at])
          if (component[from] < 0) {
            component[from] = id;
            stack.push_back(from);
          }
      }
      ++id;
    }
  return component;
}
template <class S>
MotionGraphT<S> build_motion_graph(const std::vector<SampledMotionT<S>> &clips,
                                   const MotionGraphOptions &o,
                                   const std::vector<GraphLandmarkT<S>> &supplied) {
  if (clips.empty() || o.window < 2 || o.stride < 1 || o.local_minimum_radius > 1000000 ||
      o.max_comparisons < 1 || o.max_transitions_per_node < 1 || !std::isfinite(o.max_rms) ||
      o.max_rms < 0)
    throw std::invalid_argument("Invalid motion graph options");
  MotionGraphT<S> g;
  g.clips = clips;
  std::vector<std::size_t> base;
  for (std::size_t c = 0; c < clips.size(); ++c) {
    const auto &m = clips[c];
    validate(m);
    if (!compatible(*m.skeleton, *clips[0].skeleton) ||
        std::abs(m.interval - clips[0].interval) > 1e-12 || m.frames() < o.window ||
        m.morph_weights.size() != clips[0].morph_weights.size())
      throw std::invalid_argument("Graph sources need compatible rig, rate, morphs, and window");
    for (const auto &x : m.morph_weights) {
      auto it = clips[0].morph_weights.find(x.first);
      if (it == clips[0].morph_weights.end() || it->second.cols() != x.second.cols())
        throw std::invalid_argument("Graph morph layout differs");
    }
    base.push_back(g.nodes.size());
    for (std::size_t f = 0; f < m.frames(); ++f)
      g.nodes.push_back({c, f, true});
  }
  g.outgoing.resize(g.nodes.size());
  auto add = [&](MotionGraphEdgeT<S> e) {
    g.outgoing[e.from].push_back(g.edges.size());
    g.edges.push_back(e);
  };
  for (std::size_t c = 0; c < clips.size(); ++c)
    for (std::size_t f = 0; f + 1 < clips[c].frames(); ++f)
      add({base[c] + f, base[c] + f + 1, 2, false, {}, 0});
  auto landmarks = supplied;
  if (landmarks.empty())
    for (std::size_t j = 0; j < clips[0].skeleton->size(); ++j)
      landmarks.push_back({int(j), Vec3<S>::Zero(), S(1)});
  for (const auto &l : landmarks)
    if (l.joint < 0 || l.joint >= int(clips[0].skeleton->size()) || !l.offset.allFinite() ||
        !std::isfinite(l.weight) || l.weight < 0)
      throw std::invalid_argument("Invalid graph landmark");
  std::vector<S> weights;
  for (std::size_t w = 0; w < o.window; ++w)
    for (const auto &l : landmarks)
      weights.push_back(l.weight);
  const double total_weight = std::accumulate(weights.begin(), weights.end(), double(0));
  if (!std::isfinite(total_weight) || total_weight <= 0)
    throw std::invalid_argument("Graph landmark weights sum to zero");
  std::vector<std::vector<Matrix<S>>> clouds(clips.size());
  for (std::size_t c = 0; c < clips.size(); ++c) {
    const auto &m = clips[c];
    Matrix<S> points(m.frames() * landmarks.size(), 3);
    for (std::size_t f = 0; f < m.frames(); ++f) {
      const auto transforms = forward_kinematics(frame_pose(m, f));
      for (std::size_t j = 0; j < landmarks.size(); ++j) {
        const auto &l = landmarks[j];
        points.row(f * landmarks.size() + j) =
            (transforms[l.joint].template block<3, 3>(0, 0) * l.offset +
             transforms[l.joint].template block<3, 1>(0, 3))
                .transpose();
      }
    }
    for (std::size_t f = 0; f + o.window <= m.frames(); f += o.stride)
      clouds[c].push_back(points.middleRows(f * landmarks.size(), o.window * landmarks.size()));
  }
  const bool height_index = o.index_window_heights && o.space == RegistrationSpace::GroundPlane;
  using Height = std::pair<double, std::size_t>;
  std::vector<std::vector<Height>> by_height(clips.size());
  std::size_t probe = 0;
  double radius = 0;
  if (height_index) {
    // Rotating around Y and translating in XZ cannot reduce a vertical residual.
    // Choose the weighted landmark/time with the largest height range.
    long double best_range = -1;
    for (std::size_t k = 0; k < weights.size(); ++k) {
      if (!weights[k])
        continue;
      double low = std::numeric_limits<double>::infinity(), high = -low;
      for (const auto &clip : clouds)
        for (const auto &window : clip) {
          const double y = window(k, 1);
          if (!std::isfinite(y))
            throw std::overflow_error("Nonfinite motion graph landmark height");
          low = std::min(low, y);
          high = std::max(high, y);
        }
      const auto range =
          (static_cast<long double>(high) - low) * std::sqrt(weights[k] / total_weight);
      if (range > best_range) {
        probe = k;
        best_range = range;
      }
    }
    // Allow for rounding of the fitter's output scalar before thresholding.
    radius = (o.max_rms + 8 * std::numeric_limits<S>::epsilon() * (1 + o.max_rms)) /
             std::sqrt(double(weights[probe]) / total_weight);
    for (std::size_t c = 0; c < clips.size(); ++c) {
      for (std::size_t j = 0; j < clouds[c].size(); ++j)
        by_height[c].emplace_back(clouds[c][j](probe, 1), j);
      std::sort(by_height[c].begin(), by_height[c].end());
    }
  }
  std::vector<MotionGraphEdgeT<S>> candidates;
  using WindowPair = std::pair<std::size_t, std::size_t>;
  for (std::size_t a = 0; a < clips.size(); ++a)
    for (std::size_t b = 0; b < clips.size(); ++b) {
      const std::size_t na = clouds[a].size(), nb = clouds[b].size();
      if (!height_index && na && nb > (o.max_comparisons - g.comparisons) / na)
        throw std::invalid_argument(
            "Motion graph exceeds comparison budget; increase stride or budget");
      std::map<WindowPair, PlanarRegistrationT<S>> fits;
      auto compare = [&](std::size_t i, std::size_t j) {
        if (g.comparisons == o.max_comparisons)
          throw std::invalid_argument("Motion graph exceeds comparison budget");
        ++g.comparisons;
        const auto gap = (std::max(i, j) - std::min(i, j)) * o.stride;
        if (a == b && gap < std::max(o.same_clip_separation, o.window))
          return;
        auto fit = register_points(clouds[b][j], clouds[a][i], o.space, weights);
        if (fit.rms <= o.max_rms)
          fits.emplace(WindowPair{i, j}, std::move(fit));
      };
      for (std::size_t i = 0; i < na; ++i) {
        if (!height_index) {
          for (std::size_t j = 0; j < nb; ++j)
            compare(i, j);
          continue;
        }
        const double y = clouds[a][i](probe, 1);
        const auto &index = by_height[b];
        const auto begin = std::lower_bound(index.begin(), index.end(),
                                            Height{std::nextafter(y - radius, -INFINITY), 0});
        for (auto entry = begin;
             entry != index.end() && entry->first <= std::nextafter(y + radius, INFINITY); ++entry)
          compare(i, entry->second);
      }
      for (const auto &entry : fits) {
        const auto [i, j] = entry.first;
        const auto first_i = i - std::min(i, o.local_minimum_radius),
                   first_j = j - std::min(j, o.local_minimum_radius);
        const auto last_i = i + std::min(na - 1 - i, o.local_minimum_radius),
                   last_j = j + std::min(nb - 1 - j, o.local_minimum_radius);
        bool minimum = true;
        for (std::size_t u = first_i; u <= last_i && minimum; ++u) {
          auto other = fits.lower_bound(WindowPair{u, first_j});
          while (other != fits.end() && other->first.first == u && other->first.second <= last_j) {
            if (other->second.rms < entry.second.rms ||
                (other->second.rms == entry.second.rms && other->first < entry.first)) {
              minimum = false;
              break;
            }
            ++other;
          }
        }
        if (minimum)
          candidates.push_back({base[a] + i * o.stride, base[b] + j * o.stride + o.window - 1,
                                o.window, true, entry.second.transform, entry.second.rms});
      }
    }
  std::stable_sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
    if (a.from != b.from)
      return a.from < b.from;
    if (a.rms != b.rms)
      return a.rms < b.rms;
    return a.to < b.to;
  });
  std::vector<std::size_t> count(g.nodes.size(), 0);
  for (const auto &e : candidates)
    if (count[e.from]++ < o.max_transitions_per_node)
      add(e);
  g.component = motion_graph_components(g);
  if (o.keep_largest_cycle) {
    std::vector<std::size_t> sizes(g.nodes.size(), 0);
    for (int c : g.component)
      if (c >= 0)
        ++sizes[c];
    int best = -1;
    std::size_t largest = 1;
    for (std::size_t c = 0; c < sizes.size(); ++c)
      if (sizes[c] > largest) {
        largest = sizes[c];
        best = int(c);
      }
    for (std::size_t n = 0; n < g.nodes.size(); ++n)
      g.nodes[n].enabled = best >= 0 && g.component[n] == best;
    g.component = motion_graph_components(g);
  }
  return g;
}
template <class S>
MotionGraphT<S> build_annotated_motion_graph(const std::vector<MotionAssetT<S>> &assets,
                                             const MotionGraphOptions &options,
                                             const std::vector<GraphLandmarkT<S>> &landmarks,
                                             EventPolicy policy) {
  std::vector<SampledMotionT<S>> clips;
  std::vector<std::optional<ContactTrackT<S>>> contacts;
  for (const auto &asset : assets) {
    if (asset.contacts) {
      validate(*asset.contacts);
      if (!asset.motion.skeleton || !compatible(*asset.contacts->skeleton, *asset.motion.skeleton))
        throw std::invalid_argument("Graph contact skeleton mismatch");
    }
    clips.push_back(asset.motion);
    contacts.push_back(asset.contacts);
  }
  auto graph = build_motion_graph(clips, options, landmarks);
  graph.annotations = policy;
  graph.contact_tracks = std::move(contacts);
  return graph;
}
namespace {
template <class S, class Output>
void transfer_annotations(const MotionGraphT<S> &g, MotionGraphStateT<S> start,
                          const std::vector<std::size_t> &edges, Output &out) {
  if (g.annotations == EventPolicy::Drop)
    return;
  if (!g.contact_tracks.empty() && g.contact_tracks.size() != g.clips.size())
    throw std::invalid_argument("Graph contact track count mismatch");
  struct Span {
    std::size_t clip, source, begin, end;
    TransformT<S> placement;
  };
  std::vector<Span> spans;
  std::map<std::size_t, std::vector<std::size_t>> last;
  auto append = [&](std::size_t clip, std::size_t frame, std::size_t first, std::size_t length,
                    const TransformT<S> &placement) {
    auto &recent = last[clip];
    recent.erase(
        std::remove_if(recent.begin(), recent.end(), [&](auto i) { return spans[i].end < first; }),
        recent.end());
    for (auto i : recent) {
      auto &s = spans[i];
      if (frame == s.source + first - s.begin && s.placement.matrix() == placement.matrix()) {
        s.end = std::max(s.end, first + length);
        return;
      }
    }
    recent.push_back(spans.size());
    spans.push_back({clip, frame, first, first + length, placement});
  };
  std::size_t first = 0;
  auto place = start.placement;
  if (edges.empty()) {
    const auto &n = g.nodes[start.node];
    append(n.clip, n.frame, 0, 0, place);
  }
  for (auto id : edges) {
    const auto &e = g.edges[id];
    const auto &a = g.nodes[e.from], &b = g.nodes[e.to];
    const auto length = e.window - 1;
    if (!e.transition || g.annotations != EventPolicy::Second)
      append(a.clip, a.frame, first, length, place);
    if (e.transition) {
      place = compose_rigid(place, e.placement);
      if (g.annotations != EventPolicy::First)
        append(b.clip, b.frame - length, first, length, place);
    }
    first += length;
  }
  for (const auto &s : spans) {
    const auto &m = g.clips[s.clip];
    const double lo = m.start + s.source * m.interval,
                 hi = m.start + (s.source + s.end - s.begin) * m.interval;
    const double ol = out.motion.start + s.begin * out.motion.interval;
    const double oh = out.motion.start + s.end * out.motion.interval;
    auto mapped = [&](double t) {
      return t <= lo ? ol : t >= hi ? oh : std::clamp(ol + (t - lo), ol, oh);
    };
    for (const auto &e : m.events)
      if (e.end >= lo && e.begin <= hi)
        out.motion.events.push_back({e.name, mapped(e.begin), mapped(e.end)});
    if (g.contact_tracks.empty() || !g.contact_tracks[s.clip])
      continue;
    const auto &track = *g.contact_tracks[s.clip];
    if (!track.skeleton || !compatible(*m.skeleton, *track.skeleton))
      throw std::invalid_argument("Graph contact skeleton mismatch");
    for (std::size_t j = 0; j < track.contacts.size(); ++j) {
      auto c = track.contacts[j];
      if (c.end < lo || c.begin > hi)
        continue;
      c.begin = mapped(c.begin);
      c.end = mapped(c.end);
      c.position = s.placement.rotation * c.position + s.placement.translation;
      if (c.orientation)
        c.orientation = (s.placement.rotation * *c.orientation).normalized();
      out.contacts.push_back({s.clip, j, std::move(c)});
    }
  }
  std::stable_sort(out.motion.events.begin(), out.motion.events.end(),
                   [](const Event &a, const Event &b) { return a.begin < b.begin; });
  std::stable_sort(out.contacts.begin(), out.contacts.end(),
                   [](const auto &a, const auto &b) { return a.contact.begin < b.contact.begin; });
}
} // namespace
template <class S>
static GraphSegmentT<S> advance_edge(const MotionGraphT<S> &g, MotionGraphStateT<S> &state,
                                     std::size_t edge, bool annotate) {
  check_topology(g);
  if (state.node >= g.nodes.size() || !g.nodes[state.node].enabled || !std::isfinite(state.time) ||
      edge >= g.edges.size())
    throw std::invalid_argument("Invalid graph state/edge");
  (void)inverse_rigid(state.placement);
  const auto &e = g.edges[edge];
  if (e.from != state.node || !g.nodes[e.to].enabled)
    throw std::invalid_argument("Edge does not leave current active node");
  const auto &a = g.nodes[e.from];
  const auto &b = g.nodes[e.to];
  const auto &first = g.clips[a.clip];
  const auto &second = g.clips[b.clip];
  validate(first);
  validate(second);
  if (!compatible(*first.skeleton, *second.skeleton) ||
      std::abs(first.interval - second.interval) > 1e-12 ||
      first.morph_weights.size() != second.morph_weights.size())
    throw std::invalid_argument("Graph source layout changed");
  for (const auto &x : first.morph_weights) {
    const auto it = second.morph_weights.find(x.first);
    if (it == second.morph_weights.end() || it->second.cols() != x.second.cols())
      throw std::invalid_argument("Graph source morph layout changed");
  }
  if (e.window < 2 || e.window > first.frames() || a.frame > first.frames() - e.window ||
      (e.transition ? b.frame + 1 < e.window
                    : (e.window != 2 || a.clip != b.clip || b.frame != a.frame + 1)))
    throw std::invalid_argument("Graph edge window invalid");
  const auto next = compose_rigid(state.placement, e.placement);
  GraphSegmentT<S> result;
  result.motion.skeleton = first.skeleton;
  result.motion.start = state.time;
  result.motion.interval = first.interval;
  for (std::size_t f = 0; f < e.window; ++f) {
    auto p = place_pose(frame_pose(first, a.frame + f), state.placement);
    std::size_t bf = e.transition ? b.frame + 1 - e.window + f : a.frame + f;
    double weight = 0;
    if (e.transition) {
      double u = double(f) / double(e.window - 1);
      weight = u * u * (3 - 2 * u);
      auto q = place_pose(frame_pose(second, bf), next);
      for (std::size_t j = 0; j < p.local.size(); ++j) {
        p.local[j].translation =
            (S(1) - S(weight)) * p.local[j].translation + S(weight) * q.local[j].translation;
        p.local[j].scale = (S(1) - S(weight)) * p.local[j].scale + S(weight) * q.local[j].scale;
        p.local[j].rotation =
            p.local[j].rotation.slerp(S(weight), q.local[j].rotation).normalized();
      }
      for (auto &x : p.morph_weights) {
        const auto &y = q.morph_weights.at(x.first);
        if (x.second.size() != y.size())
          throw std::invalid_argument("Graph morph layout changed");
        for (std::size_t j = 0; j < x.second.size(); ++j)
          x.second[j] = (S(1) - S(weight)) * x.second[j] + S(weight) * y[j];
      }
    }
    append_pose(result.motion, p);
    result.sources.push_back({a.clip, a.frame + f, e.transition ? b.clip : a.clip, bf, weight});
  }
  if (annotate)
    transfer_annotations(g, state, {edge}, result);
  validate(result.motion);
  state.node = e.to;
  if (e.transition)
    state.placement = next;
  state.time = result.motion.end();
  return result;
}
template <class S>
GraphSegmentT<S> advance_motion_graph(const MotionGraphT<S> &g, MotionGraphStateT<S> &state,
                                      std::size_t edge) {
  return advance_edge(g, state, edge, true);
}
template <class S>
GraphWalkT<S> walk_motion_graph(const MotionGraphT<S> &g, MotionGraphStateT<S> state,
                                std::size_t max_edges, const MotionGraphSelectorT<S> &selector,
                                std::size_t max_frames) {
  check_topology(g);
  if (state.node >= g.nodes.size() || !g.nodes[state.node].enabled || !std::isfinite(state.time) ||
      max_frames < 1)
    throw std::invalid_argument("Invalid graph walk start or frame budget");
  (void)inverse_rigid(state.placement);
  GraphWalkT<S> result;
  const auto initial = state;
  const auto &first = g.nodes[state.node];
  const auto &clip = g.clips[first.clip];
  validate(clip);
  result.motion.skeleton = clip.skeleton;
  result.motion.interval = clip.interval;
  result.motion.start = state.time;
  append_pose(result.motion, place_pose(frame_pose(clip, first.frame), state.placement));
  result.sources.push_back({first.clip, first.frame, first.clip, first.frame, 0});
  for (std::size_t step = 0; step < max_edges; ++step) {
    std::vector<std::size_t> outgoing;
    for (auto e : g.outgoing[state.node])
      if (g.nodes[g.edges[e].to].enabled)
        outgoing.push_back(e);
    if (outgoing.empty()) {
      result.dead_end = true;
      break;
    }
    auto chosen =
        selector ? selector(state, outgoing) : std::optional<std::size_t>(outgoing.front());
    if (!chosen) {
      result.stopped = true;
      break;
    }
    if (std::find(outgoing.begin(), outgoing.end(), *chosen) == outgoing.end())
      throw std::invalid_argument("Selector returned a non-outgoing edge");
    auto window = g.edges[*chosen].window;
    if (window < 2 || window - 1 > max_frames - result.motion.frames())
      throw std::invalid_argument("Graph walk exceeds frame budget");
    auto segment = advance_edge(g, state, *chosen, false);
    for (std::size_t f = 1; f < segment.motion.frames(); ++f) {
      append_pose(result.motion, frame_pose(segment.motion, f));
      result.sources.push_back(segment.sources[f]);
    }
    result.edges.push_back(*chosen);
  }
  transfer_annotations(g, initial, result.edges, result);
  result.state = state;
  validate(result.motion);
  return result;
}
template <class S>
GraphWalkT<S> route_motion_graph(const MotionGraphT<S> &g, MotionGraphStateT<S> state,
                                 std::size_t target, std::size_t steps, std::size_t budget) {
  check_topology(g);
  if (state.node >= g.nodes.size() || target >= g.nodes.size() || !g.nodes[state.node].enabled ||
      !g.nodes[target].enabled || !std::isfinite(state.time) || !budget)
    throw std::invalid_argument("Invalid motion graph route");
  const auto absent = g.edges.size();
  std::vector<std::size_t> previous(g.nodes.size(), absent);
  std::vector<std::size_t> distance(g.nodes.size(), std::numeric_limits<std::size_t>::max());
  using Entry = std::pair<std::size_t, std::size_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
  distance[state.node] = 1;
  queue.emplace(1, state.node);
  while (!queue.empty()) {
    auto [frames, node] = queue.top();
    queue.pop();
    if (frames != distance[node])
      continue;
    if (node == target)
      break;
    for (auto index : g.outgoing[node]) {
      const auto &edge = g.edges[index];
      if (!g.nodes[edge.to].enabled || edge.window < 2 || edge.window - 1 > budget - frames)
        continue;
      auto cost = frames + (edge.window - 1);
      if (cost < distance[edge.to]) {
        distance[edge.to] = cost;
        previous[edge.to] = index;
        queue.emplace(cost, edge.to);
      }
    }
  }
  if (target == state.node || previous[target] != absent) {
    std::vector<std::size_t> path;
    for (std::size_t n = target; n != state.node; n = g.edges[previous[n]].from)
      path.push_back(previous[n]);
    std::reverse(path.begin(), path.end());
    std::size_t k = 0;
    MotionGraphSelectorT<S> choose = [&](const auto &, const auto &) -> std::optional<std::size_t> {
      return path.at(k++);
    };
    return walk_motion_graph(g, state, path.size(), choose, budget);
  }
  if (!steps || steps >= budget)
    throw std::length_error("Procedural bridge exceeds frame budget");
  (void)inverse_rigid(state.placement);
  const auto first = g.nodes[state.node], last = g.nodes[target];
  const auto &left = g.clips.at(first.clip), &right = g.clips.at(last.clip);
  validate(left);
  validate(right);
  if (!compatible(*left.skeleton, *right.skeleton) || first.frame >= left.frames() ||
      last.frame >= right.frames())
    throw std::invalid_argument("Incompatible procedural bridge endpoints");
  auto posed = [&](const auto &m, std::size_t f) {
    return place_pose(frame_pose(m, f), state.placement);
  };
  auto velocity = [&](const auto &m, std::size_t frame, bool outgoing) {
    if (m.frames() == 1)
      return zero_velocity(posed(m, frame));
    auto lo = (outgoing && frame + 1 < m.frames()) || !frame ? frame : frame - 1;
    return pose_velocity(posed(m, lo), posed(m, lo + 1), m.interval);
  };
  const auto a = posed(left, first.frame), b = posed(right, last.frame);
  const auto va = velocity(left, first.frame, false), vb = velocity(right, last.frame, true);
  if (a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Unequal morph layouts");
  for (const auto &[id, v] : a.morph_weights)
    if (!b.morph_weights.count(id) || b.morph_weights.at(id).size() != v.size())
      throw std::invalid_argument("Unequal morph layouts");
  const double duration = steps * left.interval;
  if (!std::isfinite(duration) || !std::isfinite(state.time + duration))
    throw std::range_error("Unrepresentable bridge duration");
  GraphWalkT<S> result;
  auto &m = result.motion;
  m.name = "Procedural bridge";
  m.skeleton = left.skeleton;
  m.start = state.time;
  m.interval = left.interval;
  for (std::size_t k = 0; k <= steps; ++k) {
    const S t = S(double(k) / steps), u = 1 - t, d = S(duration);
    auto hermite = [&](S x, S y, S v, S w) {
      return u * u * (1 + 2 * t) * x + t * t * (3 - 2 * t) * y + t * u * d * (u * v - t * w);
    };
    auto p = k == steps ? b : a;
    if (k && k < steps) {
      for (std::size_t j = 0; j < p.local.size(); ++j) {
        for (int i = 0; i < 3; ++i) {
          p.local[j].translation[i] = hermite(a.local[j].translation[i], b.local[j].translation[i],
                                              va.translation[j][i], vb.translation[j][i]);
          const auto x = a.local[j].scale[i], y = b.local[j].scale[i];
          if ((x > 0) != (y > 0) || x == 0 || y == 0)
            throw std::domain_error("Bridge would cross singular scale");
          p.local[j].scale[i] =
              std::copysign(std::exp(hermite(std::log(std::abs(x)), std::log(std::abs(y)),
                                             va.scale[j][i] / x, vb.scale[j][i] / y)),
                            x);
        }
        auto q0 = a.local[j].rotation, q3 = b.local[j].rotation;
        Quat<S> q1 = rotation_exp<S>((va.rotation[j] * d / 3).eval()) * q0;
        Quat<S> q2 = rotation_exp<S>((-vb.rotation[j] * d / 3).eval()) * q3;
        auto mid = slerp(q1, q2, t);
        p.local[j].rotation =
            slerp(slerp(slerp(q0, q1, t), mid, t), slerp(mid, slerp(q2, q3, t), t), t);
      }
      for (auto &[id, v] : p.morph_weights)
        for (std::size_t i = 0; i < v.size(); ++i)
          v[i] = hermite(a.morph_weights.at(id)[i], b.morph_weights.at(id)[i], va.morph.at(id)[i],
                         vb.morph.at(id)[i]);
    }
    append_pose(m, p);
    result.sources.push_back(
        {first.clip, first.frame, last.clip, last.frame, double(t), k > 0 && k < steps});
  }
  auto endpoint = [&](const auto &node, double time) {
    const auto &clip = g.clips.at(node.clip);
    const double at = clip.start + node.frame * clip.interval;
    for (const auto &e : clip.events)
      if (e.begin <= at && at <= e.end)
        m.events.push_back({e.name, time, time});
    if (node.clip < g.contact_tracks.size() && g.contact_tracks[node.clip]) {
      const auto &track = *g.contact_tracks[node.clip];
      for (std::size_t j = 0; j < track.contacts.size(); ++j) {
        auto c = track.contacts[j];
        if (c.begin <= at && at <= c.end) {
          c.begin = c.end = time;
          c.position = state.placement.translation + state.placement.rotation * c.position;
          if (c.orientation)
            c.orientation = normalized<S>(state.placement.rotation * (*c.orientation));
          result.contacts.push_back({node.clip, j, c});
        }
      }
    }
  };
  if (g.annotations != EventPolicy::Drop) {
    endpoint(first, m.start);
    endpoint(last, m.end());
  }
  validate(m);
  state.node = target;
  state.time = m.end();
  result.state = state;
  return result;
}
template GraphWalkT<float> route_motion_graph(const MotionGraphT<float> &, MotionGraphStateT<float>,
                                              std::size_t, std::size_t, std::size_t);
template GraphWalkT<double> route_motion_graph(const MotionGraphT<double> &,
                                               MotionGraphStateT<double>, std::size_t, std::size_t,
                                               std::size_t);
#define INST(S)                                                                                    \
  template PlanarRegistrationT<S> register_planar(const Matrix<S> &, const Matrix<S> &,            \
                                                  const std::vector<S> &);                         \
  template MotionGraphT<S> build_annotated_motion_graph(                                           \
      const std::vector<MotionAssetT<S>> &, const MotionGraphOptions &,                            \
      const std::vector<GraphLandmarkT<S>> &, EventPolicy);                                        \
  template MotionGraphT<S> build_motion_graph(const std::vector<SampledMotionT<S>> &,              \
                                              const MotionGraphOptions &,                          \
                                              const std::vector<GraphLandmarkT<S>> &);             \
  template std::vector<int> motion_graph_components(const MotionGraphT<S> &);                      \
  template GraphSegmentT<S> advance_motion_graph(const MotionGraphT<S> &, MotionGraphStateT<S> &,  \
                                                 std::size_t);                                     \
  template GraphWalkT<S> walk_motion_graph(const MotionGraphT<S> &, MotionGraphStateT<S>,          \
                                           std::size_t, const MotionGraphSelectorT<S> &,           \
                                           std::size_t);
INST(float)
INST(double)
#undef INST
} // namespace anima
