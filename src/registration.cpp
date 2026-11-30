// SPDX-License-Identifier: MPL-2.0
#include "sampling_grid.h"
#include <algorithm>
#include <anima/blending.h>
#include <anima/kinematics.h>
#include <anima/registration.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>
#include <set>
namespace anima {
DTWResult bounded_time_warp(const Eigen::MatrixXd &cost, int limit, size_t max_states) {
  if (!cost.rows() || !cost.cols() || !cost.allFinite() || (cost.array() < 0).any() || limit < 1 ||
      limit > 1000)
    throw std::invalid_argument("Invalid bounded DTW costs or run limit");
  const size_t n = size_t(cost.rows()), m = size_t(cost.cols()), states = size_t(1 + 2 * limit);
  if (m > max_states / states || n > max_states / (m * states))
    throw std::length_error("DTW state budget exceeded");
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> dp(n * m * states, inf);
  std::vector<int> prev(dp.size(), -1);
  auto at = [&](size_t i, size_t j, size_t s) { return (i * m + j) * states + s; };
  dp[0] = cost(0, 0);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j) {
      if (!i && !j)
        continue;
      auto relax = [&](int state, size_t pi, size_t pj, int ps) {
        const auto k = at(i, j, size_t(state));
        const double v = dp[at(pi, pj, size_t(ps))] + cost(i, j);
        if (v < dp[k]) {
          dp[k] = v;
          prev[k] = ps;
        }
      };
      if (i && j)
        for (int s = 0; s < int(states); ++s)
          relax(0, i - 1, j - 1, s);
      if (i) {
        relax(1, i - 1, j, 0);
        for (int s = limit + 1; s < int(states); ++s)
          relax(1, i - 1, j, s);
        for (int s = 2; s <= limit; ++s)
          relax(s, i - 1, j, s - 1);
      }
      if (j) {
        relax(limit + 1, i, j - 1, 0);
        for (int s = 1; s <= limit; ++s)
          relax(limit + 1, i, j - 1, s);
        for (int s = limit + 2; s < int(states); ++s)
          relax(s, i, j - 1, s - 1);
      }
    }
  int s = 0;
  for (int k = 1; k < int(states); ++k)
    if (dp[at(n - 1, m - 1, k)] < dp[at(n - 1, m - 1, s)])
      s = k;
  DTWResult out;
  out.cost = dp[at(n - 1, m - 1, s)];
  out.reachable = std::isfinite(out.cost);
  if (!out.reachable)
    return out;
  size_t i = n - 1, j = m - 1;
  for (;;) {
    out.path.emplace_back(i, j);
    if (!i && !j)
      break;
    int ps = prev[at(i, j, s)];
    if (s == 0) {
      --i;
      --j;
    } else if (s <= limit)
      --i;
    else
      --j;
    s = ps;
  }
  std::reverse(out.path.begin(), out.path.end());
  return out;
}
namespace {
std::vector<double> slopes(const std::vector<double> &x, const std::vector<double> &y,
                           bool monotone) {
  std::vector<double> d(x.size() - 1), s(x.size());
  for (size_t i = 0; i < d.size(); ++i)
    d[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
  for (double value : d)
    if (!std::isfinite(value) || (monotone && value <= 0))
      throw std::invalid_argument("Unrepresentable registration slope");
  s.front() = d.front();
  s.back() = d.back();
  for (size_t i = 1; i + 1 < x.size(); ++i) {
    double h0 = x[i] - x[i - 1], h1 = x[i + 1] - x[i];
    if (monotone) {
      double w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
      s[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    } else
      s[i] = (h1 * d[i - 1] + h0 * d[i]) / (h0 + h1);
  }
  // Fritsch-Carlson sufficient monotonicity bound on each interval.
  if (monotone)
    for (size_t i = 0; i < d.size(); ++i) {
      double a = s[i] / d[i], b = s[i + 1] / d[i], norm = std::hypot(a, b);
      if (norm > 3) {
        s[i] *= 3 / norm;
        s[i + 1] *= 3 / norm;
      }
    }
  for (double value : s)
    if (!std::isfinite(value) || (monotone && value <= 0))
      throw std::invalid_argument("Unrepresentable registration tangent");
  return s;
}
double cubic(const std::vector<double> &x, const std::vector<double> &y, double t, bool monotone) {
  if (!std::isfinite(t) || t < x.front() || t > x.back())
    throw std::out_of_range("Registration time outside range");
  if (t == x.back())
    return y.back();
  auto k = size_t(std::upper_bound(x.begin(), x.end(), t) - x.begin() - 1);
  const double h = x[k + 1] - x[k], u = (t - x[k]) / h;
  auto s = slopes(x, y, monotone);
  const double result =
      (2 * u * u * u - 3 * u * u + 1) * y[k] + (u * u * u - 2 * u * u + u) * h * s[k] +
      (-2 * u * u * u + 3 * u * u) * y[k + 1] + (u * u * u - u * u) * h * s[k + 1];
  if (!std::isfinite(result))
    throw std::invalid_argument("Registration interpolation overflow");
  return result;
}
struct QuadraticBasis {
  std::size_t first;
  std::array<double, 3> values{1, 0, 0};
};
double open_knot(std::size_t i, std::size_t n) {
  return std::clamp((double(i) - 2) / double(n - 2), 0., 1.);
}
QuadraticBasis spline_basis(double u, std::size_t n) {
  const auto span = std::min(n - 1, std::size_t(std::floor(u * (n - 2))) + 2);
  QuadraticBasis basis{span - 2};
  std::array<double, 3> left{}, right{};
  for (int degree = 1; degree <= 2; ++degree) {
    left[degree] = u - open_knot(span + 1 - degree, n);
    right[degree] = open_knot(span + degree, n) - u;
    double saved = 0;
    for (int k = 0; k < degree; ++k) {
      const double t = basis.values[k] / (right[k + 1] + left[degree - k]);
      basis.values[k] = saved + right[k + 1] * t;
      saved = left[degree - k] * t;
    }
    basis.values[degree] = saved;
  }
  return basis;
}
void check_controls(const std::vector<double> &controls) {
  if (controls.empty())
    return;
  if (controls.size() < 3 || controls.front() != 0 || controls.back() != 1)
    throw std::invalid_argument("Invalid clamped registration spline");
  for (std::size_t i = 1; i < controls.size(); ++i)
    if (!std::isfinite(controls[i]) || controls[i] <= controls[i - 1])
      throw std::invalid_argument("Registration controls must increase");
}
double fitted_time(const TimeMap &t, const std::vector<double> &controls, double output) {
  if (controls.empty())
    return smooth_source_time(t, output);
  if (!std::isfinite(output) || output < t.output_times.front() || output > t.output_times.back())
    throw std::out_of_range("Registration time outside fitted domain");
  if (output == t.output_times.front())
    return t.source_times.front();
  if (output == t.output_times.back())
    return t.source_times.back();
  const double u =
      (output - t.output_times.front()) / (t.output_times.back() - t.output_times.front());
  const auto b = spline_basis(u, controls.size());
  double v = 0;
  for (std::size_t k = 0; k < 3; ++k)
    v += b.values[k] * controls[b.first + k];
  return t.source_times.front() +
         (t.source_times.back() - t.source_times.front()) * std::clamp(v, 0., 1.);
}
// Euclidean projection onto monotonically increasing controls, with fixed endpoints.
void project_controls(Eigen::VectorXd &x) {
  struct Block {
    double sum;
    std::size_t count;
  };
  std::vector<Block> blocks;
  const double gap = 1e-8 / (x.size() - 1);
  for (Eigen::Index i = 1; i + 1 < x.size(); ++i) {
    blocks.push_back({x[i] - gap * i, 1});
    while (blocks.size() >= 2) {
      const auto last = blocks.back();
      auto &prior = blocks[blocks.size() - 2];
      if (prior.sum / prior.count <= last.sum / last.count)
        break;
      prior.sum += last.sum;
      prior.count += last.count;
      blocks.pop_back();
    }
  }
  x[0] = 0;
  x[x.size() - 1] = 1;
  Eigen::Index i = 1;
  for (const auto &b : blocks) {
    const double level = std::clamp(b.sum / b.count, 0., 1. - gap * (x.size() - 1));
    for (std::size_t j = 0; j < b.count; ++j, ++i)
      x[i] = level + gap * i;
  }
}
template <class S>
void fit_group_clocks(std::vector<RegistrationCurveT<S>> &curves,
                      const std::vector<SampledMotionT<S>> &motions, const std::vector<S> &weights,
                      std::size_t ref_frames, const RegistrationOptions &o) {
  const auto n = o.group_spline_controls, count = motions.size();
  if (n < 3 || !o.group_spline_iterations || !std::isfinite(o.group_spline_coupling) ||
      o.group_spline_coupling < 0)
    throw std::invalid_argument("Invalid group spline options");
  if (n > o.max_cells / n || count > o.max_cells / (n * n))
    throw std::length_error("Group spline exceeds fit budget");
  std::vector<Eigen::MatrixXd> H;
  std::vector<Eigen::VectorXd> rhs, controls;
  double lipschitz = 0, sum = 0;
  for (std::size_t k = 0; k < count; ++k) {
    sum += double(weights[k]);
    auto &h = H.emplace_back(Eigen::MatrixXd::Zero(n, n));
    auto &b = rhs.emplace_back(Eigen::VectorXd::Zero(n));
    const auto &path = curves[k].correspondence.path;
    for (const auto &pair : path) {
      const auto basis = spline_basis(double(pair.second) / (ref_frames - 1), n);
      const double target = double(pair.first) / (motions[k].frames() - 1);
      for (std::size_t i = 0; i < 3; ++i) {
        b[basis.first + i] += basis.values[i] * target / path.size();
        for (std::size_t j = 0; j < 3; ++j)
          h(basis.first + i, basis.first + j) += basis.values[i] * basis.values[j] / path.size();
      }
    }
    auto &c = controls.emplace_back(n);
    for (std::size_t j = 0; j < n; ++j)
      c[j] = .5 * (open_knot(j + 1, n) + open_knot(j + 2, n));
    lipschitz = std::max(lipschitz, h.rowwise().sum().maxCoeff());
  }
  const double step = 1. / (lipschitz + 2 * o.group_spline_coupling);
  if (!(step > 0) || !std::isfinite(step))
    throw std::invalid_argument("Unrepresentable group spline fit");
  for (std::size_t iteration = 0; iteration < o.group_spline_iterations; ++iteration) {
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(n);
    for (std::size_t k = 0; k < count; ++k)
      mean += (double(weights[k]) / sum) * controls[k];
    double change = 0;
    for (std::size_t k = 0; k < count; ++k) {
      auto next = (controls[k] - step * (H[k] * controls[k] - rhs[k] +
                                         o.group_spline_coupling * (controls[k] - mean)))
                      .eval();
      project_controls(next);
      change = std::max(change, (next - controls[k]).cwiseAbs().maxCoeff());
      controls[k] = std::move(next);
    }
    if (change <= 1e-12)
      break;
  }
  for (std::size_t k = 0; k < count; ++k) {
    curves[k].spline_controls.assign(controls[k].data(), controls[k].data() + n);
    check_controls(curves[k].spline_controls);
  }
}
template <class S> void curve_ok(const RegistrationCurveT<S> &c) {
  validate(c.time);
  check_controls(c.spline_controls);
  if (c.alignment_times.size() < 2 ||
      c.alignment.rows() != Eigen::Index(c.alignment_times.size()) || c.alignment.cols() != 3 ||
      !c.alignment.allFinite())
    throw std::invalid_argument("Invalid alignment curve");
  if (!c.spatial_rotations.empty()) {
    if (c.spatial_rotations.size() != c.alignment_times.size())
      throw std::invalid_argument("Spatial rotation count differs from alignment knots");
    for (const auto &q : c.spatial_rotations)
      if (!q.coeffs().allFinite() || std::abs(q.norm() - S(1)) > S(1e-4))
        throw std::invalid_argument("Invalid spatial alignment quaternion");
  }
  for (size_t i = 0; i < c.alignment_times.size(); ++i)
    if (!std::isfinite(c.alignment_times[i]) ||
        (i && c.alignment_times[i] <= c.alignment_times[i - 1]))
      throw std::invalid_argument("Alignment times must increase");
  if (c.alignment_times.front() != c.time.output_times.front() ||
      c.alignment_times.back() != c.time.output_times.back())
    throw std::invalid_argument("Registration ranges differ");
}
template <class S>
Matrix<S> cloud(const SampledMotionT<S> &m, double time, int radius,
                const std::vector<int> &joints) {
  Matrix<S> out((2 * radius + 1) * joints.size(), 3);
  Eigen::Index row = 0;
  for (int k = -radius; k <= radius; ++k) {
    auto positions =
        joint_positions(sample(m, std::clamp(time + k * m.interval, m.start, m.end())));
    for (int j : joints)
      out.row(row++) = positions[size_t(j)];
  }
  return out;
}
template <class S>
void fit_spatial(RegistrationCurveT<S> &out, const SampledMotionT<S> &source,
                 const SampledMotionT<S> &reference, const std::vector<Matrix<S>> &b,
                 const std::vector<int> &joints, int radius, RegistrationSpace space) {
  out.alignment_times.clear();
  out.rms.clear();
  out.yaw_determined.clear();
  out.spatial_rotations.clear();
  out.rotation_determined.clear();
  out.alignment.resize(reference.frames(), 3);
  for (size_t f = 0; f < reference.frames(); ++f) {
    double t = reference.start + f * reference.interval;
    out.alignment_times.push_back(t);
    auto fit = register_points(
        cloud(source, fitted_time(out.time, out.spline_controls, t), radius, joints), b[f], space);
    out.rotation_determined.push_back(fit.rotation_determined);
    if (space == RegistrationSpace::Rigid3D) {
      out.spatial_rotations.push_back(fit.transform.rotation);
      out.alignment.row(f) = fit.transform.translation.transpose();
      out.rms.push_back(fit.rms);
      continue;
    }
    S yaw = rotation_log(fit.transform.rotation).y();
    if (f) {
      while (yaw - out.alignment(f - 1, 0) > S(3.141592653589793))
        yaw -= S(6.283185307179586);
      while (yaw - out.alignment(f - 1, 0) < S(-3.141592653589793))
        yaw += S(6.283185307179586);
    }
    out.alignment.row(f) << yaw, fit.transform.translation.x(), fit.transform.translation.z();
    out.rms.push_back(fit.rms);
    out.yaw_determined.push_back(fit.yaw_determined);
  }
}
} // namespace
double smooth_source_time(const TimeMap &m, double t) {
  validate(m);
  return cubic(m.output_times, m.source_times, t, true);
}
double smooth_output_time(const TimeMap &m, double t) {
  validate(m);
  if (!std::isfinite(t) || t < m.source_times.front() || t > m.source_times.back())
    throw std::out_of_range("Registration source time outside range");
  if (t == m.source_times.front())
    return m.output_times.front();
  if (t == m.source_times.back())
    return m.output_times.back();
  double a = m.output_times.front(), b = m.output_times.back();
  for (int i = 0; i < 60; ++i) {
    double mid = a + (b - a) * .5;
    if (smooth_source_time(m, mid) < t)
      a = mid;
    else
      b = mid;
  }
  return a + (b - a) * .5;
}
template <class S> double registration_source_time(const RegistrationCurveT<S> &c, double t) {
  validate(c.time);
  check_controls(c.spline_controls);
  return fitted_time(c.time, c.spline_controls, t);
}
template <class S> double registration_output_time(const RegistrationCurveT<S> &c, double t) {
  if (c.spline_controls.empty())
    return smooth_output_time(c.time, t);
  validate(c.time);
  check_controls(c.spline_controls);
  if (!std::isfinite(t) || t < c.time.source_times.front() || t > c.time.source_times.back())
    throw std::out_of_range("Registration source time outside fitted domain");
  auto a = c.time.output_times.front(), b = c.time.output_times.back();
  if (t == c.time.source_times.front())
    return a;
  if (t == c.time.source_times.back())
    return b;
  for (int i = 0; i < 60; ++i) {
    const double mid = a + .5 * (b - a);
    if (fitted_time(c.time, c.spline_controls, mid) < t)
      a = mid;
    else
      b = mid;
  }
  return a + .5 * (b - a);
}
template <class S>
RegistrationCurveT<S> register_motion(const SampledMotionT<S> &source,
                                      const SampledMotionT<S> &reference,
                                      const RegistrationOptions &o) {
  validate(source);
  validate(reference);
  if (!compatible(*source.skeleton, *reference.skeleton) || source.frames() < 2 ||
      reference.frames() < 2 || o.window_radius < 0 || o.window_radius > 100 || o.max_run < 1 ||
      o.max_run > 1000)
    throw std::invalid_argument("Invalid registration input");
  if (reference.frames() > o.max_cells || source.frames() > o.max_cells / reference.frames())
    throw std::length_error("Registration cell budget exceeded");
  std::vector<int> joints = o.joints;
  if (joints.empty())
    for (size_t j = 0; j < source.skeleton->size(); ++j)
      if (!source.skeleton->joints()[j].end_site)
        joints.push_back(int(j));
  std::set<int> seen;
  for (int j : joints)
    if (j < 0 || size_t(j) >= source.skeleton->size() || !seen.insert(j).second)
      throw std::invalid_argument("Invalid registration joint");
  if (joints.empty())
    throw std::invalid_argument("No registration joints");
  std::vector<Matrix<S>> a, b;
  for (size_t f = 0; f < source.frames(); ++f)
    a.push_back(cloud(source, source.start + f * source.interval, o.window_radius, joints));
  for (size_t f = 0; f < reference.frames(); ++f)
    b.push_back(
        cloud(reference, reference.start + f * reference.interval, o.window_radius, joints));
  Eigen::MatrixXd cost(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < b.size(); ++j) {
      double e = register_points(a[i], b[j], o.space).rms;
      cost(i, j) = e * e;
    }
  RegistrationCurveT<S> out;
  const size_t states = size_t(1 + 2 * o.max_run);
  if (o.max_cells > std::numeric_limits<size_t>::max() / states)
    throw std::length_error("Registration state overflow");
  out.correspondence = bounded_time_warp(cost, o.max_run, o.max_cells * states);
  if (!out.correspondence.reachable)
    throw std::runtime_error("No path satisfies registration slope limit");
  out.time = time_map(out.correspondence, source.start, source.interval, source.frames(),
                      reference.start, reference.interval, reference.frames());
  fit_spatial(out, source, reference, b, joints, o.window_radius, o.space);
  return out;
}
template <class S> TransformT<S> registration_transform(const RegistrationCurveT<S> &c, double t) {
  curve_ok(c);
  double value[3];
  for (int j = 0; j < 3; ++j) {
    std::vector<double> y(c.alignment_times.size());
    for (size_t i = 0; i < y.size(); ++i)
      y[i] = c.alignment(i, j);
    value[j] = cubic(c.alignment_times, y, t, false);
  }
  TransformT<S> out;
  if (!c.spatial_rotations.empty()) {
    if (c.spatial_rotations.size() != c.alignment_times.size())
      throw std::invalid_argument("Invalid spatial rotation track");
    auto end = std::lower_bound(c.alignment_times.begin(), c.alignment_times.end(), t);
    std::size_t hi =
        std::min<std::size_t>(end - c.alignment_times.begin(), c.alignment_times.size() - 1);
    std::size_t lo = hi ? hi - 1 : 0;
    double alpha = lo == hi ? 0
                            : std::clamp((t - c.alignment_times[lo]) /
                                             (c.alignment_times[hi] - c.alignment_times[lo]),
                                         0., 1.);
    out.rotation = slerp(c.spatial_rotations[lo], c.spatial_rotations[hi], S(alpha));
    out.translation = Vec3<S>(S(value[0]), S(value[1]), S(value[2]));
    return out;
  }
  out.rotation = Quat<S>(Eigen::AngleAxis<S>(S(value[0]), Vec3<S>::UnitY()));
  out.translation = Vec3<S>(S(value[1]), 0, S(value[2]));
  return out;
}
template <class S>
PoseT<S> sample_registered(const SampledMotionT<S> &source, const RegistrationCurveT<S> &c,
                           double t) {
  validate(source);
  auto transform = registration_transform(c, t);
  if (c.time.source_times.front() < detail::snap_map_endpoint(source.start, c.time.source_times) ||
      c.time.source_times.back() > detail::snap_map_endpoint(source.end(), c.time.source_times))
    throw std::invalid_argument("Registration exceeds source");
  auto pose = sample(source, fitted_time(c.time, c.spline_controls, t));
  for (size_t j = 0; j < pose.local.size(); ++j)
    if (pose.skeleton->joints()[j].parent < 0) {
      auto &r = pose.local[j];
      r.translation = transform.rotation * r.translation + transform.translation;
      r.rotation = normalized<S>(transform.rotation * r.rotation);
    }
  validate(pose);
  return pose;
}
template <class S>
SampledMotionT<S> apply_registration(const SampledMotionT<S> &source,
                                     const RegistrationCurveT<S> &c, double fps) {
  curve_ok(c);
  if (!std::isfinite(fps) || fps <= 0)
    throw std::invalid_argument("Invalid registration rate");
  auto out = source;
  out.split_events.reset();
  out.local.clear();
  out.events.clear();
  out.morph_weights.clear();
  out.start = c.time.output_times.front();
  out.interval = 1 / fps;
  const detail::SamplingGrid grid{out.start, out.interval};
  const auto frames = grid.frames_through(c.time.output_times.back());
  if (!std::isfinite(frames) || frames < 1 || frames > 10000001)
    throw std::length_error("Registration sample budget exceeded");
  const size_t count = size_t(frames);
  for (size_t f = 0; f < count; ++f) {
    double t = std::min(c.time.output_times.back(), out.start + f * out.interval);
    auto p = sample_registered(source, c, t);
    out.local.insert(out.local.end(), p.local.begin(), p.local.end());
    for (const auto &[key, w] : p.morph_weights) {
      auto &v = out.morph_weights[key];
      if (!f)
        v.resize(count, w.size());
      for (size_t k = 0; k < w.size(); ++k)
        v(f, k) = w[k];
    }
  }
  for (auto e : source.events) {
    e.begin = std::max(detail::snap_map_endpoint(e.begin, c.time.source_times),
                       c.time.source_times.front());
    e.end =
        std::min(detail::snap_map_endpoint(e.end, c.time.source_times), c.time.source_times.back());
    if (e.begin > e.end)
      continue;
    e.begin = registration_output_time(c, e.begin);
    e.end = registration_output_time(c, e.end);
    out.events.push_back(e);
  }
  detail::crop_events_to_grid(out);
  if (out.start == source.start && out.interval == source.interval &&
      out.frames() == source.frames() && c.spline_controls.empty() &&
      c.time.source_times == c.time.output_times) {
    out.events = source.events;
    out.split_events = source.split_events;
    detail::crop_events_to_grid(out);
  }
  validate(out);
  return out;
}
template <class S>
ConstraintSetT<S> registration_contacts(const ContactTrackT<S> &a, const ContactTrackT<S> &b,
                                        const RegistrationCurveT<S> &c, S w) {
  validate(a);
  validate(b);
  curve_ok(c);
  if (!compatible(*a.skeleton, *b.skeleton) || !std::isfinite(w) || w < 0 || w > 1)
    throw std::invalid_argument("Invalid contact registration");
  ConstraintSetT<S> out;
  out.skeleton = b.skeleton;
  out.start = c.time.output_times.front();
  out.end = c.time.output_times.back();
  for (const auto &source : a.contacts) {
    double begin = std::max(source.begin, c.time.source_times.front()),
           end = std::min(source.end, c.time.source_times.back());
    if (begin > end)
      continue;
    begin = registration_output_time(c, begin);
    end = registration_output_time(c, end);
    for (const auto &reference : b.contacts)
      if (source.joint == reference.joint) {
        double lo = std::max(begin, reference.begin), hi = std::min(end, reference.end);
        if (lo > hi)
          continue;
        auto t = registration_transform(c, (lo + hi) * .5);
        TimedConstraintT<S> target;
        target.begin = lo;
        target.end = hi;
        target.target.joint = source.joint;
        target.target.position = Vec3<S>(w * (t.rotation * source.position + t.translation) +
                                         (1 - w) * reference.position);
        if (source.orientation && reference.orientation)
          target.target.orientation =
              slerp<S>(*reference.orientation, Quat<S>(t.rotation * *source.orientation), w);
        out.targets.push_back(target);
      }
  }
  validate(out);
  return out;
}
template <class S>
RegisteredBlendT<S>
blend_registered_contacts(const SampledMotionT<S> &source, const ContactTrackT<S> &sc,
                          const SampledMotionT<S> &reference, const ContactTrackT<S> &rc, S w,
                          const RegistrationOptions &registration, const IKOptions &ik,
                          EventPolicy events) {
  validate(sc);
  validate(rc);
  if (!source.skeleton || !reference.skeleton || !compatible(*source.skeleton, *sc.skeleton) ||
      !compatible(*reference.skeleton, *rc.skeleton) || !std::isfinite(w) || w < 0 || w > 1)
    throw std::invalid_argument("Incompatible registered blend assets or weight");
  RegisteredBlendT<S> out;
  out.alignment = register_motion(source, reference, registration);
  auto aligned = apply_registration(source, out.alignment, 1 / reference.interval);
  auto blended = blend(reference, aligned, w, events);
  out.constraints = registration_contacts(sc, rc, out.alignment, w);
  out.corrected = correct_contacts(blended, out.constraints, ik);
  return out;
}
template <class S>
GroupRegistrationT<S> register_motions(const std::vector<SampledMotionT<S>> &motions,
                                       const std::vector<S> &weights, std::size_t clock,
                                       std::size_t updates, const RegistrationOptions &options) {
  if (motions.size() < 2 || weights.size() != motions.size() || clock >= motions.size() || !updates)
    throw std::invalid_argument(
        "Group registration requires a seed clock, weights, and at least two motions");
  S sum = 0;
  for (auto w : weights) {
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("Invalid group registration weight");
    sum += w;
  }
  if (!std::isfinite(sum) || sum <= 0)
    throw std::invalid_argument("Group registration needs positive weight");
  GroupRegistrationT<S> group;
  group.reference = motions[clock];
  group.reference.events.clear();
  for (std::size_t pass = 0;; ++pass) {
    group.curves.clear();
    group.aligned.clear();
    for (const auto &input : motions)
      group.curves.push_back(register_motion(input, group.reference, options));
    if (options.group_spline_controls) {
      fit_group_clocks(group.curves, motions, weights, group.reference.frames(), options);
      auto joints = options.joints;
      if (joints.empty())
        for (std::size_t j = 0; j < group.reference.skeleton->size(); ++j)
          if (!group.reference.skeleton->joints()[j].end_site)
            joints.push_back(int(j));
      std::vector<Matrix<S>> windows;
      for (std::size_t f = 0; f < group.reference.frames(); ++f)
        windows.push_back(cloud(group.reference,
                                group.reference.start + f * group.reference.interval,
                                options.window_radius, joints));
      for (std::size_t k = 0; k < motions.size(); ++k)
        fit_spatial(group.curves[k], motions[k], group.reference, windows, joints,
                    options.window_radius, options.space);
    }
    for (std::size_t k = 0; k < motions.size(); ++k)
      group.aligned.push_back(
          apply_registration(motions[k], group.curves[k], 1 / group.reference.interval));
    if (pass == updates)
      return group;
    group.reference = weighted_blend(group.aligned, weights, {});
  }
}
template GroupRegistrationT<float> register_motions(const std::vector<SampledMotionT<float>> &,
                                                    const std::vector<float> &, std::size_t,
                                                    std::size_t, const RegistrationOptions &);
template GroupRegistrationT<double> register_motions(const std::vector<SampledMotionT<double>> &,
                                                     const std::vector<double> &, std::size_t,
                                                     std::size_t, const RegistrationOptions &);
template RegisteredBlendT<float>
blend_registered_contacts(const SampledMotionT<float> &, const ContactTrackT<float> &,
                          const SampledMotionT<float> &, const ContactTrackT<float> &, float,
                          const RegistrationOptions &, const IKOptions &, EventPolicy);
template RegisteredBlendT<double>
blend_registered_contacts(const SampledMotionT<double> &, const ContactTrackT<double> &,
                          const SampledMotionT<double> &, const ContactTrackT<double> &, double,
                          const RegistrationOptions &, const IKOptions &, EventPolicy);
template double registration_source_time(const RegistrationCurveT<float> &, double);
template double registration_source_time(const RegistrationCurveT<double> &, double);
template double registration_output_time(const RegistrationCurveT<float> &, double);
template double registration_output_time(const RegistrationCurveT<double> &, double);
#define INSTANTIATE(S)                                                                             \
  template RegistrationCurveT<S> register_motion(                                                  \
      const SampledMotionT<S> &, const SampledMotionT<S> &, const RegistrationOptions &);          \
  template TransformT<S> registration_transform(const RegistrationCurveT<S> &, double);            \
  template PoseT<S> sample_registered(const SampledMotionT<S> &, const RegistrationCurveT<S> &,    \
                                      double);                                                     \
  template SampledMotionT<S> apply_registration(const SampledMotionT<S> &,                         \
                                                const RegistrationCurveT<S> &, double);            \
  template ConstraintSetT<S> registration_contacts(                                                \
      const ContactTrackT<S> &, const ContactTrackT<S> &, const RegistrationCurveT<S> &, S);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
