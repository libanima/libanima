// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/evaluation.h>
#include <anima/kinematics.h>
#include <anima/processing.h>
#include <anima/runtime.h>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
namespace anima {
namespace {
std::string precise(double value) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}
void scale_valid(double scale, const std::string &unit) {
  if (!std::isfinite(scale) || scale <= 0 || unit.empty())
    throw std::invalid_argument("Invalid metric scale/unit");
}
void series_valid(const MetricSeries &s) {
  if (s.name.empty() || s.unit.empty())
    throw std::invalid_argument("Metric needs name and unit");
  for (const auto &v : s.samples)
    if (!std::isfinite(v.value) || !std::isfinite(v.time))
      throw std::invalid_argument("Nonfinite metric observation");
}
MetricSummary summary(const std::vector<double> &v) {
  MetricSummary r;
  r.count = v.size();
  if (v.empty())
    return r;
  long double sum = 0, square = 0;
  for (double x : v) {
    sum += x;
    square += static_cast<long double>(x) * x;
  }
  r.mean = double(sum / v.size());
  r.rms = double(std::sqrt(square / v.size()));
  r.minimum = *std::min_element(v.begin(), v.end());
  r.maximum = *std::max_element(v.begin(), v.end());
  return r;
}
template <class S> S heading(const Mat4<S> &m) {
  const Vec3<S> f = m.template block<3, 1>(0, 2);
  if (std::hypot(f.x(), f.z()) < S(1e-8))
    throw std::domain_error("Undefined evaluation heading");
  return std::atan2(f.x(), f.z());
}
template <class S>
TransformT<S> alignment(const SampledMotionT<S> &a, const SampledMotionT<S> &b, int root) {
  const auto ga = forward_kinematics(sample(a, a.start)),
             gb = forward_kinematics(sample(b, b.start));
  TransformT<S> t;
  t.rotation = rotation_exp<S>(Vec3<S>(0, heading(gb[root]) - heading(ga[root]), 0));
  Vec3<S> pa = ga[root].template block<3, 1>(0, 3), pb = gb[root].template block<3, 1>(0, 3);
  pa.y() = pb.y() = 0;
  t.translation = pb - t.rotation * pa;
  return t;
}
} // namespace
MetricSummary summarize(const MetricSeries &s) {
  series_valid(s);
  std::vector<double> v;
  for (const auto &x : s.samples)
    v.push_back(x.value);
  return summary(v);
}
std::map<std::size_t, MetricSummary> summarize_frames(const MetricSeries &s) {
  series_valid(s);
  std::map<std::size_t, std::vector<double>> groups;
  for (const auto &x : s.samples)
    groups[x.frame].push_back(x.value);
  std::map<std::size_t, MetricSummary> out;
  for (const auto &g : groups)
    out[g.first] = summary(g.second);
  return out;
}
MetricSummary summarize_dataset(const std::vector<MetricSeries> &series, AggregationWeight weight) {
  if (weight != AggregationWeight::Samples && weight != AggregationWeight::Clips)
    throw std::invalid_argument("Invalid aggregation weight");
  std::vector<double> values;
  std::vector<MetricSummary> clips;
  MetricSummary out;
  for (const auto &s : series) {
    series_valid(s);
    const auto &first = series.front();
    if (s.name != first.name || s.unit != first.unit || s.element_kind != first.element_kind ||
        s.settings != first.settings)
      throw std::invalid_argument("Incompatible dataset metric definitions");
    if (weight == AggregationWeight::Samples) {
      for (const auto &x : s.samples)
        values.push_back(x.value);
    } else {
      auto c = summarize(s);
      if (c.count)
        clips.push_back(c);
    }
  }
  if (weight == AggregationWeight::Samples)
    return summary(values);
  if (clips.empty())
    return out;
  long double sum = 0, square = 0;
  double lo = *clips.front().minimum, hi = *clips.front().maximum;
  for (const auto &c : clips) {
    out.count += c.count;
    sum += *c.mean;
    square += static_cast<long double>(*c.rms) * (*c.rms);
    lo = std::min(lo, *c.minimum);
    hi = std::max(hi, *c.maximum);
  }
  out.mean = double(sum / clips.size());
  out.rms = double(std::sqrt(square / clips.size()));
  out.minimum = lo;
  out.maximum = hi;
  return out;
}
template <class S> EvaluationResult evaluate_motion(const EvaluationContextT<S> &c) {
  if (!c.motion)
    throw std::invalid_argument("Missing evaluation motion");
  validate(*c.motion);
  const auto &m = *c.motion;
  const auto &o = c.options;
  scale_valid(o.length_scale, o.length_unit);
  if (o.root < 0 || o.root >= int(m.skeleton->size()) ||
      (o.alignment != EvaluationAlignment::None &&
       o.alignment != EvaluationAlignment::FirstRootPlanar))
    throw std::invalid_argument("Invalid evaluation root/alignment");
  std::vector<int> joints = o.joints;
  if (joints.empty())
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      joints.push_back(int(j));
  std::set<int> unique;
  for (int j : joints)
    if (j < 0 || j >= int(m.skeleton->size()) || !unique.insert(j).second)
      throw std::invalid_argument("Invalid/duplicate evaluation joint");
  std::set<std::size_t> transitions;
  for (auto f : o.transition_frames)
    if (!f || f >= m.frames() || !transitions.insert(f).second)
      throw std::invalid_argument("Invalid/duplicate transition frame");
  if (c.reference) {
    validate(*c.reference);
    if (!compatible(*m.skeleton, *c.reference->skeleton) || m.frames() != c.reference->frames() ||
        std::abs(m.start - c.reference->start) > 1e-9 ||
        std::abs(m.interval - c.reference->interval) > 1e-9)
      throw std::invalid_argument("Evaluation reference must share skeleton and sample grid");
  }
  if (o.alignment != EvaluationAlignment::None && !c.reference)
    throw std::invalid_argument("Alignment requires reference");
  TransformT<S> placement;
  if (o.alignment == EvaluationAlignment::FirstRootPlanar)
    placement = alignment(m, *c.reference, o.root);
  EvaluationResult out;
  auto create = [&](const std::string &name, const std::string &unit,
                    const std::string &kind) -> std::size_t {
    MetricSeries s;
    s.name = name;
    s.unit = unit;
    s.element_kind = kind;
    s.input_id = c.input_id;
    s.reference_id = c.reference_id;
    s.settings["alignment"] =
        o.alignment == EvaluationAlignment::None ? "none" : "first-root-planar";
    s.settings["length_scale"] = precise(o.length_scale);
    s.settings["root"] = std::to_string(o.root);
    std::string selected;
    for (int joint : joints)
      selected += (selected.empty() ? "" : ",") + std::to_string(joint);
    s.settings["joints"] = selected;
    out.metrics.push_back(std::move(s));
    return out.metrics.size() - 1;
  };
  auto append = [&](std::size_t index, std::size_t f, int element, double value) {
    if (!std::isfinite(value))
      throw std::domain_error("Nonfinite metric result");
    out.metrics[index].samples.push_back({f, m.start + f * m.interval, element, value});
  };
  const auto absent = std::numeric_limits<std::size_t>::max();
  std::size_t jp = absent, jr = absent, rp = absent, rh = absent;
  if (c.reference) {
    jp = create("joint_position_error", o.length_unit, "joint");
    rp = create("root_position_error", o.length_unit, "joint");
    rh = create("root_heading_error", "rad", "joint");
    if (o.rotation_errors)
      jr = create("joint_rotation_error", "rad", "joint");
  }
  std::size_t limits = o.limits.empty() ? absent : create("joint_limit_violation", "rad", "joint");
  std::size_t penetration =
      c.colliders.empty() ? absent : create("penetration_depth", o.length_unit, "collider");
  std::size_t tj = transitions.empty() ? absent
                                       : create("transition_position_jump", o.length_unit, "joint"),
              tr = transitions.empty() || !o.rotation_errors
                       ? absent
                       : create("transition_rotation_jump", "rad", "joint");
  Matrix<S> positions(m.frames(), joints.size() * 3);
  std::vector<Mat4<S>> previous;
  SampledMotionT<S> aligned = m;
  for (std::size_t f = 0; f < m.frames(); ++f) {
    const double t = m.start + f * m.interval;
    auto pose = sample(m, t);
    if (o.alignment != EvaluationAlignment::None) {
      pose = place_pose(pose, placement);
      std::copy(pose.local.begin(), pose.local.end(),
                aligned.local.begin() + f * pose.local.size());
    }
    const auto globals = forward_kinematics(pose);
    for (std::size_t k = 0; k < joints.size(); ++k)
      positions.template block<1, 3>(f, k * 3) =
          globals[joints[k]].template block<3, 1>(0, 3).transpose();
    if (c.reference) {
      const auto ref = forward_kinematics(sample(*c.reference, t));
      for (int j : joints) {
        append(jp, f, j,
               (globals[j].template block<3, 1>(0, 3) - ref[j].template block<3, 1>(0, 3)).norm() /
                   o.length_scale);
        if (jr != absent)
          append(
              jr, f, j,
              angular_distance(from_rotation_matrix(Mat3<S>(globals[j].template block<3, 3>(0, 0))),
                               from_rotation_matrix(Mat3<S>(ref[j].template block<3, 3>(0, 0)))));
      }
      append(rp, f, o.root,
             (globals[o.root].template block<3, 1>(0, 3) - ref[o.root].template block<3, 1>(0, 3))
                     .norm() /
                 o.length_scale);
      const S delta = heading(globals[o.root]) - heading(ref[o.root]);
      append(rh, f, o.root, std::abs(std::atan2(std::sin(delta), std::cos(delta))));
    }
    if (limits != absent) {
      const auto projected = enforce_joint_limits(pose, o.limits);
      for (const auto &l : o.limits)
        append(limits, f, l.joint,
               angular_distance(pose.local[l.joint].rotation, projected.local[l.joint].rotation));
    }
    if (penetration != absent) {
      std::vector<double> depth(c.colliders.size(), 0);
      for (const auto &p : penetrations(pose, c.colliders, c.obstacles))
        depth[p.collider] = std::max(depth[p.collider], double(p.depth));
      for (std::size_t k = 0; k < depth.size(); ++k)
        append(penetration, f, int(k), depth[k] / o.length_scale);
      out.metrics[penetration].settings["aggregation_over_obstacles"] =
          "maximum depth per collider";
    }
    if (transitions.count(f)) {
      for (int j : joints) {
        append(tj, f, j,
               (globals[j].template block<3, 1>(0, 3) - previous[j].template block<3, 1>(0, 3))
                       .norm() /
                   o.length_scale);
        if (tr != absent)
          append(tr, f, j,
                 angular_distance(
                     from_rotation_matrix(Mat3<S>(globals[j].template block<3, 3>(0, 0))),
                     from_rotation_matrix(Mat3<S>(previous[j].template block<3, 3>(0, 0)))));
      }
    }
    previous = globals;
  }
  if (o.derivatives) {
    const std::string names[] = {"joint_speed", "joint_acceleration", "joint_jerk"};
    for (int order = 1; order <= 3; ++order) {
      if (m.frames() <= std::size_t(order)) {
        out.warnings.push_back(names[order - 1] +
                               " requires more frames than its derivative order");
        continue;
      }
      const int stencil = int(std::min<std::size_t>(5, m.frames()));
      const auto derivative = differentiate(positions, m.interval, order, 5);
      const auto k = create(names[order - 1],
                            o.length_unit + (order == 1   ? "/s"
                                             : order == 2 ? "/s^2"
                                                          : "/s^3"),
                            "joint");
      out.metrics[k].settings["derivative_stencil"] = std::to_string(stencil);
      for (std::size_t f = 0; f < m.frames(); ++f)
        for (std::size_t j = 0; j < joints.size(); ++j)
          append(k, f, joints[j],
                 derivative.template block<1, 3>(f, j * 3).norm() / o.length_scale);
    }
  }
  if (c.contacts) {
    const auto diagnostics = contact_diagnostics(aligned, *c.contacts);
    auto cp = create("contact_position_error", o.length_unit, "attachment"),
         co = create("contact_orientation_error", "rad", "attachment"),
         cs = create("contact_sliding_speed", o.length_unit + "/s", "attachment"),
         ca = create("contact_angular_speed", "rad/s", "attachment");
    for (auto k : {cp, co, cs, ca}) {
      out.metrics[k].settings["contact_reference"] =
          "requested attachment in its moving reference frame";
      out.metrics[k].settings["contact_schedule_start"] = precise(c.contacts->start);
    }
    for (const auto &d : diagnostics) {
      const auto &target = c.contacts->attachments[d.attachment].local_target;
      if (target.position) {
        append(cp, d.frame, int(d.attachment), d.position_error / o.length_scale);
        if (d.velocity_valid)
          append(cs, d.frame, int(d.attachment), d.sliding_speed / o.length_scale);
      }
      if (target.orientation) {
        append(co, d.frame, int(d.attachment), d.orientation_error);
        if (d.velocity_valid)
          append(ca, d.frame, int(d.attachment), d.angular_speed);
      }
    }
  }
  return out;
}
template <class S>
std::vector<MetricSeries> target_residuals(const PoseT<S> &pose,
                                           const std::vector<IKTargetT<S>> &targets, double scale,
                                           const std::string &unit) {
  validate(pose);
  scale_valid(scale, unit);
  const auto global = forward_kinematics(pose);
  MetricSeries p, r;
  p.name = "target_position_residual";
  p.unit = unit;
  p.element_kind = "target";
  p.settings["length_scale"] = precise(scale);
  r.name = "target_orientation_residual";
  r.unit = "rad";
  r.element_kind = "target";
  for (std::size_t i = 0; i < targets.size(); ++i) {
    const auto &t = targets[i];
    if (t.joint < 0 || t.joint >= int(pose.local.size()) || (!t.position && !t.orientation))
      throw std::invalid_argument("Invalid residual target");
    if (t.position) {
      if (!t.position->allFinite())
        throw std::invalid_argument("Nonfinite target");
      p.samples.push_back(
          {0, 0, int(i),
           (global[t.joint].template block<3, 1>(0, 3) - *t.position).norm() / scale});
    }
    if (t.orientation)
      r.samples.push_back({0, 0, int(i),
                           angular_distance(from_rotation_matrix(Mat3<S>(
                                                global[t.joint].template block<3, 3>(0, 0))),
                                            normalized(*t.orientation))});
  }
  return {p, r};
}
template <class S>
DetectionReport evaluate_contacts(const ContactTrackT<S> &p, const ContactTrackT<S> &r,
                                  const std::vector<double> &times,
                                  const std::vector<int> &joints) {
  validate(p);
  validate(r);
  if (!p.detection_valid || !r.detection_valid || !compatible(*p.skeleton, *r.skeleton) ||
      times.empty() || joints.empty())
    throw std::invalid_argument("Invalid contact evaluation inputs");
  std::set<int> unique;
  for (int j : joints)
    if (j < 0 || j >= int(p.skeleton->size()) || !unique.insert(j).second ||
        !contact_joint_observed(p, j) || !contact_joint_observed(r, j))
      throw std::invalid_argument("Invalid contact evaluation joints");
  auto active = [](const ContactTrackT<S> &track, int joint, double time) {
    for (const auto &c : track.contacts)
      if (c.joint == joint && time >= c.begin && time <= c.end)
        return true;
    return false;
  };
  DetectionReport out;
  for (std::size_t k = 0; k < times.size(); ++k) {
    double t = times[k];
    if (!std::isfinite(t) || (k && t <= times[k - 1]) || !contact_time_observed(p, t) ||
        !contact_time_observed(r, t))
      throw std::invalid_argument("Contact evaluation times must increase within both tracks");
    for (int j : joints) {
      bool a = active(p, j, t), b = active(r, j, t);
      if (a && b)
        ++out.true_positive;
      else if (a)
        ++out.false_positive;
      else if (b)
        ++out.false_negative;
      else
        ++out.true_negative;
    }
  }
  if (out.true_positive + out.false_positive)
    out.precision = double(out.true_positive) / double(out.true_positive + out.false_positive);
  if (out.true_positive + out.false_negative)
    out.recall = double(out.true_positive) / double(out.true_positive + out.false_negative);
  return out;
}
template <class S>
ContactBoundaryReport contact_boundary_errors(const ContactTrackT<S> &p, const ContactTrackT<S> &r,
                                              double tolerance, std::size_t max_cells) {
  validate(p);
  validate(r);
  if (!compatible(*p.skeleton, *r.skeleton) || !p.detection_valid || !r.detection_valid ||
      contact_windows(p) != contact_windows(r) || !std::isfinite(tolerance) || tolerance < 0)
    throw std::invalid_argument(
        "Contact boundary evaluation requires current tracks on a shared timeline");
  for (std::size_t j = 0; j < p.skeleton->size(); ++j)
    if (contact_joint_observed(p, int(j)) != contact_joint_observed(r, int(j)))
      throw std::invalid_argument("Contact boundary evaluation requires the same observed joints");
  using Indices = std::vector<std::size_t>;
  std::map<int, std::pair<Indices, Indices>> joints;
  for (std::size_t i = 0; i < p.contacts.size(); ++i)
    joints[p.contacts[i].joint].first.push_back(i);
  for (std::size_t i = 0; i < r.contacts.size(); ++i)
    joints[r.contacts[i].joint].second.push_back(i);
  ContactBoundaryReport out;
  struct Cell {
    std::size_t matches = 0;
    double error = 0;
    char step = 'p';
  };
  auto better = [](const Cell &a, const Cell &b) {
    return a.matches > b.matches || (a.matches == b.matches && a.error < b.error);
  };
  for (auto &group : joints) {
    auto &a = group.second.first, &b = group.second.second;
    std::sort(a.begin(), a.end(),
              [&](auto i, auto j) { return p.contacts[i].begin < p.contacts[j].begin; });
    std::sort(b.begin(), b.end(),
              [&](auto i, auto j) { return r.contacts[i].begin < r.contacts[j].begin; });
    if (a.empty()) {
      out.missed.insert(out.missed.end(), b.begin(), b.end());
      continue;
    }
    if (b.empty()) {
      out.extra.insert(out.extra.end(), a.begin(), a.end());
      continue;
    }
    const auto cols = b.size() + 1;
    if (a.size() + 1 > max_cells / cols)
      throw std::length_error("Contact matching cell budget exceeded");
    std::vector<Cell> cells((a.size() + 1) * cols);
    max_cells -= cells.size();
    for (std::size_t i = 1; i <= a.size(); ++i)
      for (std::size_t j = 1; j <= b.size(); ++j) {
        const auto &x = p.contacts[a[i - 1]], &y = r.contacts[b[j - 1]];
        const double start = std::abs(x.begin - y.begin), stop = std::abs(x.end - y.end);
        auto best = cells[(i - 1) * cols + j];
        best.step = 'p';
        auto skip = cells[i * cols + j - 1];
        skip.step = 'r';
        if (better(skip, best))
          best = skip;
        if (start <= tolerance && stop <= tolerance) {
          auto match = cells[(i - 1) * cols + j - 1];
          ++match.matches;
          match.error += start + stop;
          match.step = 'm';
          if (!better(best, match))
            best = match;
        }
        cells[i * cols + j] = best;
      }
    std::size_t i = a.size(), j = b.size();
    while (i || j) {
      const char step = i && j ? cells[i * cols + j].step : (i ? 'p' : 'r');
      if (step == 'p')
        out.extra.push_back(a[--i]);
      else if (step == 'r')
        out.missed.push_back(b[--j]);
      else {
        auto pi = a[--i], ri = b[--j];
        out.matches.push_back({group.first, pi, ri, p.contacts[pi].begin - r.contacts[ri].begin,
                               p.contacts[pi].end - r.contacts[ri].end});
      }
    }
  }
  std::sort(out.matches.begin(), out.matches.end(),
            [](const auto &a, const auto &b) { return a.reference < b.reference; });
  std::sort(out.extra.begin(), out.extra.end());
  std::sort(out.missed.begin(), out.missed.end());
  return out;
}
template ContactBoundaryReport contact_boundary_errors(const ContactTrackT<float> &,
                                                       const ContactTrackT<float> &, double,
                                                       std::size_t);
template ContactBoundaryReport contact_boundary_errors(const ContactTrackT<double> &,
                                                       const ContactTrackT<double> &, double,
                                                       std::size_t);
template <class S>
MetricSeries skinning_displacement(const Matrix<S> &p, const Matrix<S> &r, double scale,
                                   const std::string &unit) {
  scale_valid(scale, unit);
  if (p.cols() != 3 || p.rows() != r.rows() || r.cols() != 3 || !p.allFinite() || !r.allFinite())
    throw std::invalid_argument("Invalid skin comparison arrays");
  MetricSeries out;
  out.name = "skinning_displacement";
  out.unit = unit;
  out.element_kind = "vertex";
  out.settings["length_scale"] = precise(scale);
  for (Eigen::Index k = 0; k < p.rows(); ++k)
    out.samples.push_back({0, 0, int(k), (p.row(k) - r.row(k)).norm() / scale});
  return out;
}
template <class S>
MetricSeries trajectory_error(const Matrix<S> &p, const Matrix<S> &r,
                              const std::vector<double> &times, double scale,
                              const std::string &unit) {
  auto out = skinning_displacement(p, r, scale, unit);
  if (times.size() != std::size_t(p.rows()))
    throw std::invalid_argument("Trajectory time count mismatch");
  out.name = "trajectory_position_error";
  out.element_kind = "trajectory";
  for (std::size_t k = 0; k < times.size(); ++k) {
    if (!std::isfinite(times[k]) || (k && times[k] <= times[k - 1]))
      throw std::invalid_argument("Invalid trajectory times");
    out.samples[k].frame = k;
    out.samples[k].time = times[k];
    out.samples[k].element = 0;
  }
  return out;
}
template <class S>
RetrievalReport evaluate_retrieval(const SearchResultT<S> &r,
                                   const std::set<std::size_t> &relevant) {
  if (relevant.empty())
    throw std::invalid_argument("Retrieval evaluation requires relevant reference rows");
  RetrievalReport out;
  out.returned = r.neighbors.size();
  std::set<std::size_t> seen;
  for (std::size_t i = 0; i < r.neighbors.size(); ++i) {
    auto row = r.neighbors[i].row;
    if (!seen.insert(row).second)
      throw std::invalid_argument("Duplicate retrieval result");
    if (relevant.count(row)) {
      ++out.relevant;
      if (!out.reciprocal_rank)
        out.reciprocal_rank = 1. / double(i + 1);
    }
  }
  if (out.returned)
    out.precision = double(out.relevant) / out.returned;
  out.recall = double(out.relevant) / relevant.size();
  if (!out.reciprocal_rank)
    out.reciprocal_rank = 0;
  return out;
}
template <class S>
void MetricRegistryT<S>::add(const std::string &name, MetricFunctionT<S> function) {
  if (name.empty() || !function || functions_.count(name))
    throw std::invalid_argument("Invalid/duplicate metric registration");
  functions_[name] = std::move(function);
}
template <class S> std::vector<std::string> MetricRegistryT<S>::names() const {
  std::vector<std::string> out;
  for (const auto &p : functions_)
    out.push_back(p.first);
  return out;
}
template <class S>
EvaluationResult MetricRegistryT<S>::evaluate(const EvaluationContextT<S> &context,
                                              const std::vector<std::string> &names) const {
  EvaluationResult out;
  std::set<std::string> used;
  for (const auto &name : names) {
    auto it = functions_.find(name);
    if (it == functions_.end() || !used.insert(name).second)
      throw std::invalid_argument("Unknown/duplicate metric request");
    auto result = it->second(context);
    for (auto &s : result) {
      series_valid(s);
      out.metrics.push_back(std::move(s));
    }
  }
  return out;
}
StageProfile profile_stage(const std::string &name, const std::function<void()> &operation,
                           std::size_t repetitions, std::size_t warmups, std::size_t bytes) {
  if (name.empty() || !operation || !repetitions)
    throw std::invalid_argument("Invalid profile request");
  for (std::size_t i = 0; i < warmups; ++i)
    operation();
  StageProfile out;
  out.name = name;
  out.numeric_payload_bytes = bytes;
  for (std::size_t i = 0; i < repetitions; ++i) {
    const auto start = std::chrono::steady_clock::now();
    operation();
    out.seconds.push_back(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  return out;
}
#define I(S)                                                                                       \
  template std::vector<MetricSeries> target_residuals(                                             \
      const PoseT<S> &, const std::vector<IKTargetT<S>> &, double, const std::string &);           \
  template EvaluationResult evaluate_motion(const EvaluationContextT<S> &);                        \
  template DetectionReport evaluate_contacts(const ContactTrackT<S> &, const ContactTrackT<S> &,   \
                                             const std::vector<double> &,                          \
                                             const std::vector<int> &);                            \
  template MetricSeries skinning_displacement(const Matrix<S> &, const Matrix<S> &, double,        \
                                              const std::string &);                                \
  template MetricSeries trajectory_error(const Matrix<S> &, const Matrix<S> &,                     \
                                         const std::vector<double> &, double,                      \
                                         const std::string &);                                     \
  template RetrievalReport evaluate_retrieval(const SearchResultT<S> &,                            \
                                              const std::set<std::size_t> &);                      \
  template class MetricRegistryT<S>;
I(float) I(double)
#undef I
} // namespace anima
