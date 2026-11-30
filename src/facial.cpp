// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/facial.h>
namespace anima {
namespace {
double smooth(double u) {
  return u * u * (3 - 2 * u);
}
template <class S> void check_layout(const FacialWeights &neutral, const SkeletonT<S> &rig) {
  for (const auto &row : neutral)
    if (row.first < 0 || std::size_t(row.first) >= rig.size())
      throw std::invalid_argument("Facial morph node outside skeleton");
}
} // namespace
struct FacialPerformance::Data {
  struct Entry {
    FacialCue cue;
    double first, last;
  };
  FacialWeights neutral;
  FacialPoses poses;
  std::vector<Entry> entries;
  std::vector<double> latest_end;
  FacialWeights offsets(double t) const {
    if (!std::isfinite(t))
      throw std::invalid_argument("Facial cue time must be finite");
    const auto past =
        std::upper_bound(entries.begin(), entries.end(), t,
                         [](double time, const auto &entry) { return time < entry.first; });
    std::vector<std::pair<const FacialCue *, double>> active;
    std::map<std::string, double> sums;
    for (std::size_t i = std::size_t(past - entries.begin()); i > 0 && latest_end[i - 1] >= t;
         --i) {
      const auto &entry = entries[i - 1];
      const auto &q = entry.cue;
      if (t > entry.last)
        continue;
      const double weight = t < q.begin ? smooth((t - entry.first) / q.attack)
                            : t > q.end ? smooth((entry.last - t) / q.release)
                                        : 1.;
      const double a = q.strength * std::clamp(weight, 0., 1.);
      if (a > 0) {
        active.emplace_back(&q, a);
        sums[q.group] += a;
      }
    }
    FacialWeights result;
    for (const auto &[cue, a] : active)
      for (const auto &[node, values] : poses.at(cue->pose)) {
        auto &out = result[node];
        if (out.empty())
          out.resize(values.size());
        for (std::size_t k = 0; k < values.size(); ++k)
          out[k] += a / std::max(1., sums.at(cue->group)) * values[k];
      }
    return result;
  }
};
FacialPerformance::FacialPerformance(FacialWeights neutral, FacialPoses poses,
                                     std::vector<FacialCue> cues) {
  auto d = std::make_shared<Data>();
  d->neutral = std::move(neutral);
  d->poses = std::move(poses);
  auto finite = [](const auto &weights) {
    return std::all_of(weights.begin(), weights.end(), [](double x) { return std::isfinite(x); });
  };
  for (const auto &[node, weights] : d->neutral)
    if (node < 0 || weights.empty() || !finite(weights))
      throw std::invalid_argument("Invalid neutral morph layout");
  for (const auto &[name, targets] : d->poses) {
    if (name.empty() || targets.empty())
      throw std::invalid_argument("Empty facial pose");
    for (const auto &[node, weights] : targets) {
      auto rest = d->neutral.find(node);
      if (rest == d->neutral.end() || weights.size() != rest->second.size() || !finite(weights))
        throw std::invalid_argument("Facial pose does not match the neutral morph layout");
    }
  }
  for (auto &q : cues) {
    const double first = q.begin - q.attack, last = q.end + q.release;
    if (!d->poses.count(q.pose) || q.group.empty() || !std::isfinite(first) ||
        !std::isfinite(last) || q.end < q.begin || q.attack < 0 || q.release < 0 ||
        !std::isfinite(q.strength) || q.strength < 0 || q.strength > 1)
      throw std::invalid_argument("Invalid facial cue timing, pose, group, or strength");
    d->entries.push_back({std::move(q), first, last});
  }
  std::stable_sort(d->entries.begin(), d->entries.end(),
                   [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &e : d->entries)
    d->latest_end.push_back(d->latest_end.empty() ? e.last
                                                  : std::max(e.last, d->latest_end.back()));
  data_ = std::move(d);
}
FacialWeights FacialPerformance::sample(double t) const {
  auto result = data_->neutral;
  for (const auto &[node, offset] : data_->offsets(t))
    for (std::size_t k = 0; k < offset.size(); ++k) {
      auto &w = result.at(node)[k];
      w += offset[k];
      if (!std::isfinite(w))
        throw std::overflow_error("Facial weight overflow");
    }
  return result;
}
template <class S> FacialWeights facial_neutral(const CharacterT<S> &character) {
  validate(character);
  FacialWeights result;
  for (const auto &mesh : character.meshes)
    if (!mesh.morph_targets.empty()) {
      std::vector<double> weights(mesh.morph_targets.size());
      if (!mesh.morph_defaults.empty())
        std::copy(mesh.morph_defaults.begin(), mesh.morph_defaults.end(), weights.begin());
      const auto [at, inserted] = result.emplace(mesh.mesh_node, weights);
      if (!inserted && at->second != weights)
        throw std::invalid_argument(
            "Multiple meshes supply different neutral weights for one node");
    }
  return result;
}
template <class S> PoseT<S> FacialPerformance::apply(const PoseT<S> &source, double time) const {
  validate(source);
  check_layout(data_->neutral, *source.skeleton);
  const auto offsets = data_->offsets(time);
  auto result = source;
  for (const auto &[node, neutral] : data_->neutral) {
    auto &weights = result.morph_weights[node];
    if (weights.empty())
      weights.assign(neutral.begin(), neutral.end());
    if (weights.size() != neutral.size())
      throw std::invalid_argument("Source pose morph dimensions differ from facial rig");
    const auto at = offsets.find(node);
    if (at != offsets.end())
      for (std::size_t k = 0; k < weights.size(); ++k)
        weights[k] += S(at->second[k]);
  }
  validate(result);
  return result;
}
std::optional<std::pair<double, double>> FacialPerformance::cue_range() const {
  if (data_->entries.empty())
    return std::nullopt;
  return std::make_pair(data_->entries.front().first, data_->latest_end.back());
}
template <class S>
SampledMotionT<S> FacialPerformance::bake(const SampledMotionT<S> &source) const {
  return bake(source, 10000000);
}
template <class S>
SampledMotionT<S> FacialPerformance::bake(const SampledMotionT<S> &source,
                                          std::size_t max_transforms) const {
  validate(source);
  check_layout(data_->neutral, *source.skeleton);
  auto result = source;
  if (auto range = cue_range(); source.frames() == 1 && range) {
    const double first = std::min(source.start, range->first);
    const double last = std::max(source.end(), range->second);
    const long double steps = std::ceil((static_cast<long double>(last) - first) / source.interval);
    if (!std::isfinite(steps) || steps + 1 > max_transforms / source.skeleton->size())
      throw std::length_error("Facial bake exceeds transform budget");
    const auto frames = std::size_t(steps) + 1;
    result.start = first;
    result.local.resize(frames * source.skeleton->size());
    for (std::size_t i = 1; i < frames; ++i)
      std::copy(source.local.begin(), source.local.end(), result.frame(i).begin());
    for (auto &[node, weights] : result.morph_weights)
      weights = source.morph_weights.at(node).replicate(frames, 1);
    if (frames > 1)
      result.split_events.reset();
  }
  for (const auto &[node, neutral] : data_->neutral) {
    auto &weights = result.morph_weights[node];
    if (!weights.size()) {
      weights.resize(result.frames(), neutral.size());
      for (std::size_t k = 0; k < neutral.size(); ++k)
        weights.col(k).setConstant(S(neutral[k]));
    } else if (std::size_t(weights.cols()) != neutral.size())
      throw std::invalid_argument("Source motion morph dimensions differ from facial rig");
  }
  for (std::size_t f = 0; f < result.frames(); ++f) {
    for (const auto &[node, offset] : data_->offsets(result.start + result.interval * f))
      for (std::size_t k = 0; k < offset.size(); ++k)
        result.morph_weights.at(node)(f, k) += S(offset[k]);
  }
  validate(result);
  return result;
}
template FacialWeights facial_neutral(const CharacterT<float> &);
template FacialWeights facial_neutral(const CharacterT<double> &);
template PoseT<float> FacialPerformance::apply(const PoseT<float> &, double) const;
template PoseT<double> FacialPerformance::apply(const PoseT<double> &, double) const;
template SampledMotionT<float> FacialPerformance::bake(const SampledMotionT<float> &) const;
template SampledMotionT<double> FacialPerformance::bake(const SampledMotionT<double> &) const;
template SampledMotionT<float> FacialPerformance::bake(const SampledMotionT<float> &,
                                                       std::size_t) const;
template SampledMotionT<double> FacialPerformance::bake(const SampledMotionT<double> &,
                                                        std::size_t) const;
} // namespace anima
