// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/asset_edit.h>
#include <anima/dataset.h>
#include <numeric>
#include <random>
namespace anima {
namespace {
std::uint32_t bounded(std::mt19937 &rng, std::uint32_t n) {
  if (!n)
    throw std::invalid_argument("Zero random bound");
  const std::uint32_t threshold = std::uint32_t(-n) % n;
  for (;;) {
    const auto v = std::uint32_t(rng());
    if (v >= threshold)
      return v % n;
  }
}
std::vector<std::size_t> permutation(std::size_t size, std::uint32_t seed) {
  if (size > std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("Dataset exceeds seeded sampler range");
  std::vector<std::size_t> order(size);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(seed);
  for (std::size_t i = size; i > 1; --i)
    std::swap(order[i - 1], order[bounded(rng, std::uint32_t(i))]);
  return order;
}
void filter_valid(const DatasetFilter &f) {
  if (!std::isfinite(f.min_duration) || f.min_duration < 0 || std::isnan(f.max_duration) ||
      f.max_duration < f.min_duration || f.max_frames < f.min_frames)
    throw std::invalid_argument("Invalid dataset filter");
}
} // namespace
void validate(const DatasetManifest &m) {
  std::set<std::string> ids;
  for (const auto &e : m.entries)
    if (e.id.empty() || !ids.insert(e.id).second || e.motion.empty())
      throw std::invalid_argument("Manifest needs unique IDs and motion references");
}
DatasetManifest filter_dataset(const DatasetManifest &m, const DatasetFilter &filter) {
  validate(m);
  filter_valid(filter);
  DatasetManifest out;
  out.name = m.name;
  for (const auto &e : m.entries) {
    if (!filter.partitions.empty() && !filter.partitions.count(e.partition))
      continue;
    bool accepted = true;
    for (const auto &p : filter.metadata) {
      auto it = e.metadata.find(p.first);
      if (it == e.metadata.end() || it->second != p.second)
        accepted = false;
    }
    if (accepted)
      out.entries.push_back(e);
  }
  return out;
}
std::vector<std::vector<std::size_t>> batch_indices(std::size_t size, std::size_t batch_size,
                                                    bool shuffle, std::uint32_t seed,
                                                    bool drop_last) {
  if (!batch_size)
    throw std::invalid_argument("Zero batch size");
  auto order = permutation(size, seed);
  if (!shuffle)
    std::iota(order.begin(), order.end(), 0);
  std::vector<std::vector<std::size_t>> out;
  for (std::size_t i = 0; i < size;) {
    const auto n = std::min(batch_size, size - i);
    if (n < batch_size && drop_last)
      break;
    out.emplace_back(order.begin() + std::ptrdiff_t(i), order.begin() + std::ptrdiff_t(i + n));
    i += n;
  }
  return out;
}
DatasetManifest partition_dataset(const DatasetManifest &m,
                                  const std::vector<std::pair<std::string, double>> &fractions,
                                  std::uint32_t seed) {
  validate(m);
  if (fractions.empty())
    throw std::invalid_argument("No partitions");
  std::set<std::string> names;
  double total = 0;
  for (const auto &p : fractions) {
    if (p.first.empty() || !names.insert(p.first).second || !std::isfinite(p.second) ||
        p.second < 0)
      throw std::invalid_argument("Invalid partition");
    total += p.second;
  }
  if (std::abs(total - 1) > 1e-9)
    throw std::invalid_argument("Partition fractions must sum to one");
  const auto order = permutation(m.entries.size(), seed);
  auto out = m;
  std::size_t first = 0;
  double cumulative = 0;
  for (std::size_t p = 0; p < fractions.size(); ++p) {
    cumulative += fractions[p].second;
    const auto end = p + 1 == fractions.size() ? order.size()
                                               : std::size_t(std::floor(cumulative * order.size()));
    for (auto i = first; i < end; ++i)
      out.entries[order[i]].partition = fractions[p].first;
    first = end;
  }
  return out;
}
DatasetManifest partition_dataset(const DatasetManifest &m,
                                  const std::vector<std::pair<std::string, double>> &fractions,
                                  std::uint32_t seed, const std::string &key) {
  validate(m);
  if (key.empty())
    throw std::invalid_argument("Missing partition group key");
  std::map<std::string, std::vector<std::size_t>> groups;
  for (std::size_t i = 0; i < m.entries.size(); ++i) {
    const auto &metadata = m.entries[i].metadata;
    auto it = metadata.find(key);
    if (it == metadata.end() || it->second.empty())
      throw std::invalid_argument("Missing " + key + " for dataset entry " + m.entries[i].id);
    groups[it->second].push_back(i);
  }
  DatasetManifest representatives;
  for (const auto &g : groups) {
    auto entry = m.entries[g.second.front()];
    entry.id = g.first;
    representatives.entries.push_back(std::move(entry));
  }
  const auto split = partition_dataset(representatives, fractions, seed);
  auto out = m;
  for (const auto &entry : split.entries)
    for (auto i : groups.at(entry.id))
      out.entries[i].partition = entry.partition;
  return out;
}
std::vector<std::size_t> sample_indices(std::size_t size, std::size_t count, std::uint32_t seed,
                                        bool replacement) {
  if ((!size && count) || (!replacement && count > size))
    throw std::invalid_argument("Invalid sample count");
  if (!replacement) {
    auto order = permutation(size, seed);
    order.resize(count);
    return order;
  }
  if (size > std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("Sampling range exceeded");
  std::mt19937 rng(seed);
  std::vector<std::size_t> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.push_back(bounded(rng, std::uint32_t(size)));
  return out;
}
template <class S>
BatchResultT<S> process_dataset(const DatasetManifest &manifest, AssetLoaderT<S> loader,
                                const std::vector<ProcessingStageT<S>> &stages,
                                const DatasetFilter &filter,
                                const std::map<std::string, std::string> &configuration) {
  if (!loader)
    throw std::invalid_argument("Missing asset loader");
  for (const auto &s : stages)
    if (s.name.empty() || !s.operation ||
        (s.contacts != DerivedContactPolicy::Invalidate &&
         s.contacts != DerivedContactPolicy::Preserve && s.contacts != DerivedContactPolicy::Drop))
      throw std::invalid_argument("Invalid processing stage");
  const auto selected = filter_dataset(manifest, filter);
  std::set<std::string> ids;
  for (const auto &e : selected.entries)
    ids.insert(e.id);
  BatchResultT<S> out;
  out.configuration = configuration;
  for (const auto &e : manifest.entries) {
    out.input_ids.push_back(e.id);
    if (!ids.count(e.id)) {
      out.filtered_ids.push_back(e.id);
      continue;
    }
    std::string stage = "load";
    try {
      auto a = loader(e);
      a.id = e.id;
      for (const auto &p : e.metadata)
        a.metadata[p.first] = p.second;
      validate(a.motion);
      if (a.motion.duration() < filter.min_duration || a.motion.duration() > filter.max_duration ||
          a.motion.frames() < filter.min_frames || a.motion.frames() > filter.max_frames) {
        out.filtered_ids.push_back(e.id);
        continue;
      }
      for (const auto &s : stages) {
        stage = s.name;
        s.operation(a);
        validate(a.motion);
        if (a.id != e.id)
          throw std::invalid_argument("A processing stage changed the source identifier");
        if (s.contacts == DerivedContactPolicy::Drop)
          a.contacts.reset();
        else if (a.contacts && s.contacts == DerivedContactPolicy::Invalidate) {
          a.contacts->detection_valid = false;
          out.warnings.push_back(
              {e.id, s.name,
               "Contact estimates invalidated; recompute before using as observations"});
        }
        if (a.contacts) {
          validate(*a.contacts);
          if (!compatible(*a.motion.skeleton, *a.contacts->skeleton))
            throw std::invalid_argument("Processing changed contact skeleton compatibility");
        }
      }
      out.outputs.push_back(std::move(a));
    } catch (const std::exception &error) {
      out.failures.push_back({e.id, stage, error.what()});
    }
  }
  return out;
}
template <class S>
std::vector<MotionAssetT<S>> motion_windows(const MotionAssetT<S> &a, std::size_t frames,
                                            std::size_t stride, bool partial) {
  validate(a.motion);
  if (!frames || !stride)
    throw std::invalid_argument("Zero window length/stride");
  std::vector<MotionAssetT<S>> out;
  for (std::size_t first = 0; first < a.motion.frames();) {
    const auto count = std::min(frames, a.motion.frames() - first);
    if (count < frames && !partial)
      break;
    auto w = crop(a, first, first + count);
    w.id = a.id + "/window/" + std::to_string(first);
    w.metadata["source_id"] = a.id;
    w.metadata["first_frame"] = std::to_string(first);
    out.push_back(std::move(w));
    if (stride > a.motion.frames() - first)
      break;
    first += stride;
  }
  return out;
}
template <class S>
FeatureNormalizationT<S> fit_partition_normalization(const FeatureDatabaseT<S> &db,
                                                     const DatasetManifest &m,
                                                     const std::set<std::string> &partitions,
                                                     const FeatureVectorT<S> &weights) {
  validate(m);
  if (partitions.empty())
    throw std::invalid_argument("Designate normalization partitions explicitly");
  std::set<std::string> selected;
  for (const auto &e : m.entries)
    if (partitions.count(e.partition))
      selected.insert(e.id);
  std::vector<std::size_t> rows;
  for (std::size_t i = 0; i < db.frames.size(); ++i)
    if (selected.count(db.frames[i].source_id))
      rows.push_back(i);
  if (rows.empty())
    throw std::invalid_argument("Normalization partition contains no feature rows");
  return fit_normalization(db.raw, rows, weights);
}
template <class S> ProcessingStageT<S> augmentation_stage(const AugmentationOptions &options) {
  ProcessingStageT<S> stage;
  stage.name = "seeded augmentation";
  stage.contacts = DerivedContactPolicy::Drop;
  stage.operation = [options](MotionAssetT<S> &a) {
    auto configured = options;
    std::uint32_t hash = 2166136261u;
    for (unsigned char c : a.id) {
      hash ^= c;
      hash *= 16777619u;
    }
    configured.seed ^= hash;
    auto result = augment(a.motion, configured);
    a.motion = std::move(result.motion);
    a.metadata["augmentation_seed"] = std::to_string(configured.seed);
    a.metadata["augmentation_speed"] = std::to_string(result.speed);
    a.metadata["augmentation_mirrored"] = result.mirrored ? "true" : "false";
  };
  return stage;
}
#define I(S)                                                                                       \
  template BatchResultT<S> process_dataset(                                                        \
      const DatasetManifest &, AssetLoaderT<S>, const std::vector<ProcessingStageT<S>> &,          \
      const DatasetFilter &, const std::map<std::string, std::string> &);                          \
  template std::vector<MotionAssetT<S>> motion_windows(const MotionAssetT<S> &, std::size_t,       \
                                                       std::size_t, bool);                         \
  template FeatureNormalizationT<S> fit_partition_normalization(                                   \
      const FeatureDatabaseT<S> &, const DatasetManifest &, const std::set<std::string> &,         \
      const FeatureVectorT<S> &);                                                                  \
  template ProcessingStageT<S> augmentation_stage(const AugmentationOptions &);
I(float) I(double)
#undef I
} // namespace anima
