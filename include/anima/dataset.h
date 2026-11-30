// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "features.h"
#include "processing.h"
#include <filesystem>
#include <limits>
namespace anima {
struct DatasetEntry {
  std::string id, partition;
  std::filesystem::path motion, skeleton, annotations, asset;
  std::map<std::string, std::string> metadata;
};
struct DatasetManifest {
  std::string name;
  std::vector<DatasetEntry> entries;
};
void validate(const DatasetManifest &manifest);
struct DatasetFilter {
  std::set<std::string> partitions;
  std::map<std::string, std::string> metadata;
  double min_duration = 0, max_duration = std::numeric_limits<double>::infinity();
  std::size_t min_frames = 1, max_frames = std::numeric_limits<std::size_t>::max();
};
DatasetManifest filter_dataset(const DatasetManifest &manifest, const DatasetFilter &filter);
/// Deterministic Fisher-Yates sampling with mt19937 and rejection-bounded draws.
std::vector<std::vector<std::size_t>> batch_indices(std::size_t size, std::size_t batch_size,
                                                    bool shuffle = false, std::uint32_t seed = 0,
                                                    bool drop_last = false);
DatasetManifest partition_dataset(const DatasetManifest &manifest,
                                  const std::vector<std::pair<std::string, double>> &fractions,
                                  std::uint32_t seed);
/// Assign whole metadata groups to partitions. Fractions apply to the number of
/// distinct groups. Every record must carry a nonempty value for the chosen key.
DatasetManifest partition_dataset(const DatasetManifest &manifest,
                                  const std::vector<std::pair<std::string, double>> &fractions,
                                  std::uint32_t seed, const std::string &group_key);
std::vector<std::size_t> sample_indices(std::size_t size, std::size_t count, std::uint32_t seed,
                                        bool replacement = false);
enum class DerivedContactPolicy { Invalidate, Preserve, Drop };
template <class S> struct ProcessingStageT {
  std::string name;
  std::function<void(MotionAssetT<S> &)> operation;
  DerivedContactPolicy contacts = DerivedContactPolicy::Invalidate;
};
struct BatchIssue {
  std::string id, stage, message;
};
template <class S> struct BatchResultT {
  std::vector<MotionAssetT<S>> outputs;
  std::vector<std::string> input_ids, filtered_ids;
  std::vector<BatchIssue> failures, warnings;
  std::map<std::string, std::string> configuration;
};
template <class S> using AssetLoaderT = std::function<MotionAssetT<S>(const DatasetEntry &)>;
/// Entries own stable IDs. A stage changes a loaded working copy; derived contact
/// handling is explicit. Failures are isolated per entry and retain stage/name.
template <class S>
BatchResultT<S> process_dataset(const DatasetManifest &manifest, AssetLoaderT<S> loader,
                                const std::vector<ProcessingStageT<S>> &stages = {},
                                const DatasetFilter &filter = {},
                                const std::map<std::string, std::string> &configuration = {});
template <class S>
std::vector<MotionAssetT<S>> motion_windows(const MotionAssetT<S> &asset, std::size_t frames,
                                            std::size_t stride, bool include_partial = false);
/// Fit only rows whose source IDs belong to the designated manifest partitions.
/// An empty selection is an error, never an implicit fit on the whole database.
template <class S>
FeatureNormalizationT<S> fit_partition_normalization(const FeatureDatabaseT<S> &database,
                                                     const DatasetManifest &manifest,
                                                     const std::set<std::string> &partitions,
                                                     const FeatureVectorT<S> &weights = {});
template <class S> ProcessingStageT<S> augmentation_stage(const AugmentationOptions &options);
using ProcessingStage = ProcessingStageT<double>;
using BatchResult = BatchResultT<double>;
} // namespace anima
