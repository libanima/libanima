// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "contacts.h"
#include <functional>
#include <set>
namespace anima {
template <class S> using FeatureVectorT = Eigen::Matrix<S, Eigen::Dynamic, 1>;
struct FeatureOptions {
  int root = 0;
  std::vector<int> joints;
  std::vector<double> windows{0}; // Seconds relative to the query; endpoints clamp.
  std::vector<double> trajectory_times;
  bool positions = true, velocities = true, orientations = false, root_features = true,
       contacts = false;
  bool root_relative = true;
  Eigen::Vector3d forward = Eigen::Vector3d::UnitZ(); // Y up; projected heading.
};
template <class S> struct MotionAssetT {
  std::string id;
  SampledMotionT<S> motion;
  std::optional<ContactTrackT<S>> contacts;
  std::map<std::string, std::string> metadata;
};
/// Layout: for each window and joint, position xyz, velocity xyz, rotation's first
/// two columns (if enabled); then contact state (1 active, 0 inactive, -1 outside observed
/// coverage). Root block: local velocity xyz, heading angular velocity, world height. Trajectories:
/// relative root xyz and relative forward xyz per time. Velocities use clamped one-frame
/// differences. Heading uses Y up. Heading/orientations use rotation channels; positions use affine
/// FK.
template <class S>
FeatureVectorT<S> motion_features(const MotionAssetT<S> &asset, double time,
                                  const FeatureOptions &options = {});
template <class S>
using FeatureExtractorT = std::function<FeatureVectorT<S>(const MotionAssetT<S> &, double)>;
template <class S> struct FeatureNormalizationT {
  FeatureVectorT<S> mean, scale, weights;
};
/// Population standard deviation per dimension on explicitly designated rows.
/// Empty fit_rows means all rows. Numerically constant dimensions use scale one
/// (standard deviation below max(1e-8, 64*epsilon*max(1, absolute fit maximum))). Weights are
/// nonnegative squared-distance weights; normalized values multiply sqrt(weight).
template <class S>
FeatureNormalizationT<S> fit_normalization(const Matrix<S> &data,
                                           const std::vector<std::size_t> &fit_rows = {},
                                           const FeatureVectorT<S> &weights = {});
template <class S>
FeatureVectorT<S> normalize_features(const FeatureVectorT<S> &value,
                                     const FeatureNormalizationT<S> &normalization);
template <class S>
FeatureVectorT<S> denormalize_features(const FeatureVectorT<S> &value,
                                       const FeatureNormalizationT<S> &normalization);
struct FrameReference {
  std::string source_id;
  std::size_t clip = 0, frame = 0;
  double time = 0, remaining = 0;
  std::vector<std::string> events;
  std::vector<int> contacts;
  std::map<std::string, std::string> metadata;
  bool contacts_observed = false; // False for absent, stale, or out-of-domain observations.
};
namespace detail {
template <class S>
void observe_frame_contacts(FrameReference &frame, const std::optional<ContactTrackT<S>> &track) {
  frame.contacts_observed = track && track->detection_valid &&
                            contact_time_observed(*track, frame.time) &&
                            (!track->observed_joints || !track->observed_joints->empty());
  if (frame.contacts_observed)
    for (const auto &c : track->contacts)
      if (c.begin <= frame.time && frame.time <= c.end)
        frame.contacts.push_back(c.joint);
}
} // namespace detail
template <class S> struct FeatureDatabaseT {
  std::vector<MotionAssetT<S>> sources;
  Matrix<S> raw, features;
  FeatureNormalizationT<S> normalization;
  std::vector<FrameReference> frames;
  FeatureOptions options;
  // Retained callable for extraction at arbitrary times, including custom features.
  FeatureExtractorT<S> extractor;
};
template <class S>
FeatureDatabaseT<S>
build_database(const std::vector<MotionAssetT<S>> &sources, const FeatureOptions &options = {},
               std::size_t stride = 1, const std::vector<std::size_t> &fit_rows = {},
               const FeatureVectorT<S> &weights = {}, FeatureExtractorT<S> extractor = {});
struct SearchFilter {
  std::set<std::string> sources, excluded_sources, required_events;
  std::set<int> required_contacts;
  std::map<std::string, std::string> metadata;
  double min_remaining = 0;
  std::function<bool(const FrameReference &)> predicate;
  bool accepts(const FrameReference &frame) const;
};
template <class S>
using FeatureDistanceT = std::function<S(const FeatureVectorT<S> &, const FeatureVectorT<S> &)>;
template <class S> struct NeighborT {
  std::size_t row = 0;
  FrameReference source;
  S distance = 0;
};
template <class S> struct SearchResultT {
  std::vector<NeighborT<S>> neighbors;
  std::size_t visited = 0;
  bool exact = true;
};
/// Exact squared Euclidean search by default. Custom distances must return a
/// finite nonnegative value. Ties prefer the smaller source row.
template <class S>
SearchResultT<S> search(const FeatureDatabaseT<S> &database, const FeatureVectorT<S> &raw_query,
                        std::size_t count = 1, const SearchFilter &filter = {},
                        FeatureDistanceT<S> distance = {});
/// Immutable search snapshot. Rebuild after changing database features or metadata.
/// An exact k-d tree for squared Euclidean distance; max_visits optionally bounds
/// work and marks an interrupted search as approximate. Filters do not alter bounds.
template <class S> class FeatureIndexT {
public:
  explicit FeatureIndexT(const FeatureDatabaseT<S> &database);
  SearchResultT<S> search(const FeatureVectorT<S> &raw_query, std::size_t count = 1,
                          const SearchFilter &filter = {}, std::size_t max_visits = 0) const;
  std::size_t memory_bytes() const;

private:
  struct Node {
    std::size_t row = 0;
    int axis = 0, left = -1, right = -1;
  };
  Matrix<S> data_;
  FeatureNormalizationT<S> normalization_;
  std::vector<FrameReference> frames_;
  std::vector<Node> nodes_;
  int build(std::vector<std::size_t> &order, std::size_t first, std::size_t last);
};
using MotionAsset = MotionAssetT<double>;
using FeatureVector = FeatureVectorT<double>;
using FeatureNormalization = FeatureNormalizationT<double>;
using FeatureDatabase = FeatureDatabaseT<double>;
using FeatureIndex = FeatureIndexT<double>;
using SearchResult = SearchResultT<double>;
} // namespace anima
