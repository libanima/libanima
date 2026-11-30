// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "array_io.h"
#include "dataset.h"
#include "evaluation.h"
#include "retarget.h"
#include "retarget_setup.h"
#include "runtime.h"
#include "parameters.h"
#include <nlohmann/json.hpp>
namespace anima {
using Json = nlohmann::json;
Json encode(const ParameterValues &values);
template<class S> Json encode_ik_trace(const IKResultT<S> &result);
Json encode(const std::vector<ParameterDescriptor> &descriptors);
/// Decode against the schema's declared scalar types; integral JSON values may
/// initialize a declared double, but fractional numbers never initialize ints.
ParameterValues decode_parameters(const Json &document,
                                    const std::vector<ParameterDescriptor> &descriptors);
/// Arbitrary JSON configuration/experiment documents, with finite-number validation.
Json read_json(const std::filesystem::path &path, const ArrayReadOptions &options = {});
void write_json(const std::filesystem::path &path, const Json &document);
Json encode(const DatasetManifest &manifest);
DatasetManifest decode_manifest(const Json &document);
DatasetManifest resolve_paths(const DatasetManifest &manifest, const std::filesystem::path &base);
Json encode(const SkeletonMap &map);
SkeletonMap decode_skeleton_map(const Json &document);
/// Versioned profile with full rig signatures, separate calibration poses,
/// mapping, root/alignment settings, target sole landmarks, and cleanup controls.
template <class S> Json encode(const RetargetProfileT<S> &profile);
template <class S = double> RetargetProfileT<S> decode_retarget_profile(const Json &document);
/// Return a validated version-4 copy. Version 1 gains an empty rotation chain
/// list; versions 1 and 2 gain relative-local scale transfer. Other fields,
/// including application metadata, are preserved. Versions 1 to 3 gain automatic
/// foot-cleanup selection and its default temporal solver settings.
/// Does not write or overwrite a file. Unknown future versions are rejected.
Json migrate_retarget_profile(const Json &document);
template <class S>
void save_retarget_profile(const std::filesystem::path &path, const RetargetProfileT<S> &profile) {
  write_json(path, encode(profile));
}
template <class S = double>
RetargetProfileT<S> load_retarget_profile(const std::filesystem::path &path) {
  return decode_retarget_profile<S>(read_json(path));
}
Json encode(const std::vector<RecordedInput> &inputs);
std::vector<RecordedInput> decode_recorded_inputs(const Json &document);
Json encode(const EvaluationResult &result);
Json encode(const StageProfile &profile);
Json encode(const DetectionReport &report);
Json encode(const RetrievalReport &report);
void write_metrics_csv(const std::filesystem::path &path, const EvaluationResult &result);
void write_features_csv(const std::filesystem::path &path, const FeatureDatabase &database);
template <class S> Json encode(const TransformT<S> &transform);
template <class S = double> TransformT<S> decode_transform(const Json &document);
template <class S> Json encode(const SkeletonT<S> &skeleton);
template <class S = double>
std::shared_ptr<const SkeletonT<S>> decode_skeleton(const Json &document);
template <class S> Json encode(const ContactTrackT<S> &contacts);
template <class S = double> ContactTrackT<S> decode_contacts(const Json &document);
template <class S> Json encode(const ConstraintSetT<S> &constraints);
template <class S = double> ConstraintSetT<S> decode_constraints(const Json &document);
template <class S> Json encode(const ContactScheduleT<S> &schedule);
template <class S = double> ContactScheduleT<S> decode_schedule(const Json &document);
template <class S> Json encode(const FeatureNormalizationT<S> &normalization);
template <class S = double> FeatureNormalizationT<S> decode_normalization(const Json &document);
/// Native .anima bundle: ZIP manifest.json plus named NPY arrays, version 1.
/// Metadata is arbitrary JSON; arrays are flat names. The enclosing manifest
/// identifies the bundle format independently of the metadata's own schema.
struct NativeBundle {
  Json metadata = Json::object();
  std::map<std::string, NumericArray> arrays;
};
/// Reject a one-file replacement of an existing BVH exchange companion.
void protect_bvh_companion(const std::filesystem::path &destination);
void write_bundle(const std::filesystem::path &path, const NativeBundle &bundle,
                  bool compress = true);
Json feature_metadata(const FeatureDatabase &database, const Json &configuration);
NativeBundle feature_bundle(const FeatureDatabase &database, const Json &configuration);
NativeBundle read_bundle(const std::filesystem::path &path, const ArrayReadOptions &options = {});
template <class S> NativeBundle motion_bundle(const MotionAssetT<S> &asset);
/// Requires matching float/double dtype; no implicit precision conversion.
template <class S = double> MotionAssetT<S> bundle_motion(const NativeBundle &bundle);
/// A contact track must refer to a compatible skeleton. Validation precedes file replacement.
template <class S>
void save_motion(const std::filesystem::path &path, const MotionAssetT<S> &asset) {
  write_bundle(path, motion_bundle(asset));
}
template <class S = double>
MotionAssetT<S> load_motion(const std::filesystem::path &path,
                            const ArrayReadOptions &options = {}) {
  return bundle_motion<S>(read_bundle(path, options));
}
/// Versioned packed .anima bundle. Retains encoded tracks, skeleton, events,
/// morphs, and source-error statistics without expanding/recompressing motion.
/// Float/double precision must match; array read limits and ZIP CRC checks apply.
template <class S> NativeBundle compressed_motion_bundle(const CompressedMotionT<S> &motion);
template <class S = double>
CompressedMotionT<S> bundle_compressed_motion(const NativeBundle &bundle);
template <class S>
void save_compressed_motion(const std::filesystem::path &path, const CompressedMotionT<S> &motion) {
  write_bundle(path, compressed_motion_bundle(motion));
}
/// Pack an editable asset, retaining its identity, contacts, cut history, and metadata.
template <class S>
NativeBundle compressed_asset_bundle(const MotionAssetT<S> &asset,
                                     const CompressionOptions &options = {});
template <class S>
void save_compressed_asset(const std::filesystem::path &path, const MotionAssetT<S> &asset,
                           const CompressionOptions &options = {}) {
  write_bundle(path, compressed_asset_bundle(asset, options));
}
/// Decode either native storage representation in its original precision.
template <class S>
MotionAssetT<S> unpack_motion_asset(const NativeBundle &bundle, std::size_t max_transforms,
                                    const std::string &fallback_id = {});
template <class S = double>
CompressedMotionT<S> load_compressed_motion(const std::filesystem::path &path,
                                            const ArrayReadOptions &options = {}) {
  return bundle_compressed_motion<S>(read_bundle(path, options));
}
/// A seekable packed file (.animmap) for playback without heap allocation of its
/// animation payload. Opening validates the file and scans its checksum once.
/// The mapped clip uses the regular sampler, state machine, and prepared player.
/// Publish replacements through the writer so existing players retain their generation.
template <class S>
void save_mapped_motion(const std::filesystem::path &, const MotionAssetT<S> &,
                        const CompressionOptions & = {});
template <class S = double>
CompressedMotionT<S> map_motion(const std::filesystem::path &,
                                std::size_t max_header_bytes = 64 * 1024 * 1024);
template <class S = double>
MotionAssetT<S> read_mapped_asset(const std::filesystem::path &,
                                  std::size_t max_transforms = 10000000,
                                  std::size_t max_header_bytes = 64 * 1024 * 1024);
/// Write one RGBA image or stream full APNG frames from a callback. Each frame
/// lasts delay_numerator / delay_denominator seconds. Replacement is atomic.
void save_png(const std::filesystem::path &, const Image &);
void save_apng(const std::filesystem::path &, std::size_t frames, std::uint16_t delay_numerator,
               std::uint16_t delay_denominator, const std::function<Image(std::size_t)> &frame);
} // namespace anima
