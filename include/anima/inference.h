// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "curves.h"
#include "io.h"
namespace anima {
struct TensorSchema {
  std::string name;
  ArrayType type = ArrayType::Float32;
  std::vector<std::int64_t> shape; // Positive fixed dimensions or -1 dynamic dimensions.
  std::string meaning;
};
struct RecurrentBinding {
  std::string input, output;
  NumericArray initial;
};
struct InferenceContract {
  std::vector<TensorSchema> inputs, outputs;
  std::vector<RecurrentBinding> recurrent;
  std::map<std::string, FeatureNormalization> input_normalization, output_normalization;
  std::shared_ptr<const Skeleton> skeleton;
  double interval = 0; // Required for the animation controller, optional for generic tensors.
  std::string length_unit = "m", up_axis = "+Y", forward_axis = "+Z";
};
Json encode(const InferenceContract &contract);
InferenceContract decode_inference_contract(const Json &document);
struct InferenceState {
  std::map<std::string, NumericArray> tensors; // Recurrent input names, in model tensor space.
  void reset() { tensors.clear(); }
};
struct InferenceResult {
  std::map<std::string, NumericArray> outputs;
  double seconds = 0;
};
/// CPU execution only. Declared names/dtypes/ranks match model metadata at load;
/// fixed dimensions are checked again per call. Input normalization and output
/// denormalization apply on the last dimension of floating arrays. Recurrent
/// states retain raw model outputs, before output denormalization. No training.
class OnnxModel {
public:
  OnnxModel(const std::filesystem::path &path, InferenceContract contract, int threads = 1);
  ~OnnxModel();
  OnnxModel(OnnxModel &&) noexcept;
  OnnxModel &operator=(OnnxModel &&) noexcept;
  OnnxModel(const OnnxModel &) = delete;
  OnnxModel &operator=(const OnnxModel &) = delete;
  const InferenceContract &contract() const;
  InferenceResult run(const std::map<std::string, NumericArray> &inputs,
                      InferenceState &state) const;
  void check_animation(const Skeleton &skeleton, double interval,
                       const std::string &length_unit = "m", const std::string &up = "+Y",
                       const std::string &forward = "+Z") const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
enum class PoseTensorEncoding { TranslationQuaternionScale, TranslationRotation6DScale };
/// Complete local TRS in skeleton storage order. Shapes [joints,10/12] or
/// [1,joints*(10/12)]. Quaternion order xyzw; rotations are explicitly normalized
/// or reconstructed from two matrix columns. Floating dtypes only, morphs separate.
template <class S = double>
PoseT<S>
pose_from_tensor(const NumericArray &tensor, std::shared_ptr<const SkeletonT<S>> skeleton,
                 PoseTensorEncoding encoding = PoseTensorEncoding::TranslationQuaternionScale);
/// Floating [samples,3] positions on an explicit regular time grid.
template <class S = double>
CurveT<S> trajectory_from_tensor(const NumericArray &tensor, double start, double interval);
/// Convenience adapter for a model with one externally supplied feature tensor.
/// Uses contract skeleton/interval and pose output; world root stays in the pose.
/// Caller captures/resets InferenceState and replays every step when seeking.
ControllerFrame update_inference_controller(
    const OnnxModel &model, const FeatureVector &features, InferenceState &state, double dt,
    const std::string &input_name, const std::string &pose_output,
    PoseTensorEncoding encoding = PoseTensorEncoding::TranslationQuaternionScale);
} // namespace anima
