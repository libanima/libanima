// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/phase_inference.h>
namespace anima {
InferenceContract phase_inbetween_contract() {
  InferenceContract c;
  c.interval = 1. / 30.;
  c.inputs = {{"X",
               ArrayType::Float32,
               {1, 784},
               "Target-relative trajectory, root-relative current and target poses, contact "
               "history, phase manifold"}};
  c.outputs = {{"Y",
                ArrayType::Float32,
                {1, 757},
                "Bidirectional trajectory and posture predictions, contacts, future phases"},
               {"W", ArrayType::Float32, {8, 1}, "Mixture-of-experts weights"}};
  return c;
}
std::vector<double> predict_phase_inbetween(const OnnxModel &model,
                                            const std::vector<double> &features) {
  const auto &c = model.contract();
  if (features.size() != 784 || !c.input_normalization.empty() || !c.output_normalization.empty() ||
      !c.recurrent.empty())
    throw std::invalid_argument(
        "Phase model requires 784 physical input features and embedded normalization");
  InferenceState state;
  auto out = model.run(
      {{"X", numeric_array(std::vector<float>(features.begin(), features.end()), {1, 784})}},
      state);
  const auto values = array_values<float>(out.outputs.at("Y"));
  if (values.size() != 757)
    throw std::invalid_argument("Phase model output dimension mismatch");
  return {values.begin(), values.end()};
}
} // namespace anima
