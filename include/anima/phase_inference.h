// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "inference.h"
#include "phase.h"
namespace anima {
/// Contract for the released LaFAN1_150_DeepPhases.onnx (X:784, Y:757, W:8x1).
/// Model weights and training data are supplied separately under their own terms.
InferenceContract phase_inbetween_contract();
/// Run the actual trained model using the typed feature representation.
/// Returned values are physical outputs; normalization is already inside the model.
std::vector<double> predict_phase_inbetween(const OnnxModel &model,
                                            const std::vector<double> &features);
} // namespace anima
