// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "animation_methods.h"
#include "delta_mush.h"
#include "evaluation.h"
#include "parameters.h"
#include "procedural_controller.h"

namespace anima {
/// Scalar settings for discoverable controls. Structured arrays, frames, enums,
/// and size_t budgets retain typed access. apply() is atomic; affects identifies
/// derived data that the application must recompute, not work performed here.
const ParameterSchema<DeformationOptions> &deformation_parameters();
const ParameterSchema<FeatureOptions> &feature_parameters();
const ParameterSchema<EvaluationOptions> &evaluation_parameters();
const ParameterSchema<PlaybackOptions> &playback_parameters();
const ParameterSchema<GaitControl> &gait_parameters();
const ParameterSchema<DeltaMushOptions> &delta_mush_parameters();

/// Validate asset-independent settings, including structured fields. Bounds that
/// require a skeleton, motion, mesh, or rig are checked when the method runs.
/// These functions neither normalize inputs nor modify settings.
void validate_settings(const DeformationOptions &options);
void validate_settings(const FeatureOptions &options);
void validate_settings(const EvaluationOptions &options);
void validate_settings(const RootExtractionOptions &options);
void validate_settings(const PlaybackOptions &options);
void validate_settings(const GaitControl &options);
void validate_settings(const DeltaMushOptions &options);
} // namespace anima
