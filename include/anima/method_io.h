// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "animation_parameters.h"
#include "io.h"
#include "methods.h"

namespace anima {
/// Optional anima::io configuration envelope. This records settings, not assets,
/// prepared deformation data, controller state, captured callables, or executable
/// code. Reproduction also requires those application-owned inputs. settings is
/// a typed settings document below or an application-defined object.
struct MethodConfiguration {
  std::string method_id;
  int method_version = 1;
  Json settings = Json::object();
};
Json encode(const MethodConfiguration &configuration);
/// Envelope version is checked; custom method IDs remain supported. This
/// overload cannot validate an unknown application's settings object.
MethodConfiguration decode_method_configuration(const Json &document);
/// Also require the expected stable method ID and version before dispatch.
MethodConfiguration decode_method_configuration(const Json &document,
                                                const MethodDescriptor &expected);
Json encode(const MethodDescriptor &method);
Json encode(const MethodDiagnostics &diagnostics);

/// Complete version-1 settings documents, not partial updates. Unknown/missing
/// fields, unsupported versions, invalid enums, and invalid ranges are errors.
/// JSON numbers may represent a double as an integer, but integer/bool fields
/// never accept fractional numbers or numeric/bool coercion. Size_t values are
/// range-checked. Decoders return a new value and cannot partially mutate inputs.
Json encode(const DeformationOptions &options);
DeformationOptions decode_deformation_options(const Json &document);
Json encode(const FeatureOptions &options);
FeatureOptions decode_feature_options(const Json &document);
Json encode(const EvaluationOptions &options);
EvaluationOptions decode_evaluation_options(const Json &document);
Json encode(const RootExtractionOptions &options);
RootExtractionOptions decode_root_extraction_options(const Json &document);
Json encode(const PlaybackOptions &options);
PlaybackOptions decode_playback_options(const Json &document);
Json encode(const GaitControl &options);
GaitControl decode_gait_control(const Json &document);
Json encode(const DeltaMushOptions &options);
DeltaMushOptions decode_delta_mush_options(const Json &document);
} // namespace anima
