// SPDX-License-Identifier: MPL-2.0
#include <anima/animation_parameters.h>
#ifdef ANIMA_TEST_IO
#include <anima/method_io.h>
#endif
#include <iostream>
#include <limits>
using namespace anima;
namespace {
int checks = 0;
void require(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F operation) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Expected invalid settings rejection");
}
template <class T> void schema_contract(const ParameterSchema<T> &schema, T options) {
  for (const auto &d : schema.descriptors()) {
    require(!d.name.empty() && !d.label.empty() && !d.description.empty() && !d.unit.empty() &&
                !d.frame.empty() && !d.affects.empty(),
            "Incomplete parameter metadata");
    validate_parameter(d, d.default_value);
  }
  const auto before = schema.values(options);
  require(schema.apply(options, before).empty(), "No-op settings changed dependencies");
  rejects([&] { schema.apply(options, {{"unknown", 0}}); });
  require(schema.values(options) == before, "Unknown update mutated options");
}
#ifdef ANIMA_TEST_IO
template <class T, class Decoder> void roundtrip(const T &o, Decoder decode) {
  const auto document = Json::parse(encode(o).dump());
  require(encode(decode(document)) == document, "Settings roundtrip changed fields");
  auto invalid = document;
  invalid["version"] = 2;
  rejects([&] { decode(invalid); });
  invalid = document;
  invalid["unknown"] = true;
  rejects([&] { decode(invalid); });
  invalid = document;
  invalid.erase("format");
  rejects([&] { decode(invalid); });
  if (document.contains("parameters")) {
    invalid = document;
    invalid["parameters"]["unknown"] = 0;
    rejects([&] { decode(invalid); });
    invalid = document;
    invalid["parameters"].erase(invalid["parameters"].begin());
    rejects([&] { decode(invalid); });
  }
}
#endif
} // namespace
int main() {
  try {
    schema_contract(feature_parameters(), FeatureOptions{});
    schema_contract(evaluation_parameters(), EvaluationOptions{});
    schema_contract(playback_parameters(), PlaybackOptions{});
    schema_contract(gait_parameters(), GaitControl{});
    schema_contract(delta_mush_parameters(), DeltaMushOptions{});
    schema_contract(deformation_parameters(), DeformationOptions{});
    GaitControl gait;
    auto changes = gait_parameters().apply(gait, {{"speed", -1.2}, {"period", .4}});
    require(gait.speed == -1.2 && gait.period == .4 && changes.names.size() == 2 &&
                std::find(changes.affects.begin(), changes.affects.end(), "support_events") !=
                    changes.affects.end(),
            "Gait settings dependencies");
    const auto before = gait_parameters().values(gait);
    rejects([&] { gait_parameters().apply(gait, {{"speed", 2.}, {"period", .01}}); });
    require(gait_parameters().values(gait) == before, "Failed range update was not atomic");
    rejects([&] { gait_parameters().apply(gait, {{"speed", 2}}); });
    rejects([&] {
      gait_parameters().apply(gait, {{"speed", std::numeric_limits<double>::infinity()}});
    });
    rejects([&] {
      gait_parameters().apply(gait,
                              {{"speed", std::numeric_limits<double>::max()}, {"period", 2.}});
    });
    require(gait_parameters().values(gait) == before, "Failed coupled validation was not atomic");
    FeatureOptions features;
    rejects([&] { feature_parameters().apply(features, {{"root_features", false}}); });
    require(features.root_features, "Empty layout update was not atomic");
    features.joints = {1, 4};
    features.windows = {-.2, 0, .3};
    features.trajectory_times = {.2, .8};
    features.root = 1;
    features.positions = false;
    features.orientations = true;
    features.contacts = true;
    features.root_relative = false;
    features.forward = Eigen::Vector3d::UnitX();
    feature_parameters().apply(features, {{"root_features", false}});
    EvaluationOptions evaluation;
    evaluation.joints = {2, 1};
    evaluation.root = 1;
    evaluation.length_scale = 100;
    evaluation.length_unit = "body length";
    evaluation.alignment = EvaluationAlignment::FirstRootPlanar;
    evaluation.transition_frames = {1, 17, std::numeric_limits<std::size_t>::max()};
    JointLimit limit;
    limit.joint = 3;
    limit.axis = Eigen::Vector3d::UnitX();
    limit.max_swing = 1.2;
    limit.min_twist = -.3;
    limit.max_twist = .5;
    evaluation.limits = {limit};
    evaluation.derivatives = false;
    evaluation.rotation_errors = false;
    PlaybackOptions playback;
    playback.speed = -1.25;
    playback.loop = false;
    playback.root = 2;
    playback.extract_root = true;
    playback.max_event_crossings = std::numeric_limits<std::size_t>::max();
    playback.root_extraction.translation_axes = {false, true, true};
    playback.root_extraction.rotation = RootRotation::Full;
    playback.root_extraction.reference = RootReference::Rest;
    playback.root_extraction.up = Eigen::Vector3d::UnitZ();
    playback.root_extraction.forward = -Eigen::Vector3d::UnitY();
    DeltaMushOptions ddm;
    ddm.iterations = 0;
    ddm.rotation_smoothing = 2.5;
    ddm.translation_smoothing = .3;
    ddm.translation_blend = .4;
    ddm.rotation_weights = Eigen::Vector3d(0, .3, 1);
    ddm.translation_weights = Eigen::Vector3d(.5, 1, .25);
    ddm.blend_weights = Eigen::Vector3d(.2, .5, 1);
    ddm.additional_edges.resize(2, 2);
    ddm.additional_edges << 0, 2, 1, 2;
    rejects([&] {
      delta_mush_parameters().apply(ddm, {{"iterations", 10}, {"translation_blend", 1.}});
    });
    require(ddm.iterations == 0, "Failed DDM update was not atomic");
    DeformationOptions deformation;
    deformation.tangents = false;
    deformation.normals = NormalOutput::PreserveInput;
#ifdef ANIMA_TEST_IO
    roundtrip(features, decode_feature_options);
    roundtrip(evaluation, decode_evaluation_options);
    roundtrip(playback, decode_playback_options);
    roundtrip(playback.root_extraction, decode_root_extraction_options);
    roundtrip(gait, decode_gait_control);
    roundtrip(ddm, decode_delta_mush_options);
    roundtrip(deformation, decode_deformation_options);
    const auto f = decode_feature_options(encode(features));
    require(f.joints == features.joints && f.windows == features.windows &&
                f.trajectory_times == features.trajectory_times && f.forward == features.forward &&
                f.contacts && !f.root_relative,
            "Structured feature fields lost");
    const auto e = decode_evaluation_options(encode(evaluation));
    require(e.transition_frames == evaluation.transition_frames && e.limits.size() == 1 &&
                e.limits[0].axis == limit.axis && e.limits[0].min_twist == limit.min_twist &&
                e.length_unit == evaluation.length_unit,
            "Structured evaluation fields lost");
    const auto p = decode_playback_options(encode(playback));
    require(p.max_event_crossings == playback.max_event_crossings &&
                p.root_extraction.translation_axes == playback.root_extraction.translation_axes &&
                p.root_extraction.forward == playback.root_extraction.forward,
            "Structured playback fields lost");
    const auto d = decode_delta_mush_options(encode(ddm));
    require(d.rotation_weights == ddm.rotation_weights &&
                d.translation_weights == ddm.translation_weights &&
                d.blend_weights == ddm.blend_weights && d.additional_edges == ddm.additional_edges,
            "Structured DDM fields lost");
    auto j = encode(features);
    j["joints"][0] = 1.5;
    rejects([&] { decode_feature_options(j); });
    j = encode(features);
    j["windows"][0] = "-0.2";
    rejects([&] { decode_feature_options(j); });
    j = encode(features);
    j["parameters"]["contacts"] = 1;
    rejects([&] { decode_feature_options(j); });
    j = encode(features);
    j["forward"] = {0, 0, 0};
    rejects([&] { decode_feature_options(j); });
    j = encode(evaluation);
    j["transition_frames"][0] = -1;
    rejects([&] { decode_evaluation_options(j); });
    j = encode(evaluation);
    j["limits"][0]["axis"] = {0, 0, 2};
    rejects([&] { decode_evaluation_options(j); });
    j = encode(evaluation);
    j["limits"][0]["unknown"] = 0;
    rejects([&] { decode_evaluation_options(j); });
    j = encode(evaluation);
    j["alignment"] = "automatic";
    rejects([&] { decode_evaluation_options(j); });
    j = encode(evaluation);
    j["parameters"]["length_scale"] = 0;
    rejects([&] { decode_evaluation_options(j); });
    j = encode(playback);
    j["max_event_crossings"] = 1.5;
    rejects([&] { decode_playback_options(j); });
    j = encode(playback);
    j["max_event_crossings"] = 0;
    rejects([&] { decode_playback_options(j); });
    j = encode(playback);
    j["root_extraction"]["translation_axes"][0] = 1;
    rejects([&] { decode_playback_options(j); });
    j = encode(playback);
    j["root_extraction"]["version"] = 2;
    rejects([&] { decode_playback_options(j); });
    j = encode(playback);
    j["root_extraction"]["up"] = {0, -1, 0};
    rejects([&] { decode_playback_options(j); });
    j = encode(ddm);
    j["parameters"]["translation_blend"] = 1;
    rejects([&] { decode_delta_mush_options(j); });
    j = encode(ddm);
    j["rotation_weights"][0] = -1;
    rejects([&] { decode_delta_mush_options(j); });
    j = encode(ddm);
    j["additional_edges"][0] = {0, 0};
    rejects([&] { decode_delta_mush_options(j); });
    j = encode(ddm);
    j["additional_edges"][0] = {0, std::numeric_limits<std::uint64_t>::max()};
    rejects([&] { decode_delta_mush_options(j); });
    j = encode(ddm);
    j["blend_weights"] = {0};
    rejects([&] { decode_delta_mush_options(j); });
    j = encode(deformation);
    j["normals"] = 0;
    rejects([&] { decode_deformation_options(j); });
    MethodDescriptor descriptor{"Playback", "", "", "", {}, "anima.playback", 1};
    MethodConfiguration config{descriptor.id, descriptor.version, encode(playback)};
    auto restored = decode_method_configuration(Json::parse(encode(config).dump()), descriptor);
    require(restored.method_id == config.method_id && restored.settings == config.settings,
            "Method configuration roundtrip");
    require(encode(decode_playback_options(restored.settings)) == config.settings,
            "Configuration settings not reusable");
    j = encode(config);
    j["version"] = 2;
    rejects([&] { decode_method_configuration(j); });
    j = encode(config);
    j["method_version"] = 2;
    rejects([&] { decode_method_configuration(j, descriptor); });
    j = encode(config);
    j["method_id"] = "other";
    rejects([&] { decode_method_configuration(j, descriptor); });
    j = encode(config);
    j["method_version"] = -1;
    rejects([&] { decode_method_configuration(j); });
    j = encode(config);
    j["unknown"] = 0;
    rejects([&] { decode_method_configuration(j); });
    j = encode(config);
    j["settings"] = Json::array();
    rejects([&] { decode_method_configuration(j); });
    MethodConfiguration custom{"application.custom", 7, {{"gain", .4}}};
    require(decode_method_configuration(encode(custom)).method_version == 7,
            "Custom methods unsupported");
    custom.settings["gain"] = std::numeric_limits<double>::infinity();
    rejects([&] { encode(custom); });
    require(encode(descriptor).at("id") == descriptor.id, "Descriptor identity missing");
    MethodDiagnostics diagnostic;
    diagnostic.outcome = "unmeasured";
    diagnostic.measurements.push_back({"rms", "m", "world", std::nullopt});
    require(encode(diagnostic).at("measurements")[0].at("value").is_null(),
            "Missing metric became zero");
    diagnostic.measurements[0].value = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { encode(diagnostic); });
    diagnostic.measurements[0].value = 0.;
    diagnostic.measurements.push_back(diagnostic.measurements[0]);
    rejects([&] { encode(diagnostic); });
#endif
    std::cout << "Method settings: " << checks << " checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
