// SPDX-License-Identifier: MPL-2.0
#include "binding_scene.h"
#include "fitting_scene.h"
#include <fstream>
#ifdef ANIMA_COMPOSITION_IO
#include <anima/method_io.h>
#endif
using namespace anima;

SampledMotion compose(const SampledMotion &source, const SampledMotion &neutral,
                      const BlendMethodAdapter &blend_method) {
  PlaybackOptions options;
  options.loop = false;
  auto action_player = make_player_controller(source, options);
  auto neutral_player = make_player_controller(neutral, options);
  auto output = workflows::recording(source.skeleton, 1 / source.interval);
  output.start = source.start;
  for (std::size_t f = 0; f < source.frames(); ++f) {
    ControllerRequest step{{}, f ? source.interval : 0};
    auto a = neutral_player(step).result.frame.pose;
    auto b = action_player(step).result.frame.pose;
    // Identical inputs, weights, and mask semantics for either selected method.
    workflows::append(output, blend_method({{a, b}, {.35, .65}, {}}).result);
  }
  return output;
}
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto scene = examples::fitting_scene(false);
    auto weighted = make_weighted_blend_method();
    auto pairwise = make_pairwise_blend_method();
    auto output = compose(scene.truth, scene.initial, weighted);
    auto alternative = compose(scene.truth, scene.initial, pairwise);
    // An application callable uses the same request/result and contract checks.
    auto custom_descriptor = weighted.descriptor();
    custom_descriptor.name = "Application blend";
    custom_descriptor.id = "example.application_blend";
    BlendMethodAdapter custom(custom_descriptor, [](const BlendRequest &request) {
      return weighted_blend(request.poses, request.weights, request.masks);
    });
    auto custom_output = compose(scene.truth, scene.initial, custom);
    workflows::require(examples::fitting_joint_error(output, custom_output) < 1e-10,
                       "Application adapter changed the delegated method");

    // A value copy retains independent controller state; reset returns to start.
    PlaybackOptions playback;
    playback.loop = false;
    auto controller = make_player_controller(scene.truth, playback);
    controller({{}, 0});
    controller({{}, 3});
    auto checkpoint = controller;
    auto next = controller({{}, .5}).result.frame.pose;
    auto replayed = checkpoint({{}, .5}).result.frame.pose;
    workflows::require(next.local[0].matrix().isApprox(replayed.local[0].matrix()),
                       "Checkpoint replay changed the root");
    controller.reset();
    workflows::require(controller({{}, 0}).result.frame.pose.local[0].matrix().isApprox(
                           sample(scene.truth, scene.truth.start).local[0].matrix()),
                       "Controller reset changed the initial pose");

    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "weighted.bvh", output);
    save_bvh(args.output / "pairwise.bvh", alternative);
    MotionAsset asset;
    asset.id = "weighted";
    asset.motion = output;
    FeatureOptions features;
    features.joints = {output.skeleton->find_joint("LeftWrist"),
                       output.skeleton->find_joint("RightWrist")};
    features.windows = {-.1, 0, .1};
    features.trajectory_times = {.2};
    auto extractor = make_feature_method();
    auto layout = motion_feature_layout(asset, features);
    std::ofstream csv(args.output / "features.csv");
    csv << "time";
    for (const auto &channel : layout)
      csv << ',' << channel.name;
    csv << '\n';
    for (std::size_t f = 0; f < output.frames(); ++f) {
      double t = output.start + f * output.interval;
      auto result = extractor({&asset, t, features, "m", layout});
      csv << t;
      for (auto value : result.result.values)
        csv << ',' << value;
      csv << '\n';
    }
    EvaluationContext context;
    context.motion = &alternative;
    context.reference = &output;
    context.input_id = "pairwise";
    context.reference_id = "weighted";
    auto measurement = make_measurement_method()({context, motion_metric_layout(context)});

    // The same deformation adapter works with any compatible skinned mesh.
    auto character = examples::binding_scene(13, 12);
    auto bind = rest_pose(character.skeleton);
    auto mesh = bind_skin(character.meshes[0], bind);
    auto pose = sample(examples::binding_motion(character.skeleton), 6);
    auto lbs = make_deformation_method(SkinningMethod::LinearBlend);
    auto dqs = make_deformation_method(SkinningMethod::DualQuaternion);
    auto ddm = make_delta_mush_method(prepare_delta_mush(mesh, bind));
    DeformationRequest deformation{&mesh, pose, {}};
    auto linear = lbs(deformation), dual = dqs(deformation), mush = ddm(deformation);
    std::ofstream report(args.output / "composition.txt");
    report
        << "duration_seconds " << output.duration() << "\nfeature_channels " << layout.size()
        << "\nmetric_series " << measurement.result.metrics.size()
        << "\npairwise_weighted_joint_rms_m " << examples::fitting_joint_error(alternative, output)
        << "\ndeformed_vertices " << linear.result.mesh.positions.rows()
        << "\nmaximum_lbs_dqs_difference_m "
        << (linear.result.mesh.positions - dual.result.mesh.positions).rowwise().norm().maxCoeff()
        << "\nmaximum_lbs_ddm_difference_m "
        << (linear.result.mesh.positions - mush.result.mesh.positions).rowwise().norm().maxCoeff()
        << '\n';
#ifdef ANIMA_COMPOSITION_IO
    Json settings;
    settings["feature_configuration"] = encode(MethodConfiguration{
        extractor.descriptor().id, extractor.descriptor().version, encode(features)});
    settings["controller_configuration"] = encode(MethodConfiguration{
        controller.descriptor().id, controller.descriptor().version, encode(playback)});
    settings["blend"] = encode(weighted.descriptor());
    settings["feature_layout"] = Json::array();
    for (const auto &channel : layout)
      settings["feature_layout"].push_back(
          {{"name", channel.name}, {"unit", channel.unit}, {"frame", channel.frame}});
    settings["measurements"] = encode(measurement.result);
    settings["diagnostics"] = encode(measurement.diagnostics);
    auto restored =
        decode_method_configuration(settings["feature_configuration"], extractor.descriptor());
    auto restored_features = decode_feature_options(restored.settings);
    workflows::require(motion_feature_layout(asset, restored_features) == layout,
                       "Restored settings changed feature layout");
    std::ofstream json(args.output / "configuration-and-results.json");
    json << settings.dump(2) << '\n';
    if (!json)
      throw std::runtime_error("Cannot write composition JSON");
#endif
    if (!report || !csv)
      throw std::runtime_error("Cannot write composition diagnostics");
    std::cout << "Composed " << output.duration() << " seconds; " << layout.size()
              << " named feature channels; " << measurement.result.metrics.size()
              << " metric series\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(scene.truth, "Source action");
      viewer.add_motion(output, "Blend with neutral pose");
      workflows::style(viewer);
      viewer.set_color(0, {.48f, .55f, .62f});
      viewer.set_color(1, {.30f, .46f, .64f});
      viewer.set_root_trails_visible(false);
      workflows::show(viewer, args, 2);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
