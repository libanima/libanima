// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    Json results = Json::array();
    for (const auto &fixture : ik_reference_cases<>())
      for (auto method : fixture.methods) {
        auto request = fixture.request_for(method);
        ik_parameters().apply(request.options, {{"record_trace", true}});
        auto run = make_ik_method<>(method)(request);
        const auto &r = run.result;
        const auto stem = fixture.name + "-" + std::to_string(int(method));
        write_json(args.output / (stem + "-trace.json"), encode_ik_trace(r));
        auto motion = workflows::recording(r.pose.skeleton);
        workflows::append(motion, r.pose);
        save_bvh(args.output / (stem + ".bvh"), motion);
        results.push_back({{"case", fixture.name},
                           {"method", run.method.name},
                           {"status", int(r.status)},
                           {"iterations", r.iterations},
                           {"position_residuals", r.position_residuals},
                           {"analytic_lower_bound", fixture.minimum_max_error},
                           {"settings", encode(ik_parameters().values(request.options))},
                           {"trace", stem + "-trace.json"}});
      }
    write_json(args.output / "results.json", results);
    write_json(args.output / "parameters.json",
               {{"ik", encode(ik_parameters().descriptors())},
                {"retarget", encode(retarget_parameters().descriptors())},
                {"temporal", encode(temporal_parameters().descriptors())},
                {"deformation", encode(deformation_parameters().descriptors())},
                {"features", encode(feature_parameters().descriptors())},
                {"evaluation", encode(evaluation_parameters().descriptors())},
                {"playback", encode(playback_parameters().descriptors())},
                {"gait", encode(gait_parameters().descriptors())},
                {"delta_mush", encode(delta_mush_parameters().descriptors())}});
    // A callable uses the same typed request/result while retaining its own identity.
    auto native = make_ik_method<>(IKMethod::DampedLeastSquares);
    auto descriptor = native.descriptor();
    descriptor.name = "Custom damping example";
    descriptor.id = "example.custom_damping";
    descriptor.adaptation =
        "Demonstrates a wrapper changing the DLS damping; not a new IK algorithm.";
    IKMethodAdapter custom(descriptor, [](const IKRequest &request) {
      auto options = request.options;
      options.damping = .02;
      return solve_ik_custom(request.initial, request.targets, request.custom_terms, options);
    });
    auto custom_result = custom(ik_reference_cases<>()[0].request);
    std::cout << results.size() << " native solves and one custom callback; residual "
              << custom_result.result.position_residuals.front() << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      auto fixture = examples::locomotion("humanoid", 0, 1, 30);
      Viewer viewer;
      viewer.add_motion(fixture.motion, "Solve inspection");
      workflows::style(viewer);
      viewer.set_layout(ViewerLayout::FourViews);
      viewer.set_time(.4);
      const int wrist = fixture.motion.skeleton->find_joint("LeftHand");
      workflows::require(wrist >= 0, "Missing example wrist");
      auto target = capture_target(sample(fixture.motion, .4), wrist);
      *target.position += Eigen::Vector3d(.02, .06, .02);
      ViewerTarget marker;
      marker.target = target;
      marker.begin = 0;
      marker.end = 1;
      viewer.set_targets(0, {marker});
      IKOptions options;
      options.record_trace = true;
      options.active_joints = {fixture.motion.skeleton->find_joint("LeftShoulder"),
                               fixture.motion.skeleton->find_joint("LeftElbow")};
      viewer.apply_ik(0, .4, options);
      viewer.preview_solver_step(0, 0);
      viewer.on_controls = [&](Viewer &v) {
        if (ImGui::CollapsingHeader("Example solver parameters")) {
          edit_parameters(ik_parameters(), options);
          if (ImGui::Button("Solve with these settings"))
            v.apply_ik(0, .4, options);
        }
      };
      ViewerOptions window;
      window.width = 1450;
      window.height = 900;
      if (!args.interface.empty() || !args.capture.empty()) {
        window.visible = false;
        window.frame_limit = 3;
        window.capture = !args.interface.empty() ? args.interface : args.capture;
        window.throw_on_render_error = true;
      }
      viewer.launch(window);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
