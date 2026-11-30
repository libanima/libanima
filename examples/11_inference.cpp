// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/inference.h>
#include <iostream>
#ifdef ANIMA_INFERENCE_VIEWER
#include <anima/viewer.h>
#endif
int main(int argc, char **argv) {
  try {
    const std::filesystem::path directory = argc > 1 ? argv[1] : "assets/models";
    auto contract =
        anima::decode_inference_contract(anima::read_json(directory / "recurrent_pose.json"));
    anima::OnnxModel model(directory / "recurrent_pose.onnx", contract);
    anima::InferenceState state;
    anima::FeatureVector query(3);
    anima::SampledMotion motion;
    motion.skeleton = contract.skeleton;
    motion.interval = contract.interval;
    for (int frame = 0; frame < 120; ++frame) {
      query << std::sin(frame / 60.), 0, 0;
      auto result = anima::update_inference_controller(model, query, state, contract.interval,
                                                       "features", "pose");
      motion.local.insert(motion.local.end(), result.pose.local.begin(), result.pose.local.end());
    }
    anima::EvaluationContext context;
    context.motion = &motion;
    context.input_id = "recurrent-pose-fixture";
    auto measurements = anima::evaluate_motion(context);
    std::cout << motion.frames() << " recurrent CPU poses; " << measurements.metrics.size()
              << " motion measures\n";
#ifdef ANIMA_INFERENCE_VIEWER
    if (argc > 2 && std::string(argv[2]) == "--view") {
      anima::Viewer viewer;
      const auto layer = viewer.add_motion(motion, "Recurrent CPU fixture");
      int frame = 0;
      viewer.replay_controller(
          layer, 120, contract.interval,
          [&] {
            state.reset();
            frame = 0;
            return anima::rest_pose(contract.skeleton);
          },
          [&](double dt) {
            query << std::sin(++frame / 60.), 0, 0;
            return anima::update_inference_controller(model, query, state, dt, "features", "pose");
          });
      viewer.launch();
    }
#endif
    // Custom applications can evaluate this motion or save_motion(...).
    // This algebraic fixture demonstrates the adapter; it is not a trained model.
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
