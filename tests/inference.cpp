// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/inference.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f, const char *m) {
  bool b = false;
  try {
    f();
  } catch (const std::exception &) {
    b = true;
  }
  check(b, m);
}
int main(int argc, char **argv) {
  try {
    if (argc < 2)
      return 1;
    const std::filesystem::path dir = argv[1];
    auto contract = decode_inference_contract(read_json(dir / "recurrent_pose.json"));
    check(encode(decode_inference_contract(encode(contract))) == encode(contract),
          "contract JSON round trip");
    OnnxModel model(dir / "recurrent_pose.onnx", contract);
    InferenceState state;
    FeatureVector features(3);
    features << 2, 0, 1;
    auto a = update_inference_controller(model, features, state, 1. / 60, "features", "pose");
    check((a.pose.local[0].translation - Vec3<double>(1, 1, .5)).norm() < 1e-6,
          "CPU model first recurrent step");
    auto checkpoint = state;
    auto b = update_inference_controller(model, features, state, 1. / 60, "features", "pose");
    check((b.pose.local[0].translation - Vec3<double>(1.5, 1, .75)).norm() < 1e-6,
          "CPU recurrent state propagation");
    auto again =
        update_inference_controller(model, features, checkpoint, 1. / 60, "features", "pose");
    check(b.pose.local[0].matrix() == again.pose.local[0].matrix(), "recurrent checkpoint replay");
    state.reset();
    double filtered = 0;
    for (int k = 0; k < 100; ++k) {
      features << std::sin(k * .05), 0, 0;
      filtered = .5 * features[0] + .5 * filtered;
      auto f = update_inference_controller(model, features, state, 1. / 60, "features", "pose");
      check(std::abs(f.pose.local[0].translation.x() - filtered) < 1e-6,
            "recurrent sequence analytic comparison");
    }
    state.reset();
    features << 2, 0, 1;
    check(update_inference_controller(model, features, state, 1. / 60, "features", "pose")
                  .pose.local[0]
                  .matrix() == a.pose.local[0].matrix(),
          "reset returns initial state");
    auto before = state;
    rejects([&] { model.run({{"features", numeric_array<double>({2, 0, 1}, {1, 3})}}, state); },
            "dtype mismatch rejected");
    check(state.tensors.at("memory").bytes == before.tensors.at("memory").bytes,
          "failed inference preserves recurrent state");
    rejects([&] { update_inference_controller(model, features, state, .1, "features", "pose"); },
            "sampling mismatch rejected");
    rejects([&] { model.check_animation(*contract.skeleton, 1. / 60, "cm"); },
            "coordinate unit mismatch rejected");
    auto joints = contract.skeleton->joints();
    joints[2].rest.translation.x() = .5;
    Skeleton other(joints);
    rejects([&] { model.check_animation(other, 1. / 60); }, "rig proportions mismatch rejected");
    auto bad = contract;
    bad.inputs[0].shape = {1, 4};
    rejects([&] { OnnxModel invalid(dir / "recurrent_pose.onnx", bad); },
            "model metadata shape mismatch rejected at load");
    FeatureNormalization norm;
    norm.mean = FeatureVector::Constant(3, 1);
    norm.scale = FeatureVector::Constant(3, 2);
    norm.weights = FeatureVector::Ones(3);
    auto normalized = contract;
    normalized.input_normalization["features"] = norm;
    OnnxModel normalized_model(dir / "recurrent_pose.onnx", normalized);
    state.reset();
    features << 3, 1, 1;
    auto f =
        update_inference_controller(normalized_model, features, state, 1. / 60, "features", "pose");
    check(std::abs(f.pose.local[0].translation.x() - .5) < 1e-6,
          "feature normalization before inference");
    state.reset();
    auto raw = model.run({{"features", numeric_array<float>({2, 0, 1}, {1, 3})}}, state);
    auto pf = pose_from_tensor<float>(raw.outputs.at("pose"),
                                      decode_skeleton<float>(encode(*contract.skeleton)));
    check(std::abs(pf.local[0].translation.x() - 1) < 1e-6, "float pose decoding");
    auto trajectory =
        trajectory_from_tensor(numeric_array<double>({0, 0, 0, 1, 0, 1}, {2, 3}), 2, .5);
    check(trajectory.times[1] == 2.5 && trajectory.values(1, 2) == 1, "trajectory decoding");
    auto six = numeric_array<double>({0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1}, {1, 12});
    std::vector<Joint> one(1);
    one[0].name = "root";
    auto one_rig = std::make_shared<const Skeleton>(one);
    check(pose_from_tensor(six, one_rig, PoseTensorEncoding::TranslationRotation6DScale)
              .local[0]
              .rotation.isApprox(Quat<double>::Identity(), 1e-9),
          "6D rotation decoding");
    std::cout << checks << " ONNX CPU checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
