// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "procedural.h"
#include <anima/anima.h>
#ifdef ANIMA_RUNTIME_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
#ifdef ANIMA_RUNTIME_PARALLEL
#include <anima/batch.h>
#endif
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto walk = examples::locomotion("humanoid", .3).motion;
    auto quick = examples::locomotion("humanoid", .6).motion;
    // Full translation/rotation can be extracted relative to the first pose.
    RootExtractionOptions extraction;
    extraction.translation_axes = {true, true, true};
    extraction.rotation = RootRotation::Full;
    extraction.reference = RootReference::Initial;
    auto split = extract_root_motion(walk, 0, extraction, true);
    auto restored = apply_root_motion(split.in_place, split.root);
    double reconstruction_error = 0;
    for (std::size_t i = 0; i < walk.local.size(); ++i)
      reconstruction_error = std::max(reconstruction_error,
                                      (walk.local[i].matrix() - restored.local[i].matrix()).norm());
    if (reconstruction_error > 1e-8)
      throw std::runtime_error("Root reconstruction failed");
    std::cout << "Full root reconstruction matrix error: " << reconstruction_error << '\n';
#ifdef ANIMA_RUNTIME_PARALLEL
    auto packed = compress_motion(walk);
    std::vector<SamplingRequest> requests;
    for (int i = 0; i < 64; ++i)
      requests.push_back({&packed, i * .03, Boundary::Loop});
    auto batch = sample_batch(requests, {4, true});
    std::cout << batch.size() << " independent poses sampled with parallel FK\n";
#endif
    StateMachine machine;
    PlaybackOptions playback;
    playback.extract_root = true;
    machine.states = {{"walk", walk, playback}, {"quick", quick, playback}};
    machine.transitions = {{0, 1, 0, .2, [](const RuntimeInput &input) {
                              return input.parameters.at("speed") > .45;
                            }}};
    std::vector<RecordedInput> inputs;
    for (int frame = 0; frame < 180; ++frame)
      inputs.push_back({1. / 60, {{{"speed", frame < 90 ? .3 : .6}}}});
    StateMachineState state;
    auto output = replay(machine, inputs, state);
    SampledMotion result;
    result.skeleton = walk.skeleton;
    result.interval = 1. / 60;
    Transform placement;
    for (const auto &frame : output) {
      placement.translation += placement.rotation * frame.root_delta.translation;
      placement.rotation = (placement.rotation * frame.root_delta.rotation).normalized();
      auto pose = place_pose(frame.pose, placement);
      result.local.insert(result.local.end(), pose.local.begin(), pose.local.end());
    }
    validate(result);
    // Align one cycle per clip before mixing slow/medium/fast locomotion.
    // Imported walk/jog/run clips use their own matching cycle markers here.
    std::vector<SampledMotion> cycles;
    for (double speed : {.3, .6, .8})
      cycles.push_back(examples::locomotion("humanoid", speed, 1.1).motion);
    for (auto &clip : cycles)
      clip.events = {{"opposite_foot", .55, .55}};
    auto synchronized = synchronize_phase(cycles, 0, {"opposite_foot"}, 60);
    BlendTree tree;
    tree.clips = synchronized.motions;
    BlendNode a, b, c, mix;
    b.clip = 1;
    c.clip = 2;
    a.playback.extract_root = b.playback.extract_root = c.playback.extract_root = true;
    mix.kind = BlendNodeKind::Weighted;
    mix.children = {0, 1, 2};
    mix.weights = blend_weights_1d({.3, .6, .8}, .5);
    tree.nodes = {a, b, c, mix};
    tree.root = 3;
    BlendTreeState tree_state;
    ControllerFrame mixed;
    Transform steering;
    for (int frame = 0; frame < 60; ++frame) {
      mixed = update_blend_tree(tree, tree_state, {}, 1. / 60);
      if (mixed.root_owner != RootOwnership::Separate)
        throw std::runtime_error("Blend root ownership changed");
      steering.rotation =
          (steering.rotation * Quat<double>(Eigen::AngleAxisd(.12 / 60, Eigen::Vector3d::UnitY())))
              .normalized();
      steering.translation += steering.rotation * mixed.root_delta.translation;
      steering.rotation = (steering.rotation * mixed.root_delta.rotation).normalized();
      validate(place_pose(mixed.pose, steering));
    }
    const double distance = steering.translation.head<3>().norm();
    if (distance < .49 || distance > .51)
      throw std::runtime_error("Synchronized pose/root blend displacement changed");
    std::cout << "Three-speed pose/root blend distance with steering: " << distance << " m\n";
    Spring spring;
    update_spring<double>(spring, Eigen::Vector3d(1, 0, 1), 8., 1. / 60);
    PathFollowerState path;
    auto target = follow_path<double>({{0, 0, 0}, {0, 0, 2}, {1, 0, 3}}, path, .5, 1. / 60);
    auto looking = look_at<double>(mixed.pose, walk.skeleton->find_joint("Head"),
                                   Eigen::Vector3d(1, 1.5, 2), .5);
    (void)target;
    validate(looking);
    std::cout << output.size()
              << " replayed frames; blend tree, spring, path, and look-at evaluated\n";
#ifdef ANIMA_RUNTIME_VIEWER
    if (argc > 1 && std::string(argv[1]) == "--view")
      view(result);
#else
    (void)argc;
    (void)argv;
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
