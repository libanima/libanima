// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    auto source = args.source.empty() ? examples::locomotion("humanoid", .45, 2, 30).motion
                                      : load_bvh(args.source, args.bvh_options());
    auto packed = compress_motion(source);
    const auto path = args.output / "runtime.anima";
    save_compressed_motion(path, packed);
    auto loaded = load_compressed_motion(path);
    StateMachine machine;
    AnimationState state;
    state.name = "walk";
    state.compressed_motion = loaded;
    state.playback.extract_root = true;
    state.playback.loop = false;
    machine.states = {state};
    StateMachineState state_data;
    auto output = workflows::recording(source.skeleton, 1 / source.interval);
    output.start = source.start;
    Transform placement = extract_root_motion(source, 0).root.transforms.front();
    for (std::size_t f = 0; f < source.frames(); ++f) {
      auto frame = update_state_machine(machine, state_data, {}, f ? source.interval : 0);
      placement.translation += placement.rotation * frame.root_delta.translation;
      placement.rotation = (placement.rotation * frame.root_delta.rotation).normalized();
      workflows::append(output, place_pose(frame.pose, placement));
    }
    // Compare the same sampled times and root convention, separately from file size.
    double error = 0;
    for (std::size_t f = 0; f < source.frames(); ++f) {
      auto a = sample(packed, source.start + f * source.interval),
           b = sample(loaded, source.start + f * source.interval);
      for (std::size_t j = 0; j < a.local.size(); ++j)
        error = std::max(error, (a.local[j].matrix() - b.local[j].matrix()).norm());
    }
    workflows::require(error == 0, "Packed roundtrip changed samples");
    write_json(args.output / "report.json",
               {{"archive_bytes", std::filesystem::file_size(path)},
                {"encoded_value_bytes", loaded.statistics().encoded_value_bytes},
                {"descriptor_bytes", loaded.statistics().descriptor_bytes},
                {"source_value_bytes", loaded.statistics().source_value_bytes},
                {"reload_error", error}});
    std::cout << "Saved/reloaded " << path << "; exact packed sample roundtrip; " << output.frames()
              << " controller frames\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(source, "Editable source");
      v.add_motion(output, "Reloaded packed controller");
      workflows::style(v);
      v.look_at({2.8f, 1.8f, 3.5f}, {0, .9f, .4f});
      workflows::show(v, args, source.start + .5 * (source.end() - source.start));
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
