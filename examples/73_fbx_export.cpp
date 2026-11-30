// SPDX-License-Identifier: MPL-2.0
#include "humanoid_walk.h"
#include "rigged_capsules.h"
#include "workflow_common.h"
#include <anima/asset_io.h>
#include <anima/fbx.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    const auto path = args.output / "character.fbx";
    if (!args.source.empty() &&
        std::filesystem::weakly_canonical(path) == std::filesystem::weakly_canonical(args.source))
      throw std::invalid_argument("Choose an output directory separate from the source");
    Character source;
    if (args.source.empty()) {
      const auto fixture = examples::humanoid_walk({}, 3, 60);
      source = examples::rigged_capsules(fixture.motion.skeleton);
      source.clips = {to_clip(fixture.motion)};
    } else {
      auto loaded = load_asset(args.source);
      source = std::move(loaded.character);
      if (source.clips.empty())
        source.clips = {to_clip(loaded.motion.motion)};
    }
    std::filesystem::create_directories(args.output);
    FbxWriteOptions writing;
    writing.bake_rate = 30;
    writing.accuracy = FbxExportAccuracy{};
    writing.accuracy->check_vertices = true;
    writing.accuracy->bound_intervals = true;
    const auto report = save_fbx(path, source, writing);
    FbxOptions reading;
    reading.bake_rate = 120;
    const auto restored = load_fbx(path, reading);
    workflows::require(restored.clips.size() == source.clips.size(), "FBX stack count changed");
    double maximum_position_error = 0;
    for (std::size_t clip = 0; clip < source.clips.size(); ++clip) {
      const auto &motion = source.clips[clip];
      for (int f = 0; f <= 60; ++f) {
        const double t = motion.start + (motion.end - motion.start) * f / 60.;
        const auto original = joint_positions(sample(motion, t));
        const auto copy = joint_positions(sample(restored.clips[clip], t));
        for (std::size_t j = 0; j < source.skeleton->size(); ++j) {
          const int mapped = restored.skeleton->find_joint(source.skeleton->joints()[j].name);
          workflows::require(mapped >= 0, "FBX joint name lost");
          maximum_position_error =
              std::max(maximum_position_error, (original[j] - copy[mapped]).norm());
        }
      }
    }
    std::cout << report.bytes << " bytes, " << report.keys
              << " keys; maximum sampled joint-position difference " << maximum_position_error
              << " m\n";
    for (const auto &a : report.accuracy)
      std::cout << a.clip << ": " << a.samples
                << " samples; adaptive probe errors: " << a.position_error << " m joints, "
                << a.vertex_error << " m vertices, " << a.orientation_error << " rad; "
                << a.refinements << " refinements; interval bounds " << a.position_bound
                << " m joints, " << a.vertex_bound << " m vertices\n";
    for (const auto &warning : report.warnings)
      std::cout << warning << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_character(source, 0, 60, "Source");
      viewer.add_character(restored, 0, 60, "FBX export and import");
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      workflows::style(viewer);
      viewer.set_root_trails_visible(false);
      workflows::show(viewer, args, source.clips.front().start + .5);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
