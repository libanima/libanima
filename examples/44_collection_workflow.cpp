// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    bool fixture = args.inputs.empty();
    if (fixture) {
      args.inputs = args.output / "inputs";
      std::filesystem::create_directories(args.inputs);
      int i = 0;
      for (double speed : {.25, .5, .75}) {
        auto motion = examples::locomotion("humanoid", speed, 2, 30).motion;
        motion.events.clear(); // BVH has no event channel.
        save_bvh(args.inputs / ("walk-" + std::to_string(i++) + ".bvh"), motion);
      }
      std::ofstream(args.inputs / "invalid.bvh")
          << "deliberately invalid input for failure reporting\n";
    }
    DatasetManifest manifest;
    manifest.name = "motion-collection";
    for (auto &entry : std::filesystem::directory_iterator(args.inputs))
      if (entry.path().extension() == ".bvh") {
        DatasetEntry e;
        e.id = entry.path().stem().string();
        e.motion = std::filesystem::absolute(entry.path());
        manifest.entries.push_back(e);
      }
    std::sort(manifest.entries.begin(), manifest.entries.end(),
              [](auto &a, auto &b) { return a.id < b.id; });
    AssetLoaderT<double> loader = [&](const DatasetEntry &e) {
      MotionAsset a;
      a.id = e.id;
      a.motion = load_bvh(e.motion, args.bvh_options());
      return a;
    };
    ProcessingStage stage;
    stage.name = "resample-60Hz";
    stage.operation = [](MotionAsset &a) { a.motion = resample(a.motion, 60); };
    stage.contacts = DerivedContactPolicy::Invalidate;
    ProcessingStage contact_stage;
    contact_stage.name = "detect-contacts";
    contact_stage.contacts = DerivedContactPolicy::Preserve;
    contact_stage.operation = [](MotionAsset &a) {
      std::vector<int> feet;
      auto roles = suggest_mapping(*a.motion.skeleton, *a.motion.skeleton).source_roles;
      for (std::size_t j = 0; j < roles.size(); ++j)
        if (roles[j] == "left.foot" || roles[j] == "right.foot")
          feet.push_back(int(j));
      if (feet.size() == 2)
        a.contacts = detect_foot_contacts(
            a.motion, setup_foot_landmarks(rest_pose(a.motion.skeleton), feet).limbs());
    };
    auto batch = process_dataset<double>(manifest, loader, {stage, contact_stage});
    Json report = {{"outputs", Json::array()}, {"failures", Json::array()}};
    for (auto &a : batch.outputs) {
      save_motion(args.output / (a.id + ".anima"), a);
      report["outputs"].push_back({{"id", a.id},
                                   {"frames", a.motion.frames()},
                                   {"contacts", a.contacts ? a.contacts->contacts.size() : 0}});
    }
    for (const auto &failure : batch.failures)
      report["failures"].push_back(
          {{"id", failure.id}, {"stage", failure.stage}, {"message", failure.message}});
    write_json(args.output / "report.json", report);
    write_json(args.output / "manifest.json", encode(manifest));
    workflows::require(!batch.outputs.empty(), "No usable motions; inspect report.json");
    if (!batch.outputs.empty()) {
      auto database = build_database(batch.outputs);
      write_features_csv(args.output / "features.csv", database);
    }
    if (fixture)
      workflows::require(batch.outputs.size() == 3 && batch.failures.size() == 1,
                         "Per-file failure isolation changed");
    std::cout << batch.outputs.size() << " outputs; " << batch.failures.size()
              << " reported failures\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual() && !batch.outputs.empty()) {
      Viewer v;
      for (const auto &a : batch.outputs)
        v.add_motion(a.motion, a.id);
      workflows::style(v);
      v.look_at({2.8f, 2.0f, 4.0f}, {0, .9f, .5f});
      workflows::show(v, args, .8);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
