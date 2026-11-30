// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/workflow.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    WorkflowRecipe recipe;
    if (args.source.empty()) {
      MotionAsset asset;
      asset.id = "procedural-humanoid";
      asset.motion = examples::locomotion("humanoid", .45, 2, 30).motion;
      save_motion(args.output / "source.anima", asset);
      recipe.nodes.push_back({"source", "load_motion", {}, {{"path", "source.anima"}}});
    } else {
      recipe.nodes.push_back({"source",
                              "load_motion",
                              {},
                              {{"path", std::filesystem::absolute(args.source).string()},
                               {"unit_scale", args.units},
                               {"up", args.up}}});
    }
    recipe.nodes.push_back({"timed", "retime", {"source"}, {{"speed", 1.25}}});
    recipe.nodes.push_back({"smoothed", "smooth", {"timed"}, {{"radius", 1}}});
    recipe.nodes.push_back(
        {"features", "features", {"smoothed"}, {{"joints", {0}}, {"stride", 2}}});
    recipe.nodes.push_back({"measurements", "evaluate", {"smoothed"}});
    recipe.exports = {{"smoothed", "motion.anima"},
                      {"features", "features.anima"},
                      {"measurements", "measurements.csv"}};
    write_json(args.output / "recipe.json", encode(recipe));
    Workflow workflow(recipe, builtin_workflow_operations(), args.output);
    auto first = export_workflow(workflow, args.output / "first");
    write_json(args.output / "first-run.json", encode(first));
    workflow.set_parameters("timed", {{"speed", .8}});
    workflows::require(!workflow.dirty("source") && workflow.dirty("features"),
                       "Dependency update failed");
    auto updated = export_workflow(workflow, args.output / "updated");
    write_json(args.output / "updated-run.json", encode(updated));
    std::cout << "Saved recipe and two runs; changing speed reused the loaded source.\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(std::get<ImportedAsset>(*first.outputs.at("smoothed")).motion.motion,
                        "Speed 1.25");
      viewer.add_motion(std::get<ImportedAsset>(*updated.outputs.at("smoothed")).motion.motion,
                        "Speed 0.8");
      workflows::style(viewer);
      viewer.set_root_trails_visible(false);
      viewer.set_layout(ViewerLayout::Comparison);
      workflows::show(viewer, args, .5);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
