// SPDX-License-Identifier: MPL-2.0
#include "external_motion_scene.h"
#include "rigged_capsules.h"
#include "workflow_common.h"
#include <anima/gltf.h>
#include <anima/motion_input_io.h>
#include <anima/workflow.h>
using namespace anima;
namespace {
ContactSchedule planted(const SampledMotion &motion) {
  ContactSchedule s;
  s.skeleton = motion.skeleton;
  s.start = motion.start;
  s.end = motion.end();
  auto p = sample(motion, motion.start);
  for (const char *name : {"LeftAnkle", "RightAnkle"}) {
    Attachment a;
    a.begin = s.start;
    a.end = s.end;
    a.local_target = capture_target(p, p.skeleton->find_joint(name));
    s.attachments.push_back(a);
  }
  return s;
}
} // namespace
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    const bool fixture = args.source.empty();
    auto original = examples::external_motion::reach();
    if (fixture) {
      examples::external_motion::input_files(original, args.output);
      args.source = std::filesystem::absolute(args.output / "rotations.json");
    }
    auto kind = read_json(args.source).at("kind").get<std::string>();
    WorkflowNode source{"source",
                        kind == "rotations" ? "load_rotation_tracks" : "fit_position_tracks",
                        {},
                        {{"path", std::filesystem::absolute(args.source).string()}}};
    if (kind != "rotations" && kind != "positions")
      throw std::invalid_argument("Select a rotation or position description");
    Workflow source_workflow({{source}, {}});
    auto source_run = source_workflow.evaluate({"source"});
    auto input = std::get<ImportedAsset>(*source_run.outputs.at("source"));
    // This shipped fixture uses named humanoid joints. Other rigs supply their own
    // target, mapping, schedule, and pair selections through a saved workflow.
    for (auto name :
         {"LeftShoulder", "LeftElbow", "LeftWrist", "Chest", "Spine", "LeftAnkle", "RightAnkle"})
      workflows::require(
          input.motion.motion.skeleton->find_joint(name) >= 0,
          "Fixture needs named humanoid joints; use your own workflow selections for another rig");
#ifdef ANIMA_WORKFLOW_VIEWER
    Viewer viewer;
#endif
    Json outcomes = Json::array();
    for (int variant = 0; variant < 2; ++variant) {
      const std::string name = variant == 0 ? "slender" : "broad";
      auto dir = args.output / name;
      std::filesystem::create_directories(dir);
      const double scale = variant == 0 ? .92 : 1.12;
      auto joints = input.motion.motion.skeleton->joints();
      for (auto &j : joints)
        j.rest.translation *= scale;
      auto rig = std::make_shared<const Skeleton>(joints);
      auto target = examples::rigged_capsules(rig, 1, 8);
      // Change torso breadth independently of bone lengths and arm radius.
      const auto rest = joint_positions(rest_pose(rig));
      for (auto &mesh : target.meshes) {
        mesh.material.base_color = {.30, .46, .64, 1};
        if (mesh.name == "Chest surface" || mesh.name == "Spine surface") {
          const auto center = rest[mesh.mesh_node];
          for (int k = 0; k < mesh.positions.rows(); ++k) {
            mesh.positions(k, 0) =
                center.x() + (mesh.positions(k, 0) - center.x()) * (variant == 0 ? 2. : 4.);
            mesh.positions(k, 2) =
                center.z() + (mesh.positions(k, 2) - center.z()) * (variant == 0 ? 2. : 4.);
          }
          mesh.normals = vertex_normals(mesh.positions, mesh.triangles);
        }
      }
      save_gltf(dir / "target.glb", target);
      // Importers choose mesh identities; select the loaded surface names by their
      // reviewed rigid skin joint, rather than assuming exporter names survive.
      const auto loaded = load_asset(dir / "target.glb");
      std::vector<std::string> arm_meshes, torso_meshes;
      for (const auto &mesh : loaded.character.meshes) {
        if (mesh.joint_nodes.size() != 1)
          continue;
        const auto &joint_name = loaded.character.skeleton->joints()[mesh.joint_nodes[0]].name;
        if (joint_name == "LeftElbow" || joint_name == "LeftWrist")
          arm_meshes.push_back(mesh.name);
        if (joint_name == "Root" || joint_name == "Spine")
          torso_meshes.push_back(mesh.name);
      }
      const auto map = map_by_name(*input.motion.motion.skeleton, *rig);
      write_json(dir / "map.json", encode(map));
      RetargetOptions ro;
      ro.root_scale = scale;
      const auto transferred = retarget(input.motion.motion, rig, map, ro).motion;
      const auto schedule = planted(transferred);
      write_json(dir / "contacts.json", encode(schedule));
      WorkflowRecipe recipe;
      auto recipe_source = source;
      if (fixture)
        recipe_source.parameters["path"] = "../rotations.json";
      recipe.nodes = {recipe_source,
                      {"target", "load_motion", {}, {{"path", "target.glb"}}},
                      {"transfer",
                       "retarget",
                       {"source", "target"},
                       {{"map", "map.json"}, {"root_scale", scale}}},
                      {"contacts", "load_schedule", {}, {{"path", "contacts.json"}}},
                      {"contact_motion",
                       "refine_contacts",
                       {"transfer", "contacts"},
                       {{"settings", {{"max_iterations", 5}}}}},
                      {"geometry",
                       "refine_geometry_contacts",
                       {"contact_motion", "contacts"},
                       {{"pairs", Json::array({{{"first", arm_meshes}, {"second", torso_meshes}}})},
                        {"rotations", {"LeftShoulder", "LeftElbow"}},
                        {"translations", Json::array()},
                        {"max_queries", 30000},
                        {"safety_margin", .008},
                        {"temporal_iterations", 8},
                        {"max_refinements", 2},
                        {"pin_endpoints", false}}},
                      {"contact_metrics", "evaluate_contacts", {"geometry", "contacts"}},
                      {"change_metrics", "compare", {"transfer", "geometry"}}};
      recipe.exports = {{"transfer", "baseline.anima"},
                        {"geometry", "adapted.anima"},
                        {"contact_metrics", "contact-metrics.json"},
                        {"change_metrics", "change-metrics.json"}};
      write_json(dir / "recipe.json", encode(recipe));
      if (fixture) {
        auto position_recipe = recipe;
        position_recipe.nodes[0] = {"source",
                                    "fit_position_tracks_from_motion",
                                    {"initial"},
                                    {{"path", "../positions.json"},
                                     {"rotations", {"LeftShoulder", "LeftElbow"}},
                                     {"translations", Json::array()},
                                     {"pose_weight", .00001},
                                     {"acceleration_weight", .00001},
                                     {"max_iterations", 80}}};
        position_recipe.nodes.push_back(
            {"initial", "load_motion", {}, {{"path", "../initial.anima"}}});
        write_json(dir / "position-recipe.json", encode(position_recipe));
      }
      Workflow workflow(decode_workflow(read_json(dir / "recipe.json")),
                        builtin_workflow_operations(), dir);
      auto run = export_workflow(workflow, dir / "results");
      write_json(dir / "run.json", encode(run));
      const auto &baseline = std::get<ImportedAsset>(*run.outputs.at("transfer"));
      const auto &adapted = std::get<ImportedAsset>(*run.outputs.at("geometry"));
      for (const auto &stage : run.stages)
        if (stage.node == "geometry") {
          outcomes.push_back({{"target", name}, {"geometry", stage.diagnostics}});
          std::cout << name << ": selected-pair clearance "
                    << stage.diagnostics.at("collision_free") << ", constraints "
                    << stage.diagnostics.at("constraints_satisfied") << '\n';
        }
#ifdef ANIMA_WORKFLOW_VIEWER
      if (args.visual()) {
        auto before = baseline.character;
        for (auto &mesh : before.meshes)
          mesh.material.base_color = {.48, .55, .62, 1};
        viewer.add_character(before, baseline.motion.motion, name + " / transfer");
        viewer.add_character(adapted.character, adapted.motion.motion, name + " / adapted");
      }
#endif
    }
    write_json(args.output / "results.json", outcomes);
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      workflows::style(viewer);
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      viewer.set_root_trails_visible(false);
      viewer.set_camera({{0, .9f, 0}, .35f, .18f, 3.3f});
      examples::external_motion::show(viewer, args, 3);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
