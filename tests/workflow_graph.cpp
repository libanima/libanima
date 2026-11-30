// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <anima/io.h>
#include <anima/workflow.h>
#include <fstream>
#include <iostream>
using namespace anima;
void require(bool v, const char *m) {
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool yes = false;
  try {
    f();
  } catch (const std::exception &) {
    yes = true;
  }
  require(yes, "Expected rejection");
}
ImportedAsset fixture() {
  Joint root, tip;
  root.name = "root";
  tip.name = "tip";
  tip.parent = 0;
  tip.rest.translation = {1, 0, 0};
  ImportedAsset a;
  a.motion.id = "test";
  a.motion.motion.skeleton = std::make_shared<Skeleton>(std::vector<Joint>{root, tip});
  a.motion.motion.interval = .1;
  for (int f = 0; f < 6; ++f) {
    auto p = rest_pose(a.motion.motion.skeleton);
    p.local[0].rotation = rotation_exp<double>({0, 0, .1 * f});
    a.motion.motion.local.insert(a.motion.motion.local.end(), p.local.begin(), p.local.end());
  }
  a.motion.motion.events = {{"end", 0, a.motion.motion.end()}};
  return a;
}
int main(int argc, char **argv) {
  try {
    const std::filesystem::path dir = argv[1];
    std::filesystem::create_directories(dir);
    auto a = fixture();
    {
      auto input = a;
      update_selected_clip(input.character, 0, input.motion.motion);
      ContactTrack track;
      track.skeleton = input.motion.motion.skeleton;
      track.end = input.motion.motion.end();
      track.contacts.push_back({1, .11, .12, Vec3<double>::UnitY(), {}});
      input.motion.contacts = track;
      WorkflowRecipe stages{{{"input", "input_motion"},
                             {"observed", "detect_contacts", {"input"}, {{"joints", {"tip"}}}},
                             {"attached", "attach_contacts", {"input", "observed"}}},
                            {}};
      Workflow workflow(stages, builtin_workflow_operations(), dir);
      workflow.bind_motion("input", input);
      auto outputs = workflow.evaluate({"input", "attached"}).outputs;
      for (const auto &name : {"input", "attached"}) {
        const auto &value = std::get<ImportedAsset>(*outputs.at(name));
        require(value.motion.contacts && Json::parse(value.character.clip_contact_annotations.at(
                                             0)) == encode(*value.motion.contacts),
                "Workflow returned stale character annotations");
      }
    }
    if (argc > 2) {
      auto binary_registry = builtin_workflow_operations();
      register_motion_plugin(binary_registry, MotionPlugin(argv[2]));
      WorkflowRecipe test{{{"input", "input_motion", {}, Json::object()},
                           {"plugin", "offset", {"input"}, Json::object()}},
                          {}};
      Workflow recipe(test, binary_registry);
      recipe.bind_motion("input", a);
      auto output = recipe.evaluate({"plugin"}).outputs.at("plugin");
      const auto &processed = std::get<ImportedAsset>(*output);
      require(processed.motion.id == a.motion.id &&
                  processed.motion.motion.frame(0)[0].translation.x() == .25 &&
                  processed.character.clips.size() == 1 &&
                  a.motion.motion.frame(0)[0].translation.x() == 0,
              "Registered binary method processes a workflow branch");
      recipe.set_parameters("plugin", {{"reject", true}});
      rejects([&] { recipe.evaluate({"plugin"}); });
    }
    {
      const auto dest = dir / "interleaved";
      std::filesystem::create_directories(dest);
      const auto primary = dest / "motion.bvh";
      const auto side = std::filesystem::path(primary.string() + ".anima");
      std::filesystem::remove(side); // Test-owned output from a preceding run.
      save_bvh_exchange(primary, a.motion);
      auto read = [](const auto &p) {
        std::ifstream file(p, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
      };
      const auto original = read(primary);
      auto registry = builtin_workflow_operations();
      registry.add("interleaved", {"interleaved writer",
                                   {WorkflowKind::Motion},
                                   WorkflowKind::Motion,
                                   [](const Json &) {},
                                   [&](const auto &, const auto &,
                                       const WorkflowInputs &inputs) -> WorkflowResult {
                                     std::ofstream(side) << "independent file";
                                     return {*inputs[0], Json::object()};
                                   }});
      WorkflowRecipe r{{{"in", "input_motion"}, {"edit", "interleaved", {"in"}}},
                       {{"edit", "interleaved/motion.bvh"}}};
      Workflow wf(r, registry);
      wf.bind_motion("in", a);
      rejects([&] { export_workflow(wf, dir); });
      require(read(primary) == original && read(side) == "independent file",
              "Workflow preserved both live BVH paths after an interleaved replacement");
    }
    auto endpoint = a.motion.motion; endpoint.interval = 1./30; endpoint.events[0].end = endpoint.end();
    auto retimed = retime(endpoint, 1.25); auto keyed = to_clip(retimed); validate(keyed);
    require(keyed.events[0].end <= keyed.end, "Retimed endpoint roundoff");
    auto bound = a;
    update_selected_clip(bound.character, 0, bound.motion.motion);
    bound.motion.motion.local.at(2).translation.z() += .35;
    bound.motion.motion.events[0].name = "edited event";
    auto projected = character_for_export(bound.character, bound.motion, 0, true, false);
    auto reopened = resample(projected.clips.at(0), 1 / bound.motion.motion.interval);
    require(
        reopened.events[0].name == "edited event" &&
            std::abs(reopened.local.at(2).translation.z() -
                     bound.motion.motion.local.at(2).translation.z()) < 1e-12,
        "A caller's sampled pose and event edits survive export alongside older keyed channels");
    save_motion(dir / "input.anima", a.motion);
    WorkflowRecipe r{
        {{"input", "input_motion", {}, {}},
         {"speed", "retime", {"input"}, {{"speed", 2}}},
         {"features", "features", {"speed"}, {{"joints", {"tip"}}}},
         {"independent", "evaluate", {"input"}, {}},
         {"metrics", "evaluate", {"speed"}, {}}},
        {{"speed", "speed.anima"}, {"features", "features.anima"}, {"metrics", "metrics.json"}}};
    // Braced empty Json is null; use the default object for parameterless nodes.
    for (auto &n : r.nodes)
      if (n.parameters.is_null())
        n.parameters = Json::object();
    require(encode(decode_workflow(encode(r))) == encode(r), "Recipe round trip");
    Workflow w(r);
    rejects([&] { w.evaluate({"speed"}); });
    w.bind_motion("input", a);
    auto duration = [](const WorkflowValue &v) {
      return Eigen::VectorXd::Constant(1, std::get<ImportedAsset>(v).motion.motion.duration())
          .eval();
    };
    const auto jac = w.parameter_jacobian("speed", {{"speed", "/speed", 1e-4}}, duration);
    const double expected = -a.motion.motion.duration() / 4.;
    require(std::abs(jac.jacobian(0, 0) - expected) < 1e-8,
            "Numerical workflow parameter derivative");
    require(w.dirty("speed"), "Independent derivative evaluation does not change the caller cache");
    auto derivative_registry = builtin_workflow_operations();
    derivative_registry.set_pushforward(
        "retime",
        [](const Json &p, const WorkflowInputs &inputs, const WorkflowValue &,
           const std::vector<Eigen::VectorXd> &derivatives, const WorkflowDirections &seed) {
          const double speed = p.at("speed"),
                       length = std::get<ImportedAsset>(*inputs.front()).motion.motion.duration();
          const double dx = derivatives.front().size() ? derivatives.front()[0] : 0;
          const double ds = seed.count("/speed") ? seed.at("/speed") : 0;
          return Eigen::VectorXd::Constant(1, dx / speed - length * ds / (speed * speed)).eval();
        });
    Workflow differentiated(r, derivative_registry);
    differentiated.bind_motion("input", a);
    const auto exact = differentiated.pushforward("speed", {{"speed", {{"/speed", 1.}}}},
                                                  {{"input", Eigen::VectorXd::Constant(1, 3.)}});
    require(exact.size() == 1 && std::abs(exact[0] - (1.5 + expected)) < 1e-12,
            "Chain rule combines input and parameter tangents");
    rejects([&] { w.pushforward("speed", {{"speed", {{"/speed", 1.}}}}); });
    auto first = w.evaluate({"speed", "features", "independent", "metrics"});
    require(first.stages.size() == 5, "Shared dependency evaluated once");
    auto old = first.outputs.at("speed");
    require(std::get<ImportedAsset>(*old).motion.motion.interval == .05, "Retiming");
    w.set_parameters("speed", {{"speed", 2}});
    require(!w.dirty("speed"), "Identical update should retain cache");
    w.set_parameters("speed", {{"speed", .5}});
    require(w.dirty("speed") && w.dirty("features") && w.dirty("metrics") && !w.dirty("input") &&
                !w.dirty("independent"),
            "Transitive branch invalidation");
    require(std::get<ImportedAsset>(*old).motion.motion.interval == .05,
            "Retained snapshot changed");
    auto changed = w.evaluate({"features"});
    require(changed.stages.size() == 3 && changed.stages.front().cached,
            "Only requested branch recomputed");
    rejects([&] { w.set_parameters("speed", {{"speed", 0}}); });
    require(!w.dirty("speed"), "Invalid update changed cache");
    rejects([&] { w.update({"speed", "retime", {"speed"}, {{"speed", 1}}}); });
    rejects([&] { w.update({"speed", "retime", {"features"}, {{"speed", 1}}}); });
    rejects([&] { w.update({"speed", "retime", {"missing"}, {{"speed", 1}}}); });
    w.invalidate("input");
    require(w.dirty("independent"), "Source invalidation");
    auto report = export_workflow(w, dir / "exports");
    require(report.outputs.size() == 3, "Exports");
    auto saved = load_motion<>(dir / "exports/speed.anima");
    require(saved.motion.interval == .2, "Saved result");
    auto watched_path = dir / "watched.anima";
    auto watched_asset = saved;
    save_motion(watched_path, watched_asset);
    Workflow watched({{{"read", "load_motion", {}, {{"path", "watched.anima"}}}}, {}},
                     builtin_workflow_operations(), dir);
    watched.track_file_inputs();
    watched.evaluate({"read"});
    require(watched.evaluate({"read"}).stages.back().cached,
            "Unchanged file dependency missed cache");
    const auto stamp = std::filesystem::last_write_time(watched_path);
    watched_asset.motion.frame(0)[0].translation.x() += 1;
    save_motion(watched_path, watched_asset);
    std::filesystem::last_write_time(watched_path, stamp);
    auto refreshed = watched.evaluate({"read"});
    const auto &fresh = std::get<ImportedAsset>(*refreshed.outputs.at("read")).motion.motion;
    require(!refreshed.stages.back().cached && fresh.frame(0)[0].translation.x() ==
                                                   watched_asset.motion.frame(0)[0].translation.x(),
            "Changed file with preserved timestamp reused cached motion");
#ifdef ANIMA_WORKFLOW_FBX
    auto fbx_recipe = r;
    fbx_recipe.exports = {{"speed", "speed.fbx"}};
    Workflow fbx_workflow(fbx_recipe);
    fbx_workflow.bind_motion("input", a);
    const auto fbx_report = export_workflow(fbx_workflow, dir / "fbx");
    const auto fbx_asset = load_asset(dir / "fbx/speed.fbx");
    require(fbx_asset.character.clips.size() == 1 && !fbx_report.exports.empty(),
            "Workflow FBX export missing");
    require(std::abs(fbx_asset.motion.motion.duration() - .25) < 1e-8,
            "Workflow FBX retimed duration changed");
#endif
    auto database = read_bundle(dir / "exports/features.anima");
    require(database.arrays.count("raw") && database.metadata.contains("normalization"),
            "Feature metadata");
    auto bad = r;
    bad.nodes[0].operation = "missing";
    rejects([&] { Workflow t(bad); });
    bad = r;
    bad.nodes.push_back(bad.nodes[0]);
    rejects([&] { Workflow t(bad); });
    auto json = encode(r);
    json["version"] = 2;
    rejects([&] { decode_workflow(json); });
    json = encode(r);
    json["unused"] = true;
    rejects([&] { decode_workflow(json); });
    auto registry = builtin_workflow_operations();
    bool fail = false;
    int calls = 0;
    registry.add("custom",
                 {"Custom motion stage",
                  {WorkflowKind::Motion},
                  WorkflowKind::Motion,
                  [](const Json &) {},
                  [&](const auto &, const auto &, const WorkflowInputs &i) -> WorkflowResult {
                    ++calls;
                    if (fail)
                      throw std::runtime_error("planned failure");
                    return {*i[0], {{"calls", calls}}};
                  }});
    WorkflowRecipe cr{{{"input", "input_motion"}, {"custom", "custom", {"input"}}}, {}};
    Workflow custom(cr, registry);
    custom.bind_motion("input", a);
    custom.evaluate({"custom"});
    custom.evaluate({"custom"});
    require(calls == 1, "Custom callback cache");
    fail = true;
    custom.invalidate("custom");
    rejects([&] { custom.evaluate({"custom"}); });
    require(custom.dirty("custom"), "Failure retained stale output");
    fail = false;
    custom.evaluate({"custom"});
    require(calls == 3, "Recovery after failed callback");
    // File input is relative to the recipe, and export cannot overwrite it.
    auto disk = r;
    disk.nodes[0] = {"input", "load_motion", {}, {{"path", "input.anima"}}};
    const int decoded = static_cast<int>(a.motion.motion.local.size());
    disk.nodes[0].parameters["max_decoded_transforms"] = decoded;
    Workflow bounded(disk, builtin_workflow_operations(), dir);
    bounded.evaluate({"input"});
    bounded.set_parameters("input",
                           {{"path", "input.anima"}, {"max_decoded_transforms", decoded - 1}});
    rejects([&] { bounded.evaluate({"input"}); });
    rejects([&] {
      bounded.set_parameters("input", {{"path", "input.anima"}, {"max_decoded_transforms", -1}});
    });
    disk.exports = {{"speed", "input.anima"}};
    Workflow dw(disk, builtin_workflow_operations(), dir);
    rejects([&] { export_workflow(dw, dir); });
    disk.exports = {{"speed", "unsupported.txt"}};
    Workflow invalid_export(disk, builtin_workflow_operations(), dir);
    rejects([&] { export_workflow(invalid_export, dir); });
    require(!std::filesystem::exists(dir / "unsupported.txt"), "Invalid export created file");
    // An authored schedule is independent of a retiming edit; derived observations are not.
    ContactSchedule schedule;
    schedule.skeleton = a.motion.motion.skeleton;
    schedule.start = 0;
    schedule.end = 2;
    write_json(dir / "schedule.json", encode(schedule));
    WorkflowRecipe tr{{{"input", "input_motion"},
                       {"speed", "retime", {"input"}, {{"speed", 1}}},
                       {"authored", "load_schedule", {}, {{"path", "schedule.json"}}},
                       {"observed", "detect_contacts", {"speed"}, {{"joints", {"tip"}}}},
                       {"refined",
                        "refine_contacts",
                        {"speed", "authored"},
                        {{"settings", {{"max_iterations", 2}}}}}},
                      {}};
    Workflow temporal(tr, builtin_workflow_operations(), dir);
    temporal.bind_motion("input", a);
    temporal.evaluate({"refined", "observed"});
    temporal.set_parameters("speed", {{"speed", 2}});
    require(!temporal.dirty("authored") && temporal.dirty("observed") && temporal.dirty("refined"),
            "Authored/derived dependency separation");
    temporal.evaluate({"refined"});
    // Generate a portable recipe for the command-line integration test.
    disk.exports = r.exports;
    write_json(dir / "recipe.json", encode(disk));
    std::cout << "Workflow graph, invalidation, failures, and exports passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
