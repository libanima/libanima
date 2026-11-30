// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <anima/motion_input_io.h>
#include <anima/workflow.h>
#include <iostream>
using namespace anima;
namespace {
void check(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool b = false;
  try {
    f();
  } catch (const std::exception &) {
    b = true;
  }
  check(b, "Expected rejection");
}
} // namespace
int main(int argc, char **argv) {
  try {
    const std::filesystem::path dir = argv[1];
    std::filesystem::create_directories(dir);
    std::vector<Joint> j(1);
    j[0].name = "root";
    auto rig = std::make_shared<const Skeleton>(j);
    Json base = {{"format", "libanima.motion-input"},
                 {"version", 1},
                 {"kind", "rotations"},
                 {"skeleton", encode(*rig)},
                 {"joints", {"root"}},
                 {"start", 0},
                 {"interval", .1},
                 {"unit_scale", 1},
                 {"basis", {1, 0, 0, 0, 1, 0, 0, 0, 1}},
                 {"quaternion_order", "wxyz"},
                 {"rotation_space", "local"},
                 {"rotations", {{"path", "q.npy"}}}};
    write_npy(dir / "q.npy", numeric_array<double>({1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, {3, 4}));
    CsvTable scale_table;
    scale_table.columns = {"sx", "sy", "sz"};
    scale_table.values = Matrix<double>::Ones(3, 3);
    scale_table.values(1, 1) = 1.5;
    write_csv(dir / "scales.csv", scale_table);
    base["local_scales"] = {{"path", "scales.csv"}, {"columns", {"sx", "sy", "sz"}}};
    write_json(dir / "rotation.json", base);
    auto pos = base;
    for (auto key : {"rotations", "local_scales", "quaternion_order", "rotation_space"})
      pos.erase(key);
    pos["kind"] = "positions";
    pos["positions"] = {{"path", "p.npy"}};
    write_npy(dir / "p.npy", numeric_array<double>({1, 0, 0, 2, 0, 0, 3, 0, 0}, {3, 3}));
    write_json(dir / "position.json", pos);
    WorkflowRecipe recipe{{{"input", "load_rotation_tracks", {}, {{"path", "rotation.json"}}},
                           {"fit", "fit_position_tracks", {}, {{"path", "position.json"}}},
                           {"initial_fit",
                            "fit_position_tracks_from_motion",
                            {"input"},
                            {{"path", "position.json"}}}},
                          {{"input", "result.anima"}, {"fit", "fit.anima"}}};
    Workflow workflow(decode_workflow(encode(recipe)), builtin_workflow_operations(), dir);
    const auto result = export_workflow(workflow, dir);
    check(std::get<ImportedAsset>(*result.outputs.at("input")).motion.motion.frames() == 3,
          "Rotation workflow");
    check(std::get<ImportedAsset>(*result.outputs.at("fit"))
                  .motion.motion.frame(1)[0]
                  .translation.x() > 1.99,
          "Position workflow");
    const auto continued = workflow.evaluate({"initial_fit"});
    check(continued.stages.back().diagnostics.at("used_observations") == 3,
          "Initial fit diagnostics");
    auto invalid = recipe;
    invalid.nodes[1].parameters["max_iterations"] = 1.5;
    rejects([&] { Workflow w(invalid); });
    invalid = recipe;
    invalid.nodes[1].parameters["rotations"] = Json::array();
    rejects([&] { Workflow w(invalid); });
    // A measurement export could otherwise overwrite a JSON description or CSV.
    invalid = recipe;
    invalid.nodes.push_back({"metrics", "evaluate", {"input"}});
    invalid.exports = {{"metrics", "rotation.json"}};
    rejects([&] {
      Workflow w(invalid, builtin_workflow_operations(), dir);
      export_workflow(w, dir);
    });
    check(read_json(dir / "rotation.json") == base, "Input metadata remains intact");
    invalid.exports = {{"metrics", "scales.csv"}};
    rejects([&] {
      Workflow w(invalid, builtin_workflow_operations(), dir);
      export_workflow(w, dir);
    });
    check(read_csv(dir / "scales.csv").values == scale_table.values,
          "Input scale array remains intact");
    ImportedAsset a;
    a.motion.motion.skeleton = rig;
    a.motion.motion.interval = .1;
    a.motion.motion.local.resize(3);
    a.character.skeleton = rig;
    for (int m = 0; m < 2; ++m) {
      SkinnedMesh mesh;
      mesh.name = m ? "upper" : "lower";
      mesh.mesh_node = 0;
      mesh.positions.resize(3, 3);
      mesh.positions << 0, m * 2, 0, 1, m * 2, 0, 0, m * 2, 1;
      mesh.triangles.resize(1, 3);
      mesh.triangles << 0, 1, 2;
      a.character.meshes.push_back(mesh);
    }
    ContactSchedule s;
    s.skeleton = rig;
    s.start = 0;
    s.end = .2;
    Attachment attachment;
    attachment.begin = 0;
    attachment.end = .2;
    attachment.local_target = capture_target(rest_pose(rig), 0);
    s.attachments.push_back(attachment);
    write_json(dir / "schedule.json", encode(s));
    Json settings = {{"pairs", Json::array({{{"first", {"upper"}}, {"second", {"lower"}}}})},
                     {"rotations", Json::array()},
                     {"translations", {"root"}}};
    WorkflowRecipe geometry{
        {{"input", "input_motion"},
         {"contacts", "load_schedule", {}, {{"path", "schedule.json"}}},
         {"geometry", "refine_geometry_contacts", {"input", "contacts"}, settings}},
        {}};
    Workflow g(geometry, builtin_workflow_operations(), dir);
    g.bind_motion("input", a);
    auto r = g.evaluate({"geometry"});
    const auto &d = r.stages.back().diagnostics;
    check(d.at("collision_free") == true && d.at("constraints_satisfied") == true,
          "Separated surfaces preserve contacts");
    settings["derivative_limits"] = Json::array({
        {{"joint", "root"}, {"space", "world_position"}, {"order", 1}, {"maximum", .1}},
        {{"joint", "root"}, {"space", "local_rotation"}, {"order", 2}, {"maximum", 1.}}});
    geometry.nodes.back().parameters = settings;
    write_json(dir / "geometry-workflow.json", encode(geometry));
    Workflow restored(decode_workflow(read_json(dir / "geometry-workflow.json")),
                      builtin_workflow_operations(), dir);
    restored.bind_motion("input", a);
    auto bounded = restored.evaluate({"geometry"});
    auto diagnostics = bounded.stages.back().diagnostics;
    check(diagnostics.at("derivative_limits_satisfied") == true &&
              diagnostics.at("derivative_reports").size() == 2,
          "Serialized derivative bounds lost");
    a.motion.motion.frame(1)[0].translation.x() = .1;
    a.motion.motion.frame(2)[0].translation.x() = .2;
    restored.bind_motion("input", a);
    bounded = restored.evaluate({"geometry"});
    diagnostics = bounded.stages.back().diagnostics;
    const auto &violation = diagnostics.at("derivative_reports").at(0);
    check(diagnostics.at("collision_free") == true &&
              diagnostics.at("constraints_satisfied") == false &&
              diagnostics.at("derivative_limits_satisfied") == false &&
              diagnostics.at("status") != int(SolverStatus::Converged) &&
              violation.at("joint") == "root" && violation.at("space") == "world_position" &&
              violation.at("peak").get<double>() >= 1. - 1e-5 &&
              violation.at("excess").get<double>() >= .9 - 1e-5 &&
              std::abs(violation.at("time").get<double>() -
                       .1 * violation.at("frame").get<int>()) < 1e-10,
          "Serialized workflow hid infeasible limits or lost diagnostic identity");
    write_json(dir / "geometry-diagnostics.json", diagnostics);
    check(read_json(dir / "geometry-diagnostics.json") == diagnostics,
          "Derivative diagnostics do not serialize");
    for (const auto &invalid_limit : std::vector<Json>{
             {{"joint", "root"}, {"maximum", -1}},
             {{"joint", "root"}, {"maximum", 1}, {"order", 3}},
             {{"joint", "root"}, {"maximum", 1}, {"space", "global"}},
             {{"joint", "root"}},
             {{"joint", "root"}, {"maximum", 1}, {"tolerance", -1}}}) {
      auto invalid_settings = settings;
      invalid_settings["derivative_limits"] = Json::array({invalid_limit});
      rejects([&] { restored.set_parameters("geometry", invalid_settings); });
    }
    auto unknown = settings;
    unknown["derivative_limits"][0]["joint"] = "absent";
    restored.set_parameters("geometry", unknown);
    rejects([&] { restored.evaluate({"geometry"}); });
    check(restored.dirty("geometry"), "Invalid derivative joint cached a result");
    auto bad = settings;
    bad["pairs"][0]["first"] = {"absent"};
    g.set_parameters("geometry", bad);
    rejects([&] { g.evaluate({"geometry"}); });
    check(g.dirty("geometry"), "Failed geometry does not cache success");
    bad = settings;
    bad["max_queries"] = 0;
    rejects([&] { g.set_parameters("geometry", bad); });
    std::cout
        << "Rotation, fitting, geometry, configuration, and source protection checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
