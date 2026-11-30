// SPDX-License-Identifier: MPL-2.0
#include "file_set.h"
#include <anima/export_group.h>
#include <anima/workflow.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
using namespace anima;
namespace fs = std::filesystem;
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  fs::path dir = fs::current_path();
  std::string command = argv[1];
  const bool nested = command == "interrupt-nested" || command == "obj-nested";
  if (nested) {
    dir /= "subdirectory";
    fs::create_directories(dir);
  }
  if (command == "cache") {
    WorkflowRecipe recipe;
    recipe.nodes = {{"a", "load_motion", {}, {{"path", "external.gltf"}}}};
    Workflow workflow(recipe, builtin_workflow_operations(), dir);
    workflow.track_file_inputs();
    auto read = [](Workflow &w) {
      auto run = w.evaluate({"a"});
      const auto &mesh = std::get<ImportedAsset>(*run.outputs.at("a")).character.meshes.at(0);
      return Json{{"x_sum", mesh.positions.col(0).sum()}, {"cached", run.stages.back().cached}};
    };
    auto setx = [&](float value) {
      std::fstream f(dir / "external.bin", std::ios::binary | std::ios::in | std::ios::out);
      f.exceptions(std::ios::badbit | std::ios::failbit);
      f.seekp(24);
      f.write(reinterpret_cast<const char *>(&value), sizeof(value));
      f.close();
    };
    Json values;
    setx(0);
    values["initial"] = read(workflow);
    setx(.25f);
    values["after_edit"] = read(workflow);
    Workflow fresh(recipe, builtin_workflow_operations(), dir);
    values["fresh"] = read(fresh);
    workflow.watch_files("a", {"external.bin"});
    values["watched"] = read(workflow);
    setx(.75f);
    values["after_watched_edit"] = read(workflow);
    std::cout << values.dump() << std::endl;
    return 0;
  }
  if (command == "interrupt" || command == "interrupt-nested") {
    auto obj = dir / "mesh.obj", mtl = dir / "mesh.mtl";
    auto geometry = [](const char *scale) {
      return std::string("mtllib mesh.mtl\no mesh\nusemtl surface\nv 0 0 0\nv ") + scale +
             " 0 0\nv 0 1 0\nf 1 2 3\n";
    };
    std::ofstream(obj) << geometry("1");
    std::ofstream(mtl) << "newmtl surface\nKd 1 0 0\n";
    detail::StagedOutput next_obj(obj), next_mtl(mtl);
    std::ofstream(next_obj.path()) << geometry("2");
    std::ofstream(next_mtl.path()) << "newmtl surface\nKd 0 1 0\n";
    const fs::path journal = nested ? dir.parent_path() / ".libanima-workflow-lock"
                                    : fs::path(obj.string() + ".libanima-lock");
    detail::publish_files({{next_obj.path(), obj}, {next_mtl.path(), mtl}}, journal, {},
                          [](std::size_t n) {
                            if (n == 1)
                              std::_Exit(77);
                          });
    return 2;
  }
  if (command == "obj" || command == "obj-nested") {
    auto path = dir / "mesh.obj";
    auto sample = [&]() {
      auto asset = load_asset(path);
      auto &mesh = asset.character.meshes.at(0);
      return Json{{"max_x", mesh.positions.col(0).maxCoeff()},
                  {"red", mesh.material.base_color[0]},
                  {"green", mesh.material.base_color[1]}};
    };
    Json out;
    out["ordinary_open"] = sample();
    recover_export_group(path, ExportGroup::ObjSnapshot);
    out["explicit_recovery_and_reopen"] = sample();
    std::cout << out.dump() << std::endl;
    return 0;
  }
  return 3;
}