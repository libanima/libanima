// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <fstream>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "Expected rejection");
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 1;
    std::filesystem::path root = argv[1];
    std::filesystem::create_directories(root / "nested");
    for (const auto &name : {"walk.BVH", "run.glb", "ignore.txt", "nested/turn.fbx"})
      std::ofstream(root / name) << "fixture";
    auto scan = scan_animation_assets(root);
    check(scan.complete && scan.entries.size() == 3,
          "Supported inventory with case-insensitive extensions");
    check(filter_assets(scan, "WALK").size() == 1, "Case-insensitive search");
    check(filter_assets(scan, "nested/turn").size() == 1, "Relative path substring");
    AssetScanOptions o;
    o.recursive = false;
    check(scan_animation_assets(root, o).entries.size() == 2, "Nonrecursive scan");
    o.recursive = true;
    o.max_files = 1;
    auto limited = scan_animation_assets(root, o);
    check(!limited.complete && limited.entries.size() == 1 && !limited.warnings.empty(),
          "File limit explicit");
    o.max_files = 10;
    o.max_depth = 0;
    check(!scan_animation_assets(root, o).complete, "Depth limit explicit");
    rejects([&] { scan_animation_assets(root / "missing"); });
    auto c = examples::box({1, 1, 1});
    auto report = inspect_meshes(c, rest_pose(c.skeleton));
    check(report.size() == 1 && report[0].vertices > 0 && report[0].triangles == 12,
          "Mesh inventory");
    check(report[0].topology.closed_oriented(), "Box topology");
    auto open = c;
    open.meshes[0].triangles.conservativeResize(11, 3);
    auto open_report = inspect_meshes(open, rest_pose(open.skeleton));
    check(open_report[0].topology.boundary_edges > 0,
          "Open boundaries reported without classifying invalid");
    std::filesystem::remove(root / "walk.BVH");
    std::filesystem::remove(root / "run.glb");
    std::filesystem::remove(root / "ignore.txt");
    std::filesystem::remove(root / "nested/turn.fbx");
    std::filesystem::remove(root / "nested");
    std::filesystem::remove(root);
    std::cout << checks << " asset browser checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
