// SPDX-License-Identifier: MPL-2.0
#include "binding_scene.h"
#include "workflow_common.h"
#include <anima/skin_binding.h>
#include <anima/usd.h>
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto source = examples::binding_scene();
    auto &mesh = source.meshes[0];
    mesh = bind_skin(mesh, rest_pose(source.skeleton));
    MorphTargetT<double> shape;
    shape.positions = Matrix<double>::Zero(mesh.positions.rows(), 3);
    for (Eigen::Index i = 0; i < mesh.positions.rows(); ++i) {
      const double u = std::sin(std::acos(-1.) * mesh.positions(i, 1) / 2.4);
      shape.positions(i, 0) = .35 * u * mesh.positions(i, 0);
      shape.positions(i, 2) = .35 * u * mesh.positions(i, 2);
    }
    mesh.morph_targets.push_back(shape);
    mesh.morph_defaults = {0};
    auto motion = examples::binding_motion(source.skeleton);
    motion.name = "Twist, bend, and combined deformation";
    motion.events = {{"twist", 0, 4}, {"bend", 4, 8}, {"combined", 8, 12}};
    auto &weights = motion.morph_weights[mesh.mesh_node];
    weights.resize(motion.frames(), 1);
    for (std::size_t f = 0; f < motion.frames(); ++f)
      weights(f, 0) = .5 - .5 * std::cos(2 * std::acos(-1.) * f * motion.interval / 4);
    source.clips = {to_clip(motion)};
    std::filesystem::create_directories(args.output);
    UsdWriteOptions writing;
    writing.fps = 15;
    writing.meters_per_unit = .01;
    writing.up_axis = "Z";
    const auto written = save_usd(args.output / "character.usdc", source, writing);
    save_usd(args.output / "character.usda", source, writing);
    UsdOptions reading;
    reading.fps = 15;
    UsdReadReport report;
    const auto restored = load_usd(args.output / "character.usdc", reading, &report);
    workflows::require(restored.meshes.size() == 1 && restored.clips.size() == 1,
                       "USD mesh/clip count changed");
    const auto &copy = restored.meshes.front();
    workflows::require(mesh.triangles.rows() == copy.triangles.rows(), "Triangle count changed");
    double maximum_error = 0;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const double t = motion.start + f * motion.interval;
      const auto a = deform_mesh(mesh, sample(motion, t));
      const auto b = deform_mesh(copy, sample(restored.clips[0], t));
      // USD corner expansion can change vertex indices; compare corresponding faces.
      for (Eigen::Index face = 0; face < mesh.triangles.rows(); ++face)
        for (int corner = 0; corner < 3; ++corner)
          maximum_error = std::max(maximum_error, (a.positions.row(mesh.triangles(face, corner)) -
                                                   b.positions.row(copy.triangles(face, corner)))
                                                      .norm());
    }
    workflows::require(maximum_error < 1e-5, "USD sampled surface preservation failed");
    std::cout << motion.frames() << " poses, " << motion.duration()
              << " seconds; maximum sampled surface error " << maximum_error << " m\n";
    std::cout << "Source convention: " << report.up_axis << " up, " << report.meters_per_unit
              << " metres per unit; imported as Y-up metres\n";
    for (const auto &warning : written.warnings)
      std::cout << warning << '\n';
    for (const auto &warning : report.warnings)
      std::cout << warning << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_character(source, motion, "Source");
      viewer.add_character(restored, 0, 15, "USD import");
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      workflows::style(viewer);
      viewer.set_root_trails_visible(false);
      workflows::show(viewer, args, 6);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
