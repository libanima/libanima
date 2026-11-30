// SPDX-License-Identifier: MPL-2.0
#include "binding_scene.h"
#include "workflow_common.h"
#include <anima/skin_binding.h>
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto source = examples::binding_scene();
    auto target = examples::binding_scene(32, 28, .35);
    target.skeleton = source.skeleton;
    auto bind = rest_pose(source.skeleton);
    auto &mesh = source.meshes[0];
    auto generated = automatic_skin_weights(mesh.positions, mesh.triangles, bind);
    mesh = bind_skin(mesh, bind);

    SkinWeightSmoothingOptions smoothing;
    smoothing.iterations = 12;
    smoothing.locks.vertices.resize(mesh.positions.rows());
    for (Eigen::Index i = 0; i < mesh.positions.rows(); ++i)
      smoothing.locks.vertices[i] = mesh.positions(i, 1) < .1 || mesh.positions(i, 1) > 2.3;
    auto original_weights = mesh.weights;
    mesh.weights = smooth_skin_weights(mesh.positions, mesh.triangles, mesh.weights, smoothing);
    for (Eigen::Index i = 0; i < mesh.positions.rows(); ++i)
      if (smoothing.locks.vertices[i])
        workflows::require(mesh.weights.row(i) == original_weights.row(i),
                           "Locked weights changed");

    // These meshes share bind coordinates and rig; unrelated rigs require an
    // explicit palette-column map and source_to_target alignment.
    SkinWeightTransferOptions transfer;
    transfer.maximum_distance = .12;
    auto copied = transfer_skin_weights(mesh.positions, mesh.triangles, mesh.weights,
                                        target.meshes[0].positions, transfer);
    auto &destination = target.meshes[0];
    destination.joint_nodes = mesh.joint_nodes;
    destination.inverse_bind = mesh.inverse_bind;
    destination.weights = copied.weights;
    validate(source);
    validate(target);
    auto motion = examples::binding_motion(source.skeleton);
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      auto pose = sample(motion, motion.start + f * motion.interval);
      workflows::require(deform_mesh(mesh, pose).positions.allFinite(),
                         "Invalid source deformation");
      workflows::require(deform_mesh(destination, pose).positions.allFinite(),
                         "Invalid target deformation");
    }
    std::filesystem::create_directories(args.output);
    std::ofstream out(args.output / "weights.csv");
    out << "vertex";
    for (int joint : destination.joint_nodes)
      out << ',' << source.skeleton->joints()[joint].name;
    out << '\n';
    for (Eigen::Index i = 0; i < destination.weights.rows(); ++i) {
      out << i;
      for (Eigen::Index j = 0; j < destination.weights.cols(); ++j)
        out << ',' << destination.weights(i, j);
      out << '\n';
    }
    if (!out)
      throw std::runtime_error("Cannot write weights.csv");
    std::cout << "Generated " << generated.weights.rows() << " weight rows on "
              << generated.connected_components << " component(s); transferred to "
              << copied.weights.rows() << " vertices; maximum surface distance "
              << copied.distances.maxCoeff() << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      source.meshes[0].material.base_color = {.48, .55, .62, 1};
      v.add_character(source, motion, "Generated and smoothed weights");
      v.add_character(target, motion, "Transferred weights");
      v.set_mesh_visible(true);
      v.set_skeleton_visible(false);
      workflows::style(v);
      v.set_root_trails_visible(false);
      workflows::show(v, args, 6);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
