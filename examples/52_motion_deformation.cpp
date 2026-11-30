// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto source = examples::locomotion("humanoid", .22, 6, 30).motion;
    int wrist = source.skeleton->find_joint("RightWrist");
    int shoulder = source.skeleton->find_joint("RightShoulder");
    std::vector<MotionDeformationKey> keys;
    for (int k = 0; k < 2; ++k) {
      double time = k ? 4. : 2.;
      auto pose = sample(source, time);
      auto limb = setup_limb(pose, wrist);
      IKTarget target;
      target.joint = wrist;
      target.position = joint_positions(pose)[shoulder] +
                        Eigen::Vector3d(k ? -.38 : -.30, k ? -.06 : -.20, k ? .18 : .30);
      auto result = solve_ik(pose, {target}, two_bone_options(limb));
      workflows::require(result.status == SolverStatus::Converged, "Edited wrist key unreachable");
      keys.push_back({time, result.pose});
    }
    auto edited = deform_motion(source, keys);
    double error = 0;
    for (const auto &key : keys)
      error = std::max(error, (joint_positions(sample(edited, key.time))[wrist] -
                               joint_positions(key.pose)[wrist])
                                  .norm());
    workflows::require(error < 1e-8, "Deformation missed the edited wrist");
    std::filesystem::create_directories(args.output);
    std::ofstream events(args.output / "events.csv");
    events << "name,begin,end\n";
    for (const auto &event : source.events)
      events << event.name << ',' << event.begin << ',' << event.end << '\n';
    auto source_bvh = source, edited_bvh = edited;
    source_bvh.events.clear();
    edited_bvh.events.clear(); // BVH has no event channel.
    save_bvh(args.output / "source.bvh", source_bvh);
    save_bvh(args.output / "deformed.bvh", edited_bvh);
    std::cout << "Two edited poses; wrist key error " << error
              << " m; original endpoints retained\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(source, "Source motion");
      v.add_motion(edited, "Two edited poses");
      workflows::style(v);
      v.set_color(0, {.48f, .55f, .62f});
      v.set_color(1, {.30f, .46f, .64f});
      v.set_overlay(false);
      v.set_root_trails_visible(false);
      v.look_at({2.5f, 1.6f, 3.4f}, {0, .95f, .55f});
      workflows::show(v, args, 2.0);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
