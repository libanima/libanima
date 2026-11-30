// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    auto fixture = examples::locomotion("humanoid", 0, 1, 30);
    auto initial = sample(fixture.motion, .3);
    int hand = initial.skeleton->find_joint("LeftWrist");
    Vec3<double> normal = Vec3<double>::UnitY();
    double height = joint_positions(initial)[hand].y() + .08;
    IKTerm term;
    term.name = "Hand height";
    term.unit = "m";
    term.rows = 1;
    term.evaluate = [hand, normal, height](const Pose &p, const std::vector<int> &active) {
      IKTermEvaluation e;
      e.residual.resize(1);
      e.residual[0] = normal.dot(joint_positions(p)[hand]) - height;
      e.jacobian = normal.transpose() * pose_jacobian(p, hand, active).topRows(3);
      return e;
    };
    IKOptions options;
    options.active_joints = {initial.skeleton->find_joint("LeftShoulder"),
                             initial.skeleton->find_joint("LeftElbow")};
    options.record_trace = true;
    auto derivative = check_ik_term_derivative(term, initial, options.active_joints);
    workflows::require(derivative.max_absolute_error < 1e-6, "Derivative mismatch");
    auto result = solve_ik_custom<double>(initial, {}, {term}, options);
    workflows::require(result.custom_terms[0].satisfied, "Hand height not reached");
    write_json(args.output / "trace.json", encode_ik_trace(result));
    write_json(args.output / "result.json", {{"status", int(result.status)},
                                             {"height", height},
                                             {"residual", result.custom_terms[0].residual},
                                             {"derivative_error", derivative.max_absolute_error}});
    auto before = workflows::recording(initial.skeleton), after = before;
    workflows::append(before, initial);
    workflows::append(after, result.pose);
    save_bvh(args.output / "result.bvh", after);
    std::cout << "Hand-height residual: " << result.custom_terms[0].residual << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(before, "Input");
      viewer.add_motion(after, "Custom hand-height term");
      workflows::style(viewer);
      viewer.set_root_trails_visible(false);
      workflows::show(viewer, args, 0);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
