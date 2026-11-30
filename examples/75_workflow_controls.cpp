// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("quadruped", 0, 1, 30);
    auto rig = setup_gait(sample(fixture.motion, 0), fixture.feet);
    ProceduralGaitController controller(rig, quadruped_gait(QuadrupedGait::Walk),
                                        GaitControllerOptions{});
    auto motion = workflows::recording(fixture.motion.skeleton);
    GaitControl input;
    input.speed = .18;
    input.foot_lift = .06;
    for (int f = 0; f <= 240; ++f) {
      if (f == 60)
        controller.transition_gait(quadruped_gait(QuadrupedGait::Trot));
      if (f == 150)
        controller.transition_gait(quadruped_gait(QuadrupedGait::Gallop));
      const auto frame = controller.update(input, f ? 1. / 30 : 0);
      workflows::require(frame.accepted, "Gait exceeds reach");
      workflows::append(motion, frame.pose);
    }
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "gait-transitions.bvh", motion);
    // Inspect the freedoms left by one position observation. An orientation or
    // another independent surface marker can constrain otherwise unobserved twist.
    auto short_motion = motion;
    short_motion.local.resize(3 * motion.skeleton->size());
    short_motion.events.clear();
    MotionObservations observations;
    for (int f = 0; f < 3; ++f)
      observations.positions.push_back(joint_position_observation<double>(
          f, fixture.feet[0],
          joint_positions(sample(short_motion, f * short_motion.interval))[fixture.feet[0]]));
    const auto observed = motion_observability(short_motion, observations);
    std::cout << "Observed rank " << observed[0].rank << " of " << observed[0].movable_dofs
              << " movable parameters\n";
    // Deliberately contradictory requests require an explicit recovery choice.
    ContactTargetsT<double> requests;
    IKTarget first;
    first.joint = fixture.feet[0];
    first.position = Eigen::Vector3d(0, 0, 0);
    auto second = first;
    second.position = Eigen::Vector3d(1, 0, 0);
    requests.effective = {first, second};
    requests.indices = {0, 1};
    requests.conflicts = {{0, 1, first.joint, 1, 0}};
    const auto rejected = resolve_contact_conflicts(requests);
    const auto selected = resolve_contact_conflicts(requests, ContactConflictPolicy::KeepFirst);
    workflows::require(!rejected.accepted && selected.omitted_attachments.size() == 1,
                       "Conflict recovery report differs");
    // Derivative bounds apply to the sampled trajectory, with contacts and fixed
    // samples retaining priority. Inspect feasibility before using the output.
    WholeBodyTemporalOptions limits;
    limits.max_iterations = 60;
    limits.derivative_limits = {{0, TemporalDerivativeSpace::WorldPosition, 1, .4, 1e-5}};
    const auto bounded = refine_whole_body(short_motion, {}, limits);
    workflows::require(bounded.derivative_limits_satisfied, "Requested speed bound unresolved");
    std::cout << "Root speed " << bounded.derivative_reports.front().peak
              << " m/s; omitted attachment " << selected.omitted_attachments.front() << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(motion, "Gait transitions");
      workflows::style(viewer);
      ViewerFollow follow;
      follow.joint = 0;
      follow.offset = viewer.camera().center -
                      joint_positions(sample(motion, motion.start))[0].cast<float>();
      viewer.set_follow_target(follow);
      viewer.set_follow(true);
      workflows::show(viewer, args, 3.);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
