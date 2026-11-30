// SPDX-License-Identifier: MPL-2.0
#include "external_motion_scene.h"
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    auto truth = examples::external_motion::reach();
    examples::external_motion::input_files(truth, args.output);
    auto rotations = read_rotation_tracks(args.output / "rotations.json");
    auto observations = read_position_tracks(args.output / "positions.json");
    auto fixture = examples::locomotion("humanoid", 0, 1, 10);
    const auto neutral = workflows::standing(fixture);
    auto initial = workflows::recording(neutral.skeleton, 10);
    for (std::size_t f = 0; f < truth.frames(); ++f)
      workflows::append(initial, neutral);
    MotionFitOptions options;
    // This original reaching fixture animates only these two rotations. Other
    // data can select different joints or retain the general whole-body defaults.
    options.solver.variables = PoseVariables{
        {truth.skeleton->find_joint("LeftShoulder"), truth.skeleton->find_joint("LeftElbow")}, {}};
    options.pose_weight = .00001;
    options.acceleration_weight = .00001;
    options.max_iterations = 80;
    auto fit = fit_motion(initial, observations, options);
    double rotation_error = 0;
    for (std::size_t f = 0; f < truth.frames(); ++f)
      for (std::size_t j = 0; j < truth.skeleton->size(); ++j)
        rotation_error =
            std::max(rotation_error, (truth.frame(f)[j].rotation.toRotationMatrix() -
                                      rotations.frame(f)[j].rotation.toRotationMatrix())
                                         .norm());
    workflows::require(rotation_error < 1e-10, "Supplied rotations changed");
    workflows::require(fit.after.position_rms < .01,
                       "Position fit residual exceeds fixture expectation");
    save_motion(args.output / "supplied-rotations.anima",
                MotionAsset{"supplied-rotations", rotations});
    save_motion(args.output / "fitted-positions.anima",
                MotionAsset{"fitted-positions", fit.motion});
    write_json(args.output / "input-report.json",
               {{"rotation_matrix_error_max", rotation_error},
                {"before_position_rms", fit.before.position_rms},
                {"after_position_rms", fit.after.position_rms},
                {"skipped_observations", fit.after.skipped_count},
                {"iterations", fit.iterations},
                {"status", int(fit.status)},
                {"duration_seconds", truth.end() - truth.start}});
    std::cout << "Supplied rotation error " << rotation_error << "; fitted position RMS "
              << fit.after.position_rms << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(rotations, "Supplied rotations");
      v.add_motion(fit.motion, "Fitted positions");
      workflows::style(v);
      v.set_color(0, {.48f, .55f, .62f});
      v.set_color(1, {.30f, .46f, .64f});
      v.set_root_trails_visible(false);
      v.set_camera({{0, .9f, 0}, .35f, .18f, 3.7f});
      examples::external_motion::show(v, args, 3);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
