// SPDX-License-Identifier: MPL-2.0
#include "fitting_scene.h"
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto scene = examples::fitting_scene();
    auto result = fit_motion(scene.initial, scene.observations, scene.options);
    const auto observability =
        motion_observability(result.motion, scene.observations, scene.options);
    std::size_t ambiguous = 0;
    for (const auto &frame : observability)
      ambiguous += frame.nullity > 0;
    std::cout << ambiguous << " frames have locally unobserved freedoms before priors\n";
    workflows::require(result.after.objective <= result.before.objective,
                       "Fitting increased its objective");
    validate(result.motion);
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "fitted.bvh", result.motion);
    std::ofstream out(args.output / "fitting.txt");
    out << "synthetic_example 1\nduration_seconds " << scene.truth.duration() << "\nobservations "
        << result.after.position_count << "\nobjective_before " << result.before.objective
        << "\nobjective_after " << result.after.objective << "\nobserved_rms_m "
        << result.after.position_rms << "\ninitial_truth_rms_m "
        << examples::fitting_joint_error(scene.initial, scene.truth) << "\nfitted_truth_rms_m "
        << examples::fitting_joint_error(result.motion, scene.truth) << "\niterations "
        << result.iterations << "\nstatus " << int(result.status) << '\n';
    std::ofstream residuals(args.output / "observations.csv");
    residuals << "frame,name,used,confidence,residual_m,robust_weight\n";
    for (const auto &r : result.observations)
      residuals << r.frame << ',' << r.name << ',' << r.used << ',' << r.confidence << ','
                << r.residual << ',' << r.robust_weight << '\n';
    if (!out || !residuals)
      throw std::runtime_error("Cannot write fitting diagnostics");
    std::cout << "Robust objective " << result.before.objective << " -> " << result.after.objective
              << "; synthetic truth joint RMS "
              << examples::fitting_joint_error(result.motion, scene.truth) << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(scene.truth, "Known synthetic motion");
      v.add_motion(result.motion, "Fit from observations");
      workflows::style(v);
      v.set_color(0, {.48f, .55f, .62f});
      v.set_color(1, {.30f, .46f, .64f});
      v.set_root_trails_visible(false);
      workflows::show(v, args, 6);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
