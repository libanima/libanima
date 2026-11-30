// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
namespace {
constexpr double duration = 10;
Eigen::Vector3d target_position(double time) {
  const double phase = 2 * std::acos(-1.) * time / duration;
  const double radius = .47 + .105 * (1 - std::cos(phase));
  const double angle = .3 + .4 * std::sin(phase);
  return {radius * std::cos(angle), 1 + radius * std::sin(angle), .08 * std::sin(2 * phase)};
}
} // namespace
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    std::filesystem::create_directories(args.output);
    std::vector<Joint> joints(3);
    joints[0].name = "Shoulder";
    joints[0].rest.translation = {0, 1, 0};
    joints[1].name = "Elbow";
    joints[1].parent = 0;
    joints[1].rest.translation = {.35, 0, 0};
    joints[2].name = "Wrist";
    joints[2].parent = 1;
    joints[2].rest.translation = {.3, 0, 0};
    auto rig = std::make_shared<const Skeleton>(joints);
    auto initial = rest_pose(rig);
    initial.local[1].rotation = Quat<double>(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitZ()));
    std::vector<SampledMotion> outputs;
    std::vector<std::string> names;
    CsvTable table;
    table.columns = {"method_index", "time_s",     "position_error_m", "iterations",  "status",
                     "target_x_m",   "target_y_m", "target_z_m",       "within_reach"};
    constexpr int frames = int(duration * 30) + 1;
    table.values.resize(4 * frames, 9);
    int row = 0;
    for (auto method :
         {IKMethod::DampedLeastSquares, IKMethod::CCD, IKMethod::FABRIK, IKMethod::TwoBone}) {
      auto output = workflows::recording(rig);
      IKOptions o;
      o.method = method;
      o.max_iterations = 150;
      o.position_tolerance = 1e-4;
      if (method == IKMethod::DampedLeastSquares)
        o.active_joints = {0, 1};
      else
        o.chain = {0, 1, 2};
      double maximum = 0;
      int failures = 0;
      for (int frame = 0; frame < frames; ++frame) {
        double t = frame / 30.;
        IKTarget target;
        target.joint = 2;
        target.position = target_position(t);
        auto result = solve_ik(initial, {target}, o);
        validate(result.pose);
        workflows::require(std::isfinite(result.position_residuals[0]),
                           "Nonfinite method-comparison residual");
        maximum = std::max(maximum, result.position_residuals[0]);
        failures += result.status != SolverStatus::Converged;
        table.values.row(row++) << outputs.size(), t, result.position_residuals[0],
            result.iterations, int(result.status), target.position->x(), target.position->y(),
            target.position->z(), ((*target.position - Eigen::Vector3d(0, 1, 0)).norm() <= .65);
        workflows::append(output, result.pose);
      }
      std::cout << ik_capabilities(method).name << ": max residual " << maximum << " m; "
                << failures << " unconverged frames\n";
      // Preserve each result, including failures; this example makes no ranking claim.
      outputs.push_back(std::move(output));
      names.push_back(ik_capabilities(method).name);
    }
    write_csv(args.output / "ik-comparison.csv", table);
    write_json(args.output / "methods.json", names);
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      for (std::size_t i = 0; i < outputs.size(); ++i)
        v.add_motion(outputs[i], names[i]);
      workflows::style(v);
      v.look_at({.8f, 1.8f, 1.7f}, {.25f, 1.1f, 0});
      v.on_frame = [&](Viewer &viewer, double) {
        double t = viewer.time();
        ViewerTarget marker;
        marker.target.joint = 2;
        marker.target.position = target_position(t);
        marker.begin = 0;
        marker.end = duration;
        for (std::size_t i = 0; i < outputs.size(); ++i)
          viewer.set_targets(i, {marker});
      };
      workflows::show(v, args, 1);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
