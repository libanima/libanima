// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <fstream>
#include <iomanip>

using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    const auto walk = examples::locomotion("humanoid", .35, 4.4, 30);
    const auto brisk = examples::locomotion("humanoid", .75, 4.4, 30);
    MotionAsset first, second;
    first.id = "walk";
    first.motion = walk.motion;
    second.id = "brisk_walk";
    second.motion = brisk.motion;
    FeatureOptions features;
    features.joints = walk.feet;
    const auto database = build_database<double>({first, second}, features);
    const FeatureIndex index(database);
    MotionMatchingOptions options;
    options.switch_cost = .05;
    MotionMatchingState state;
    auto motion = workflows::recording(walk.motion.skeleton, 30);
    motion.name = "Matching with source events";
    std::filesystem::create_directories(args.output);
    std::ofstream crossings(args.output / "crossed-events.csv");
    std::ofstream held(args.output / "active-intervals.csv");
    if (!crossings || !held)
      throw std::runtime_error("Cannot open matching event outputs");
    crossings << "controller_time,source,source_time,event,boundary\n" << std::setprecision(17);
    held << "controller_time,selected_source,source_time,event,begin,end\n"
         << std::setprecision(17);
    std::size_t event_count = 0, switches = 0;
    for (int f = 0; f <= 360; ++f) {
      const double time = f / 30.;
      const std::size_t requested = time >= 4 && time < 8 ? 1 : 0;
      // The example supplies a known source feature trajectory as its query.
      // Applications can instead construct queries from control input.
      auto query = motion_features(database.sources[requested], std::fmod(time, 4.), features);
      auto result = update_motion_matching(database, query, state, f ? motion.interval : 0.,
                                           options, {}, &index);
      workflows::require(result.frame.has_value(), "No eligible matching frame");
      workflows::append(motion, result.frame->pose);
      if (f && result.status == MatchingStatus::Matched)
        ++switches;
      // Crossed markers can belong to the outgoing clip on a switching update.
      for (const auto &source : result.source_events) {
        const auto &event = source.event;
        crossings << event.playback_time << ',' << source.source_id << ',' << source.source_time
                  << ',' << event.name << ','
                  << (event.boundary == EventBoundary::Begin ? "begin" : "end") << '\n';
        ++event_count;
      }
      // Reconcile held interactions from this destination snapshot. Jumps do
      // not fabricate historical Begin/End callbacks or replay point markers.
      for (const auto &event : result.active_events)
        held << state.elapsed << ',' << event.source_id << ',' << state.time << ',' << event.name
             << ',' << event.begin << ',' << event.end << '\n';
    }
    workflows::require(event_count > 0 && switches >= 2, "Matching example missed events/switches");
    crossings.close();
    held.close();
    if (!crossings || !held)
      throw std::runtime_error("Failed writing matching event outputs");
    save_bvh(args.output / "matching.bvh", motion);
    std::cout << "12 seconds, " << switches << " selections, " << event_count
              << " crossed boundaries; events and held intervals saved to " << args.output << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer viewer;
      viewer.add_motion(motion, "Motion matching");
      workflows::style(viewer);
      viewer.set_time(motion.end());
      viewer.fit_camera();
      workflows::show(viewer, args, 4);
    }
#endif
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
