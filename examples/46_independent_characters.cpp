// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#ifdef ANIMA_WORKFLOW_PARALLEL
#include <anima/batch.h>
#endif
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto cycle = examples::locomotion("humanoid", .35, 1.1, 30).motion;
    cycle.events = {{"step", .55, .55}};
    auto packed = compress_motion(cycle);
    std::vector<PlaybackState> states(9);
    std::vector<SampledMotion> outputs(9, workflows::recording(cycle.skeleton));
    std::vector<std::size_t> event_counts(9);
    for (std::size_t i = 0; i < states.size(); ++i)
      states[i].clock = i * .11;
    constexpr double duration = 12;
    for (int f = 0; f <= int(duration * 30); ++f) {
#ifdef ANIMA_WORKFLOW_PARALLEL
      std::vector<SamplingRequest> requests;
#endif
      for (std::size_t i = 0; i < states.size(); ++i) {
        PlaybackOptions o;
        o.speed = .65 + i * .08;
        o.extract_root = true;
        auto frame = update_player(packed, states[i], f ? 1. / 30 : 0, o);
        event_counts[i] += frame.events.size();
        Transform placement;
        placement.translation = {double(i % 3) * 1.5 - 1.5, 0, double(i / 3) * 1.5 - 1.5};
        workflows::append(outputs[i], place_pose(frame.pose, placement));
#ifdef ANIMA_WORKFLOW_PARALLEL
        requests.push_back({&packed, cycle.start + states[i].clock, Boundary::Loop});
#endif
      }
#ifdef ANIMA_WORKFLOW_PARALLEL
      auto batch = sample_batch(requests, {3, true});
      for (std::size_t i = 0; i < batch.size(); ++i) {
        auto serial = sample(packed, requests[i].time, Boundary::Loop);
        for (std::size_t j = 0; j < serial.local.size(); ++j)
          workflows::require(
              serial.local[j].matrix().isApprox(batch[i].pose.local[j].matrix(), 1e-12),
              "Serial/batch mismatch");
      }
#endif
    }
    workflows::require(states[0].clock != states[8].clock, "Playback states were coupled");
    for (auto count : event_counts)
      workflows::require(count >= 6, "Independent events did not span several complete cycles");
    auto untouched = states[8].clock;
    states[0].reset();
    workflows::require(states[8].clock == untouched, "Reset affected another character");
    std::cout << "Nine independent clocks/events share one immutable clip; " << outputs[0].frames()
              << " frames each\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      for (auto &motion : outputs)
        v.add_motion(motion, "Independent playback");
      v.set_overlay(true);
      workflows::style(v);
      v.look_at({3.8f, 3.3f, 4.7f}, {0, .7f, 0});
      workflows::show(v, args, 1);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
