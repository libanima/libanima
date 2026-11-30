// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Malformed graph accepted");
}
template <class S> void run() {
  Matrix<S> a(4, 3);
  a << 0, 1, 0, 1, 2, 0, 0, 3, 1, 2, 0, 3;
  TransformT<S> transform;
  transform.translation = Vec3<S>(3, 0, -2);
  transform.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), Vec3<S>::UnitY()));
  Matrix<S> b(4, 3);
  for (int i = 0; i < 4; ++i)
    b.row(i) =
        (transform.rotation * Vec3<S>(a.row(i).transpose()) + transform.translation).transpose();
  auto reg = register_planar(a, b, std::vector<S>{1, 2, 3, 4});
  check(reg.rms < S(2e-6), "Planar fit residual");
  check((reg.transform.matrix() - transform.matrix()).norm() < S(2e-6),
        "Planar fit yaw sign or translation");
  b.col(1).array() += S(.2);
  reg = register_planar(a, b);
  check(std::abs(reg.rms - S(.2)) < S(2e-6), "Planar fit discarded height differences");
  auto collapsed = Matrix<S>::Zero(3, 3).eval();
  auto flat = register_planar(collapsed, collapsed);
  check(!flat.yaw_determined && flat.rms == 0, "Degenerate fit not explicit");
  rejects([&] { register_planar(a, b, std::vector<S>(4, S(0))); });
  std::vector<JointT<S>> js(3);
  js[0].name = "root";
  js[1].name = "left";
  js[2].name = "right";
  js[1].parent = js[2].parent = 0;
  js[1].rest.translation = Vec3<S>(-1, 1, 0);
  js[2].rest.translation = Vec3<S>(1, 1, 0);
  std::shared_ptr<const SkeletonT<S>> sk = std::make_shared<const SkeletonT<S>>(js);
  SampledMotionT<S> m;
  m.skeleton = sk;
  m.interval = .1;
  m.start = 2;
  for (int f = 0; f < 18; ++f) {
    auto p = rest_pose(sk);
    p.local[0].translation = Vec3<S>(0, 0, S(.05 * f));
    p.local[1].rotation = rotation_exp<S>(Vec3<S>(0, S(.2 * std::sin(f)), 0));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.morph_weights[0] = Matrix<S>::Constant(18, 2, S(.3));
  m.events = {{"source", 2.1, 2.5}};
  auto moved = transform_motion(m, transform);
  MotionGraphOptions options;
  options.window = 4;
  options.local_minimum_radius = 0;
  options.max_rms = 1e-4;
  options.same_clip_separation = 30;
  std::vector<GraphLandmarkT<S>> landmarks{
      {0, Vec3<S>::Zero(), 1}, {1, Vec3<S>(0, 0, S(.3)), 1}, {2, Vec3<S>::Zero(), 1}};
  auto graph = build_motion_graph(std::vector<SampledMotionT<S>>{m, moved}, options, landmarks);
  auto disconnected = graph;
  disconnected.edges.clear();
  for (auto &edges : disconnected.outgoing)
    edges.clear();
  for (auto &n : disconnected.nodes)
    n.enabled = true;
  MotionGraphStateT<S> start;
  start.node = 1;
  start.time = 8;
  const auto dest = m.frames() + 4;
  // A one-edge transition needs six frames. Two shorter edges reach the
  // same recorded destination within the three-frame output limit.
  auto routes = disconnected;
  auto link = [&](std::size_t from, std::size_t to, std::size_t window, bool transition) {
    MotionGraphEdgeT<S> edge;
    edge.from = from;
    edge.to = to;
    edge.window = window;
    edge.transition = transition;
    routes.outgoing[from].push_back(routes.edges.size());
    routes.edges.push_back(edge);
  };
  link(0, 5, 6, true);
  link(0, 1, 2, false);
  link(1, 5, 2, true);
  auto within_budget = route_motion_graph(routes, MotionGraphStateT<S>{}, 5, 0, 3);
  check(within_budget.edges == std::vector<std::size_t>{1, 2} && within_budget.state.node == 5,
        "Route ignored a recorded path that fits the frame budget");
  auto bridge = route_motion_graph(disconnected, start, dest, 12);
  check(bridge.state.node == dest && bridge.motion.frames() == 13 &&
            bridge.sources[1].synthesized && !bridge.sources.front().synthesized &&
            !bridge.sources.back().synthesized && bridge.edges.empty(),
        "Procedural route provenance and endpoints");
  check((bridge.motion.frame(0)[0].translation - m.frame(1)[0].translation).norm() < S(1e-6) &&
            (bridge.motion.frame(12)[0].translation - moved.frame(4)[0].translation).norm() <
                S(1e-6),
        "Bridge reaches the specified source frames");
  auto direct = route_motion_graph(graph, MotionGraphStateT<S>{}, 1, 12);
  check(direct.state.node == 1 && !direct.edges.empty() && !direct.sources.back().synthesized,
        "Route retains a recorded continuation");
  bool limited = false;
  try {
    route_motion_graph(disconnected, start, dest, 12, 6);
  } catch (const std::length_error &) {
    limited = true;
  }
  check(limited, "Procedural routing respects its output budget");
  check(graph.nodes.size() == 36, "Graph nodes");
  check(graph.comparisons == 900, "Graph comparison count");
  auto lifted = graph.clips;
  for (std::size_t f = 0; f < lifted.back().frames(); ++f)
    lifted.back().frame(f)[0].translation.y() += S(10);
  auto exhaustive = build_motion_graph(lifted, options);
  auto sparse_options = options;
  sparse_options.index_window_heights = true;
  const auto sparse = build_motion_graph(lifted, sparse_options);
  check(sparse.comparisons < exhaustive.comparisons &&
            sparse.edges.size() == exhaustive.edges.size(),
        "Height index prunes distant windows");
  for (std::size_t e = 0; e < sparse.edges.size(); ++e)
    check(sparse.edges[e].from == exhaustive.edges[e].from &&
              sparse.edges[e].to == exhaustive.edges[e].to &&
              sparse.edges[e].rms == exhaustive.edges[e].rms,
          "Height index preserves exhaustive edges and tie order");

  std::size_t chosen = graph.edges.size();
  for (auto e : graph.outgoing[0])
    if (graph.edges[e].transition && graph.nodes[graph.edges[e].to].clip == 1) {
      chosen = e;
      break;
    }
  check(chosen < graph.edges.size(), "Automatic matching transition absent");
  MotionGraphStateT<S> state;
  auto segment = advance_motion_graph(graph, state, chosen);
  check(segment.motion.frames() == 4 && state.node == graph.edges[chosen].to,
        "Graph advance bookkeeping");
  for (int f = 0; f < 4; ++f) {
    auto got = forward_kinematics(sample(segment.motion, segment.motion.start + f * .1));
    auto expected = forward_kinematics(sample(m, 2 + f * .1));
    for (int j = 0; j < 3; ++j)
      check((got[j] - expected[j]).norm() < S(3e-6),
            "Aligned graph transition changes equivalent motion");
  }
  check(segment.motion.events.empty() && graph.clips[0].events.size() == 1,
        "Graph event ownership");
  check(segment.motion.morph_weights.at(0).isApprox(Matrix<S>::Constant(4, 2, S(.3)), S(1e-6)),
        "Graph morph interpolation");
  MotionGraphStateT<S> replay;
  auto again = advance_motion_graph(graph, replay, chosen);
  check((replay.placement.matrix() - state.placement.matrix()).norm() < S(1e-7),
        "Graph replay placement");
  auto walk = walk_motion_graph(graph, MotionGraphStateT<S>{}, 100);
  check(walk.dead_end && walk.motion.frames() == m.frames(),
        "Default walk lost continuation/dead end");
  check(walk.sources.size() == walk.motion.frames(), "Graph provenance length");
  MotionAssetT<S> asset;
  asset.motion = m;
  auto &track = asset.contacts.emplace();
  track.skeleton = sk;
  track.start = m.start;
  track.end = m.end();
  track.contacts.push_back({1, 2.035, 2.55, Vec3<S>(1, 2, 3), Quat<S>::Identity()});
  auto shifted = track;
  shifted.contacts[0].begin += .01;
  shifted.contacts[0].end -= .02;
  auto bounds = contact_boundary_errors(shifted, track, .03);
  check(bounds.matches.size() == 1 && std::abs(bounds.matches[0].onset_error - .01) < 1e-12 &&
            std::abs(bounds.matches[0].release_error + .02) < 1e-12 &&
            contact_boundary_errors(shifted, track, .005).missed.size() == 1,
        "Contact interval timing");
  auto annotated =
      build_annotated_motion_graph(std::vector<MotionAssetT<S>>{asset}, options, landmarks);
  MotionGraphStateT<S> placed_state;
  placed_state.time = -2;
  placed_state.placement = transform;
  auto recorded = walk_motion_graph(annotated, placed_state, 100);
  check(recorded.motion.events.size() == 1 &&
            std::abs(recorded.motion.events[0].end + 1.5) < 1e-12 &&
            recorded.contacts.size() == 1 &&
            std::abs(recorded.contacts[0].contact.begin + 1.965) < 1e-12 &&
            recorded.contacts[0].contact.position.isApprox(transform.rotation * Vec3<S>(1, 2, 3) +
                                                           transform.translation),
        "Annotated graph walk lost subframe intervals or anchor placement");
  MotionGraphSelectorT<S> stop = [](const auto &, const auto &) {
    return std::optional<std::size_t>{};
  };
  auto stopped = walk_motion_graph(graph, MotionGraphStateT<S>{}, 4, stop);
  check(stopped.stopped && stopped.motion.frames() == 1, "Explicit stop lost");
  MotionGraphSelectorT<S> selector = [&](const auto &, const auto &edges) {
    for (auto e : edges)
      if (graph.edges[e].transition)
        return std::optional<std::size_t>(e);
    return std::optional<std::size_t>(edges.front());
  };
  auto jumps = walk_motion_graph(graph, MotionGraphStateT<S>{}, 4, selector);
  check(jumps.edges.size() == 4, "Transition walk length");
  for (std::size_t f = 1; f < jumps.motion.frames(); ++f)
    check((jumps.motion.frame(f)[0].translation - jumps.motion.frame(f - 1)[0].translation).norm() <
              S(.051),
          "Accumulated placement has a root jump");
  auto bad = graph;
  bad.edges[chosen].window = 100;
  auto unchanged = state;
  rejects([&] { advance_motion_graph(bad, unchanged, chosen); });
  check(unchanged.node == state.node, "Failed graph advance mutated state");
  rejects([&] { walk_motion_graph(graph, MotionGraphStateT<S>{}, 20, selector, 2); });
  options.max_comparisons = 1;
  rejects([&] { build_motion_graph(std::vector<SampledMotionT<S>>{m}, options); });
  options.max_comparisons = 2000000;
  options.keep_largest_cycle = true;
  options.local_minimum_radius = 1;
  options.max_rms = .2;
  options.same_clip_separation = 4;
  auto cyclic = build_motion_graph(std::vector<SampledMotionT<S>>{m, moved}, options);
  int enabled = 0, component = -1;
  for (std::size_t n = 0; n < cyclic.nodes.size(); ++n)
    if (cyclic.nodes[n].enabled) {
      ++enabled;
      if (component < 0)
        component = cyclic.component[n];
      check(cyclic.component[n] == component, "Pruned graph has multiple components");
    }
  check(enabled > 1, "Largest cyclic component missing");
  auto no_cycle = build_motion_graph(std::vector<SampledMotionT<S>>{m},
                                     MotionGraphOptions{4, 1, 1, 30, 4, 2000000, 0, true});
  check(
      std::none_of(no_cycle.nodes.begin(), no_cycle.nodes.end(), [](auto n) { return n.enabled; }),
      "Acyclic graph claims usable cycle");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " motion graph checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
