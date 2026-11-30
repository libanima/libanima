// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
namespace {
void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
template <class F> void rejects(F function) {
  bool rejected = false;
  try { function(); } catch (const std::exception &) { rejected = true; }
  require(rejected, "Invalid transition request was accepted");
}
template <class S> PoseT<S> rig() {
  std::vector<JointT<S>> joints(6);
  for (int j = 0; j < 6; ++j) joints[j].name = std::to_string(j);
  joints[0].rest.translation = {0, 1, 0};
  joints[1].parent = 0; joints[1].rest.translation = {0, S(.5), 0};
  joints[2].parent = 1; joints[2].rest.translation = {1, 0, 0};
  joints[3].parent = 0;
  joints[3].rest.rotation = rotation_exp<S>({S(-.25), 0, 0});
  joints[4].parent = 3; joints[4].rest.translation = {0, S(-.4), 0};
  joints[4].rest.rotation = rotation_exp<S>({S(.5), 0, 0});
  joints[5].parent = 4; joints[5].rest.translation = {0, S(-.4), 0};
  return rest_pose(std::make_shared<const SkeletonT<S>>(joints));
}
template <class S> void trajectory() {
  auto p = rig<S>();
  SampledMotionT<S> input; input.skeleton = p.skeleton; input.interval = .05;
  input.events = {{"gesture", .2, .2}};
  input.morph_weights[0].resize(17, 1);
  for (int f = 0; f < 17; ++f) {
    auto q = p;
    if (f >= 3 && f <= 13) {
      q.local[1].rotation = rotation_exp<S>({0, 0, f == 8 ? S(-.7) : S(.1 * std::sin(f))});
      q.local[3].rotation = normalized<S>(q.local[3].rotation * rotation_exp<S>({S(.03),0,0}));
    }
    input.local.insert(input.local.end(), q.local.begin(), q.local.end());
    input.morph_weights[0](f, 0) = S(f / 20.);
  }
  ContactScheduleT<S> schedule;
  schedule.skeleton = p.skeleton; schedule.end = input.end();
  AttachmentT<S> plant;
  plant.end = input.end(); plant.local_target.joint = 5;
  plant.local_target.position = joint_positions(p)[5];
  plant.transition = ContactTransition::PreserveContact;
  schedule.attachments = {plant};
  TransitionConstraintsT<S> constraints; constraints.contacts = schedule;
  constraints.clearances.push_back({joint_point<S>(2), PlaneT<S>{Vec3<S>::UnitY(),S(1.3)},0,1});
  TransitionRefinementOptions options;
  const auto result = refine_transition(input, constraints, options);
  require(result.trajectory.constraints_satisfied, "Joint contact/clearance refinement failed");
  require(result.trajectory.after.world_acceleration_rms < result.trajectory.before.world_acceleration_rms * .9,
          "World-space trajectory acceleration did not improve");
  const S tolerance = std::is_same_v<S,float> ? S(3e-5) : S(1.1e-5);
  for (std::size_t f = 0; f < input.frames(); ++f) {
    const auto q = sample(result.trajectory.motion, f * input.interval);
    const auto points = joint_positions(q);
    require((points[5] - *plant.local_target.position).norm() <= tolerance, "Held contact moved");
    require(points[2].y() >= S(1.3) - tolerance, "Clearance constraint lost during smoothing");
    require(q.local[0].matrix().isApprox(p.local[0].matrix(), S(0)), "Root trajectory changed");
    for (std::size_t j = 1; j < p.local.size(); ++j)
      require(q.local[j].translation == p.local[j].translation, "Bone offset changed");
    if (f < 2 || f + 2 >= input.frames())
      for (std::size_t j = 0; j < p.local.size(); ++j)
        require(q.local[j].matrix().isApprox(input.frame(f)[j].matrix(), tolerance),
                "Boundary pose/finite-difference velocity changed");
  }
  require(result.trajectory.motion.events.size() == 1 &&
              result.trajectory.motion.morph_weights.at(0) == input.morph_weights.at(0),
          "Motion metadata changed");
  auto conflict = plant; *conflict.local_target.position += Vec3<S>(S(.2),0,0);
  constraints.contacts->attachments.push_back(conflict);
  auto unresolved = refine_transition(input, constraints, options);
  require(!unresolved.trajectory.constraints_satisfied && !unresolved.conflicts[8].empty(),
          "Conflicting requested contacts were hidden");
  auto invalid = options; invalid.temporal.world_acceleration_weight = -1;
  rejects([&] { refine_transition(input, constraints, invalid); });
  invalid = options; invalid.temporal.world_joints = {2,2};
  rejects([&] { refine_transition(input, constraints, invalid); });
  FootLimbT<S> foot; foot.chain = {3,4,5}; foot.heel = {0,0,0}; foot.toe = {0,0,S(.1)};
  require(foot_clearances(std::vector<FootLimbT<S>>{foot}).size() == 2, "Sole helper layout");
}
template <class S> void matching(double step = .02) {
  const auto p = rig<S>();
  std::vector<MotionAssetT<S>> assets(2);
  for (int a = 0; a < 2; ++a) {
    assets[a].id = a ? "fast" : "slow";
    auto &m = assets[a].motion; m.skeleton = p.skeleton; m.interval = .02;
    for (int f = 0; f <= 100; ++f) {
      auto q = p;
      q.local[0].translation.x() = S((a ? .4 : .2) * f * m.interval);
      q.local[1].rotation = rotation_exp<S>({0,0,S(.15 * std::sin(f * .1 + a))});
      m.local.insert(m.local.end(), q.local.begin(), q.local.end());
    }
  }
  FeatureOptions features; features.joints = {2};
  auto db = build_database(assets, features);
  MotionMatchingOptions options;
  options.limit_transition_overshoot = true; options.search_interval = 0;
  options.switch_cost = 100; // Switch only when the outgoing source is filtered out.
  MotionMatchingConstraintsT<S> constraints;
  constraints.fallback_interval = .02;
  constraints.clearances = {{joint_point<S>(2), PlaneT<S>{Vec3<S>::UnitY(),S(1.3)},0,1}};
  ContactScheduleT<S> contacts; contacts.skeleton = p.skeleton; contacts.end = 2;
  AttachmentT<S> plant; plant.begin = .3; plant.end = .65;
  plant.local_target.joint = 5;
  plant.local_target.position = Vec3<S>(joint_positions(p)[5] + Vec3<S>(S(.09),0,0));
  plant.transition = ContactTransition::PreserveContact;
  contacts.attachments = {plant};
  MotionMatchingStateT<S> state;
  bool saw_window = false;
  for (int f = 0; f * step < 1.4; ++f) {
    SearchFilter filter; filter.sources = {f * step < .4 ? "slow" : "fast"};
    auto q = db.extractor(assets[f * step < .4 ? 0 : 1], f * step);
    const auto checkpoint = state;
    auto r = update_motion_matching<S>(db, q, state, f ? step : 0, options, filter,
                                        nullptr, {}, &contacts, {}, &constraints);
    auto replay = checkpoint;
    auto rr = update_motion_matching<S>(db, q, replay, f ? step : 0, options, filter,
                                         nullptr, {}, &contacts, {}, &constraints);
    require(r.frame && rr.frame, "Constrained matching failed to produce a frame");
    const S tol = std::is_same_v<S,float> ? S(5e-5) : S(1e-8);
    for (std::size_t j = 0; j < p.local.size(); ++j)
      require(r.frame->pose.local[j].matrix().isApprox(rr.frame->pose.local[j].matrix(),tol),
              "Constrained matching replay differs");
    if (r.transition_refinement) {
      saw_window = true;
      if (!r.transition_refinement->trajectory.constraints_satisfied) {
        std::cerr << "dt " << step << " frame " << f << " scalar " << sizeof(S) << '\n';
        const auto &reports = r.transition_refinement->trajectory.constraints;
        for (std::size_t k = 0; k < reports.size(); ++k)
          for (const auto &level : reports[k]) if (!level.satisfied) {
            std::cerr << "window frame " << k << " residuals ";
            for (S v : level.position_residuals) std::cerr << v << ' ';
            std::cerr << '\n';
          }
      }
      require(r.transition_refinement->trajectory.constraints_satisfied,
              "Transition window violated held contacts or clearance");
    }
    const auto positions = joint_positions(r.frame->pose);
    if (state.elapsed >= plant.begin && state.elapsed <= plant.end)
      require((positions[5] - *plant.local_target.position).norm() < S(3e-5),
              "Constrained controller lost the planted contact");
    require(positions[2].y() >= S(1.3 - 3e-5), "Returned-time clearance failed");
    if (f) {
      const S velocity = (r.frame->pose.local[0].translation.x() - checkpoint.output->local[0].translation.x()) / S(step);
      require(velocity >= S(.2) - tol && velocity <= S(.4) + tol, "Root speed overshoot returned");
    }
  }
  require(saw_window, "Constrained matching never generated a transition");
  auto before = state; constraints.fallback_interval = 0;
  auto q = db.extractor(assets[1], 1.4);
  rejects([&] { update_motion_matching<S>(db,q,state,.02,options,{},nullptr,{},&contacts,{},&constraints); });
  require(state.elapsed == before.elapsed && state.time == before.time, "Failed update committed state");
}
} // namespace
int main() {
  try { trajectory<float>(); trajectory<double>();
    for (double step : {.01, .02, .025}) { matching<float>(step); matching<double>(step); }
    std::cout << "Coupled transition, contact, clearance, root-speed, boundary, and replay checks passed\n";
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
