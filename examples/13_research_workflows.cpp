// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "procedural.h"
#include <anima/io.h>
#ifdef ANIMA_RESEARCH_VIEWER
#include <anima/viewer.h>
#endif
#include <iomanip>
#include <iostream>
using namespace anima;
namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
void save(const std::filesystem::path &directory, const std::string &id,
          const SampledMotion &motion) {
  MotionAsset asset;
  asset.id = id;
  asset.motion = motion;
  save_motion(directory / (id + ".anima"), asset);
}
Json measures(const SampledMotion &motion, const ContactSchedule *schedule, const std::string &id) {
  EvaluationContext context;
  context.motion = &motion;
  context.contacts = schedule;
  context.input_id = id;
  return encode(evaluate_motion(context));
}
Json contact_summary(const SampledMotion &motion, const ContactSchedule &schedule) {
  auto diagnostics = contact_diagnostics(motion, schedule);
  MetricSeries position, sliding;
  position.name = "fully_active_position";
  position.unit = "m";
  sliding.name = "fully_active_sliding";
  sliding.unit = "m/s";
  std::map<std::size_t, ContactDiagnosticT<double>> previous;
  for (const auto &d : diagnostics) {
    if (d.strength >= 1 - 1e-12) {
      position.samples.push_back(
          {d.frame, motion.start + d.frame * motion.interval, int(d.attachment), d.position_error});
      auto prev = previous.find(d.attachment);
      if (d.velocity_valid && prev != previous.end() && prev->second.strength >= 1 - 1e-12 &&
          prev->second.frame + 1 == d.frame)
        sliding.samples.push_back({d.frame, motion.start + d.frame * motion.interval,
                                   int(d.attachment), d.sliding_speed});
    }
    previous[d.attachment] = d;
  }
  auto summary = [](const MetricSeries &s) {
    auto r = summarize(s);
    return Json{{"count", r.count},
                {"mean", r.mean ? Json(*r.mean) : Json()},
                {"rms", r.rms ? Json(*r.rms) : Json()},
                {"max", r.maximum ? Json(*r.maximum) : Json()}};
  };
  return {{"position_m", summary(position)}, {"sliding_m_per_s", summary(sliding)}};
}
struct Editing {
  SampledMotion source, retargeted, timed, blended, corrected, conflicted;
  ContactSchedule schedule, conflicts;
  Json report;
};
Editing editing(const std::filesystem::path &out) {
  Editing e;
  auto fixture = examples::locomotion("humanoid");
  e.source = fixture.motion;
  auto joints = e.source.skeleton->joints();
  for (auto &j : joints)
    j.rest.translation *= 1.1;
  for (const auto &leg : fixture.legs) {
    joints[leg[1]].rest.translation *= 1.05;
    joints[leg[2]].rest.translation *= .95;
  }
  auto target = std::make_shared<const Skeleton>(joints);
  auto map = map_by_name(*e.source.skeleton, *target);
  RetargetOptions transfer;
  transfer.root_scale = 1.1;
  transfer.source_root = transfer.target_root = 0;
  e.retargeted = retarget(e.source, target, map, transfer).motion;
  ContactDetectionOptions detection;
  detection.max_height = .05;
  auto observed = detect_contacts(e.source, fixture.feet, detection);
  auto mapped = retarget_contacts(observed, target, map, transfer);
  require(mapped.unmapped.empty(), "Unmapped contact in workflow");
  e.schedule = retime(contact_schedule(mapped.contacts), 1.25);
  for (auto &a : e.schedule.attachments) {
    a.fade_in = a.fade_out = std::min(.05, (a.end - a.begin) / 3);
    a.transition = ContactTransition::PreserveContact;
  }
  e.timed = resample(retime(e.retargeted, 1.25), 60);
  Matrix<double> values(4, 3);
  values << 0, -.015, 0, .06, -.015, 0, -.04, -.015, 0, 0, -.015, 0;
  auto trajectory = catmull_rom<double>({0, .8, 1.6, 2.4}, values);
  auto variant = offset_root_trajectory(e.timed, 0, trajectory);
  e.blended = weighted_blend<double>({e.timed, variant}, {.5, .5}, {TrackSelection::Source, 0});
  IKOptions solver;
  solver.max_iterations = 160;
  solver.damping = .01;
  for (const auto &leg : fixture.legs)
    solver.active_joints.insert(solver.active_joints.end(), leg.begin(), leg.end());
  auto corrected = correct_contacts(e.blended, e.schedule, solver);
  e.corrected = corrected.motion;
  std::map<std::string, std::size_t> statuses;
  double bone_change = 0;
  for (const auto &r : corrected.reports)
    ++statuses[r.status == SolverStatus::Converged ? "converged"
               : r.status == SolverStatus::Stalled ? "stalled"
                                                   : "iteration_limit"];
  for (std::size_t f = 0; f < e.blended.frames(); ++f)
    for (std::size_t j = 1; j < target->size(); ++j)
      bone_change = std::max(
          bone_change,
          (e.corrected.frame(f)[j].translation - e.blended.frame(f)[j].translation).norm());
  require(bone_change < 1e-12, "Contact correction changed bone translations");
  e.conflicts = e.schedule;
  auto conflict = e.conflicts.attachments.front();
  *conflict.local_target.position += Eigen::Vector3d(.08, 0, 0);
  e.conflicts.attachments.push_back(conflict);
  auto unresolved = correct_contacts(e.blended, e.conflicts, solver);
  e.conflicted = unresolved.motion;
  std::size_t conflicts = 0;
  for (const auto &r : unresolved.reports)
    conflicts += r.targets.conflicts.size();
  require(conflicts > 0, "Conflicting requests not reported");
  e.report = {{"frames", e.corrected.frames()},
              {"interval", e.corrected.interval},
              {"duration", e.corrected.duration()},
              {"contact_observations", observed.contacts.size()},
              {"before", contact_summary(e.blended, e.schedule)},
              {"after", contact_summary(e.corrected, e.schedule)},
              {"conflicting", contact_summary(e.conflicted, e.conflicts)},
              {"conflict_reports", conflicts},
              {"solver_statuses", statuses},
              {"max_bone_translation_change_m", bone_change},
              {"profiles", Json::array()}};
  e.report["profiles"].push_back(
      encode(profile_stage("retarget", [&] { retarget(e.source, target, map, transfer); }, 10, 2)));
  e.report["profiles"].push_back(encode(profile_stage(
      "retime_and_resample", [&] { resample(retime(e.retargeted, 1.25), 60); }, 10, 2)));
  e.report["profiles"].push_back(encode(profile_stage(
      "blend",
      [&] { weighted_blend<double>({e.timed, variant}, {.5, .5}, {TrackSelection::Source, 0}); },
      10, 2)));
  e.report["profiles"].push_back(encode(profile_stage(
      "contact_correction", [&] { correct_contacts(e.blended, e.schedule, solver); }, 10, 2)));
  for (const auto &pair :
       std::vector<std::pair<std::string, const SampledMotion *>>{{"source", &e.source},
                                                                  {"retargeted", &e.retargeted},
                                                                  {"retimed", &e.timed},
                                                                  {"blended", &e.blended},
                                                                  {"corrected", &e.corrected},
                                                                  {"conflicted", &e.conflicted}})
    save(out, pair.first, *pair.second);
  write_json(out / "contact-schedule.json", encode(e.schedule));
  write_json(out / "conflicting-schedule.json", encode(e.conflicts));
  write_json(out / "before-metrics.json", measures(e.blended, &e.schedule, "blended"));
  write_json(out / "after-metrics.json", measures(e.corrected, &e.schedule, "corrected"));
  write_json(out / "conflicting-metrics.json", measures(e.conflicted, &e.conflicts, "conflicted"));
  write_json(out / "report.json", e.report);
  return e;
}
struct MatchingRun {
  SampledMotion motion;
  std::vector<MotionMatchingResult> frames;
  std::vector<FeatureVector> queries;
  std::vector<double> seconds;
};
MatchingRun run_matching(const FeatureDatabase &db, bool indexed) {
  MatchingRun run;
  run.motion.skeleton = db.sources[0].motion.skeleton;
  run.motion.interval = 1. / 60;
  run.motion.name = "Matching replay";
  MotionMatchingState state;
  FeatureIndex index(db);
  MotionMatchingOptions options;
  options.limit_transition_overshoot = true;
  MotionMatchingConstraints constraints;
  const auto geometry = stick_geometry(*run.motion.skeleton);
  for (std::size_t j = 0; j < geometry.joint_radii.size(); ++j)
    constraints.clearances.push_back(
        {joint_point<double>(int(j)), Plane{}, geometry.joint_radii[j], 1});
  for (int frame = 0; frame < 240; ++frame) {
    const std::size_t source = frame < 120 ? 0 : 2;
    const double time = std::fmod(frame / 60., 2.7);
    auto query = db.extractor(db.sources[source], time);
    auto start = std::chrono::steady_clock::now();
    auto result = update_motion_matching<double>(db, query, state, frame == 0 ? 0 : run.motion.interval,
                                                  options, {}, indexed ? &index : nullptr,
                                                  {}, nullptr, {}, &constraints);
    run.seconds.push_back(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    require(result.frame.has_value(), "Matching did not return a frame");
    if (result.transition_refinement)
      require(result.transition_refinement->trajectory.constraints_satisfied,
              "Matching transition constraints were not satisfied");
    if (result.constraint_result)
      for (const auto &level : result.constraint_result->levels)
        require(level.satisfied, "Matching output clearance was not satisfied");
    run.motion.local.insert(run.motion.local.end(), result.frame->pose.local.begin(),
                            result.frame->pose.local.end());
    run.frames.push_back(result);
    run.queries.push_back(query);
  }
  validate(run.motion);
  return run;
}
Json run_summary(const MatchingRun &run, const std::string &name,
                 const std::filesystem::path &out) {
  double max_step = 0;
  std::size_t switches = 0;
  Json selected = Json::array();
  for (std::size_t f = 0; f < run.frames.size(); ++f) {
    const auto &r = run.frames[f];
    if (f && r.status == MatchingStatus::Matched)
      ++switches;
    selected.push_back({{"output_frame", f},
                        {"source", r.selected.source.source_id},
                        {"source_frame", r.selected.source.frame},
                        {"source_time", r.selected.source.time},
                        {"distance", r.selected.distance},
                        {"switch", r.status == MatchingStatus::Matched}});
    if (f) {
      auto a = joint_positions(sample(run.motion, (f - 1) * run.motion.interval)),
           b = joint_positions(sample(run.motion, f * run.motion.interval));
      for (std::size_t j = 0; j < a.size(); ++j)
        max_step = std::max(max_step, (b[j] - a[j]).norm());
    }
  }
  Matrix<double> speed(run.motion.frames(), 1);
  auto v = joint_velocities(run.motion, 0);
  for (std::size_t f = 0; f < v.size(); ++f)
    speed(f, 0) = v[f].norm();
  write_csv(out / (name + "-root-speed.csv"), {{"root_speed_m_per_s"}, speed});
  save(out, name, run.motion);
  write_json(out / (name + "-selections.json"), selected);
  write_json(out / (name + "-metrics.json"), measures(run.motion, nullptr, name));
  StageProfile profile;
  profile.name = name + "_update";
  profile.seconds = run.seconds;
  return {{"switches", switches}, {"max_joint_step_m", max_step}, {"profile", encode(profile)}};
}
struct Retrieval {
  FeatureDatabase database;
  MatchingRun exact, indexed, custom;
  Json report;
};
Retrieval retrieval(const std::filesystem::path &out) {
  Retrieval r;
  DatasetManifest manifest;
  manifest.name = "Procedural speed library";
  const std::vector<double> speeds = {.3, .45, .6};
  for (std::size_t i = 0; i < speeds.size(); ++i) {
    auto example = examples::locomotion("humanoid", speeds[i]);
    MotionAsset a;
    a.id = "walk-" + std::to_string(i);
    a.motion = example.motion;
    a.metadata = {{"kind", "humanoid"}, {"speed", std::to_string(speeds[i])}};
    save_motion(out / (a.id + ".anima"), a);
    manifest.entries.push_back({a.id, "database", a.id + ".anima", {}, {}, {}, a.metadata});
  }
  ProcessingStage contacts;
  contacts.name = "detect_feet";
  contacts.contacts = DerivedContactPolicy::Preserve;
  contacts.operation = [](MotionAsset &a) {
    ContactDetectionOptions o;
    o.max_height = .05;
    a.contacts = detect_contacts(
        a.motion,
        {a.motion.skeleton->find_joint("RightAnkle"), a.motion.skeleton->find_joint("LeftAnkle")},
        o);
  };
  auto prepared = process_dataset<double>(
      resolve_paths(manifest, out), [](const DatasetEntry &e) { return load_motion(e.motion); },
      {contacts});
  require(prepared.failures.empty(), "Dataset preparation failed");
  FeatureOptions options;
  options.joints = {prepared.outputs[0].motion.skeleton->find_joint("RightAnkle"),
                    prepared.outputs[0].motion.skeleton->find_joint("LeftAnkle")};
  options.trajectory_times = {.2, .4};
  r.database = build_database<double>(prepared.outputs, options);
  FeatureIndex index(r.database);
  std::size_t agreement = 0;
  for (std::size_t row = 0; row < r.database.frames.size(); row += 3) {
    FeatureVector query = r.database.raw.row(row).transpose();
    auto a = search(r.database, query, 5), b = index.search(query, 5);
    require(a.neighbors.size() == b.neighbors.size(), "Search result count mismatch");
    for (std::size_t k = 0; k < a.neighbors.size(); ++k)
      require(a.neighbors[k].row == b.neighbors[k].row, "Exact/indexed search disagreement");
    ++agreement;
  }
  r.exact = run_matching(r.database, false);
  r.indexed = run_matching(r.database, true);
  auto replay = run_matching(r.database, true);
  double mismatch = 0;
  for (std::size_t i = 0; i < replay.motion.local.size(); ++i) {
    mismatch =
        std::max(mismatch, (replay.motion.local[i].matrix() - r.indexed.motion.local[i].matrix())
                               .cwiseAbs()
                               .maxCoeff());
    require(r.exact.motion.local[i].matrix().isApprox(r.indexed.motion.local[i].matrix(), 1e-10),
            "Indexed runtime changes exact result");
  }
  require(mismatch == 0, "Reset replay mismatch");
  FeatureExtractorT<double> velocity = [](const MotionAsset &a, double t) {
    FeatureOptions o;
    o.positions = false;
    o.velocities = false;
    o.root_features = true;
    auto f = motion_features(a, t, o);
    return FeatureVector(f.head(3));
  };
  auto custom = build_database<double>(prepared.outputs, options, 1, {}, {}, velocity);
  r.custom = run_matching(custom, true);
  r.report = {{"database_clips", r.database.sources.size()},
              {"rows", r.database.raw.rows()},
              {"dimensions", r.database.raw.cols()},
              {"numeric_storage_bytes", index.memory_bytes()},
              {"top5_query_agreement_count", agreement},
              {"max_replay_matrix_difference", mismatch},
              {"exact", run_summary(r.exact, "exact", out)},
              {"indexed", run_summary(r.indexed, "indexed", out)},
              {"custom_velocity_features", run_summary(r.custom, "velocity", out)},
              {"custom_dimensions", custom.raw.cols()},
              {"profiles", Json::array()}};
  r.report["profiles"].push_back(encode(profile_stage(
      "feature_database", [&] { build_database<double>(prepared.outputs, options); }, 10, 2)));
  r.report["profiles"].push_back(
      encode(profile_stage("index_build", [&] { FeatureIndex rebuilt(r.database); }, 10, 2)));
  write_json(out / "normalization.json", encode(r.database.normalization));
  write_features_csv(out / "features.csv", r.database);
  write_json(out / "manifest.json", encode(manifest));
  write_json(out / "report.json", r.report);
  for (const auto &a : r.database.sources)
    save_motion(out / (a.id + ".anima"), a);
  return r;
}
} // namespace
int main(int argc, char **argv) {
  try {
    const std::filesystem::path output = argc > 1 ? argv[1] : "workflow-output";
    std::filesystem::create_directories(output / "editing");
    std::filesystem::create_directories(output / "retrieval");
    auto e = editing(output / "editing");
    auto r = retrieval(output / "retrieval");
    std::cout << "Editing: " << e.report.at("before") << " -> " << e.report.at("after")
              << "\nRetrieval: " << r.database.raw.rows() << " rows, " << r.database.raw.cols()
              << " dimensions; indexed/exact and replay agree\n";
#ifdef ANIMA_RESEARCH_VIEWER
    if (argc > 2) {
      std::string mode = argv[2];
      Viewer v;
      ViewerOptions options;
      options.width = 1280;
      options.height = 800;
      if (mode == "--edit-view" || mode == "--edit-capture" || mode == "--edit-sequence") {
        auto a = v.add_motion(e.blended, "Blended input"),
             b = v.add_motion(e.corrected, "Contact correction");
        v.set_schedule(a, e.schedule);
        v.set_schedule(b, e.schedule);
        v.set_follow(true);
        if (mode == "--edit-capture" && argc == 5) {
          options.visible = false;
          options.frame_limit = 1;
          options.capture = argv[3];
          v.set_time(std::stod(argv[4]));
          v.set_playing(false);
          options.show_controls = false;
          options.show_labels = false;
        }
        if (mode == "--edit-sequence" && argc == 4) {
          options.visible = false;
          options.frame_limit = int(e.corrected.frames());
          options.fixed_step = e.corrected.interval;
          options.sequence = argv[3];
          options.show_controls = false;
          options.show_labels = false;
        }
      } else if (mode == "--matching-view" || mode == "--matching-sequence") {
        auto n = v.add_motion(r.indexed.motion, "Indexed motion matching");
        v.set_follow(true);
        if (mode == "--matching-sequence" && argc == 4) {
          v.add_motion(r.custom.motion, "Custom velocity features");
          options.visible = false;
          options.frame_limit = int(r.indexed.motion.frames());
          options.fixed_step = r.indexed.motion.interval;
          options.sequence = argv[3];
          options.show_controls = false;
          options.show_labels = false;
        } else {
          for (const auto &source : r.database.sources)
            v.add_motion(source.motion, source.id);
          v.on_frame = [&](Viewer &viewer, double) {
            auto f = std::min(r.indexed.frames.size() - 1,
                              std::size_t(viewer.time() / r.indexed.motion.interval));
            viewer.set_search_results(n, r.indexed.queries[f], r.indexed.frames[f].candidates);
          };
        }
      } else
        throw std::invalid_argument("Unknown research viewer option");
      v.launch(options);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
