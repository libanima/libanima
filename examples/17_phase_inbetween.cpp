// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/anima.h>
#include <anima/phase_inference.h>
#ifdef ANIMA_PHASE_VIEWER
#include <anima/viewer.h>
#endif
#include <iomanip>
#include <iostream>
using namespace anima;
namespace {
Eigen::Vector3d vector3(const Json &a) {
  return {a.at(0).get<double>(), a.at(1).get<double>(), a.at(2).get<double>()};
}
PhaseRoot root(const Json &j) {
  PhaseRoot r;
  r.transform.translation = vector3(j.at("position"));
  r.transform.rotation = Eigen::AngleAxisd(j.at("yaw").get<double>(), Eigen::Vector3d::UnitY());
  r.velocity = vector3(j.at("velocity"));
  return r;
}
PhaseFrame frame(const Json &j) {
  PhaseFrame f;
  f.root = root(j.at("root"));
  for (const auto &a : j.at("bones")) {
    Eigen::Matrix3d m;
    Transform t;
    for (int i = 0; i < 3; ++i) {
      t.translation[i] = a.at(i).at(3).get<double>();
      for (int k = 0; k < 3; ++k)
        m(i, k) = a.at(i).at(k).get<double>();
    }
    t.rotation = Eigen::Quaterniond(m).normalized();
    f.bones.push_back(t);
  }
  for (const auto &a : j.at("velocities"))
    f.velocities.push_back(vector3(a));
  return f;
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      throw std::invalid_argument(
          "Usage: anima_phase_inbetween model.onnx motion-example.json [--view | --sequence "
          "directory | --export motion.bvh | --check reference.json]");
    const auto data = read_json(argv[2]);
    if (data.at("format") != "libanima-phase-example-1")
      throw std::invalid_argument("Unknown phase example format");
    const auto &samples = data.at("frames");
    const double begin = data.at("begin"), end = data.at("end");
    const int start = int(std::llround((begin - samples.at(0).at("time").get<double>()) * 30)),
              finish = start + int(std::llround((end - begin) * 30));
    PhaseInbetweenState state;
    state.time = begin;
    state.frame = frame(samples.at(start));
    PhaseTarget target{end, frame(samples.at(finish))};
    std::vector<Joint> joints(22);
    for (int j = 0; j < 22; ++j) {
      joints[j].name = data.at("names").at(j);
      if (joints[j].name != phase_bone_names()[j])
        throw std::invalid_argument("Model bone order differs");
      joints[j].parent = data.at("parents").at(j);
      const int p = joints[j].parent;
      auto t = state.frame.bones[j];
      if (p >= 0) {
        t.translation = state.frame.bones[p].rotation.conjugate() *
                        (t.translation - state.frame.bones[p].translation);
        t.rotation = (state.frame.bones[p].rotation.conjugate() * t.rotation).normalized();
      }
      joints[j].rest = t;
    }
    std::shared_ptr<const Skeleton> skeleton = std::make_shared<const Skeleton>(joints);
    for (int i = 0; i < 61; ++i) {
      const int index = start + i - 30;
      state.trajectory[i] = root(samples.at(index).at("root"));
      for (int c = 0; c < 5; ++c) {
        state.contacts[i][c] = samples.at(std::min(start, index)).at("contacts").at(c);
        const auto &p = samples.at(std::min(start, index)).at("phases").at(c);
        PhaseChannel channel{p.at(0), p.at(1), p.at(2), p.at(3)};
        state.phases[i][c] = i <= 30 ? channel : advance_phase(channel, (i - 30) / 30.);
      }
    }
    // Only the planar root path is supplied inside the interval; body poses are generated.
    PhaseGuideT<double> guide = [&](double t) {
      std::array<PhaseRoot, 7> g;
      for (int k = 0; k < 7; ++k) {
        double alpha = std::clamp((t + k / 6. - begin) / (end - begin), 0., 1.);
        g[k].transform.translation = (1 - alpha) * state.frame.root.transform.translation +
                                     alpha * target.frame.root.transform.translation;
        g[k].transform.rotation =
            state.frame.root.transform.rotation.slerp(alpha, target.frame.root.transform.rotation);
        g[k].velocity =
            (target.frame.root.transform.translation - state.frame.root.transform.translation) /
            (end - begin);
      }
      return g;
    };
    OnnxModel model(argv[1], phase_inbetween_contract());
    PhasePredictor predict = [&](const std::vector<double> &x) {
      return predict_phase_inbetween(model, x);
    };
    if (argc == 5 && std::string(argv[3]) == "--check") {
      const auto ref = read_json(argv[4]);
      const auto x = phase_inbetween_features(state, target), y = predict(x);
      double dx = 0, dy = 0;
      for (int i = 0; i < 784; ++i)
        dx = std::max(dx, std::abs(x[i] - ref.at("features").at(i).get<double>()));
      for (int i = 0; i < 757; ++i)
        dy = std::max(dy, std::abs(y[i] - ref.at("prediction").at(i).get<double>()));
      std::cout << std::setprecision(9) << "Feature reference max error " << dx
                << "; NumPy network max error " << dy << '\n';
      if (dx > 2e-5 || dy > 2e-4)
        throw std::runtime_error("Independent phase reference mismatch");
    }
    // The supplied recording has some joint centers below its nominal ground plane.
    // Prepare feasible endpoint poses with explicit clearance before conditioning the model.
    PriorityIKOptions legs;
    legs.max_iterations = 150;
    legs.position_tolerance = 1e-5;
    for (const auto &name :
         {"LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"})
      legs.active_joints.push_back(skeleton->find_joint(name));
    IKPriority ground;
    for (const auto &name : {"LeftFoot", "LeftToe", "RightFoot", "RightToe"})
      ground.separations.push_back(
          {joint_point<double>(skeleton->find_joint(name)), Plane{}, .035, 1});
    auto ground_pose = [&](const Pose &pose) {
      IKPriority prior;
      for (const auto &t : pose.local)
        prior.reference_rotations.push_back(t.rotation);
      const auto corrected =
          solve_ik_prioritized(pose, std::vector<IKPriority>{ground, prior}, legs);
      if (!corrected.levels[0].satisfied)
        throw std::runtime_error("Cannot prepare a ground-clear endpoint");
      return corrected.pose;
    };
    auto replace_bones = [&](PhaseFrame &f, const Pose &p) {
      const auto world = forward_kinematics(p);
      for (int j = 0; j < 22; ++j) {
        f.bones[j].translation = world[j].block<3, 1>(0, 3);
        f.bones[j].rotation = Eigen::Quaterniond(world[j].block<3, 3>(0, 0)).normalized();
      }
    };
    replace_bones(state.frame, ground_pose(phase_pose(state.frame, skeleton)));
    replace_bones(target.frame, ground_pose(phase_pose(target.frame, skeleton)));
    auto result = inbetween_phases(state, target, skeleton, guide, predict);
    FrameConstraints constraints(result.motion.frames(), std::vector<IKPriority>{ground});
    TemporalOptions cleanup;
    cleanup.solver = legs;
    cleanup.acceleration_weight = .00001;
    cleanup.max_iterations = 15;
    auto corrected = refine_temporal(result.motion, constraints, cleanup);
    if (!corrected.constraints_satisfied)
      throw std::runtime_error("Generated ground constraints remain unsatisfied");
    result.motion = corrected.motion;
    SampledMotion reference;
    reference.skeleton = skeleton;
    reference.start = begin;
    reference.interval = 1. / 30.;
    double max_step = 0, min_height = 1e10, max_bone_error = 0;
    std::vector<Eigen::Vector3d> previous;
    for (int f = 0; f <= finish - start; ++f) {
      auto p = ground_pose(phase_pose(frame(samples.at(start + f)), skeleton));
      reference.local.insert(reference.local.end(), p.local.begin(), p.local.end());
      auto positions = joint_positions(sample(result.motion, begin + f / 30.));
      for (int j = 0; j < 22; ++j) {
        if (!previous.empty())
          max_step = std::max(max_step, (positions[j] - previous[j]).norm());
        min_height = std::min(min_height, positions[j].y());
        if (joints[j].parent >= 0)
          max_bone_error = std::max(max_bone_error,
                                    std::abs((positions[j] - positions[joints[j].parent]).norm() -
                                             joints[j].rest.translation.norm()));
      }
      previous = positions;
    }
    std::cout << result.motion.frames() << " generated frames; maximum joint step " << max_step
              << " m; minimum joint height " << min_height << " m; maximum bone-length deviation "
              << max_bone_error << " m\n";
    const auto first = phase_pose(state.frame, skeleton), last = phase_pose(target.frame, skeleton);
    for (int j = 0; j < 22; ++j)
      if ((result.motion.frame(0)[j].matrix() - first.local[j].matrix()).norm() > 1e-10 ||
          (result.motion.frame(result.motion.frames() - 1)[j].matrix() - last.local[j].matrix())
                  .norm() > 1e-10)
        throw std::runtime_error("Endpoint mismatch");
    if (argc >= 4) {
      const std::string mode = argv[3];
      if (mode == "--export" && argc == 5) {
        auto exported = result.motion;
        exported.start = 0; // BVH represents relative time, not the recording's absolute start.
        auto bvh_joints = skeleton->joints();
        for (auto &joint : bvh_joints)
          joint.rest.rotation.setIdentity(); // Poses already contain complete local rotations.
        exported.skeleton = std::make_shared<const Skeleton>(bvh_joints);
        save_bvh(argv[4], exported);
        const auto loaded = load_bvh<double>(argv[4]);
        for (std::size_t f = 0; f < exported.frames(); ++f) {
          const auto a = forward_kinematics(sample(exported, f * exported.interval));
          const auto b = forward_kinematics(sample(loaded, f * loaded.interval));
          for (int j = 0; j < 22; ++j)
            if ((a[j] - b[loaded.skeleton->find_joint(joints[j].name)]).norm() > 1e-6)
              throw std::runtime_error("BVH export changed the generated pose");
        }
        std::cout << "Exported BVH at time zero with identity rest rotations; sampled poses "
                     "preserved and checked after reload\n";
      }
      else if (mode == "--check" && argc == 5) {
      } else {
#ifdef ANIMA_PHASE_VIEWER
        ViewerOptions options;
        options.width = 1440;
        options.height = 800;
        options.title = "libanima | Phase-based in-betweening";
        if (mode == "--sequence" && argc == 5) {
          options.visible = false;
          options.frame_limit = int(result.motion.frames());
          options.fixed_step = 1. / 30.;
          options.sequence = argv[4];
          options.show_controls = false;
        } else if (mode != "--view" || argc != 4)
          throw std::invalid_argument("Unknown phase example option");
        Viewer viewer;
        auto shown_reference = reference, shown_result = result.motion;
        if (mode == "--sequence") {
          const auto a =
              std::vector<Transform>(shown_reference.frame(shown_reference.frames() - 1).begin(),
                                     shown_reference.frame(shown_reference.frames() - 1).end());
          const auto b =
              std::vector<Transform>(shown_result.frame(shown_result.frames() - 1).begin(),
                                     shown_result.frame(shown_result.frames() - 1).end());
          shown_reference.local.insert(shown_reference.local.end(), a.begin(), a.end());
          shown_result.local.insert(shown_result.local.end(), b.begin(), b.end());
        }
        viewer.add_motion(shown_reference, "Recording with ground clearance");
        viewer.add_motion(shown_result, "Generated transition with ground clearance");
        viewer.set_color(0, {.49f, .53f, .59f});
        viewer.set_color(1, {.26f, .43f, .63f});
        viewer.fit_camera();
        auto camera = viewer.camera();
        Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e10), hi = -lo;
        for (const auto *clip : {&reference, &result.motion})
          for (std::size_t f = 0; f < clip->frames(); ++f)
            for (const auto &p : joint_positions(sample(*clip, clip->start + f * clip->interval))) {
              lo = lo.cwiseMin(p);
              hi = hi.cwiseMax(p);
            }
        camera.center = ((lo + hi) * .5).cast<float>();
        camera.distance = float((hi - lo).norm() * 1.5);
        camera.yaw = .4f;
        camera.pitch = .25f;
        viewer.set_camera(camera);
        viewer.set_playing(true);
        options.throw_on_render_error = true;
        viewer.launch(options);
#else
        throw std::invalid_argument("Enable the viewer to display the phase example");
#endif
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
