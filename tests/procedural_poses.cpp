// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include "../examples/humanoid_walk.h"
#include <iostream>
using namespace anima;
int main() {
  try {
    double minimum_elbow = 1e9, minimum_knee = 1e9;
    for (const std::string kind : {"humanoid", "humanoid-hands"})
      for (double speed : {0., .25, .65}) {
        auto fixture = examples::locomotion(kind, speed, 3, 60);
        auto &motion = fixture.motion;
        for (std::size_t f = 0; f < motion.frames(); ++f) {
          auto pose = sample(motion, f * motion.interval);
          auto points = joint_positions(pose);
          auto world = forward_kinematics(pose);
          for (const std::string side : {"Right", "Left"}) {
            const int shoulder = motion.skeleton->find_joint(side + "Shoulder"),
                      elbow = motion.skeleton->find_joint(side + "Elbow"),
                      wrist = motion.skeleton->find_joint(side + "Wrist");
            // For this rig, +Z in the shoulder frame is the flexion direction.
            // This signed test distinguishes forward bending from a geometrically
            // reachable but backwards elbow. Distance/penetration tests cannot.
            Eigen::Vector3d forearm =
                world[shoulder].block<3, 3>(0, 0).transpose() * (points[wrist] - points[elbow]);
            minimum_elbow = std::min(minimum_elbow, forearm.z());
          }
          for (const auto &leg : fixture.legs) {
            const Eigen::Vector3d line = (points[leg[2]] - points[leg[0]]).normalized();
            const Eigen::Vector3d bend =
                points[leg[1]] - points[leg[0]] - line * line.dot(points[leg[1]] - points[leg[0]]);
            minimum_knee =
                std::min(minimum_knee, bend.dot(pose.local[0].rotation * Eigen::Vector3d::UnitZ()));
          }
        }
      }
    if (minimum_elbow < .03 || minimum_knee <= .01)
      throw std::runtime_error("Procedural humanoid elbow or knee bends backwards");
    double minimum_surface = 1e9, maximum_stance_gap = 0, maximum_step = 0;
    for (bool hands : {false, true})
      for (double speed : {.25, .65, 1.}) {
        examples::HumanoidWalkOptions options;
        options.speed = speed;
        auto fixture = examples::humanoid_walk(options, 2.2, 120, hands);
        std::vector<Eigen::Vector3d> previous;
        for (std::size_t f = 0; f < fixture.motion.frames(); ++f) {
          const double time = f*fixture.motion.interval;
          const auto pose = sample(fixture.motion, time);
          const auto points = joint_positions(pose);
          const auto world = forward_kinematics(pose);
          if (!previous.empty())
            for (std::size_t j = 0; j < points.size(); ++j)
              maximum_step = std::max(maximum_step, (points[j]-previous[j]).norm());
          previous = points;
          for (int foot : fixture.feet) {
            const int toe = pose.skeleton->find_joint(
                pose.skeleton->joints()[foot].name == "RightAnkle" ? "RightToe" : "LeftToe");
            double bottom = std::min(points[foot].y(), points[toe].y()) -
                            stick_geometry(*pose.skeleton).bone_radii[toe];
            minimum_surface = std::min(minimum_surface, bottom);
            for (const auto &event : fixture.motion.events)
              if (event.name == pose.skeleton->joints()[foot].name+" stance" &&
                  time >= event.begin && time <= event.end)
                maximum_stance_gap = std::max(maximum_stance_gap, std::abs(bottom));
          }
          for (const auto &chain : fixture.legs) {
            for (int j : {chain[1], chain[2]})
              if ((pose.local[j].translation-pose.skeleton->joints()[j].rest.translation).norm() > 1e-12)
                throw std::runtime_error("Walk stretches leg bones");
            const Eigen::Vector3d line = (points[chain[2]]-points[chain[0]]).normalized();
            const Eigen::Vector3d bend = points[chain[1]]-points[chain[0]] -
                line*line.dot(points[chain[1]]-points[chain[0]]);
            if (bend.dot(pose.local[0].rotation*Eigen::Vector3d::UnitZ()) < .01)
              throw std::runtime_error("Walk knee bends backwards");
          }
          for (const std::string side : {"Left", "Right"}) {
            int shoulder = pose.skeleton->find_joint(side+"Shoulder");
            int elbow = pose.skeleton->find_joint(side+"Elbow");
            int wrist = pose.skeleton->find_joint(side+"Wrist");
            Eigen::Vector3d forearm = world[shoulder].block<3,3>(0,0).transpose() *
                (points[wrist]-points[elbow]);
            if (forearm.z() < .02)
              throw std::runtime_error("Walk elbow bends backwards");
          }
        }
      }
    if (minimum_surface < -1e-8 || maximum_stance_gap > 1e-8 || maximum_step > .06)
      throw std::runtime_error("Walk surface contact or temporal continuity failed: " +
          std::to_string(minimum_surface)+", "+std::to_string(maximum_stance_gap)+", "+std::to_string(maximum_step));
    // The previous gait passed contact and joint-step tests but snapped near
    // knee extension. Check the actual angular trajectory and key boundaries.
    auto dense = examples::humanoid_walk({}, 2.2, 240);
    auto keyed = examples::humanoid_walk({}, 1.1, 60);
    auto clip = examples::humanoid_walk_clip(keyed.motion);
    double maximum_knee_acceleration = 0, maximum_velocity_jump = 0;
    for (const auto &leg : dense.legs) {
      std::vector<double> angles;
      for (std::size_t f = 0; f < dense.motion.frames(); ++f) {
        const auto x = joint_positions(sample(dense.motion,f*dense.motion.interval));
        const Eigen::Vector3d thigh = (x[leg[1]]-x[leg[0]]).normalized();
        const Eigen::Vector3d shin = (x[leg[2]]-x[leg[1]]).normalized();
        angles.push_back(std::acos(std::clamp(thigh.dot(shin),-1.,1.)));
      }
      for (std::size_t f = 1; f+1 < angles.size(); ++f)
        maximum_knee_acceleration = std::max(maximum_knee_acceleration,
            std::abs(angles[f+1]-2*angles[f]+angles[f-1])/
            (dense.motion.interval*dense.motion.interval));
    }
    for (std::size_t f = 0; f < keyed.motion.frames(); ++f) {
      const double t = f*keyed.motion.interval, epsilon = 1e-5;
      const auto a = joint_positions(sample(keyed.motion,t));
      const auto b = joint_positions(sample(dense.motion,t));
      for (std::size_t j = 0; j < a.size(); ++j)
        if ((a[j]-b[j]).norm() > 1e-9)
          throw std::runtime_error("Walk changes with export duration or frame rate");
      if (f == 0 || f+1 == keyed.motion.frames()) continue;
      const auto before = joint_positions(sample(clip,t-epsilon));
      const auto at = joint_positions(sample(clip,t));
      const auto after = joint_positions(sample(clip,t+epsilon));
      for (std::size_t j = 0; j < at.size(); ++j)
        maximum_velocity_jump = std::max(maximum_velocity_jump,
            ((after[j]-at[j])-(at[j]-before[j])).norm()/epsilon);
    }
    if (maximum_knee_acceleration > 120 || maximum_velocity_jump > .005)
      throw std::runtime_error("Walk knee acceleration or key velocity is discontinuous: " +
          std::to_string(maximum_knee_acceleration)+", "+std::to_string(maximum_velocity_jump));
    std::cout << "Minimum forward forearm component " << minimum_elbow
              << " m; minimum forward knee offset " << minimum_knee << " m\n"
              << "Walk lowest surface " << minimum_surface << " m; stance gap "
              << maximum_stance_gap << " m; maximum 120 Hz joint step " << maximum_step << " m\n"
              << "Maximum knee acceleration " << maximum_knee_acceleration
              << " rad/s^2; key velocity mismatch " << maximum_velocity_jump << " m/s\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
