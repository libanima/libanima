// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <iostream>
#include <set>
using namespace anima;
void require(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
template <class F> void rejects(F call) {
  bool rejected = false; try { call(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "Invalid gait input accepted");
}
double segment_distance(const Eigen::Vector3d &a, const Eigen::Vector3d &b,
                        const Eigen::Vector3d &c, const Eigen::Vector3d &d) {
  const Eigen::Vector3d u = b - a, v = d - c, w = a - c;
  double A = u.squaredNorm(), B = u.dot(v), C = v.squaredNorm(), D = u.dot(w), E = v.dot(w),
         best = 1e100;
  auto candidate = [&](double t, double s) {
    best = std::min(best, (w + std::clamp(t, 0., 1.) * u - std::clamp(s, 0., 1.) * v).norm());
  };
  if (A < 1e-20 || C < 1e-20) {
    candidate(A > 0 ? -D / A : 0, 0);
    candidate(0, C > 0 ? E / C : 0);
    return best;
  }
  candidate(0, E / C);
  candidate(1, (B + E) / C);
  candidate(-D / A, 0);
  candidate((B - D) / A, 1);
  const double det = A * C - B * B;
  if (det > 1e-20) {
    const double t = (B * E - C * D) / det, s = (A * E - B * D) / det;
    if (t >= 0 && t <= 1 && s >= 0 && s <= 1)
      candidate(t, s);
  }
  return best;
}
int main() {
  try {
    double worst_drift = 0, worst_residual = 0, lowest = 1e9;
    for (const std::string kind : {"quadruped", "trex"}) {
      auto fixture = examples::locomotion(kind, 0, 1, 30);
      auto rig = setup_gait(sample(fixture.motion, 0), fixture.feet);
      for (int preset = 0; preset < (kind == "quadruped" ? 3 : 2); ++preset) {
        auto pattern = kind == "quadruped" ? quadruped_gait(QuadrupedGait(preset))
                                            : biped_gait(BipedGait(preset));
        for (double period : {.65, .8, 1.1}) {
          GaitOptions o; o.period = period; o.speed = .45; o.foot_lift = .12;
          o.body_bounce = .015; o.phase = .13;
          auto motion = generate_gait(rig, pattern, 3, 60, o);
          auto radii = stick_geometry(*motion.skeleton).joint_radii;
          for (int frame = 0; frame <= 180; ++frame) {
            double t = frame / 60.; auto state = sample_gait(rig, pattern, t, o);
            auto positions = joint_positions(state.pose);
            auto later = joint_positions(sample_gait(rig, pattern, t + period, o).pose);
            for (std::size_t j = 0; j < positions.size(); ++j) {
              require((later[j] - positions[j] - rig.forward * (o.speed * period)).norm() < 1e-7,
                      "Gait is not periodic up to root translation");
              lowest = std::min(lowest, positions[j].y() - radii[j]);
            }
            for (std::size_t i = 0; i < rig.limbs.size(); ++i) {
              worst_residual = std::max(worst_residual, double(state.residuals[i]));
              // A point strictly inside stance must remain fixed as the root advances.
              if (state.phases[i] < pattern.duty_factor[i] - .001 / period) {
                auto next = joint_positions(sample_gait(rig, pattern, t + .001, o).pose);
                int foot = rig.limbs[i].chain[2];
                worst_drift = std::max(worst_drift, (positions[foot] - next[foot]).norm());
              }
              for (std::size_t j = 0; j < state.pose.local.size(); ++j)
                if (int(j) != rig.root)
                  require(state.pose.local[j].translation.isApprox(rig.calibration.local[j].translation, 1e-12),
                          "Gait changed local bone lengths");
            }
          }
          // Every exported interval corresponds to support, and retiming moves events with poses.
          auto fast = retime(motion, 1.5);
          require(fast.events.size() == motion.events.size(), "Retime lost stance intervals");
          for (std::size_t i = 0; i < motion.events.size(); ++i) {
            auto &event = motion.events[i];
            int foot = motion.skeleton->find_joint(event.name.substr(0, event.name.size() - 7));
            auto index = std::find(fixture.feet.begin(), fixture.feet.end(), foot) - fixture.feet.begin();
            require(sample_gait(rig, pattern, (event.begin + event.end) / 2, o).stance[index],
                    "Event disagrees with generated support");
            require(std::abs(fast.events[i].begin * 1.5 - event.begin) < 1e-12,
                    "Stance time was not retimed");
          }
        }
      }
      GaitOptions o;
      auto p = kind == "quadruped" ? quadruped_gait(QuadrupedGait::Gallop) : biped_gait(BipedGait::Run);
      o.speed = 10; require(!sample_gait(rig, p, 0, o).reached, "Unreachable gait reported success");
      o.speed = .4; o.period = 0; rejects([&]{ sample_gait(rig, p, 0, o); });
      o.period = 1; p.duty_factor[0] = 1; rejects([&]{sample_gait(rig, p, 0, o);});
      rejects([&]{setup_gait(rig.calibration, {fixture.feet[0], fixture.feet[0]});});
    }
    // Inspect every stored sample of the five tutorial settings, including
    // capsule clearance between nonadjacent rendered bones.
    double clearance = 1e9;
    for (const std::string kind : {"quadruped", "trex"}) {
      auto fixture = examples::locomotion(kind, 0, 1, 30);
      auto rig = setup_gait(sample(fixture.motion, 0), fixture.feet);
      auto geometry = stick_geometry(*fixture.motion.skeleton);
      auto &joints = fixture.motion.skeleton->joints();
      for (int preset = 0; preset < (kind == "quadruped" ? 3 : 2); ++preset) {
        auto pattern = kind == "quadruped" ? quadruped_gait(QuadrupedGait(preset)) : biped_gait(BipedGait(preset));
        GaitOptions options; options.body_bounce = .015;
        options.period = preset == 0 ? 1.1 : kind == "quadruped" ? .8 : .7;
        options.speed = preset == 0 ? .45 : kind == "trex" ? .8 : preset == 1 ? .65 : .75;
        options.foot_lift = kind == "quadruped" ? .12 : .14;
        auto motion = generate_gait(rig, pattern, 8, 30, options);
        for (std::size_t f = 0; f < motion.frames(); ++f) {
          auto p = joint_positions(sample(motion, f * motion.interval));
          for (std::size_t a = 0; a < joints.size(); ++a) {
            require(p[a].y() >= geometry.joint_radii[a] - 1e-8, "Tutorial joint crosses floor");
            int pa = joints[a].parent;
            if (pa < 0) continue;
            for (std::size_t b = a + 1; b < joints.size(); ++b) {
              int pb = joints[b].parent;
              if (pb < 0 || pa == pb || pa == int(b) || pb == int(a)) continue;
              double gap = segment_distance(p[pa], p[a], p[pb], p[b]) -
                  std::min(geometry.bone_radii[pa], geometry.bone_radii[a]) -
                  std::min(geometry.bone_radii[pb], geometry.bone_radii[b]);
              clearance = std::min(clearance, gap);
            }
          }
        }
      }
    }
    require(clearance >= -1e-8, "Tutorial rendered bones intersect");
    auto gallop = quadruped_gait(QuadrupedGait::Gallop);
    require(gallop.touchdown[2] < gallop.touchdown[3] && gallop.touchdown[3] < gallop.touchdown[0] &&
            gallop.touchdown[0] < gallop.touchdown[1], "Transverse gallop touchdown order changed");
    require(worst_drift < 1e-7 && worst_residual < 1e-7 && lowest > -1e-7,
            "Stance, reach, or ground clearance failed");
    std::cout << "Maximum stance drift " << worst_drift << "; IK residual " << worst_residual
              << "; minimum rendered joint ground clearance " << lowest
              << "; tutorial nonadjacent bone clearance " << clearance << '\n';
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
