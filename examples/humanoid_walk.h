// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "procedural.h"
#include "walk_timing.h"

namespace examples {
// Artistic controls for the original Y-up humanoid fixture, in metres, seconds,
// and radians. This is a kinematic walk, not captured motion or a dynamics model.
struct HumanoidWalkOptions {
  double speed = .65, period = 1.1, stance = .62;
  double foot_lift = .065, body_bounce = .012, body_sway = .025;
  double pelvis_yaw = .055, chest_counter = .075;
  double arm_swing = .30, elbow_flexion = .28;
  double heel_angle = .18, toe_angle = .42;
  double floor_height = 0;
};

inline ProceduralMotion humanoid_walk(const HumanoidWalkOptions &o = {},
                                      double duration = 4.4, double fps = 60,
                                      bool articulated_hands = false) {
  using namespace anima;
  for (double v : {o.speed, o.period, o.stance, o.foot_lift, o.body_bounce, o.body_sway,
                   o.pelvis_yaw, o.chest_counter, o.arm_swing, o.elbow_flexion,
                   o.heel_angle, o.toe_angle, o.floor_height, duration, fps})
    if (!std::isfinite(v))
      throw std::invalid_argument("Walk settings must be finite");
  if (o.speed <= 0 || o.speed > 1 || o.period < .6 || o.period > 1.8 ||
      o.stance < .5 || o.stance > .75 || o.foot_lift < 0 || o.foot_lift > .2 ||
      o.body_bounce < 0 || o.body_bounce > .04 || o.body_sway < 0 || o.body_sway > .06 ||
      std::abs(o.pelvis_yaw) > .2 || std::abs(o.chest_counter) > .3 ||
      o.arm_swing < 0 || o.arm_swing > .6 || o.elbow_flexion < .15 || o.elbow_flexion > .8 ||
      o.heel_angle < 0 || o.heel_angle > .5 || o.toe_angle < 0 || o.toe_angle > .8 ||
      duration <= 0 || duration > 60 || fps < 10 || fps > 240)
    throw std::invalid_argument("Walk settings outside the humanoid example range");
  auto result = locomotion(articulated_hands ? "humanoid-hands" : "humanoid", 0, .1, 30);
  auto &motion = result.motion;
  motion.local.clear();
  motion.events.clear();
  motion.interval = 1 / fps;
  motion.name = "procedural walk";
  const auto rest = rest_pose(motion.skeleton);
  const auto positions = joint_positions(rest);
  const auto geometry = stick_geometry(*motion.skeleton);
  const double pi = std::acos(-1.);
  auto smooth = [](double x) { x = std::clamp(x, 0., 1.); return x*x*x*(10+x*(-15+6*x)); };
  auto rx = [](double a) { return Eigen::Quaterniond(Eigen::AngleAxisd(a, Eigen::Vector3d::UnitX())); };
  auto ry = [](double a) { return Eigen::Quaterniond(Eigen::AngleAxisd(a, Eigen::Vector3d::UnitY())); };
  auto rz = [](double a) { return Eigen::Quaterniond(Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ())); };
  struct Frame { Pose pose; std::array<IKTarget, 2> targets; };
  auto make_frame = [&](double time) {
    const double cycle_phase = time / o.period;
    const double step = 2*pi*cycle_phase, support = 2*pi*(cycle_phase-o.stance/2);
    auto p = rest;
    p.local[0].translation = { -o.body_sway*std::cos(support),
        o.floor_height + .90 + o.body_bounce*std::cos(2*support), o.speed*time };
    const double yaw = o.pelvis_yaw*std::cos(step), roll = -.018*std::cos(support);
    p.local[0].rotation = ry(yaw)*rz(roll)*rx(.015);
    // Counterrotation is shared through the trunk; the head stays nearly level.
    p.local[motion.skeleton->find_joint("Spine")].rotation =
        ry(-.6*(yaw+o.chest_counter*std::cos(step)))*rz(-.65*roll)*rx(.012);
    p.local[motion.skeleton->find_joint("Chest")].rotation =
        ry(-.4*(yaw+o.chest_counter*std::cos(step)))*rz(-.35*roll);
    p.local[motion.skeleton->find_joint("Neck")].rotation =
        ry(.65*o.chest_counter*std::cos(step))*rx(-.018);
    auto world = forward_kinematics(p);
    for (int side : {-1, 1}) {
      const std::string name = side < 0 ? "Right" : "Left";
      int shoulder = motion.skeleton->find_joint(name+"Shoulder");
      int elbow = motion.skeleton->find_joint(name+"Elbow");
      const double swing = side*std::cos(step-.12);
      const Eigen::Vector3d direction(side*.10, -1, o.arm_swing*swing+.025);
      const int parent = motion.skeleton->joints()[shoulder].parent;
      p.local[shoulder].rotation = Eigen::Quaterniond(world[parent].block<3,3>(0,0)).conjugate() *
          Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d(side,0,0), direction.normalized());
      p.local[elbow].rotation = ry(-side*(o.elbow_flexion+.08*swing));
      if (articulated_hands)
        for (const auto &digit : {"Thumb", "Index", "Middle", "Ring", "Little"})
          for (const auto &part : {"Base", "Middle", "Distal"}) {
            int j = motion.skeleton->find_joint(name+digit+part);
            p.local[j].rotation = rz(-side*(std::string(digit)=="Thumb" ? .12 : .22));
          }
    }
    Frame frame{p, {}};
    world = forward_kinematics(p);
    for (std::size_t leg = 0; leg < 2; ++leg) {
      const auto &chain = result.legs[leg];
      const double offset = leg == 0 ? 0 : .5;
      const double cycle = std::floor(cycle_phase+offset), phase = cycle_phase+offset-cycle;
      const int ankle = chain[2], toe = motion.skeleton->find_joint(leg == 0 ? "RightToe" : "LeftToe");
      const double length = (positions[toe]-positions[ankle]).norm();
      // The imported example uses rigged_capsules(), whose foot is a rounded
      // bone capsule rather than the debug skeleton's larger joint spheres.
      const double radius = geometry.bone_radii[toe];
      const double anchor = o.speed*o.period*(cycle-offset+o.stance/2);
      double angle = 0, y = o.floor_height+radius, z = anchor;
      if (phase <= .12) {
        angle = -o.heel_angle*(1-smooth(phase/.12));
      } else if (phase > o.stance-.22 && phase <= o.stance) {
        angle = o.toe_angle*smooth((phase-(o.stance-.22))/.22);
        y += length*std::sin(angle);
        z += length*(1-std::cos(angle));
      } else if (phase > o.stance) {
        const double u = (phase-o.stance)/(1-o.stance), blend = smooth(u);
        angle = o.toe_angle+(-o.heel_angle-o.toe_angle)*blend;
        z += length*(1-std::cos(o.toe_angle))*(1-blend) + o.speed*o.period*blend;
        y += length*std::sin(o.toe_angle)*(1-blend) +
             o.foot_lift*64*std::pow(u*(1-u), 3);
      }
      auto &target = frame.targets[leg];
      target.joint = ankle;
      target.position = Eigen::Vector3d(positions[ankle].x(), y, z);
      target.orientation = rx(angle);
    }
    return frame;
  };
  // Inspect an entire stride even for short output requests, so the gait does
  // not change with export duration or sample rate.
  constexpr int stride_samples = 256;
  std::vector<Frame> frames;
  double lowering = 0;
  for (int f = 0; f < stride_samples; ++f) {
    auto frame = make_frame(o.period*f/stride_samples);
    const auto world = forward_kinematics(frame.pose);
    for (int leg = 0; leg < 2; ++leg) {
      const auto &chain = result.legs[leg];
      const Eigen::Vector3d hip = world[chain[0]].block<3,1>(0,3);
      const Eigen::Vector3d delta = *frame.targets[leg].position-hip;
      const double reach = .9945*((positions[chain[1]]-positions[chain[0]]).norm()+
                                 (positions[chain[2]]-positions[chain[1]]).norm());
      const double horizontal2 = delta.x()*delta.x()+delta.z()*delta.z();
      if (horizontal2 >= reach*reach)
        throw std::invalid_argument("Walk stride exceeds leg reach; reduce speed or period");
      lowering = std::max(lowering, -delta.y()-std::sqrt(reach*reach-horizontal2));
    }
    frames.push_back(std::move(frame));
  }
  Eigen::VectorXd height(stride_samples);
  std::array<walk_detail::LegPath,2> paths;
  for (int leg = 0; leg < 2; ++leg) {
    auto &path = paths[leg]; const auto &chain = result.legs[leg];
    path.vertical.resize(stride_samples); path.horizontal2.resize(stride_samples);
    path.clearance.resize(stride_samples);
    path.upper = (positions[chain[1]]-positions[chain[0]]).norm();
    path.lower = (positions[chain[2]]-positions[chain[1]]).norm();
    const int toe = motion.skeleton->find_joint(leg ? "LeftToe" : "RightToe");
    for (int f = 0; f < stride_samples; ++f) {
      const auto &frame = frames[f];
      const auto world = forward_kinematics(frame.pose);
      const Eigen::Vector3d delta = world[chain[0]].block<3,1>(0,3)-*frame.targets[leg].position;
      path.vertical[f] = delta.y()-lowering;
      path.horizontal2[f] = delta.x()*delta.x()+delta.z()*delta.z();
      const Eigen::Vector3d toe_offset = *frame.targets[leg].orientation*
                                         (positions[toe]-positions[chain[2]]);
      path.clearance[f] = frame.targets[leg].position->y()+std::min(0.,toe_offset.y())-
                          o.floor_height-geometry.bone_radii[toe];
      height[f] = frame.pose.local[0].translation.y()-lowering;
    }
  }
  const auto coordination = walk_detail::coordinate_stride(height,paths,o.period,o.stance);
  for (std::size_t f = 0; f <= std::size_t(std::floor(duration*fps)); ++f) {
    const double phase = (f/fps)/o.period;
    auto frame = make_frame(f/fps);
    auto &p = frame.pose;
    p.local[0].translation.y() += walk_detail::body_basis(phase).dot(coordination)-lowering;
    for (std::size_t leg = 0; leg < 2; ++leg) {
      frame.targets[leg].position->y() +=
          walk_detail::swing_basis(phase+(leg ? .5 : 0),o.stance).dot(coordination);
      IKOptions ik;
      ik.method = IKMethod::TwoBone;
      ik.chain = {result.legs[leg][0], result.legs[leg][1], result.legs[leg][2]};
      ik.pole_target = joint_positions(p)[ik.chain[0]] + p.local[0].rotation*Eigen::Vector3d::UnitZ();
      auto solved = solve_ik(p, {frame.targets[leg]}, ik);
      if (solved.status != SolverStatus::Converged)
        throw std::runtime_error("Procedural walk foot constraint not reached");
      p = std::move(solved.pose);
    }
    motion.local.insert(motion.local.end(), p.local.begin(), p.local.end());
  }
  for (std::size_t leg = 0; leg < 2; ++leg)
    for (int cycle = -1; cycle < int(duration/o.period)+2; ++cycle) {
      const double offset = leg == 0 ? 0 : .5;
      const double begin = std::max(0., (cycle-offset)*o.period);
      const double end = std::min(motion.end(), (cycle-offset+o.stance)*o.period);
      if (end > begin)
        motion.events.push_back({motion.skeleton->joints()[result.feet[leg]].name+" stance", begin, end});
    }
  validate(motion);
  return result;
}

// Retain continuous angular velocity between exported keys. Quaternion signs
// are aligned before differentiating, and derivatives lie in the unit-sphere
// tangent plane. This is also used for the corresponding transferred clip.
inline anima::MotionClip humanoid_walk_clip(const anima::SampledMotion &motion) {
  auto clip = anima::to_clip(motion);
  for (auto &channel : clip.channels) {
    const int n = int(channel.times.size());
    if (n < 3) continue;
    if (channel.property == anima::ChannelProperty::Rotation)
      for (int i = 1; i < n; ++i)
        if (channel.values.row(i).dot(channel.values.row(i-1)) < 0)
          channel.values.row(i) *= -1;
    channel.interpolation = anima::Interpolation::CubicSpline;
    channel.in_tangents.resizeLike(channel.values);
    for (int i = 0; i < n; ++i) {
      Eigen::RowVectorXd tangent;
      if (i == 0)
        tangent = (-3*channel.values.row(0)+4*channel.values.row(1)-channel.values.row(2))/(2*motion.interval);
      else if (i == n-1)
        tangent = (3*channel.values.row(i)-4*channel.values.row(i-1)+channel.values.row(i-2))/(2*motion.interval);
      else
        tangent = (channel.values.row(i+1)-channel.values.row(i-1))/(2*motion.interval);
      if (channel.property == anima::ChannelProperty::Rotation)
        tangent -= channel.values.row(i)*channel.values.row(i).dot(tangent);
      channel.in_tangents.row(i) = tangent;
    }
    channel.out_tangents = channel.in_tangents;
  }
  anima::validate(clip);
  return clip;
}
} // namespace examples
