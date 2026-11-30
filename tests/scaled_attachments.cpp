// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
namespace {
void require(bool b, const char *message) {
  if (!b)
    throw std::runtime_error(message);
}
template <class S> void run() {
  std::vector<JointT<S>> joints(3);
  for (int j = 0; j < 3; ++j) {
    joints[j].name = std::to_string(j);
    joints[j].parent = j - 1;
  }
  joints[0].rest.scale = {S(-1.4), S(.8), S(1.2)};
  joints[1].rest.translation = {S(.7), S(.2), S(.1)};
  joints[1].rest.scale = {S(.7), S(1.2), S(.9)};
  joints[2].rest.translation = {S(.6), S(-.1), S(.2)};
  auto skeleton = std::make_shared<const SkeletonT<S>>(joints);
  SampledMotionT<S> motion;
  motion.skeleton = skeleton;
  motion.start = 3;
  motion.interval = .025;
  ReferenceFrameT<S> moving;
  moving.times.clear();
  moving.transforms.clear();
  for (int f = 0; f <= 20; ++f) {
    auto p = rest_pose(skeleton);
    p.local[0].rotation = rotation_exp<S>({S(.1), S(.02 * f), S(.2)});
    p.local[1].rotation = rotation_exp<S>({S(.3), S(.15), S(.01 * f)});
    p.local[2].rotation = rotation_exp<S>({S(-.1), S(.005 * f), S(.05)});
    p.local[0].scale.y() += S(.08 * std::sin(f * .2));
    moving.times.push_back(motion.start + f * motion.interval);
    moving.transforms.push_back(joint_frame(p, 2));
    p.local[1].rotation =
        normalized(Quat<S>(p.local[1].rotation * rotation_exp<S>({0, S(.08), 0})));
    p.local[2].rotation =
        normalized(Quat<S>(p.local[2].rotation * rotation_exp<S>({S(-.05), 0, 0})));
    motion.local.insert(motion.local.end(), p.local.begin(), p.local.end());
  }
  motion.events = {{"grasp", 3.1, 3.4}};
  motion.morph_weights[0] = Matrix<S>::Constant(21, 1, S(.3));
  ContactScheduleT<S> schedule;
  schedule.skeleton = skeleton;
  schedule.start = motion.start;
  schedule.end = motion.end();
  AttachmentT<S> a;
  a.begin = 3.1;
  a.end = 3.4;
  a.fade_in = a.fade_out = .1;
  a.reference = moving;
  a.local_target.joint = 2;
  a.local_target.position = Vec3<S>::Zero();
  a.local_target.orientation = Quat<S>::Identity();
  a.transition = ContactTransition::PreserveContact;
  schedule.attachments = {a};
  auto p = sample(motion, 3.05);
  const auto targets = contact_targets(p, schedule, 3.05);
  const S strength = S(contact_strength(a, 3.05));
  require(targets.effective.size() == 1 && targets.effective[0].position->isApprox(
                                               Vec3<S>((1 - strength) * joint_positions(p)[2] +
                                                       strength * sample(moving, 3.05).translation),
                                               S(1e-5)),
          "Scaled approach used a non-affine position");
  require(angular_distance(
              *targets.effective[0].orientation,
              slerp(forward_rotations(p)[2], sample(moving, 3.05).rotation, strength)) < S(1e-5),
          "Scaled approach used stretch as a rotation");
  IKOptions o;
  o.max_iterations = 160;
  o.active_joints = {0, 1, 2};
  o.position_tolerance = o.orientation_tolerance = std::is_same<S, float>::value ? 2e-4 : 2e-6;
  const auto corrected = correct_contacts(motion, schedule, o);
  for (const auto &row : corrected.diagnostics)
    if (row.in_contact) {
      require(row.position_error <= S(o.position_tolerance), "Scaled moving anchor missed");
      require(row.orientation_error <= S(o.orientation_tolerance),
              "Scaled moving orientation missed");
    }
  for (std::size_t f = 0; f < motion.frames(); ++f)
    for (int j = 0; j < 3; ++j) {
      require(corrected.motion.frame(f)[j].scale == motion.frame(f)[j].scale,
              "Attachment changed scale");
      require(corrected.motion.frame(f)[j].translation == motion.frame(f)[j].translation,
              "Attachment changed offset");
    }
  require(corrected.motion.events.size() == 1 && corrected.motion.events[0].name == "grasp" &&
              corrected.motion.morph_weights.at(0) == motion.morph_weights.at(0),
          "Attachment lost metadata");
  EvaluationContextT<S> context;
  context.motion = &corrected.motion;
  context.contacts = &schedule;
  require(!evaluate_motion(context).metrics.empty(), "Scaled schedule measurement unavailable");
  const auto captured = capture_attachment(p, 2, 3.05, 3.1, 3.4, moving, true);
  const auto world = target_to_world(captured.local_target, moving, 3.05);
  require(world.position->isApprox(joint_positions(p)[2], S(1e-5)) &&
              angular_distance(*world.orientation, forward_rotations(p)[2]) < S(1e-5),
          "Scaled capture changed joint frame");
  TransformT<S> prop;
  prop.translation = {S(2), S(.3), S(-.4)};
  prop.scale = {S(1), S(2), S(3)};
  const auto attachment = capture_prop_attachment(p, 2, prop);
  require(prop_placement(p, attachment).matrix().isApprox(prop.matrix(), S(1e-5)),
          "Scaled prop capture moved prop");
  // Singular scale does not erase the rotation-channel orientation. Position
  // constraints that become unreachable still report a nonzero residual.
  for (auto &t : p.local)
    t.scale.setZero();
  require(capture_target(p, 2, true).orientation->coeffs().allFinite(), "Singular capture failed");
  require(!contact_targets(p, schedule, 3.05).effective.empty(),
          "Singular schedule target missing");
  o.method = IKMethod::CCD;
  bool rejected = false;
  try {
    (void)correct_contacts(motion, schedule, o);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Explicit rigid solver choice silently replaced");
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Scaled moving attachment checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
