// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "staged_output.h"
#include <anima/bvh.h>
#include <anima/export_group.h>
#include <anima/kinematics.h>
#include <anima/motion.h>
#include <anima/rotations.h>
#include <cctype>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_set>

namespace anima {
namespace {
struct Tokens {
  std::istream &in;
  std::string next() {
    std::string s;
    if (!(in >> s))
      throw std::runtime_error("BVH: unexpected end of input");
    return s;
  }
  void expect(const std::string &s) {
    const auto t = next();
    if (t != s)
      throw std::runtime_error("BVH: expected '" + s + "', got '" + t + "'");
  }
  double number() {
    const auto s = next();
    std::istringstream stream(s);
    stream.imbue(std::locale::classic());
    double v;
    char extra;
    if (!(stream >> v) || (stream >> extra) || !std::isfinite(v))
      throw std::runtime_error("BVH: invalid number '" + s + "'");
    return v;
  }
  std::size_t count(std::size_t maximum) {
    const auto s = next();
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
      throw std::runtime_error("BVH: invalid count");
    std::size_t value = 0;
    for (char c : s) {
      const auto digit = static_cast<std::size_t>(c - '0');
      if (digit > maximum || value > (maximum - digit) / 10)
        throw std::runtime_error("BVH: count exceeds configured limit");
      value = value * 10 + digit;
    }
    return value;
  }
};
struct Channel {
  int axis;
  bool rotation;
};
} // namespace
Eigen::Matrix3d up_axis_basis(const std::string &axis) {
  Eigen::Vector3d up = Eigen::Vector3d::Zero();
  std::string s = axis;
  for (auto &c : s)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  double sign = 1;
  if (!s.empty() && (s.front() == '-' || s.front() == '+')) {
    sign = s.front() == '-' ? -1 : 1;
    s.erase(s.begin());
  }
  if (s.size() != 1 || s[0] < 'x' || s[0] > 'z')
    throw std::invalid_argument("Up axis must be x, y, z, -x, -y, or -z");
  up[s[0] - 'x'] = sign;
  return Eigen::Quaterniond::FromTwoVectors(up, Eigen::Vector3d::UnitY()).toRotationMatrix();
}
template <class S> std::optional<std::string> detect_bvh_up_axis(const SampledMotionT<S> &m) {
  validate(m);
  auto find = [&](std::initializer_list<const char *> aliases) {
    int result = -1;
    for (std::size_t j = 0; j < m.skeleton->size(); ++j) {
      std::string name = m.skeleton->joints()[j].name;
      const auto prefix = name.find_last_of(":|");
      if (prefix != std::string::npos)
        name.erase(0, prefix + 1);
      std::string clean;
      for (unsigned char c : name)
        if (std::isalnum(c))
          clean += char(std::tolower(c));
      for (const char *alias : aliases)
        if (clean == alias) {
          if (result >= 0)
            return -1;
          result = int(j);
        }
    }
    return result;
  };
  int hips = find({"hips", "hip", "pelvis"});
  if (hips < 0)
    hips = find({"root"});
  const int head = find({"head"});
  const int left = find({"leftfoot", "lfoot", "leftankle", "lankle"});
  const int right = find({"rightfoot", "rfoot", "rightankle", "rankle"});
  if (hips < 0 || head < 0 || left < 0 || right < 0)
    return {};
  auto rest = joint_positions(rest_pose(m.skeleton));
  const Vec3<S> torso = rest[head] - rest[hips];
  if (torso.norm() < S(1e-8))
    return {};
  Eigen::Index axis;
  torso.cwiseAbs().maxCoeff(&axis);
  Vec3<S> up = Vec3<S>::Zero();
  up[axis] = torso[axis] < 0 ? S(-1) : S(1);
  auto agrees = [&](const auto &p) {
    for (const Vec3<S> &v :
         {Vec3<S>(p[head] - p[hips]), Vec3<S>(p[hips] - p[left]), Vec3<S>(p[hips] - p[right])})
      if (v.norm() < S(1e-8) || v.normalized().dot(up) < S(.85))
        return false;
    return true;
  };
  if (torso.normalized().dot(up) < S(.95) || !agrees(rest))
    return {};
  const std::size_t count = std::min<std::size_t>(9, m.frames());
  if (!count)
    return {};
  std::size_t agreement = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto f = count == 1 ? 0 : i * (m.frames() - 1) / (count - 1);
    if (agrees(joint_positions(sample(m, m.start + f * m.interval))))
      ++agreement;
  }
  if (agreement * 5 < count * 4)
    return {};
  return std::string(up[axis] < 0 ? "-" : "") + char('x' + axis);
}
template <class S> SampledMotionT<S> read_bvh(std::istream &input, const BvhOptions &options) {
  if (!std::isfinite(options.unit_scale) || options.unit_scale <= 0 || !options.basis.allFinite() ||
      !(options.basis.transpose() * options.basis).isApprox(Eigen::Matrix3d::Identity(), 1e-8) ||
      options.max_joints == 0 ||
      options.max_joints > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("BVH: invalid import options");
  Tokens t{input};
  t.expect("HIERARCHY");
  t.expect("ROOT");
  std::vector<JointT<S>> joints;
  std::vector<std::vector<Channel>> channels;
  const Mat3<S> basis = options.basis.cast<S>();
  std::function<void(int, bool, int)> read_joint;
  read_joint = [&](int parent, bool end, int depth) {
    if (depth > 256 || joints.size() >= options.max_joints)
      throw std::runtime_error("BVH: hierarchy exceeds configured limits");
    const int index = static_cast<int>(joints.size());
    std::string name;
    if (end) {
      t.expect("Site");
      name = joints[parent].name + "__end_" + std::to_string(index);
    } else
      name = t.next();
    joints.push_back({name, parent, {}, end, {}});
    channels.emplace_back();
    t.expect("{");
    t.expect("OFFSET");
    Vec3<S> offset;
    for (int k = 0; k < 3; ++k)
      offset[k] = static_cast<S>(t.number() * options.unit_scale);
    joints[index].rest.translation = basis * offset;
    if (end) {
      t.expect("}");
      return;
    }
    t.expect("CHANNELS");
    const auto count = t.count(6);
    std::unordered_set<std::string> used;
    for (std::size_t i = 0; i < count; ++i) {
      const auto channel = t.next();
      if (!used.insert(channel).second)
        throw std::runtime_error("BVH: repeated channel");
      const int axis =
          channel[0] == 'X' ? 0 : (channel[0] == 'Y' ? 1 : (channel[0] == 'Z' ? 2 : -1));
      const auto suffix = channel.substr(1);
      if (axis < 0 || (suffix != "position" && suffix != "rotation"))
        throw std::runtime_error("BVH: unsupported channel '" + channel + "'");
      channels[index].push_back({axis, suffix == "rotation"});
    }
    for (;;) {
      const auto token = t.next();
      if (token == "}")
        return;
      if (token == "JOINT")
        read_joint(index, false, depth + 1);
      else if (token == "End")
        read_joint(index, true, depth + 1);
      else
        throw std::runtime_error("BVH: unexpected hierarchy token '" + token + "'");
    }
  };
  read_joint(-1, false, 0);
  t.expect("MOTION");
  t.expect("Frames:");
  const auto frames = t.count(options.max_frames);
  if (frames == 0 || frames > options.max_transforms / joints.size())
    throw std::runtime_error("BVH: invalid frame count or storage limit exceeded");
  t.expect("Frame");
  t.expect("Time:");
  const double dt = t.number();
  if (dt <= 0)
    throw std::runtime_error("BVH: frame interval must be positive");
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  m.interval = dt;
  m.local.resize(frames * m.skeleton->size());
  const S radians = static_cast<S>(std::acos(-1.0) / 180.0);
  for (std::size_t f = 0; f < frames; ++f)
    for (std::size_t j = 0; j < m.skeleton->size(); ++j) {
      auto &x = m.frame(f)[j];
      Vec3<S> translation = Vec3<S>::Zero();
      Quat<S> rotation = Quat<S>::Identity();
      for (const auto &c : channels[j]) {
        const S value = static_cast<S>(t.number());
        if (c.rotation)
          rotation =
              rotation * Quat<S>(Eigen::AngleAxis<S>(value * radians, Vec3<S>::Unit(c.axis)));
        else
          translation +=
              rotation * (Vec3<S>::Unit(c.axis) * (value * static_cast<S>(options.unit_scale)));
      }
      x.translation = m.skeleton->joints()[j].rest.translation + basis * translation;
      x.rotation =
          normalized(Quat<S>(Mat3<S>(basis * rotation.toRotationMatrix() * basis.transpose())));
    }
  std::string trailing;
  if (input >> trailing)
    throw std::runtime_error("BVH: extra data after declared motion frames");
  if (input.bad())
    throw std::runtime_error("BVH: input read failure");
  validate(m);
  quaternion_continuity(m);
  return m;
}
template <class S>
SampledMotionT<S> load_bvh(const std::filesystem::path &path, const BvhOptions &options) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("Cannot open BVH: " + path.string());
  auto m = read_bvh<S>(input, options);
  m.name = path.stem().string();
  return m;
}
template <class S> void write_bvh(std::ostream &output, const SampledMotionT<S> &m) {
  validate(m);
  if (m.start != 0 || !m.events.empty() || !m.morph_weights.empty())
    throw std::invalid_argument("BVH cannot store absolute start times, events, or morph weights");
  const auto &joints = m.skeleton->joints();
  int root = -1;
  std::vector<std::vector<int>> children(joints.size());
  for (std::size_t j = 0; j < joints.size(); ++j) {
    const auto &x = joints[j];
    if (!x.labels.empty())
      throw std::invalid_argument("BVH cannot preserve semantic joint labels");
    if (x.parent < 0) {
      if (root >= 0 || x.end_site)
        throw std::invalid_argument("BVH requires one non-End-Site root");
      root = static_cast<int>(j);
    } else
      children[x.parent].push_back(static_cast<int>(j));
    if (x.name.find_first_of(" \t\r\n{}") != std::string::npos)
      throw std::invalid_argument("BVH joint name contains unsupported whitespace or braces");
    if (!x.rest.scale.isApprox(Vec3<S>::Ones(), S(1e-6)) ||
        angular_distance<S>(x.rest.rotation, Quat<S>::Identity()) > S(1e-6))
      throw std::invalid_argument("BVH cannot preserve rest rotation or scale");
    for (std::size_t f = 0; f < m.frames(); ++f) {
      const auto &a = m.frame(f)[j];
      if (!a.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
        throw std::invalid_argument("BVH cannot preserve animated scale");
      if (x.end_site && (!a.translation.isApprox(x.rest.translation, S(1e-6)) ||
                         angular_distance<S>(a.rotation, Quat<S>::Identity()) > S(1e-6)))
        throw std::invalid_argument("BVH cannot preserve animated End Sites");
    }
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<S>::max_digits10);
  out << "HIERARCHY\n";
  std::vector<int> order;
  std::function<void(int, int)> emit;
  emit = [&](int j, int depth) {
    if (depth > 256)
      throw std::invalid_argument("BVH hierarchy exceeds supported depth");
    const auto &x = joints[j];
    const std::string indent(static_cast<std::size_t>(depth) * 2, ' ');
    out << indent << (x.end_site ? "End Site" : (x.parent < 0 ? "ROOT " : "JOINT ") + x.name)
        << "\n"
        << indent << "{\n";
    const auto &p = x.rest.translation;
    out << indent << "  OFFSET " << p.x() << ' ' << p.y() << ' ' << p.z() << "\n";
    if (!x.end_site) {
      out << indent << "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n";
      order.push_back(j);
    }
    for (int child : children[j])
      emit(child, depth + 1);
    out << indent << "}\n";
  };
  emit(root, 0);
  out << "MOTION\nFrames: " << m.frames() << "\nFrame Time: " << std::setprecision(17) << m.interval
      << "\n";
  const S degrees = S(180) / static_cast<S>(std::acos(-1.0));
  for (std::size_t f = 0; f < m.frames(); ++f) {
    for (int j : order) {
      const auto &x = m.frame(f)[j];
      const Vec3<S> p = x.translation - joints[j].rest.translation;
      const Vec3<S> r = to_euler(x.rotation, {2, 0, 1}) * degrees;
      out << p.x() << ' ' << p.y() << ' ' << p.z() << ' ' << r[0] << ' ' << r[1] << ' ' << r[2]
          << ' ';
    }
    out << '\n';
  }
  output << out.str();
  if (!output)
    throw std::runtime_error("BVH write failure");
}
template <class S> void save_bvh(const std::filesystem::path &path, const SampledMotionT<S> &m) {
  std::ostringstream data;
  write_bvh(data, m); // Reject unsupported data before opening a file.
  const auto bytes = data.str();
  inspect_export_group(path, ExportGroup::BvhExchange, [&] {
    if (std::filesystem::exists(std::filesystem::symlink_status(path.string() + ".anima")))
      throw std::invalid_argument(
          "Use save_bvh_exchange to replace a BVH with an adjacent companion");
    detail::save_bytes(path, bytes.data(), bytes.size());
  });
}
#define INSTANTIATE(S)                                                                             \
  template std::optional<std::string> detect_bvh_up_axis(const SampledMotionT<S> &);               \
  template SampledMotionT<S> read_bvh(std::istream &, const BvhOptions &);                         \
  template SampledMotionT<S> load_bvh(const std::filesystem::path &, const BvhOptions &);          \
  template void write_bvh(std::ostream &, const SampledMotionT<S> &);                              \
  template void save_bvh(const std::filesystem::path &, const SampledMotionT<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
