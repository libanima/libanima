// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/acclaim.h>
#include <anima/kinematics.h>
#include <cctype>
#include <fstream>
#include <set>
#include <sstream>
namespace anima {
namespace {
void need(bool ok, const std::string &what) {
  if (!ok)
    throw std::runtime_error("ASF/AMC: " + what);
}
std::string lower(std::string s) {
  for (auto &c : s)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}
std::vector<std::string> words(std::string s) {
  s = s.substr(0, s.find('#'));
  for (auto &c : s)
    if (c == '(' || c == ')')
      c = ' ';
  std::istringstream in(s);
  std::vector<std::string> out;
  std::string word;
  while (in >> word)
    out.push_back(word);
  return out;
}
double number(const std::string &s) {
  std::size_t n = 0;
  double d = std::stod(s, &n);
  need(n == s.size() && std::isfinite(d), "invalid finite number: " + s);
  return d;
}
std::vector<std::vector<std::string>> lines(std::istream &in, std::size_t limit) {
  std::vector<std::vector<std::string>> out;
  std::string s;
  std::size_t bytes = 0;
  while (std::getline(in, s)) {
    need(s.size() < limit && bytes <= limit - s.size() - 1, "file byte budget exceeded");
    bytes += s.size() + 1;
    auto w = words(s);
    if (!w.empty())
      out.push_back(std::move(w));
  }
  need(!in.bad(), "input read failure");
  return out;
}
Eigen::Vector3d triple(const std::vector<std::string> &w) {
  need(w.size() >= 4, "expected three coordinates");
  return {number(w[1]), number(w[2]), number(w[3])};
}
int axis(char c) {
  auto p = std::string("xyz").find(char(std::tolower(static_cast<unsigned char>(c))));
  need(p != std::string::npos, "invalid axis");
  return int(p);
}
Eigen::Quaterniond euler(const Eigen::Vector3d &v, const std::string &order, double scale) {
  need(order.size() == 3, "axis order must contain XYZ once each");
  std::set<int> used;
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  for (char c : order) {
    int a = axis(c);
    need(used.insert(a).second, "duplicate axis");
    q = Eigen::Quaterniond(Eigen::AngleAxisd(v[a] * scale, Eigen::Vector3d::Unit(a))) * q;
  }
  return q.normalized();
}
void channels(const std::vector<std::string> &dof, bool root) {
  std::set<std::string> used;
  for (const auto &s : dof) {
    if (s == "l")
      need(!root, "length is a bone channel");
    else {
      need(s.size() == 2 && (s[0] == 'r' || s[0] == 't'), "unsupported DOF: " + s);
      axis(s[1]);
    }
    need(used.insert(s).second, "duplicate DOF: " + s);
  }
}
struct Bone {
  std::string name, order = "xyz", parent;
  Eigen::Vector3d direction = Eigen::Vector3d::Zero(), angles = Eigen::Vector3d::Zero();
  double length = 0;
  std::vector<std::string> dof;
  std::vector<std::pair<double, double>> limits;
  bool direction_set = false, length_set = false;
};
} // namespace
template <class S> AcclaimRigT<S> read_asf(std::istream &in, const AsfOptions &o) {
  need(o.max_joints > 0 && o.max_file_bytes > 0 && std::isfinite(o.length_unit_meters) &&
           o.length_unit_meters > 0 && o.basis.allFinite() &&
           (o.basis.transpose() * o.basis).isApprox(Eigen::Matrix3d::Identity(), 1e-8),
       "invalid ASF options");
  auto rows = lines(in, o.max_file_bytes);
  Bone root;
  root.name = "root";
  root.dof = {"tx", "ty", "tz", "rx", "ry", "rz"};
  std::vector<Bone> bones{root};
  std::map<std::string, int> names{{"root", 0}};
  std::vector<std::vector<std::string>> hierarchy;
  std::string section;
  bool inside = false, limits = false, have_version = false;
  double length_scale = 1, angle_scale = std::acos(-1.) / 180.;
  Eigen::Vector3d root_position = Eigen::Vector3d::Zero();
  Bone bone;
  auto add_limits = [&](const std::vector<std::string> &w, std::size_t start) {
    need((w.size() - start) % 2 == 0, "invalid limit pair");
    for (auto k = start; k < w.size(); k += 2) {
      auto a = number(w[k]), b = number(w[k + 1]);
      need(a <= b, "reversed DOF limits");
      bone.limits.push_back({a, b});
    }
  };
  for (const auto &w : rows) {
    auto key = lower(w[0]);
    if (key[0] == ':') {
      need(!inside, "section inside unfinished bone");
      section = key;
      limits = false;
      if (key == ":version") {
        need(w.size() == 2 && w[1] == "1.10", "only ASF 1.10 is supported");
        have_version = true;
      } else
        need(key == ":name" || key == ":units" || key == ":documentation" || key == ":root" ||
                 key == ":bonedata" || key == ":hierarchy",
             "unsupported ASF section: " + key);
      continue;
    }
    if (section == ":units") {
      if (key == "length") {
        need(w.size() == 2, "invalid length scale");
        length_scale = number(w[1]);
      } else if (key == "angle") {
        need(w.size() == 2, "invalid angle units");
        auto unit = lower(w[1]);
        need(unit == "deg" || unit == "rad", "unknown angle units");
        angle_scale = unit == "deg" ? std::acos(-1.) / 180. : 1.;
      } else
        need(key == "mass", "unsupported unit: " + key);
    } else if (section == ":root") {
      if (key == "order") {
        bones[0].dof.clear();
        for (std::size_t k = 1; k < w.size(); ++k)
          bones[0].dof.push_back(lower(w[k]));
      } else if (key == "axis") {
        need(w.size() == 2, "invalid root axis order");
        bones[0].order = lower(w[1]);
      } else if (key == "position")
        root_position = triple(w);
      else if (key == "orientation")
        bones[0].angles = triple(w);
      else
        need(false, "unsupported root field: " + key);
    } else if (section == ":bonedata") {
      if (key == "begin") {
        need(!inside, "nested bone");
        inside = true;
        bone = Bone{};
        limits = false;
      } else if (key == "end") {
        need(inside && !bone.name.empty() && bone.direction_set && bone.length_set,
             "incomplete bone");
        need(bones.size() < o.max_joints, "joint budget exceeded");
        need(names.emplace(bone.name, int(bones.size())).second, "duplicate bone name");
        need(bone.limits.empty() || bone.limits.size() == bone.dof.size(), "DOF/limits mismatch");
        channels(bone.dof, false);
        bones.push_back(bone);
        inside = false;
        limits = false;
      } else {
        need(inside, "bone field outside begin/end");
        if (key == "id") {
          need(w.size() == 2, "invalid bone id");
          number(w[1]);
          limits = false;
        } else if (key == "name") {
          need(w.size() == 2, "invalid bone name");
          bone.name = w[1];
          limits = false;
        } else if (key == "direction") {
          bone.direction = triple(w);
          bone.direction_set = true;
          limits = false;
        } else if (key == "length") {
          need(w.size() == 2, "invalid bone length");
          bone.length = number(w[1]);
          need(bone.length >= 0, "negative bone length");
          bone.length_set = true;
          limits = false;
        } else if (key == "axis") {
          need(w.size() == 5, "invalid bone axis");
          bone.angles = triple(w);
          bone.order = lower(w[4]);
          limits = false;
        } else if (key == "dof") {
          for (std::size_t k = 1; k < w.size(); ++k)
            bone.dof.push_back(lower(w[k]));
          limits = false;
        } else if (key == "limits") {
          limits = true;
          add_limits(w, 1);
        } else if (limits)
          add_limits(w, 0);
        else
          need(false, "unsupported bone field: " + key);
      }
    } else if (section == ":hierarchy") {
      if (key != "begin" && key != "end")
        hierarchy.push_back(w);
    }
  }
  need(have_version && !inside && bones.size() > 1, "incomplete ASF skeleton");
  need(std::isfinite(length_scale) && length_scale > 0, "invalid ASF length scale");
  const double scale = o.unit_scale.value_or(o.length_unit_meters / length_scale);
  need(std::isfinite(scale) && scale > 0, "invalid source-to-metre scale");
  channels(bones[0].dof, true);
  for (const auto &row : hierarchy) {
    need(names.count(row[0]), "unknown hierarchy parent: " + row[0]);
    for (std::size_t k = 1; k < row.size(); ++k) {
      need(names.count(row[k]) && row[k] != "root", "unknown/root child: " + row[k]);
      auto &b = bones[names.at(row[k])];
      need(b.parent.empty(), "multiple parents");
      b.parent = row[0];
    }
  }
  AcclaimRigT<S> out;
  out.unit_scale = scale;
  out.angle_scale = angle_scale;
  out.declared_length_scale = length_scale;
  out.basis = o.basis;
  std::vector<JointT<S>> joints;
  std::vector<bool> children(bones.size(), false);
  const auto basis = o.basis.template cast<S>().eval();
  for (std::size_t i = 0; i < bones.size(); ++i) {
    const auto &b = bones[i];
    JointT<S> j;
    j.name = b.name;
    need(i == 0 || !b.parent.empty(), "bone missing from hierarchy: " + b.name);
    j.parent = i == 0 ? -1 : names.at(b.parent);
    Eigen::Vector3d offset = root_position;
    if (i) {
      const auto &p = bones[j.parent];
      offset = p.direction * p.length;
      children[j.parent] = true;
    }
    j.rest.translation = (o.basis * offset * scale).template cast<S>();
    joints.push_back(j);
    AcclaimBoneT<S> channel;
    channel.name = b.name;
    channel.channels = b.dof;
    channel.length = b.length;
    channel.direction = (o.basis * b.direction).template cast<S>();
    channel.limits = b.limits;
    channel.axis = euler(b.angles, b.order, angle_scale).template cast<S>();
    out.bones.push_back(channel);
  }
  for (std::size_t i = 1; i < bones.size(); ++i)
    if (!children[i] && (bones[i].length > 0 || std::find(bones[i].dof.begin(), bones[i].dof.end(),
                                                          "l") != bones[i].dof.end())) {
      need(joints.size() < o.max_joints, "joint budget exceeded including endpoints");
      JointT<S> j;
      j.name = bones[i].name + "_end";
      while (names.count(j.name))
        j.name += "_";
      names[j.name] = int(joints.size());
      j.parent = int(i);
      j.end_site = true;
      j.rest.translation =
          (basis * (bones[i].direction * bones[i].length * scale).template cast<S>()).eval();
      joints.push_back(j);
      AcclaimBoneT<S> end;
      end.name = j.name;
      out.bones.push_back(end);
    }
  out.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  return out;
}
template <class S>
SampledMotionT<S> read_amc(std::istream &in, const AcclaimRigT<S> &rig, const AmcOptions &o) {
  need(rig.skeleton && rig.bones.size() == rig.skeleton->size(), "invalid ASF rig");
  need(std::isfinite(o.fps) && o.fps > 0 && o.max_frames > 0 && o.max_transforms > 0,
       "invalid AMC options");
  auto rows = lines(in, o.max_file_bytes);
  SampledMotionT<S> out;
  out.skeleton = rig.skeleton;
  out.interval = 1 / o.fps;
  std::map<std::string, int> names;
  for (std::size_t i = 0; i < rig.bones.size(); ++i)
    names[rig.bones[i].name] = int(i);
  std::vector<std::vector<double>> values;
  for (const auto &bone : rig.bones) {
    auto &v = values.emplace_back(bone.channels.size(), 0);
    for (std::size_t k = 0; k < bone.channels.size(); ++k)
      if (bone.channels[k] == "l")
        v[k] = bone.length;
  }
  bool fully = false, active = false;
  double angles = rig.angle_scale;
  std::set<int> seen;
  long long current = 0, first = 0, previous = 0, stride = 0;
  auto commit = [&] {
    if (!active)
      return;
    if (fully)
      for (std::size_t j = 0; j < rig.bones.size(); ++j)
        need(rig.bones[j].channels.empty() || seen.count(int(j)),
             "fully specified frame omits " + rig.bones[j].name);
    need(out.frames() < o.max_frames && rig.bones.size() <= o.max_transforms - out.local.size(),
         "AMC frame/transform budget exceeded");
    const std::size_t extra =
        o.fill_missing_frames && previous ? std::size_t(current - previous) : 1;
    need(extra <= o.max_frames - out.frames() &&
             extra <= (o.max_transforms - out.local.size()) / rig.bones.size(),
         "AMC interpolated frame budget exceeded");
    auto pose = rest_pose(rig.skeleton);
    std::vector<std::optional<S>> lengths(rig.bones.size());
    const auto b = rig.basis.template cast<S>().eval();
    for (std::size_t j = 0; j < rig.bones.size(); ++j) {
      Quat<S> q = Quat<S>::Identity();
      Vec3<S> t = Vec3<S>::Zero();
      for (std::size_t k = 0; k < rig.bones[j].channels.size(); ++k) {
        const auto &name = rig.bones[j].channels[k];
        if (name == "l") {
          need(values[j][k] >= 0, "negative animated bone length");
          lengths[j] = S(values[j][k] * rig.unit_scale);
          continue;
        }
        int a = axis(name[1]);
        if (name[0] == 't')
          t[a] = S(values[j][k] * rig.unit_scale);
        else
          q = Quat<S>(Eigen::AngleAxis<S>(S(values[j][k] * angles), Vec3<S>::Unit(a))) * q;
      }
      const auto c = rig.bones[j].axis;
      pose.local[j].rotation =
          Quat<S>(b * (c * q * c.conjugate()).toRotationMatrix() * b.transpose()).normalized();
      pose.local[j].translation += b * (j ? c * t : t);
    }
    for (auto j : rig.skeleton->traversal()) {
      int parent = rig.skeleton->joints()[j].parent;
      if (parent >= 0 && lengths[parent])
        pose.local[j].translation += *lengths[parent] * rig.bones[parent].direction -
                                     rig.skeleton->joints()[j].rest.translation;
    }
    if (extra > 1) {
      const auto last = out.local.size() - pose.local.size();
      for (std::size_t f = 1; f < extra; ++f) {
        const S w = S(double(f) / extra);
        for (std::size_t j = 0; j < pose.local.size(); ++j) {
          const auto &a = out.local[last + j], &b = pose.local[j];
          TransformT<S> t;
          t.translation = (S(1) - w) * a.translation + w * b.translation;
          t.rotation = a.rotation.slerp(w, b.rotation).normalized();
          out.local.push_back(t);
        }
      }
    }
    out.local.insert(out.local.end(), pose.local.begin(), pose.local.end());
    previous = current;
  };
  for (const auto &w : rows) {
    auto key = lower(w[0]);
    if (key[0] == ':') {
      need(!active, "AMC directives must precede frames");
      if (key == ":fully-specified")
        fully = true;
      else if (key == ":degrees")
        angles = std::acos(-1.) / 180.;
      else if (key == ":radians")
        angles = 1;
      else
        need(false, "unsupported AMC directive: " + key);
      continue;
    }
    if (std::isdigit(static_cast<unsigned char>(w[0][0]))) {
      need(w.size() == 1, "invalid frame header");
      commit();
      std::size_t parsed = 0;
      current = std::stoll(w[0], &parsed);
      need(parsed == w[0].size() && current > previous, "frame numbers must increase");
      if (!active) {
        first = current;
        out.start = double(first - 1) / o.fps;
      } else if (o.fill_missing_frames) {
        out.interval = 1 / o.fps;
      } else if (!stride) {
        stride = current - previous;
        out.interval = double(stride) / o.fps;
      } else
        need(current - previous == stride, "irregular frame numbers cannot form a sampled motion");
      active = true;
      seen.clear();
      continue;
    }
    need(active && names.count(w[0]), "unknown bone or channel before first frame: " + w[0]);
    auto j = names.at(w[0]);
    need(seen.insert(j).second, "duplicate bone in frame");
    need(w.size() == values[j].size() + 1 && !values[j].empty(),
         "channel count mismatch for " + w[0]);
    for (std::size_t k = 1; k < w.size(); ++k)
      values[j][k - 1] = number(w[k]);
  }
  commit();
  need(active, "AMC contains no frames");
  validate(out);
  return out;
}
template <class S> AcclaimRigT<S> load_asf(const std::filesystem::path &p, const AsfOptions &o) {
  need(std::filesystem::file_size(p) <= o.max_file_bytes, "ASF byte budget exceeded");
  std::ifstream in(p);
  need(bool(in), "cannot open ASF: " + p.string());
  return read_asf<S>(in, o);
}
template <class S>
SampledMotionT<S> load_amc(const std::filesystem::path &p, const AcclaimRigT<S> &r,
                           const AmcOptions &o) {
  need(std::filesystem::file_size(p) <= o.max_file_bytes, "AMC byte budget exceeded");
  std::ifstream in(p);
  need(bool(in), "cannot open AMC: " + p.string());
  return read_amc<S>(in, r, o);
}
#define ANIMA_ACCLAIM(S)                                                                           \
  template AcclaimRigT<S> read_asf(std::istream &, const AsfOptions &);                            \
  template AcclaimRigT<S> load_asf(const std::filesystem::path &, const AsfOptions &);             \
  template SampledMotionT<S> read_amc(std::istream &, const AcclaimRigT<S> &, const AmcOptions &); \
  template SampledMotionT<S> load_amc(const std::filesystem::path &, const AcclaimRigT<S> &,       \
                                      const AmcOptions &);
ANIMA_ACCLAIM(float)
ANIMA_ACCLAIM(double)
} // namespace anima
