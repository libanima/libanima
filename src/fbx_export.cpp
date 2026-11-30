// SPDX-License-Identifier: MPL-2.0
#include "fbx_bounds_detail.h"
#include "image_export_detail.h"
#include "staged_output.h"
#include <algorithm>
#include <anima/fbx.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <variant>
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace anima {
namespace {
using Bytes = std::vector<std::uint8_t>;
using Id = std::int64_t;
using Property =
    std::variant<std::int32_t, Id, double, std::string, Bytes, std::vector<std::int32_t>,
                 std::vector<Id>, std::vector<double>, std::vector<float>>;
struct Node {
  std::string name;
  std::vector<Property> properties;
  std::vector<Node> children;
};
void require(bool value, const char *message) {
  if (!value)
    throw std::invalid_argument(std::string("FBX export: ") + message);
}
std::string typed(const std::string &name, const char *type) {
  require(name.find('\0') == std::string::npos, "embedded zero in object name");
  return name + std::string("\0\1", 2) + type;
}
Node property(std::string name, std::string type, std::vector<Property> values) {
  Node p{"P", {std::move(name), std::move(type), std::string{}, std::string("A")}, {}};
  p.properties.insert(p.properties.end(), values.begin(), values.end());
  return p;
}
Node number(const std::string &name, double value) {
  return property(name, "Number", {value});
}
Node integer(const std::string &name, int value) {
  return property(name, "int", {std::int32_t(value)});
}
Node text_property(const std::string &name, const std::string &value) {
  return property(name, "KString", {value});
}
Node vector_property(const std::string &name, const Eigen::Vector3d &v,
                     const std::string &type = "Vector3D") {
  return property(name, type, {v.x(), v.y(), v.z()});
}
template <class Derived> std::vector<double> rows(const Eigen::MatrixBase<Derived> &m) {
  std::vector<double> values;
  values.reserve(m.size());
  for (Eigen::Index r = 0; r < m.rows(); ++r)
    for (Eigen::Index c = 0; c < m.cols(); ++c)
      values.push_back(double(m(r, c)));
  return values;
}
template <class S> std::vector<double> matrix_values(const Mat4<S> &m) {
  std::vector<double> values;
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r)
      values.push_back(double(m(r, c)));
  return values;
}
Id ticks(double seconds) {
  const long double value = static_cast<long double>(seconds) * 46186158000.L;
  require(std::isfinite(seconds) &&
              std::abs(value) < static_cast<long double>(std::numeric_limits<Id>::max()) - 1,
          "time exceeds FBX clock range");
  return Id(std::llround(value));
}
Eigen::Vector3d euler(const Eigen::Quaterniond &q,
                      const std::optional<Eigen::Vector3d> &previous = {}) {
  const double pi = std::acos(-1.);
  Eigen::Vector3d a = q.toRotationMatrix().eulerAngles(2, 1, 0).reverse();
  if (previous) {
    Eigen::Vector3d b(a.x() + pi, pi - a.y(), a.z() + pi);
    for (int k = 0; k < 3; ++k) {
      a[k] += 2 * pi * std::round(((*previous)[k] - a[k]) / (2 * pi));
      b[k] += 2 * pi * std::round(((*previous)[k] - b[k]) / (2 * pi));
    }
    if ((b - *previous).squaredNorm() < (a - *previous).squaredNorm())
      a = b;
  }
  return a;
}
constexpr char source_stamp[] = "libanima/character-v1/";
std::uint64_t character_checksum(const Bytes &bytes, std::size_t field) {
  std::uint64_t hash = 14695981039346656037ull;
  for (std::size_t i = 0; i < bytes.size(); ++i)
    hash = (hash ^ ((i >= field && i - field < 16) ? '0' : bytes[i])) * 1099511628211ull;
  return hash;
}
std::size_t stamp_field(const Bytes &bytes) {
  const auto end = bytes.begin() + std::min<std::size_t>(bytes.size(), 4096);
  auto hit = std::search(bytes.begin(), end, source_stamp, source_stamp + sizeof(source_stamp) - 1);
  if (hit == end)
    return bytes.size();
  return std::size_t(hit - bytes.begin()) + sizeof(source_stamp) - 1;
}
std::string checksum_text(std::uint64_t n) {
  std::string result(16, '0');
  for (int i = 15; i >= 0; --i, n >>= 4)
    result[i] = "0123456789abcdef"[n & 15];
  return result;
}
struct Binary {
  Bytes bytes;
  std::size_t limit;
  void reserve(std::size_t count) {
    require(count <= limit && bytes.size() <= limit - count, "file byte budget exceeded");
  }
  void put(std::uint64_t v, int n) {
    reserve(n);
    for (int k = 0; k < n; ++k)
      bytes.push_back(std::uint8_t(v >> (8 * k)));
  }
  template <class T> void floating(T value) {
    require(std::isfinite(value), "nonfinite numeric property");
    using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    U bits;
    std::memcpy(&bits, &value, sizeof(T));
    put(bits, sizeof(T));
  }
  void raw(const void *p, std::size_t count) {
    reserve(count);
    const auto *b = static_cast<const std::uint8_t *>(p);
    if (count)
      bytes.insert(bytes.end(), b, b + count);
  }
  void patch(std::size_t offset, std::size_t value) {
    require(value <= std::numeric_limits<std::uint32_t>::max(),
            "FBX 7.4 node exceeds 32-bit range");
    for (int k = 0; k < 4; ++k)
      bytes[offset + k] = std::uint8_t(value >> (8 * k));
  }
  void property(const Property &property) {
    std::visit(
        [&](const auto &v) {
          using T = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<T, std::int32_t>) {
            put('I', 1);
            put(std::uint32_t(v), 4);
          } else if constexpr (std::is_same_v<T, Id>) {
            put('L', 1);
            put(std::uint64_t(v), 8);
          } else if constexpr (std::is_same_v<T, double>) {
            put('D', 1);
            floating(v);
          } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, Bytes>) {
            put(std::is_same_v<T, std::string> ? 'S' : 'R', 1);
            require(v.size() <= std::numeric_limits<std::uint32_t>::max(), "oversized property");
            put(v.size(), 4);
            raw(v.data(), v.size());
          } else {
            using V = typename T::value_type;
            const int width = sizeof(V);
            require(v.size() <= std::numeric_limits<std::uint32_t>::max() / width,
                    "oversized array");
            put(std::is_same_v<V, double>  ? 'd'
                : std::is_same_v<V, float> ? 'f'
                : std::is_same_v<V, Id>    ? 'l'
                                           : 'i',
                1);
            put(v.size(), 4);
            put(0, 4);
            put(v.size() * width, 4);
            for (const auto x : v) {
              if constexpr (std::is_floating_point_v<V>)
                floating(x);
              else
                put(std::uint64_t(x), width);
            }
          }
        },
        property);
  }
  void node(const Node &n) {
    require(n.name.size() <= 255, "oversized node name");
    const auto begin = bytes.size();
    put(0, 4);
    put(n.properties.size(), 4);
    put(0, 4);
    put(n.name.size(), 1);
    raw(n.name.data(), n.name.size());
    const auto properties_begin = bytes.size();
    for (const auto &p : n.properties)
      property(p);
    patch(begin + 8, bytes.size() - properties_begin);
    for (const auto &c : n.children)
      node(c);
    if (!n.children.empty())
      for (int k = 0; k < 13; ++k)
        put(0, 1);
    patch(begin, bytes.size());
  }
};
struct Writer {
  Id next = 1000;
  Node objects{"Objects", {}, {}}, connections{"Connections", {}, {}};
  FbxWriteReport report;
  const FbxWriteOptions &options;
  std::map<std::tuple<Id, Id, std::string>, std::size_t> curve_nodes;
  Id id() { return next++; }
  void connect(Id from, Id to, const std::string &property = {}) {
    Node n{"C", {std::string(property.empty() ? "OO" : "OP"), from, to}, {}};
    if (!property.empty())
      n.properties.push_back(property);
    connections.children.push_back(std::move(n));
  }
  void curve(Id target, Id layer, const std::string &name, const std::string &component,
             const std::vector<double> &times, const std::vector<double> &values, bool step) {
    require(values.size() == times.size() && values.size() <= options.max_keys - report.keys,
            "animation key budget exceeded");
    report.keys += values.size();
    const auto key = std::make_tuple(target, layer, name);
    auto entry = curve_nodes.find(key);
    Id node;
    if (entry == curve_nodes.end()) {
      node = id();
      curve_nodes.emplace(key, objects.children.size());
      objects.children.push_back({"AnimationCurveNode",
                                  {node, typed(name, "AnimCurveNode"), std::string{}},
                                  {{"Properties70", {}, {number(component, values.front())}}}});
      connect(node, layer);
      connect(node, target, name);
    } else {
      auto &curve_node = objects.children[entry->second];
      node = std::get<Id>(curve_node.properties.front());
      curve_node.children.front().children.push_back(number(component, values.front()));
    }
    const Id animation = id();
    connect(animation, node, component);
    std::vector<Id> time;
    for (double t : times)
      time.push_back(ticks(t));
    require(std::adjacent_find(time.begin(), time.end(), [](Id a, Id b) { return a >= b; }) ==
                time.end(),
            "animation times collapse at FBX clock precision");
    objects.children.push_back(
        {"AnimationCurve",
         {animation, typed("", "AnimCurve"), std::string{}},
         {{"Default", {values.front()}, {}},
          {"KeyVer", {std::int32_t(4009)}, {}},
          {"KeyTime", {time}, {}},
          {"KeyValueFloat", {std::vector<float>(values.begin(), values.end())}, {}},
          {"KeyAttrFlags", {std::vector<std::int32_t>{step ? 2 : 4}}, {}},
          {"KeyAttrDataFloat", {std::vector<float>{0, 0, 0, 0}}, {}},
          {"KeyAttrRefCount", {std::vector<std::int32_t>{std::int32_t(values.size())}}, {}}}});
  }
};
template <class S>
Node model(Id id, const std::string &name, const TransformT<S> &t,
           const std::string &kind = "LimbNode") {
  const Eigen::Vector3d angles = euler(t.rotation.template cast<double>()) * (180 / std::acos(-1.));
  return {"Model",
          {id, typed(name, "Model"), kind},
          {{"Version", {std::int32_t(232)}, {}},
           {"Properties70",
            {},
            {integer("RotationActive", 1), integer("RotationOrder", 0), integer("InheritType", 1),
             vector_property("Lcl Translation", t.translation.template cast<double>(),
                             "Lcl Translation"),
             vector_property("Lcl Rotation", angles, "Lcl Rotation"),
             vector_property("Lcl Scaling", t.scale.template cast<double>(), "Lcl Scaling")}},
           {"Shading", {std::int32_t(1)}, {}},
           {"Culling", {std::string("CullingOff")}, {}}}};
}
Bytes png(const Image &image) {
  require(image.width > 0 && image.height > 0 &&
              image.width <= std::numeric_limits<int>::max() / 4 &&
              std::size_t(image.width) <=
                  std::numeric_limits<std::size_t>::max() / std::size_t(image.height) / 4 &&
              image.rgba.size() == std::size_t(image.width) * image.height * 4,
          "invalid image");
  Bytes result;
  auto write = [](void *context, void *data, int size) {
    auto &out = *static_cast<Bytes *>(context);
    const auto *p = static_cast<const std::uint8_t *>(data);
    out.insert(out.end(), p, p + size);
  };
  require(stbi_write_png_to_func(write, &result, image.width, image.height, 4, image.rgba.data(),
                                 image.width * 4) != 0,
          "PNG encoding failed");
  return result;
}
} // namespace
namespace {
template <class S> struct BakedClip {
  std::vector<double> times;
  std::vector<PoseT<S>> poses;
  std::vector<std::vector<Eigen::Vector3d>> angles;
  FbxClipAccuracy report;
};
template <class S>
BakedClip<S> bake_clip(const CharacterT<S> &character, const MotionClipT<S> &clip,
                       std::map<Id, double> times, const FbxWriteOptions &options,
                       std::size_t remaining_keys, std::size_t morph_curves) {
  BakedClip<S> out;
  const auto joints = character.skeleton->size();
  std::vector<SkinnedMeshT<S>> position_meshes;
  if (options.accuracy && options.accuracy->check_vertices) {
    position_meshes = character.meshes;
    for (auto &mesh : position_meshes) {
      mesh.normals.resize(0, 0);
      mesh.tangents.resize(0, 0);
      for (auto &shape : mesh.morph_targets) {
        shape.normals.resize(0, 0);
        shape.tangents.resize(0, 0);
      }
    }
  }
  std::vector<std::array<bool, 3>> step(joints);
  std::map<int, bool> morph_step;
  for (const auto &c : clip.channels) {
    const bool held = c.interpolation == Interpolation::Step;
    if (c.property == ChannelProperty::MorphWeights)
      morph_step[c.joint] = held;
    else
      step[c.joint][c.property == ChannelProperty::Translation ? 0
                    : c.property == ChannelProperty::Rotation  ? 1
                                                               : 2] = held;
  }
  const double degrees = 180 / std::acos(-1.);
  auto quantize = [](double x) {
    const double q = double(float(x));
    require(std::isfinite(q), "curve value exceeds float precision range");
    return q;
  };
  std::size_t evaluations = 0;
  for (int pass = 0;; ++pass) {
    require(times.size() <= remaining_keys / (9 * joints + morph_curves),
            "adaptive animation key budget exceeded");
    out.times.clear();
    out.poses.clear();
    out.angles.assign(joints, {});
    out.report = {};
    out.report.clip = clip.name;
    out.report.refinements = pass;
    for (const auto &[clock, t] : times) {
      out.times.push_back(t);
      out.poses.push_back(sample(clip, t));
    }
    for (std::size_t j = 0; j < joints; ++j)
      for (const auto &p : out.poses)
        out.angles[j].push_back(
            euler(p.local[j].rotation.template cast<double>(),
                  out.angles[j].empty() ? std::optional<Eigen::Vector3d>{} : out.angles[j].back()));
    out.report.samples = out.times.size();
    if (!options.accuracy)
      return out;
    const auto &a = *options.accuracy;
    // Decode the actual float-valued Euler/TRS curves at the FBX clock times.
    auto reconstructed = [&](std::size_t left, std::size_t right, double u) {
      auto p = out.poses[left];
      auto mix = [&](double x, double y, bool held) {
        return (1 - (held ? 0 : u)) * quantize(x) + (held ? 0 : u) * quantize(y);
      };
      for (std::size_t j = 0; j < joints; ++j) {
        Eigen::Vector3d angles;
        for (int axis = 0; axis < 3; ++axis) {
          p.local[j].translation[axis] =
              S(mix(out.poses[left].local[j].translation[axis],
                    out.poses[right].local[j].translation[axis], step[j][0]));
          p.local[j].scale[axis] = S(mix(out.poses[left].local[j].scale[axis],
                                         out.poses[right].local[j].scale[axis], step[j][2]));
          angles[axis] = mix(out.angles[j][left][axis] * degrees,
                             out.angles[j][right][axis] * degrees, step[j][1]) /
                         degrees;
        }
        p.local[j].rotation =
            (Eigen::Quaterniond(Eigen::AngleAxisd(angles.z(), Eigen::Vector3d::UnitZ())) *
             Eigen::AngleAxisd(angles.y(), Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(angles.x(), Eigen::Vector3d::UnitX()))
                .template cast<S>();
      }
      std::map<int, std::vector<S>> defaults;
      for (const auto &m : character.meshes)
        if (!m.morph_targets.empty())
          defaults[m.mesh_node] = m.morph_defaults;
      for (const auto &entry : defaults) {
        const auto node = entry.first;
        const auto &fallback = entry.second;
        auto values = [&](std::size_t f) -> const std::vector<S> & {
          const auto i = out.poses[f].morph_weights.find(node);
          return i == out.poses[f].morph_weights.end() ? fallback : i->second;
        };
        const auto &x = values(left), &y = values(right);
        auto &v = p.morph_weights[node];
        v.resize(x.size());
        for (std::size_t k = 0; k < x.size(); ++k)
          v[k] = S(mix(100 * double(x[k]), 100 * double(y[k]), morph_step[node]) / 100);
      }
      return p;
    };
    std::array<double, 5> last_error{};
    auto check = [&](double t, const PoseT<S> &copy) {
      require(++evaluations <= a.max_evaluations, "accuracy evaluation budget exceeded");
      const auto original = sample(clip, t);
      const auto g0 = joint_positions(original), g1 = joint_positions(copy);
      const auto r0 = forward_rotations(original), r1 = forward_rotations(copy);
      double position = 0, orientation = 0, scale = 0, morph = 0, vertex = 0;
      for (std::size_t j = 0; j < joints; ++j) {
        position = std::max(position, double((g0[j] - g1[j]).norm()));
        orientation = std::max(orientation, double(angular_distance(r0[j], r1[j])));
        scale = std::max(
            scale, double((original.local[j].scale - copy.local[j].scale).cwiseAbs().maxCoeff()));
      }
      for (const auto &m : character.meshes) {
        if (!m.morph_targets.empty()) {
          const auto i = original.morph_weights.find(m.mesh_node);
          const auto &v = i == original.morph_weights.end() ? m.morph_defaults : i->second;
          const auto &w = copy.morph_weights.at(m.mesh_node);
          for (std::size_t k = 0; k < v.size(); ++k)
            morph = std::max(morph, std::abs(double(v[k] - w[k])));
        }
      }
      for (const auto &mesh : position_meshes) {
        const auto x = deform_mesh(mesh, original).positions, y = deform_mesh(mesh, copy).positions;
        for (Eigen::Index k = 0; k < x.rows(); ++k)
          vertex = std::max(vertex, double((x.row(k) - y.row(k)).norm()));
      }
      last_error = {position, orientation, scale, morph, vertex};
      out.report.position_error = std::max(out.report.position_error, position);
      out.report.orientation_error = std::max(out.report.orientation_error, orientation);
      out.report.scale_error = std::max(out.report.scale_error, scale);
      out.report.morph_error = std::max(out.report.morph_error, morph);
      out.report.vertex_error = std::max(out.report.vertex_error, vertex);
      return position <= a.position_tolerance && orientation <= a.orientation_tolerance &&
             scale <= a.scale_tolerance && morph <= a.morph_tolerance &&
             vertex <= a.position_tolerance;
    };
    bool keys_ok = true;
    for (std::size_t i = 0; i < out.times.size(); ++i)
      keys_ok = check(out.times[i], reconstructed(i, i, 0)) && keys_ok;
    if (a.bound_intervals) {
      out.report.position_bound = out.report.position_error;
      out.report.orientation_bound = out.report.orientation_error;
      out.report.scale_bound = out.report.scale_error;
      out.report.morph_bound = out.report.morph_error;
      out.report.vertex_bound = out.report.vertex_error;
    }
    std::vector<Id> insert;
    bool intervals_ok = true;
    for (std::size_t i = 1; i < out.times.size(); ++i) {
      const auto first = ticks(out.times[i - 1]), last = ticks(out.times[i]);
      bool ok = true;
      const double first_time = double(first) / 46186158000.,
                   last_time = double(last) / 46186158000.;
      if (!a.bound_intervals) {
        for (int k = 1; k <= a.probes_per_interval; ++k) {
          const double u = double(k) / (a.probes_per_interval + 1);
          ok = check(first_time + u * (last_time - first_time), reconstructed(i - 1, i, u)) && ok;
        }
      } else {
        out.report.interval_bounds_checked = true;
        std::vector<detail::LocalEnvelope> local(joints);
        const auto left = reconstructed(i - 1, i - 1, 0), right = reconstructed(i - 1, i, 1);
        const double duration = last_time - first_time;
        for (std::size_t j = 0; j < joints; ++j) {
          auto &l = local[j];
          l.translation.value = std::max(double(left.local[j].translation.norm()),
                                         double(right.local[j].translation.norm()));
          l.translation.speed =
              double((right.local[j].translation - left.local[j].translation).norm()) / duration;
          l.scale.value = std::max(double(left.local[j].scale.cwiseAbs().maxCoeff()),
                                   double(right.local[j].scale.cwiseAbs().maxCoeff()));
          l.scale.speed = double((right.local[j].scale - left.local[j].scale).norm()) / duration;
          if (!step[j][1]) {
            for (int axis = 0; axis < 3; ++axis)
              l.rotation.angular_speed += std::abs(quantize(out.angles[j][i][axis] * degrees) -
                                                   quantize(out.angles[j][i - 1][axis] * degrees)) /
                                          (degrees * duration);
            l.rotation.angular_acceleration = l.rotation.angular_speed * l.rotation.angular_speed;
          }
        }
        std::map<int, detail::CurveEnvelope> morphs;
        for (const auto &entry : left.morph_weights) {
          auto &r = morphs[entry.first];
          const auto &v = right.morph_weights.at(entry.first);
          for (std::size_t k = 0; k < v.size(); ++k) {
            r.value += std::max(std::abs(double(entry.second[k])), std::abs(double(v[k])));
            r.speed += std::abs(double(v[k] - entry.second[k])) / duration;
          }
        }
        const auto encoded = detail::export_envelope(character, local, morphs, a.check_vertices);
        std::vector<double> cuts{first_time, last_time};
        for (int k = 1; k <= a.probes_per_interval; ++k)
          cuts.push_back(first_time + double(k) / (a.probes_per_interval + 1) * duration);
        for (const auto &channel : clip.channels)
          for (double t : channel.times)
            if (t > first_time && t < last_time)
              cuts.push_back(t);
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        for (std::size_t k = 1; k < cuts.size(); ++k) {
          const double lo = cuts[k - 1], hi = cuts[k], upper = std::nextafter(hi, lo), h = hi - lo;
          ok = check(lo, reconstructed(i - 1, i, (lo - first_time) / duration)) && ok;
          const auto e0 = last_error;
          ok = check(upper, reconstructed(i - 1, i, (upper - first_time) / duration)) && ok;
          const auto e1 = last_error;
          const auto source = detail::source_envelope(character, clip, lo, hi, a.check_vertices);
          const double pad = 128 * std::numeric_limits<S>::epsilon() *
                             std::max(source.magnitude, encoded.magnitude);
          const double factor = h * h / 8;
          const double position =
              std::max(e0[0], e1[0]) + (source.position + encoded.position) * factor + pad;
          const double rotation_matrix = 2 * std::sqrt(2.) * std::sin(std::max(e0[1], e1[1]) / 2) +
                                         (source.rotation + encoded.rotation) * factor + pad;
          const double orientation =
              std::isfinite(rotation_matrix)
                  ? 2 * std::asin(std::clamp(rotation_matrix / (2 * std::sqrt(2.)), 0., 1.))
                  : std::numeric_limits<double>::infinity();
          const double scale = std::max(e0[2], e1[2]) + source.scale * factor +
                               8 * std::numeric_limits<S>::epsilon();
          const double morph = std::max(e0[3], e1[3]) + source.morph * factor +
                               8 * std::numeric_limits<S>::epsilon();
          const double vertex =
              a.check_vertices
                  ? std::max(e0[4], e1[4]) + (source.vertex + encoded.vertex) * factor + pad
                  : 0;
          out.report.position_bound = std::max(out.report.position_bound, position);
          out.report.orientation_bound = std::max(out.report.orientation_bound, orientation);
          out.report.scale_bound = std::max(out.report.scale_bound, scale);
          out.report.morph_bound = std::max(out.report.morph_bound, morph);
          out.report.vertex_bound = std::max(out.report.vertex_bound, vertex);
          ok = ok && std::isfinite(position) && std::isfinite(orientation) &&
               std::isfinite(scale) && std::isfinite(morph) && std::isfinite(vertex) &&
               position <= a.position_tolerance && orientation <= a.orientation_tolerance &&
               scale <= a.scale_tolerance && morph <= a.morph_tolerance &&
               vertex <= a.position_tolerance;
        }
      }
      intervals_ok = intervals_ok && ok;
      if (!ok && last - first > 1)
        insert.push_back(first + (last - first) / 2);
    }
    out.report.evaluations = evaluations;
    out.report.tolerances_met = keys_ok && intervals_ok;
    out.report.interval_bounds_checked = a.bound_intervals;
    out.report.interval_bounds_met = a.bound_intervals && out.report.tolerances_met;
    if (out.report.tolerances_met || !keys_ok || pass == a.max_refinements || insert.empty()) {
      if (!out.report.tolerances_met && a.require_tolerance) {
        std::ostringstream message;
        message << "FBX export: accuracy request unmet for " << clip.name << " (position "
                << out.report.position_error << " m, orientation " << out.report.orientation_error
                << " rad, scale " << out.report.scale_error << ", morph " << out.report.morph_error
                << ", vertex " << out.report.vertex_error << " m; position interval bound "
                << out.report.position_bound << " m, orientation bound "
                << out.report.orientation_bound << " rad)";
        throw std::invalid_argument(message.str());
      }
      return out;
    }
    for (Id clock : insert)
      times.emplace(clock, double(clock) / 46186158000.);
  }
}
} // namespace
template <class S>
FbxWriteReport save_fbx(const std::filesystem::path &path, const CharacterT<S> &character,
                        const FbxWriteOptions &options) {
  validate(character);
  require(std::isfinite(options.bake_rate) && options.bake_rate > 0 && options.max_keys > 0 &&
              options.max_keys <= std::size_t(std::numeric_limits<std::int32_t>::max()) &&
              options.max_file_bytes > 0 &&
              options.max_file_bytes <= std::numeric_limits<std::uint32_t>::max(),
          "invalid export settings");
  if (options.accuracy) {
    const auto &a = *options.accuracy;
    for (double tolerance :
         {a.position_tolerance, a.orientation_tolerance, a.scale_tolerance, a.morph_tolerance})
      require(std::isfinite(tolerance) && tolerance > 0,
              "accuracy tolerances must be finite and positive");
    require(a.probes_per_interval >= 1 && a.probes_per_interval <= 64 && a.max_refinements >= 0 &&
                a.max_refinements <= 24 && a.max_evaluations > 0,
            "invalid accuracy sampling budget");
  }
  Writer w{1000, {"Objects", {}, {}}, {"Connections", {}, {}}, {}, options};
  const auto &joints = character.skeleton->joints();
  std::vector<Id> nodes;
  for (std::size_t j = 0; j < joints.size(); ++j)
    nodes.push_back(w.id());
  for (std::size_t j = 0; j < joints.size(); ++j) {
    auto node = model(nodes[j], joints[j].name, joints[j].rest);
    auto &p = node.children[1].children;
    p.push_back(integer("anima_joint_index", int(j)));
    if (character.source_node_names.size() == joints.size())
      p.push_back(text_property("anima_source_name", character.source_node_names[j]));
    p.push_back(integer("anima_end_site", joints[j].end_site));
    p.push_back(integer("anima_label_count", int(joints[j].labels.size())));
    for (std::size_t k = 0; k < joints[j].labels.size(); ++k)
      p.push_back(text_property("anima_label_" + std::to_string(k), joints[j].labels[k]));
    w.objects.children.push_back(std::move(node));
    w.connect(nodes[j], joints[j].parent < 0 ? 0 : nodes[joints[j].parent]);
    const Id attribute = w.id();
    w.objects.children.push_back(
        {"NodeAttribute",
         {attribute, typed(joints[j].name, "NodeAttribute"), std::string("LimbNode")},
         {{"TypeFlags", {std::string("Skeleton")}, {}},
          {"Properties70", {}, {number("Size", 1)}}}});
    w.connect(attribute, nodes[j]);
  }
  struct Morph {
    int node;
    std::size_t column;
    Id channel;
    double default_weight;
  };
  std::vector<Morph> morphs;
  const auto rest = forward_kinematics(rest_pose(character.skeleton));
  for (std::size_t index = 0; index < character.meshes.size(); ++index) {
    const auto &m = character.meshes[index];
    require(m.positions.rows() <= std::numeric_limits<std::int32_t>::max(), "too many vertices");
    const Id geometry = w.id(), mesh_node = w.id(), material = w.id();
    const auto name = m.name.empty() ? "mesh_" + std::to_string(index) : m.name;
    auto attachment = model<S>(mesh_node, name, TransformT<S>{}, "Mesh");
    attachment.children[1].children.push_back(integer("anima_geometry_attachment", 1));
    w.objects.children.push_back(std::move(attachment));
    w.connect(mesh_node, nodes[m.mesh_node]);
    w.connect(geometry, mesh_node);
    w.connect(material, mesh_node);
    Node mesh{
        "Geometry",
        {geometry, typed(name, "Geometry"), std::string("Mesh")},
        {{"GeometryVersion", {std::int32_t(124)}, {}}, {"Vertices", {rows(m.positions)}, {}}}};
    std::vector<std::int32_t> indices;
    for (Eigen::Index f = 0; f < m.triangles.rows(); ++f)
      for (int k = 0; k < 3; ++k)
        indices.push_back(k == 2 ? -m.triangles(f, k) - 1 : m.triangles(f, k));
    mesh.children.push_back({"PolygonVertexIndex", {indices}, {}});
    Node layer{"Layer", {std::int32_t(0)}, {{"Version", {std::int32_t(100)}, {}}}};
    auto attribute = [&](const std::string &type, const std::string &array, Matrix<S> values) {
      if (!values.size())
        return;
      mesh.children.push_back({type,
                               {std::int32_t(0)},
                               {{"Version", {std::int32_t(101)}, {}},
                                {"Name", {std::string("map1")}, {}},
                                {"MappingInformationType", {std::string("ByVertice")}, {}},
                                {"ReferenceInformationType", {std::string("Direct")}, {}},
                                {array, {rows(values)}, {}}}});
      layer.children.push_back(
          {"LayerElement", {}, {{"Type", {type}, {}}, {"TypedIndex", {std::int32_t(0)}, {}}}});
    };
    attribute("LayerElementNormal", "Normals", m.normals);
    auto uv = m.texcoords;
    if (uv.size())
      uv.col(1) = S(1) - uv.col(1).array();
    attribute("LayerElementUV", "UV", uv);
    attribute("LayerElementColor", "Colors", m.colors);
    mesh.children.push_back({"LayerElementMaterial",
                             {std::int32_t(0)},
                             {{"Version", {std::int32_t(101)}, {}},
                              {"Name", {std::string{}}, {}},
                              {"MappingInformationType", {std::string("AllSame")}, {}},
                              {"ReferenceInformationType", {std::string("IndexToDirect")}, {}},
                              {"Materials", {std::vector<std::int32_t>{0}}, {}}}});
    layer.children.push_back({"LayerElement",
                              {},
                              {{"Type", {std::string("LayerElementMaterial")}, {}},
                               {"TypedIndex", {std::int32_t(0)}, {}}}});
    mesh.children.push_back(std::move(layer));
    w.objects.children.push_back(std::move(mesh));
    const auto color = m.material.base_color;
    w.objects.children.push_back(
        {"Material",
         {material, typed(name, "Material"), std::string{}},
         {{"Version", {std::int32_t(102)}, {}},
          {"ShadingModel", {std::string("phong")}, {}},
          {"Properties70",
           {},
           {vector_property("DiffuseColor", color.template head<3>(), "Color"),
            number("DiffuseFactor", 1), number("Opacity", color.w()),
            number("TransparencyFactor", 1 - color.w()),
            number("Shininess", 100 * std::pow(1 - m.material.roughness, 2)),
            number("ReflectionFactor", m.material.metallic),
            number("libanima_metallic", m.material.metallic),
            number("libanima_roughness", m.material.roughness),
            integer("libanima_alpha_mode", int(m.material.alpha_mode)),
            number("libanima_alpha_cutoff", m.material.alpha_cutoff),
            integer("libanima_double_sided", m.material.double_sided),
            integer("libanima_unlit", m.material.unlit),
            integer("libanima_wrap_s", m.material.wrap_s),
            integer("libanima_wrap_t", m.material.wrap_t),
            integer("libanima_mag_filter", m.material.mag_filter)}}}});
    if (m.material.base_color_image) {
      const Id video = w.id(), texture = w.id();
      const std::string filename = "texture_" + std::to_string(index) + ".png";
      w.objects.children.push_back({"Video",
                                    {video, typed(filename, "Video"), std::string("Clip")},
                                    {{"Type", {std::string("Clip")}, {}},
                                     {"Filename", {filename}, {}},
                                     {"RelativeFilename", {filename}, {}},
                                     {"Content", {png(*m.material.base_color_image)}, {}}}});
      w.objects.children.push_back({"Texture",
                                    {texture, typed(filename, "Texture"), std::string{}},
                                    {{"Type", {std::string("TextureVideoClip")}, {}},
                                     {"Version", {std::int32_t(202)}, {}},
                                     {"FileName", {filename}, {}},
                                     {"RelativeFilename", {filename}, {}},
                                     {"Properties70",
                                      {},
                                      {text_property("UVSet", "map1"), integer("UseMaterial", 1),
                                       integer("WrapModeU", m.material.wrap_s == 33071),
                                       integer("WrapModeV", m.material.wrap_t == 33071)}}}});
      w.connect(video, texture);
      w.connect(texture, material, "DiffuseColor");
    }
    if (!m.joint_nodes.empty()) {
      const Id skin = w.id();
      w.objects.children.push_back(
          {"Deformer",
           {skin, typed(name, "Deformer"), std::string("Skin")},
           {{"Version", {std::int32_t(101)}, {}}, {"SkinningType", {std::string("Linear")}, {}}}});
      w.connect(skin, geometry);
      for (std::size_t k = 0; k < m.joint_nodes.size(); ++k) {
        std::vector<std::int32_t> vertices;
        std::vector<double> weights;
        for (Eigen::Index v = 0; v < m.weights.rows(); ++v)
          if (m.weights(v, k) > 0) {
            vertices.push_back(std::int32_t(v));
            weights.push_back(double(m.weights(v, k)));
          }
        const Id cluster = w.id();
        w.objects.children.push_back(
            {"Deformer",
             {cluster, typed(name, "SubDeformer"), std::string("Cluster")},
             {{"Version", {std::int32_t(100)}, {}},
              {"Indexes", {vertices}, {}},
              {"Weights", {weights}, {}},
              {"Transform", {matrix_values(m.inverse_bind[k])}, {}},
              {"TransformLink", {matrix_values(rest[m.joint_nodes[k]])}, {}}}});
        w.connect(cluster, skin);
        w.connect(nodes[m.joint_nodes[k]], cluster);
      }
    }
    if (!m.morph_targets.empty()) {
      const Id blend = w.id();
      w.objects.children.push_back({"Deformer",
                                    {blend, typed(name, "Deformer"), std::string("BlendShape")},
                                    {{"Version", {std::int32_t(100)}, {}}}});
      w.connect(blend, geometry);
      for (std::size_t k = 0; k < m.morph_targets.size(); ++k) {
        const auto &shape = m.morph_targets[k];
        const Id target = w.id(), channel = w.id();
        std::vector<std::int32_t> vertices;
        for (Eigen::Index v = 0; v < m.positions.rows(); ++v)
          vertices.push_back(std::int32_t(v));
        Node node{"Geometry",
                  {target, typed("shape_" + std::to_string(k), "Geometry"), std::string("Shape")},
                  {{"Version", {std::int32_t(100)}, {}},
                   {"Indexes", {vertices}, {}},
                   {"Vertices",
                    {shape.positions.size() ? rows(shape.positions)
                                            : std::vector<double>(m.positions.size(), 0)},
                    {}}}};
        if (shape.normals.size())
          node.children.push_back({"Normals", {rows(shape.normals)}, {}});
        w.objects.children.push_back(std::move(node));
        w.objects.children.push_back(
            {"Deformer",
             {channel, typed("shape_" + std::to_string(k), "SubDeformer"),
              std::string("BlendShapeChannel")},
             {{"Version", {std::int32_t(100)}, {}},
              {"DeformPercent", {100 * double(m.morph_defaults[k])}, {}},
              {"Properties70", {}, {number("DeformPercent", 100 * double(m.morph_defaults[k]))}},
              {"FullWeights", {std::vector<double>{100}}, {}}}});
        w.connect(target, channel);
        w.connect(channel, blend);
        morphs.push_back({m.mesh_node, k, channel, double(m.morph_defaults[k])});
      }
    }
    if (m.material.normal_image || m.material.metallic_roughness_image)
      w.report.warnings.push_back(
          name + ": this FBX writer exports base-color textures and scalar material factors.");
    if (m.tangents.size() || std::any_of(m.morph_targets.begin(), m.morph_targets.end(),
                                         [](const auto &t) { return t.tangents.size() > 0; }))
      w.report.warnings.push_back(name +
                                  ": tangent frames are regenerated by the receiving application");
    w.report.warnings.push_back(
        name +
        ": Phong preview approximates metallic/roughness; exact "
        "material factors, alpha mode, sidedness, unlit, and sampler settings are retained in "
        "libanima properties. Other applications may ignore these properties.");
  }
  for (std::size_t take = 0; take < character.clips.size(); ++take) {
    const auto &clip = character.clips[take];
    const Id stack = w.id(), layer = w.id();
    Node properties{"Properties70",
                    {},
                    {property("LocalStart", "KTime", {ticks(clip.start)}),
                     property("LocalStop", "KTime", {ticks(clip.end)}),
                     property("ReferenceStart", "KTime", {ticks(clip.start)}),
                     property("ReferenceStop", "KTime", {ticks(clip.end)}),
                     integer("anima_event_count", int(clip.events.size()))}};
    if (auto at = character.clip_contact_annotations.find(take);
        at != character.clip_contact_annotations.end())
      properties.children.push_back(text_property("anima_contacts", at->second));
    for (std::size_t k = 0; k < clip.events.size(); ++k) {
      const auto key = "anima_event_" + std::to_string(k);
      properties.children.push_back(text_property(key + "_name", clip.events[k].name));
      properties.children.push_back(number(key + "_begin", clip.events[k].begin));
      properties.children.push_back(number(key + "_end", clip.events[k].end));
    }
    w.objects.children.push_back({"AnimationStack",
                                  {stack, typed(clip.name, "AnimStack"), std::string{}},
                                  {std::move(properties)}});
    w.objects.children.push_back(
        {"AnimationLayer", {layer, typed("BaseLayer", "AnimLayer"), std::string{}}, {}});
    w.connect(layer, stack);
    // The FBX clock is integral. A source key computed as f * dt and the
    // corresponding baking key f / rate can differ in double arithmetic while
    // representing the same FBX tick. Merge the grid in clock space, preferring
    // source times. Distinct keys within one source channel must remain distinct.
    std::map<Id, double> times{{ticks(clip.start), clip.start}, {ticks(clip.end), clip.end}};
    require(clip.end == clip.start || ticks(clip.end) > ticks(clip.start),
            "clip duration is shorter than one FBX clock tick");
    const double count = std::ceil((clip.end - clip.start) * options.bake_rate);
    require(std::isfinite(count) && count <= double(options.max_keys), "sample budget exceeded");
    for (std::size_t f = 0; f < std::size_t(count); ++f) {
      const double t = clip.start + f / options.bake_rate;
      if (t < clip.end)
        times.emplace(ticks(t), t);
    }
    for (const auto &channel : clip.channels) {
      std::optional<Id> previous;
      for (double t : channel.times)
        if (t >= clip.start && t <= clip.end) {
          const auto clock = ticks(t);
          require(!previous || clock > *previous,
                  "distinct source keys collapse at FBX clock precision");
          previous = clock;
          times[clock] = t;
        }
    }
    auto baked = bake_clip(character, clip, std::move(times), options,
                           options.max_keys - w.report.keys, morphs.size());
    const auto &sample_times = baked.times;
    const auto &poses = baked.poses;
    if (options.accuracy) {
      w.report.accuracy.push_back(baked.report);
      if (!baked.report.tolerances_met)
        w.report.warnings.push_back("Requested export accuracy was not reached for " + clip.name);
    }
    for (std::size_t j = 0; j < joints.size(); ++j) {
      const auto &angles = baked.angles[j];
      for (int property_index = 0; property_index < 3; ++property_index) {
        const auto type = property_index == 0   ? ChannelProperty::Translation
                          : property_index == 1 ? ChannelProperty::Rotation
                                                : ChannelProperty::Scale;
        const std::string name = property_index == 0   ? "Lcl Translation"
                                 : property_index == 1 ? "Lcl Rotation"
                                                       : "Lcl Scaling";
        const auto source =
            std::find_if(clip.channels.begin(), clip.channels.end(),
                         [&](const auto &c) { return c.joint == int(j) && c.property == type; });
        const bool step =
            source != clip.channels.end() && source->interpolation == Interpolation::Step;
        for (int axis = 0; axis < 3; ++axis) {
          std::vector<double> values;
          for (std::size_t f = 0; f < poses.size(); ++f)
            values.push_back(property_index == 0   ? double(poses[f].local[j].translation[axis])
                             : property_index == 1 ? angles[f][axis] * (180 / std::acos(-1.))
                                                   : double(poses[f].local[j].scale[axis]));
          w.curve(nodes[j], layer, name, std::string("d|") + "XYZ"[axis], sample_times, values,
                  step);
        }
      }
    }
    for (const auto &morph : morphs) {
      const auto source =
          std::find_if(clip.channels.begin(), clip.channels.end(), [&](const auto &c) {
            return c.joint == morph.node && c.property == ChannelProperty::MorphWeights;
          });
      const bool step =
          source != clip.channels.end() && source->interpolation == Interpolation::Step;
      std::vector<double> values;
      for (const auto &p : poses) {
        const auto found = p.morph_weights.find(morph.node);
        if (found != p.morph_weights.end())
          values.push_back(100 * double(found->second.at(morph.column)));
        else {
          values.push_back(100 * morph.default_weight);
        }
      }
      w.curve(morph.channel, layer, "DeformPercent", "d|DeformPercent", sample_times, values, step);
    }
  }
  std::vector<Node> document;
  document.push_back(
      {"FBXHeaderExtension",
       {},
       {{"FBXHeaderVersion", {std::int32_t(1003)}, {}},
        {"FBXVersion", {std::int32_t(7400)}, {}},
        {"Creator", {std::string("libanima")}, {}},
        {"AnimaCharacterSignature", {std::string(source_stamp) + std::string(16, '0')}, {}}}});
  document.push_back({"GlobalSettings",
                      {},
                      {{"Version", {std::int32_t(1000)}, {}},
                       {"Properties70",
                        {},
                        {integer("UpAxis", 1), integer("UpAxisSign", 1), integer("FrontAxis", 2),
                         integer("FrontAxisSign", 1), integer("CoordAxis", 0),
                         integer("CoordAxisSign", 1), number("UnitScaleFactor", 100),
                         integer("TimeMode", 14), number("CustomFrameRate", options.bake_rate)}}}});
  std::map<std::string, int> counts;
  for (const auto &node : w.objects.children)
    ++counts[node.name];
  Node definitions{"Definitions",
                   {},
                   {{"Version", {std::int32_t(100)}, {}},
                    {"Count", {std::int32_t(w.objects.children.size())}, {}}}};
  for (const auto &[name, count] : counts)
    definitions.children.push_back({"ObjectType", {name}, {{"Count", {std::int32_t(count)}, {}}}});
  document.push_back(std::move(definitions));
  document.push_back(std::move(w.objects));
  document.push_back(std::move(w.connections));
  Binary binary{{}, options.max_file_bytes};
  const char header[] = "Kaydara FBX Binary  \0\x1a\0";
  binary.raw(header, 23);
  binary.put(7400, 4);
  for (const auto &node : document)
    binary.node(node);
  for (int k = 0; k < 13; ++k)
    binary.put(0, 1);
  const std::uint8_t footer[] = {0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66,
                                 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e};
  binary.raw(footer, 16);
  do {
    binary.put(0, 1);
  } while (binary.bytes.size() % 16);
  binary.put(7400, 4);
  for (int k = 0; k < 120; ++k)
    binary.put(0, 1);
  const std::uint8_t end[] = {0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e,
                              0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b};
  binary.raw(end, 16);
  const auto field = stamp_field(binary.bytes);
  require(binary.bytes.size() - field >= 16, "missing character fingerprint");
  const auto checksum = checksum_text(character_checksum(binary.bytes, field));
  std::copy(checksum.begin(), checksum.end(), binary.bytes.begin() + field);
  detail::save_bytes(path, binary.bytes.data(), binary.bytes.size());
  w.report.bytes = binary.bytes.size();
  return std::move(w.report);
}
bool fbx_character_export_matches(const std::filesystem::path &path, std::size_t max_bytes) {
  const auto size = std::filesystem::file_size(path);
  if (size > max_bytes)
    return false;
  Bytes data(static_cast<std::size_t>(size), 0);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char *>(data.data()), data.size()))
    return false;
  const auto field = stamp_field(data);
  if (data.size() - field < 16)
    return false;
  const auto stored = checksum_text(character_checksum(data, field));
  return std::equal(stored.begin(), stored.end(), data.begin() + field);
}
template FbxWriteReport save_fbx(const std::filesystem::path &, const CharacterT<float> &,
                                 const FbxWriteOptions &);
template FbxWriteReport save_fbx(const std::filesystem::path &, const CharacterT<double> &,
                                 const FbxWriteOptions &);
namespace detail {
std::vector<std::uint8_t> material_png(const Image &image) {
  return png(image);
}
} // namespace detail
} // namespace anima
