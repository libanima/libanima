// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "file_edit.h"
#include "file_extension.h"
#include "staged_output.h"
#include <anima/gltf.h>
#include <nlohmann/json.hpp>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <stb_image_write.h>
namespace anima {
namespace {
using J = nlohmann::json;
using Bytes = std::vector<std::uint8_t>;
void check(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(std::string("glTF export: ") + message);
}
void put(Bytes &b, std::uint32_t v, int n = 4) {
  for (int k = 0; k < n; ++k)
    b.push_back(std::uint8_t(v >> (8 * k)));
}
std::string base64(const Bytes &b) {
  const char *chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string s;
  for (std::size_t i = 0; i < b.size(); i += 3) {
    const std::uint32_t v = (std::uint32_t(b[i]) << 16) |
                            (i + 1 < b.size() ? std::uint32_t(b[i + 1]) << 8 : 0) |
                            (i + 2 < b.size() ? b[i + 2] : 0);
    s += chars[(v >> 18) & 63];
    s += chars[(v >> 12) & 63];
    s += i + 1 < b.size() ? chars[(v >> 6) & 63] : '=';
    s += i + 2 < b.size() ? chars[v & 63] : '=';
  }
  return s;
}
struct Writer {
  J j = {{"asset", {{"version", "2.0"}, {"generator", "libanima"}}}};
  Bytes bin;
  std::size_t buffer_index = 0;
  GltfWriteReport report;
  float floating(double value) {
    const float f = float(value);
    check(std::isfinite(f), "value exceeds float precision range");
    report.max_float_absolute_error =
        std::max(report.max_float_absolute_error, std::abs(value - double(f)));
    return f;
  }
  Matrix<double> key_times(const std::vector<double> &source, double start, double end) {
    // Adjacent FBX ticks and bake samples can round to the same glTF float.
    // Reserve space from the right, then choose the closest ordered float
    // within one neighbouring float of ordinary rounding. Keep clip endpoints.
    const float infinity = std::numeric_limits<float>::infinity();
    const float limit = floating(end - start);
    std::vector<float> upper(source.size());
    for (size_t i = source.size(); i-- > 0;) {
      const float nearest = floating(source[i] - start);
      upper[i] = source[i] == end ? nearest : std::min(limit, std::nextafter(nearest, infinity));
      if (i + 1 < source.size())
        upper[i] = std::min(upper[i], std::nextafter(upper[i + 1], -infinity));
    }
    Matrix<double> out(source.size(), 1);
    for (size_t i = 0; i < source.size(); ++i) {
      const double time = source[i] - start;
      const float nearest = floating(time);
      float lower = source[i] == end ? nearest : std::max(0.f, std::nextafter(nearest, -infinity));
      if (i)
        lower = std::max(lower, std::nextafter(float(out(i - 1, 0)), infinity));
      check(lower <= upper[i], "key times exceed glTF float resolution");
      const float chosen = std::clamp(nearest, lower, upper[i]);
      out(i, 0) = chosen;
      report.max_float_absolute_error =
          std::max(report.max_float_absolute_error, std::abs(time - double(chosen)));
    }
    return out;
  }
  std::size_t view(const Bytes &bytes, int target = 0) {
    while (bin.size() % 4)
      bin.push_back(0);
    J v = {{"buffer", buffer_index}, {"byteOffset", bin.size()}, {"byteLength", bytes.size()}};
    if (target)
      v["target"] = target;
    const auto index = j["bufferViews"].size();
    j["bufferViews"].push_back(v);
    bin.insert(bin.end(), bytes.begin(), bytes.end());
    return index;
  }
  template <class S>
  std::size_t floats(const Matrix<S> &m, const std::string &type, int target = 0,
                     bool bounds = false) {
    check(m.size() > 0 && m.allFinite(), "empty/nonfinite accessor");
    Bytes bytes;
    bytes.reserve(m.size() * 4);
    for (Eigen::Index r = 0; r < m.rows(); ++r)
      for (Eigen::Index c = 0; c < m.cols(); ++c) {
        float f = floating(double(m(r, c)));
        std::uint32_t v;
        std::memcpy(&v, &f, 4);
        put(bytes, v);
      }
    J a = {{"bufferView", view(bytes, target)},
           {"componentType", 5126},
           {"count", type == "SCALAR" ? m.size() : m.rows()},
           {"type", type}};
    if (bounds) {
      a["min"] = J::array();
      a["max"] = J::array();
      for (Eigen::Index c = 0; c < m.cols(); ++c) {
        a["min"].push_back(floating(double(m.col(c).minCoeff())));
        a["max"].push_back(floating(double(m.col(c).maxCoeff())));
      }
    }
    const auto index = j["accessors"].size();
    j["accessors"].push_back(a);
    return index;
  }
  std::size_t integers(const std::vector<std::uint32_t> &v, int dim, int width, int target) {
    Bytes bytes;
    for (auto i : v) {
      check(width != 2 || i <= 65535, "joint palette exceeds unsigned short range");
      put(bytes, i, width);
    }
    J a = {{"bufferView", view(bytes, target)},
           {"componentType", width == 2 ? 5123 : 5125},
           {"count", v.size() / dim},
           {"type", dim == 1 ? "SCALAR" : "VEC4"}};
    const auto index = j["accessors"].size();
    j["accessors"].push_back(a);
    return index;
  }
};
template <class S> J vec(const Vec3<S> &v) {
  return {double(v.x()), double(v.y()), double(v.z())};
}
template <class S> J quat(const Quat<S> &q) {
  return {double(q.x()), double(q.y()), double(q.z()), double(q.w())};
}
std::size_t material(Writer &w, const Material &m, int normal_uv, int mr_uv) {
  check(m.base_color.allFinite() && (m.base_color.array() >= 0).all() &&
            (m.base_color.array() <= 1).all() && std::isfinite(m.metallic) && m.metallic >= 0 &&
            m.metallic <= 1 && std::isfinite(m.roughness) && m.roughness >= 0 && m.roughness <= 1,
        "material factors outside glTF range");
  J pbr = {
      {"baseColorFactor", {m.base_color[0], m.base_color[1], m.base_color[2], m.base_color[3]}},
      {"metallicFactor", m.metallic},
      {"roughnessFactor", m.roughness}};
  auto texture_view = [&](const Image &im, const TextureSampler &sm, int uv) -> J {
    Bytes image;
    auto callback = [](void *context, void *data, int size) {
      auto &b = *static_cast<Bytes *>(context);
      const auto *p = static_cast<std::uint8_t *>(data);
      b.insert(b.end(), p, p + size);
    };
    check(stbi_write_png_to_func(callback, &image, im.width, im.height, 4, im.rgba.data(),
                                 im.width * 4) != 0,
          "PNG encoding failed");
    const auto image_index = w.j["images"].size();
    w.j["images"].push_back({{"bufferView", w.view(image)}, {"mimeType", "image/png"}});
    const auto sampler = w.j["samplers"].size();
    check((sm.wrap_s == 33071 || sm.wrap_s == 33648 || sm.wrap_s == 10497) &&
              (sm.wrap_t == 33071 || sm.wrap_t == 33648 || sm.wrap_t == 10497) &&
              (sm.mag_filter == 9728 || sm.mag_filter == 9729),
          "unsupported sampler");
    w.j["samplers"].push_back(
        {{"wrapS", sm.wrap_s}, {"wrapT", sm.wrap_t}, {"magFilter", sm.mag_filter}});
    const auto texture = w.j["textures"].size();
    w.j["textures"].push_back({{"source", image_index}, {"sampler", sampler}});
    return {{"index", texture}, {"texCoord", uv}};
  };
  if (m.base_color_image)
    pbr["baseColorTexture"] =
        texture_view(*m.base_color_image, {m.wrap_s, m.wrap_t, m.mag_filter}, 0);
  if (m.metallic_roughness_image)
    pbr["metallicRoughnessTexture"] =
        texture_view(*m.metallic_roughness_image, m.metallic_roughness_sampler, mr_uv);
  J j = {{"name", m.name}, {"pbrMetallicRoughness", pbr}, {"doubleSided", m.double_sided}};
  if (m.normal_image) {
    j["normalTexture"] = texture_view(*m.normal_image, m.normal_sampler, normal_uv);
    j["normalTexture"]["scale"] = m.normal_scale;
  }
  if (m.alpha_mode == AlphaMode::Mask) {
    check(std::isfinite(m.alpha_cutoff) && m.alpha_cutoff >= 0, "invalid alpha cutoff");
    j["alphaMode"] = "MASK";
    j["alphaCutoff"] = m.alpha_cutoff;
  } else if (m.alpha_mode == AlphaMode::Blend)
    j["alphaMode"] = "BLEND";
  else
    check(m.alpha_mode == AlphaMode::Opaque, "invalid alpha mode");
  if (m.unlit) {
    j["extensions"]["KHR_materials_unlit"] = J::object();
    w.j["extensionsUsed"] = {"KHR_materials_unlit"};
  }
  const auto index = w.j["materials"].size();
  w.j["materials"].push_back(j);
  return index;
}
template <class S>
J animation_record(Writer &w, const CharacterT<S> &c, std::size_t take,
                   const std::map<int, std::vector<const SkinnedMeshT<S> *>> &groups) {
  const auto &clip = c.clips.at(take);
  J animation = {{"name", clip.name}, {"channels", J::array()}, {"samplers", J::array()}};
  J extras = {{"version", 1},
              {"start", clip.start},
              {"end", clip.end},
              {"time_offset", clip.start},
              {"events", J::array()}};
  for (const auto &e : clip.events)
    extras["events"].push_back({{"name", e.name}, {"begin", e.begin}, {"end", e.end}});
  if (auto at = c.clip_contact_annotations.find(take); at != c.clip_contact_annotations.end())
    extras["contacts"] = J::parse(at->second);
  animation["extras"]["libanima"] = extras;
  auto channels = clip.channels;
  for (const auto &defaults : clip.morph_defaults) {
    bool animated = false;
    for (const auto &ch : channels)
      if (ch.joint == defaults.first && ch.property == ChannelProperty::MorphWeights)
        animated = true;
    if (!animated) {
      check(groups.count(defaults.first) &&
                defaults.second.size() == groups.at(defaults.first).front()->morph_defaults.size(),
            "morph defaults require mesh targets");
      if (defaults.second != groups.at(defaults.first).front()->morph_defaults) {
        AnimationChannelT<S> ch;
        ch.joint = defaults.first;
        ch.property = ChannelProperty::MorphWeights;
        ch.interpolation = Interpolation::Step;
        ch.times = {clip.start};
        ch.values.resize(1, defaults.second.size());
        for (std::size_t k = 0; k < defaults.second.size(); ++k)
          ch.values(0, k) = defaults.second[k];
        channels.push_back(ch);
      }
    }
  }
  if (channels.empty()) {
    AnimationChannelT<S> ch;
    ch.joint = 0;
    ch.times = {clip.start};
    ch.values.resize(1, 3);
    ch.values.row(0) = c.skeleton->joints()[0].rest.translation.transpose();
    channels.push_back(ch);
  }
  for (const auto &ch : channels) {
    check(ch.times.front() >= clip.start && ch.times.back() <= clip.end,
          "channel time outside clip bounds");
    auto times = w.key_times(ch.times, clip.start, clip.end);
    const bool cubic = ch.interpolation == Interpolation::CubicSpline;
    Matrix<S> values(ch.values.rows() * (cubic ? 3 : 1), ch.values.cols());
    for (Eigen::Index k = 0; k < ch.values.rows(); ++k) {
      if (cubic) {
        values.row(3 * k) = ch.in_tangents.row(k);
        values.row(3 * k + 1) = ch.values.row(k);
        values.row(3 * k + 2) = ch.out_tangents.row(k);
      } else
        values.row(k) = ch.values.row(k);
    }
    std::string path_name, type;
    if (ch.property == ChannelProperty::Translation) {
      path_name = "translation";
      type = "VEC3";
    } else if (ch.property == ChannelProperty::Rotation) {
      path_name = "rotation";
      type = "VEC4";
    } else if (ch.property == ChannelProperty::Scale) {
      path_name = "scale";
      type = "VEC3";
    } else {
      path_name = "weights";
      type = "SCALAR";
      check(groups.count(ch.joint) &&
                std::size_t(ch.values.cols()) == groups.at(ch.joint).front()->morph_targets.size(),
            "morph animation requires matching mesh targets");
    }
    const auto sampler = animation["samplers"].size();
    animation["samplers"].push_back(
        {{"input", w.floats(times, "SCALAR", 0, true)},
         {"output", w.floats(values, type)},
         {"interpolation", cubic                                     ? "CUBICSPLINE"
                           : ch.interpolation == Interpolation::Step ? "STEP"
                                                                     : "LINEAR"}});
    animation["channels"].push_back(
        {{"sampler", sampler}, {"target", {{"node", ch.joint}, {"path", path_name}}}});
  }
  return animation;
}
// Only reuse storage while the source still has the structure we wrote. An external
// editor can create new references, including references inside extension payloads.
constexpr const char *edit_key = "libanima_animation_storage";
std::uint64_t scene_stamp(const J &scene) {
  std::uint64_t h = 14695981039346656037ull;
  for (unsigned char c : scene.dump())
    h = (h ^ c) * 1099511628211ull;
  return h;
}
J read_edit_storage(J &scene) {
  auto &buffers = scene["buffers"];
  if (buffers.is_null())
    buffers = J::array();
  if (!buffers.empty() && buffers.back().contains("extras")) {
    auto &extra = buffers.back()["extras"];
    if (extra.is_object() && extra.contains(edit_key)) {
      auto &record = extra[edit_key];
      if (record.is_object() && record.contains("stamp") && record["stamp"].is_number_unsigned() &&
          record.contains("takes") && record["takes"].is_object()) {
        const auto prior = record["stamp"].get<std::uint64_t>();
        record["stamp"] = 0;
        if (scene_stamp(scene) == prior) {
          J takes = std::move(record["takes"]);
          extra.erase(edit_key);
          return takes;
        }
        record["stamp"] = prior;
      }
    }
  }
  return J::object();
}
// Stable indices keep all unrelated resources addressable. Spare slots stay valid
// when a pose edit has fewer channels and are reused if that take grows again.
void replace_animation_storage(J &scene, J &takes, std::size_t take, Writer &generated,
                               J &animation) {
  auto &buffers = scene.at("buffers");
  auto &slots = takes[std::to_string(take)];
  if (slots.is_null()) {
    slots = {{"buffer", buffers.size()}, {"views", J::array()}, {"accessors", J::array()}};
    buffers.push_back(J::object());
  }
  auto buffer = slots.at("buffer").get<std::size_t>();
  buffers.at(buffer) = {{"byteLength", generated.bin.size()},
                        {"uri", "data:application/octet-stream;base64," + base64(generated.bin)}};
  auto install = [&](const char *field, const char *key, auto resolve) {
    auto &target = scene[field];
    const auto &source = generated.j.at(field);
    auto &indices = slots.at(key);
    for (std::size_t i = 0; i < source.size() || i < indices.size(); ++i) {
      if (i == indices.size()) {
        indices.push_back(target.size());
        target.push_back(nullptr);
      }
      auto value = source.at(i < source.size() ? i : 0);
      resolve(value);
      target.at(indices.at(i).get<std::size_t>()) = std::move(value);
    }
  };
  install("bufferViews", "views", [&](J &v) { v["buffer"] = buffer; });
  install("accessors", "accessors", [&](J &a) {
    a["bufferView"] = slots.at("views").at(a.at("bufferView").get<std::size_t>());
  });
  for (auto &sampler : animation.at("samplers"))
    for (const char *field : {"input", "output"})
      sampler[field] = slots.at("accessors").at(sampler.at(field).get<std::size_t>());
}
} // namespace
template <class S>
GltfWriteReport save_gltf(const std::filesystem::path &path, const CharacterT<S> &c) {
  validate(c);
  const auto extension = detail::file_extension(path);
  const bool binary = extension == ".glb";
  check(binary || extension == ".gltf", "destination extension must be .gltf or .glb");
  Writer w;
  w.j["asset"]["extras"]["libanima"] = {
      {"version", 1}, {"name", c.name}, {"source_node_names", c.source_node_names}};
  w.j["nodes"] = J::array();
  J roots = J::array();
  for (std::size_t i = 0; i < c.skeleton->size(); ++i) {
    const auto &n = c.skeleton->joints()[i];
    J node = {{"name", n.name},
              {"translation", vec(n.rest.translation)},
              {"rotation", quat(n.rest.rotation)},
              {"scale", vec(n.rest.scale)},
              {"extras",
               {{"libanima", {{"version", 1}, {"end_site", n.end_site}, {"labels", n.labels}}}}}};
    J children = J::array();
    for (std::size_t k = 0; k < c.skeleton->size(); ++k)
      if (c.skeleton->joints()[k].parent == int(i))
        children.push_back(k);
    if (!children.empty())
      node["children"] = children;
    w.j["nodes"].push_back(node);
    if (n.parent < 0)
      roots.push_back(i);
  }
  w.j["scenes"] = {{{"nodes", roots}}};
  w.j["scene"] = 0;
  std::map<int, std::vector<const SkinnedMeshT<S> *>> groups;
  for (const auto &m : c.meshes)
    groups[m.mesh_node].push_back(&m);
  for (const auto &group : groups) {
    const auto &base = *group.second.front();
    J mesh = {{"name", base.name}, {"primitives", J::array()}};
    if (!base.morph_defaults.empty())
      mesh["weights"] = base.morph_defaults;
    for (const auto *pointer : group.second) {
      const auto &m = *pointer;
      check(m.joint_nodes == base.joint_nodes &&
                m.inverse_bind.size() == base.inverse_bind.size() &&
                m.morph_defaults == base.morph_defaults,
            "primitives on one node need common skin/morph defaults");
      for (std::size_t k = 0; k < m.inverse_bind.size(); ++k)
        check(m.inverse_bind[k] == base.inverse_bind[k],
              "inconsistent skin binding on one mesh node");
      check(m.triangles.rows() > 0, "empty triangle primitive");
      J primitive = {{"mode", 4},
                     {"attributes", J::object()},
                     {"material", material(w, m.material, m.normal_texcoords.size() ? 1 : 0,
                                           m.metallic_roughness_texcoords.size() ? 2 : 0)}};
      auto &attributes = primitive["attributes"];
      if (m.normal_texcoords.size())
        attributes["TEXCOORD_1"] = w.floats(m.normal_texcoords, "VEC2", 34962);
      if (m.metallic_roughness_texcoords.size())
        attributes["TEXCOORD_2"] = w.floats(m.metallic_roughness_texcoords, "VEC2", 34962);
      attributes["POSITION"] = w.floats(m.positions, "VEC3", 34962, true);
      if (m.normals.size()) {
        for (Eigen::Index i = 0; i < m.normals.rows(); ++i)
          check(std::abs(m.normals.row(i).norm() - S(1)) < S(1e-4), "normals must be unit vectors");
        attributes["NORMAL"] = w.floats(m.normals, "VEC3", 34962);
      }
      if (m.tangents.size()) {
        for (Eigen::Index i = 0; i < m.tangents.rows(); ++i)
          check(std::abs(m.tangents.template block<1, 3>(i, 0).norm() - S(1)) < S(1e-4) &&
                    std::abs(std::abs(m.tangents(i, 3)) - S(1)) < S(1e-5),
                "invalid tangent frame");
        attributes["TANGENT"] = w.floats(m.tangents, "VEC4", 34962);
      }
      if (m.texcoords.size())
        attributes["TEXCOORD_0"] = w.floats(m.texcoords, "VEC2", 34962);
      if (m.colors.size()) {
        check((m.colors.array() >= 0).all() && (m.colors.array() <= 1).all(),
              "vertex colors outside [0,1]");
        attributes["COLOR_0"] = w.floats(m.colors, "VEC4", 34962);
      }
      std::vector<std::uint32_t> faces;
      for (Eigen::Index r = 0; r < m.triangles.rows(); ++r)
        for (int k = 0; k < 3; ++k)
          faces.push_back(std::uint32_t(m.triangles(r, k)));
      primitive["indices"] = w.integers(faces, 1, 4, 34963);
      if (!m.joint_nodes.empty()) {
        std::size_t max_count = 0;
        for (Eigen::Index v = 0; v < m.weights.rows(); ++v) {
          std::size_t count = 0;
          for (Eigen::Index j = 0; j < m.weights.cols(); ++j)
            count += m.weights(v, j) > 0;
          max_count = std::max(max_count, count);
        }
        const auto sets = (max_count + 3) / 4;
        for (std::size_t set = 0; set < sets; ++set) {
          std::vector<std::uint32_t> joints(std::size_t(m.weights.rows()) * 4, 0);
          Matrix<S> weights = Matrix<S>::Zero(m.weights.rows(), 4);
          for (Eigen::Index v = 0; v < m.weights.rows(); ++v) {
            std::size_t n = 0;
            for (Eigen::Index j = 0; j < m.weights.cols(); ++j)
              if (m.weights(v, j) > 0) {
                if (n / 4 == set) {
                  joints[std::size_t(v) * 4 + n % 4] = std::uint32_t(j);
                  weights(v, n % 4) = m.weights(v, j);
                }
                ++n;
              }
          }
          attributes["JOINTS_" + std::to_string(set)] = w.integers(joints, 4, 2, 34962);
          attributes["WEIGHTS_" + std::to_string(set)] = w.floats(weights, "VEC4", 34962);
        }
      }
      if (!m.morph_targets.empty()) {
        primitive["targets"] = J::array();
        for (const auto &t : m.morph_targets) {
          J target = J::object();
          if (t.positions.size())
            target["POSITION"] = w.floats(t.positions, "VEC3", 34962, true);
          if (t.normals.size())
            target["NORMAL"] = w.floats(t.normals, "VEC3", 34962);
          if (t.tangents.size())
            target["TANGENT"] = w.floats(t.tangents, "VEC3", 34962);
          check(!target.empty(), "empty morph target");
          primitive["targets"].push_back(target);
        }
      }
      mesh["primitives"].push_back(primitive);
    }
    const auto mesh_index = w.j["meshes"].size();
    w.j["meshes"].push_back(mesh);
    w.j["nodes"][group.first]["mesh"] = mesh_index;
    if (!base.joint_nodes.empty()) {
      Matrix<S> matrices(base.inverse_bind.size(), 16);
      for (std::size_t i = 0; i < base.inverse_bind.size(); ++i)
        for (int col = 0; col < 4; ++col)
          for (int row = 0; row < 4; ++row)
            matrices(i, col * 4 + row) = base.inverse_bind[i](row, col);
      J skin = {{"joints", base.joint_nodes}, {"inverseBindMatrices", w.floats(matrices, "MAT4")}};
      const auto index = w.j["skins"].size();
      w.j["skins"].push_back(skin);
      w.j["nodes"][group.first]["skin"] = index;
    }
  }
  for (std::size_t take = 0; take < c.clips.size(); ++take)
    w.j["animations"].push_back(animation_record(w, c, take, groups));
  Bytes output;
  if (!w.bin.empty()) {
    w.j["buffers"] = {{{"byteLength", w.bin.size()}}};
    if (!binary)
      w.j["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64(w.bin);
  }
  const auto text = w.j.dump();
  if (binary) {
    Bytes json(text.begin(), text.end());
    while (json.size() % 4)
      json.push_back(' ');
    while (w.bin.size() % 4)
      w.bin.push_back(0);
    const auto total = 12 + 8 + json.size() + (w.bin.empty() ? 0 : 8 + w.bin.size());
    check(total <= std::numeric_limits<std::uint32_t>::max(), "GLB exceeds 4 GiB");
    put(output, 0x46546c67);
    put(output, 2);
    put(output, std::uint32_t(total));
    put(output, std::uint32_t(json.size()));
    put(output, 0x4e4f534a);
    output.insert(output.end(), json.begin(), json.end());
    if (!w.bin.empty()) {
      put(output, std::uint32_t(w.bin.size()));
      put(output, 0x004e4942);
      output.insert(output.end(), w.bin.begin(), w.bin.end());
    }
  } else
    output.assign(text.begin(), text.end());
  w.report.bytes = output.size();
  w.report.warnings.push_back("Geometry and animation accessors use glTF float precision; libanima "
                              "timeline/events/labels use extras.");
  detail::save_bytes(path, output.data(), output.size());
  return std::move(w.report);
}
// Replace only the selected animation. Existing buffers, including external files and
// unknown GLB chunks, remain byte-identical. Accessor indices of other objects stay valid.
static GltfWriteReport replace_source_take(const std::filesystem::path &path, const Character &c,
                                       std::size_t take) {
  validate(c);
  const auto size = std::filesystem::file_size(path);
  check(size <= GltfOptions{}.max_file_bytes, "source exceeds byte limit");
  Bytes original(static_cast<std::size_t>(size), 0);
  std::ifstream input(path, std::ios::binary);
  check(bool(input.read(reinterpret_cast<char *>(original.data()), original.size())),
        "cannot read source");
  auto word = [&](std::size_t at) {
    check(at + 4 <= original.size(), "truncated GLB");
    return std::uint32_t(original[at]) | (std::uint32_t(original[at + 1]) << 8) |
           (std::uint32_t(original[at + 2]) << 16) | (std::uint32_t(original[at + 3]) << 24);
  };
  const bool binary = original.size() >= 4 && word(0) == 0x46546c67;
  std::size_t after_json = 0;
  J scene;
  Writer w;
  if (binary) {
    check(original.size() >= 20 && word(4) == 2 && word(8) == size && word(16) == 0x4e4f534a,
          "invalid source GLB");
    after_json = 20 + std::size_t(word(12));
    check(after_json <= size, "invalid JSON chunk size");
    scene = J::parse(original.begin() + 20, original.begin() + after_json);
  } else
    scene = J::parse(original.begin(), original.end());
  check(scene.at("nodes").size() == c.skeleton->size(), "edited rig differs from the source scene");
  auto &animations = scene["animations"];
  check(take < animations.size(), "in-place edit requires a source take");
  auto &old = animations.at(take);
  std::map<int, std::vector<const SkinnedMesh *>> groups;
  for (const auto &mesh : c.meshes)
    groups[mesh.mesh_node].push_back(&mesh);
  auto takes = read_edit_storage(scene);
  auto animation = animation_record(w, c, take, groups);
  for (const auto &channel : animation.at("channels"))
    check(!scene.at("nodes")
               .at(channel.at("target").at("node").get<std::size_t>())
               .contains("matrix"),
          "editing an animated matrix node requires a separate character export");
  auto same_target = [](const J &a, const J &b) {
    return a.at("target").value("node", -1) == b.at("target").value("node", -1) &&
           a.at("target").at("path") == b.at("target").at("path");
  };
  const auto &original_channels = old.at("channels");
  for (const auto &prior : original_channels)
    check(std::any_of(animation.at("channels").begin(), animation.at("channels").end(),
                      [&](const auto &channel) { return same_target(channel, prior); }),
          "replacing an unrepresented source channel requires a separate file");
  // Preserve application annotations and extensions on the channels and their samplers.
  for (auto &channel : animation["channels"]) {
    auto prior_channel =
        std::find_if(original_channels.begin(), original_channels.end(),
                     [&](const auto &prior) { return same_target(channel, prior); });
    if (prior_channel != original_channels.end()) {
      const auto &prior = *prior_channel;
      auto &sampler = animation.at("samplers").at(channel.at("sampler").get<std::size_t>());
      const auto &old_sampler = old.at("samplers").at(prior.at("sampler").get<std::size_t>());
      for (const auto *field : {"extras", "extensions"}) {
        if (prior.contains(field))
          channel[field] = prior[field];
        if (prior.at("target").contains(field))
          channel["target"][field] = prior["target"][field];
        if (old_sampler.contains(field))
          sampler[field] = old_sampler[field];
      }
    } else {
      const auto &node = scene.at("nodes").at(channel.at("target").at("node").get<std::size_t>());
      check(!node.contains("camera") && !node.contains("extensions"),
            "adding animation to another scene object requires a separate file");
    }
  }
  replace_animation_storage(scene, takes, take, w, animation);
  old["channels"] = std::move(animation["channels"]);
  old["samplers"] = std::move(animation["samplers"]);
  // Non-object extras are legal glTF. Do not replace them to introduce our metadata.
  check(!old.contains("extras") || old["extras"].is_object(),
        "animation extras require a separate output");
  auto &meta = old["extras"]["libanima"];
  check(meta.is_null() || meta.is_object(), "unrecognized animation metadata");
  if (meta.is_null())
    meta = J::object();
  meta.erase("contacts");
  meta.update(animation["extras"]["libanima"]);
  auto &record = scene["buffers"].back()["extras"][edit_key];
  record = {{"takes", std::move(takes)}, {"stamp", 0}};
  record["stamp"] = scene_stamp(scene);
  auto json = scene.dump();
  Bytes out;
  if (binary) {
    while (json.size() % 4)
      json.push_back(' ');
    auto total = 20 + json.size() + size - after_json;
    check(total <= GltfOptions{}.max_file_bytes, "edited scene exceeds byte limit");
    put(out, 0x46546c67);
    put(out, 2);
    put(out, std::uint32_t(total));
    put(out, std::uint32_t(json.size()));
    put(out, 0x4e4f534a);
    out.insert(out.end(), json.begin(), json.end());
    out.insert(out.end(), original.begin() + after_json, original.end());
  } else
    out.assign(json.begin(), json.end());
  check(out.size() <= GltfOptions{}.max_file_bytes, "edited scene exceeds byte limit");
  detail::save_bytes(path, out.data(), out.size());
  w.report.bytes = out.size();
  return w.report;
}
GltfWriteReport replace_gltf_animation(const std::filesystem::path &path, const Character &c,
                                       std::size_t take) {
  GltfWriteReport report;
  detail::edit_existing_file(path, [&] { report = replace_source_take(path, c, take); });
  return report;
}
template GltfWriteReport save_gltf(const std::filesystem::path &, const CharacterT<float> &);
template GltfWriteReport save_gltf(const std::filesystem::path &, const CharacterT<double> &);
} // namespace anima
