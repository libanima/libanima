// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "image_import_detail.h"
#include "import_resources.h"
#include "interchange_rig.h"
#include <algorithm>
#include <anima/export_group.h>
#include <anima/fbx.h>
#include <anima/obj.h>
#include <anima/rotations.h>
#include <exception>
#include <set>
#include <ufbx.h>
namespace anima {
namespace {
std::string string(ufbx_string s) {
  return std::string(s.data ? s.data : "", s.length);
}
void require(bool v, const char *message) {
  if (!v)
    throw std::runtime_error(std::string("FBX: ") + message);
}
std::runtime_error failure(const ufbx_error &e) {
  char message[4096];
  ufbx_format_error(message, sizeof(message), &e);
  return std::runtime_error(std::string("FBX: ") + message);
}
template <class S> Vec3<S> vector(ufbx_vec3 v) {
  return Vec3<S>(S(v.x), S(v.y), S(v.z));
}
template <class S> Quat<S> rotation(ufbx_quat q) {
  return normalized(Quat<S>(S(q.w), S(q.x), S(q.y), S(q.z)));
}
template <class S> TransformT<S> transform(const ufbx_transform &t) {
  TransformT<S> out;
  out.translation = vector<S>(t.translation);
  out.rotation = rotation<S>(t.rotation);
  out.scale = vector<S>(t.scale);
  return out;
}
template <class S> Mat4<S> matrix(const ufbx_matrix &m) {
  Mat4<S> out = Mat4<S>::Identity();
  for (int col = 0; col < 4; ++col)
    out.template block<3, 1>(0, col) = vector<S>(m.cols[col]);
  return out;
}
std::vector<std::filesystem::path> texture_paths(const std::filesystem::path &source,
                                                 const FbxOptions &options, const ufbx_texture *t) {
  std::vector<std::filesystem::path> paths;
  for (auto name : {t->relative_filename, t->filename, t->absolute_filename}) {
    auto value = string(name);
    std::replace(value.begin(), value.end(), '\\', '/');
    if (value.empty())
      continue;
    auto f = std::filesystem::path(value);
    if (!options.texture_directory.empty())
      paths.push_back(options.texture_directory / f.filename());
    paths.push_back(f.is_absolute() ? f : source.parent_path() / f);
    paths.push_back(source.parent_path() / f.filename());
  }
  return paths;
}
struct OpenedFiles {
  std::set<std::filesystem::path> paths;
  std::exception_ptr error;
  static bool open(void *user, ufbx_stream *stream, const char *name, size_t size,
                   const ufbx_open_file_info *info) noexcept {
    auto &files = *static_cast<OpenedFiles *>(user);
    try {
      const auto path =
          std::filesystem::absolute(std::filesystem::u8path(name, name + size)).lexically_normal();
      if (std::filesystem::is_regular_file(path))
        files.paths.insert(path);
      return ufbx_default_open_file(nullptr, stream, name, size, info);
    } catch (...) {
      files.error = std::current_exception();
      return false;
    }
  }
};
struct TextureImport {
  std::filesystem::path source;
  const FbxOptions &options;
  FbxReport &report;
  std::map<const ufbx_texture *, std::shared_ptr<Image>> images;
  std::size_t image_bytes = 0;
  std::shared_ptr<Image> read(const ufbx_texture *t) {
    if (auto it = images.find(t); it != images.end())
      return it->second;
    std::shared_ptr<Image> image;
    try {
      if (t->type != UFBX_TEXTURE_FILE)
        throw std::runtime_error("layered/procedural texture is unsupported");
      if (t->content.size) {
        require(t->content.size <= options.max_file_bytes, "embedded texture exceeds byte budget");
        image = detail::decode_image(t->content.data, t->content.size, options.max_image_pixels);
      } else {
        const auto paths = texture_paths(source, options, t);
        for (const auto &f : paths)
          if (std::filesystem::is_regular_file(f)) {
            image = detail::read_image(f, options.max_file_bytes, options.max_image_pixels);
            break;
          }
        if (!image)
          throw std::runtime_error("texture file not found: " + string(t->relative_filename));
      }
      require(image->rgba.size() <= options.max_memory_bytes - image_bytes,
              "decoded texture byte budget exceeded");
      image_bytes += image->rgba.size();
    } catch (const std::exception &e) {
      if (options.strict_textures)
        throw;
      image.reset();
      report.warnings.push_back("Texture " + string(t->name) + ": " + e.what());
    }
    images[t] = image;
    return image;
  }
};
template <class S>
Material material(const ufbx_material *m, const ufbx_mesh &source, SkinnedMeshT<S> &mesh,
                  TextureImport &textures) {
  Material out;
  if (!m)
    return out;
  out.name = string(m->name);
  const auto &base = (m->pbr.base_color.has_value || m->pbr.base_color.texture)
                         ? m->pbr.base_color
                         : m->fbx.diffuse_color;
  const double factor = m->pbr.base_factor.has_value ? m->pbr.base_factor.value_real
                                                     : m->fbx.diffuse_factor.value_real;
  const auto color = base.value_vec3;
  out.base_color = Eigen::Vector4d(color.x * factor, color.y * factor, color.z * factor, 1);
  out.roughness = m->pbr.roughness.value_real;
  out.metallic = m->pbr.metalness.value_real;
  if (m->pbr.opacity.has_value)
    out.base_color.w() = m->pbr.opacity.value_real;
  const ufbx_texture *t = base.texture_enabled ? base.texture : nullptr;
  if (t && textures.options.load_textures) {
    auto uv = &source.vertex_uv;
    if (t->uv_set.length) {
      uv = nullptr;
      for (const auto &set : source.uv_sets)
        if (string(set.name) == string(t->uv_set))
          uv = &set.vertex_uv;
    }
    if (!uv || !uv->exists) {
      if (textures.options.strict_textures)
        throw std::runtime_error("Texture UV set is missing");
      textures.report.warnings.push_back("Material " + out.name + ": texture UV set is missing");
    } else if ((out.base_color_image = textures.read(t))) {
      mesh.texcoords.resize(source.num_indices, 2);
      for (std::size_t i = 0; i < source.num_indices; ++i) {
        auto q = ufbx_get_vertex_vec2(uv, i);
        auto transformed = ufbx_transform_position(&t->uv_to_texture, {q.x, q.y, 0});
        // Library images/glTF use a top-left texture origin; FBX/OBJ use bottom-left.
        mesh.texcoords.row(i) << S(transformed.x), S(1 - transformed.y);
      }
      // Imported tangents refer to source UVs; reconstruct for transformed UVs when needed.
      if (t->has_uv_transform)
        mesh.tangents.resize(0, 0);
      else if (mesh.tangents.size())
        mesh.tangents.col(3) *= S(-1);
      out.wrap_s = t->wrap_u == UFBX_WRAP_CLAMP ? 33071 : 10497;
      out.wrap_t = t->wrap_v == UFBX_WRAP_CLAMP ? 33071 : 10497;
      for (std::size_t i = 3; i < out.base_color_image->rgba.size(); i += 4)
        if (out.base_color_image->rgba[i] < 255) {
          out.alpha_mode = AlphaMode::Blend;
          break;
        }
    }
  }
  if (out.base_color.w() < 1)
    out.alpha_mode = AlphaMode::Blend;
  out.metallic = ufbx_find_real(&m->props, "libanima_metallic", out.metallic);
  out.roughness = ufbx_find_real(&m->props, "libanima_roughness", out.roughness);
  out.alpha_cutoff = ufbx_find_real(&m->props, "libanima_alpha_cutoff", out.alpha_cutoff);
  const auto mode = ufbx_find_int(&m->props, "libanima_alpha_mode", int(out.alpha_mode));
  require(mode >= 0 && mode <= 2, "invalid material alpha mode");
  out.alpha_mode = AlphaMode(mode);
  out.double_sided =
      ufbx_find_bool(&m->props, "libanima_double_sided", m->features.double_sided.enabled);
  out.unlit = ufbx_find_bool(&m->props, "libanima_unlit", m->features.unlit.enabled);
  out.wrap_s = int(ufbx_find_int(&m->props, "libanima_wrap_s", out.wrap_s));
  out.wrap_t = int(ufbx_find_int(&m->props, "libanima_wrap_t", out.wrap_t));
  out.mag_filter = int(ufbx_find_int(&m->props, "libanima_mag_filter", out.mag_filter));
  require(std::isfinite(out.metallic) && out.metallic >= 0 && out.metallic <= 1 &&
              std::isfinite(out.roughness) && out.roughness >= 0 && out.roughness <= 1 &&
              std::isfinite(out.alpha_cutoff) && out.alpha_cutoff >= 0 && out.alpha_cutoff <= 1 &&
              (out.wrap_s == 33071 || out.wrap_s == 33648 || out.wrap_s == 10497) &&
              (out.wrap_t == 33071 || out.wrap_t == 33648 || out.wrap_t == 10497) &&
              (out.mag_filter == 9728 || out.mag_filter == 9729),
          "invalid material factors/sampler");
  for (const auto &connection : m->textures)
    if (connection.texture != t)
      textures.report.warnings.push_back("Material " + out.name + ": unsupported texture map " +
                                         string(connection.material_prop));
  return out;
}
std::vector<double> shape_weights(const ufbx_blend_channel &channel, double weight) {
  std::vector<std::pair<double, int>> knots{{0, -1}};
  for (std::size_t i = 0; i < channel.keyframes.count; ++i) {
    const double w = channel.keyframes[i].target_weight;
    require(std::isfinite(w) && w != 0, "invalid zero/nonfinite blend target weight");
    knots.push_back({w, int(i)});
  }
  std::sort(knots.begin(), knots.end());
  for (std::size_t i = 1; i < knots.size(); ++i)
    require(knots[i].first > knots[i - 1].first, "duplicate blend target weights");
  std::vector<double> result(channel.keyframes.count, 0);
  if (knots.size() < 2)
    return result;
  auto it = std::upper_bound(knots.begin(), knots.end(),
                             std::make_pair(weight, int(channel.keyframes.count)));
  std::size_t hi = std::clamp<std::size_t>(std::size_t(it - knots.begin()), 1, knots.size() - 1);
  const auto lo = hi - 1;
  const double t = (weight - knots[lo].first) / (knots[hi].first - knots[lo].first);
  if (knots[lo].second >= 0)
    result[knots[lo].second] = 1 - t;
  if (knots[hi].second >= 0)
    result[knots[hi].second] = t;
  return result;
}
template <class S>
void vector_channel(MotionClipT<S> &clip, int joint, ChannelProperty property,
                    ufbx_baked_vec3_list keys, FbxReport &report, const FbxOptions &o) {
  if (!keys.count)
    return;
  require(keys.count <= o.max_keys - report.baked_keys, "baked key budget exceeded");
  AnimationChannelT<S> c;
  c.joint = joint;
  c.property = property;
  c.times.push_back(clip.start);
  for (std::size_t k = 0; k < keys.count; ++k)
    if (keys.data[k].time > clip.start && keys.data[k].time < clip.end)
      c.times.push_back(keys.data[k].time);
  if (clip.end > clip.start)
    c.times.push_back(clip.end);
  require(c.times.size() <= o.max_keys - report.baked_keys, "baked key budget exceeded");
  c.values.resize(c.times.size(), 3);
  for (std::size_t k = 0; k < c.times.size(); ++k)
    c.values.row(k) = vector<S>(ufbx_evaluate_baked_vec3(keys, c.times[k])).transpose();
  report.baked_keys += c.times.size();
  clip.channels.push_back(std::move(c));
}
template <class S> void restore_fbx_rig(CharacterT<S> &out, const ufbx_scene &s) {
  std::vector<int> map(s.nodes.count, -1), source(s.nodes.count, -1);
  std::vector<std::string> names(s.nodes.count), original(s.nodes.count);
  std::vector<bool> ends(s.nodes.count);
  size_t count = 0;
  for (const auto *n : s.nodes) {
    if (n == s.root_node)
      continue;
    const int64_t j = ufbx_find_int(&n->props, "anima_joint_index", -1);
    if (j < 0) {
      if (!ufbx_find_int(&n->props, "anima_geometry_attachment", 0) || !n->mesh ||
          n->children.count)
        return;
      continue;
    }
    if (uint64_t(j) >= source.size() || source[j] >= 0)
      return;
    map[n->typed_id] = int(j);
    source[j] = n->typed_id;
    names[j] = string(n->name);
    original[j] = string(ufbx_find_string(&n->props, "anima_source_name", n->name));
    ends[j] = ufbx_find_int(&n->props, "anima_end_site", 0) != 0;
    ++count;
  }
  if (!count)
    return;
  for (const auto *n : s.nodes)
    if (n != s.root_node && map[n->typed_id] < 0) {
      if (!n->parent || map[n->parent->typed_id] < 0)
        return;
      map[n->typed_id] = map[n->parent->typed_id];
    }
  source.resize(count);
  names.resize(count);
  original.resize(count);
  ends.resize(count);
  detail::restore_interchange_rig(out, source, map, names, original, ends);
}
} // namespace
template <class S>
CharacterT<S> import_scene(const std::filesystem::path &path, const FbxOptions &o,
                           FbxReport *external, const ObjOptions *obj = nullptr,
                           std::vector<std::filesystem::path> *resources = nullptr) {
  require(std::isfinite(o.bake_rate) && o.bake_rate > 0 && o.max_memory_bytes > 0 &&
              o.max_nodes > 0 && o.max_vertices > 0 && o.max_keys > 0 && o.max_values > 0,
          "invalid import options");
  require(std::filesystem::file_size(path) <= o.max_file_bytes, "file exceeds byte budget");
  const bool snapshot = !obj && o.geometry_sample_time.has_value();
  if (snapshot)
    require(std::isfinite(*o.geometry_sample_time), "nonfinite geometry sample time");
  ufbx_load_opts options{};
  OpenedFiles opened;
  if (resources) {
    options.open_file_cb.fn = &OpenedFiles::open;
    options.open_file_cb.user = &opened;
    options.ignore_geometry = true;
    options.ignore_animation = true;
  }
  if (snapshot) {
    options.load_external_files = true;
    options.ignore_missing_external_files = true;
  }
  options.file_format = obj ? UFBX_FILE_FORMAT_OBJ : UFBX_FILE_FORMAT_FBX;
  std::string mtl;
  if (obj) {
    require(std::isfinite(obj->unit_scale) && obj->unit_scale > 0, "invalid OBJ unit scale");
    options.obj_unit_meters = obj->unit_scale;
    options.obj_axes = ufbx_axes_right_handed_y_up;
    options.load_external_files = true;
    options.ignore_missing_external_files = !o.strict_textures;
    if (!obj->material_file.empty()) {
      mtl = obj->material_file.string();
      options.obj_mtl_path = {mtl.c_str(), mtl.size()};
    }
  }
  options.target_axes = ufbx_axes_right_handed_y_up;
  options.target_unit_meters = 1;
  options.geometry_transform_handling = UFBX_GEOMETRY_TRANSFORM_HANDLING_HELPER_NODES;
  options.inherit_mode_handling = UFBX_INHERIT_MODE_HANDLING_HELPER_NODES;
  options.generate_missing_normals = true;
  options.use_blender_pbr_material = true;
  options.temp_allocator.memory_limit = o.max_memory_bytes;
  options.result_allocator.memory_limit = o.max_memory_bytes;
  ufbx_error error{};
  auto *raw = ufbx_load_file(path.string().c_str(), &options, &error);
  if (!raw)
    throw failure(error);
  std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> owner(raw, &ufbx_free_scene);
  if (resources) {
    if (opened.error)
      std::rethrow_exception(opened.error);
    if (o.load_textures)
      for (const auto *t : raw->textures) {
        if (t->type != UFBX_TEXTURE_FILE || t->content.size)
          continue;
        for (const auto &candidate : texture_paths(path, o, t))
          if (std::filesystem::is_regular_file(candidate)) {
            opened.paths.insert(std::filesystem::absolute(candidate).lexically_normal());
            break;
          }
      }
    resources->assign(opened.paths.begin(), opened.paths.end());
    return {};
  }
  std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> evaluated(nullptr, &ufbx_free_scene);
  if (snapshot) {
    require(raw->anim_stacks.count ? o.geometry_animation < raw->anim_stacks.count
                                   : o.geometry_animation == 0,
            "geometry animation index");
    for (auto *cache : raw->cache_deformers)
      require(cache->external_channel != nullptr, "missing geometry cache channel");
    ufbx_evaluate_opts eo{};
    eo.evaluate_skinning = true;
    eo.evaluate_caches = true;
    eo.load_external_files = true;
    eo.temp_allocator.memory_limit = o.max_memory_bytes;
    eo.result_allocator.memory_limit = o.max_memory_bytes;
    auto *anim = raw->anim_stacks.count ? raw->anim_stacks[o.geometry_animation]->anim : raw->anim;
    evaluated.reset(ufbx_evaluate_scene(raw, anim, *o.geometry_sample_time, &eo, &error));
    if (!evaluated)
      throw failure(error);
  }
  const auto &s = snapshot ? *evaluated : *raw;
  require(s.nodes.count <= o.max_nodes, "node budget exceeded");
  CharacterT<S> out;
  out.name = path.stem().string();
  FbxReport report;
  TextureImport textures{path, o, report, {}};
  std::map<int, std::vector<const ufbx_blend_channel *>> morph_channels;
  std::map<int, std::vector<S>> morph_defaults;
  report.source_unit_meters = s.settings.unit_meters;
  for (const auto &w : s.metadata.warnings)
    report.warnings.push_back(string(w.description));
  std::vector<JointT<S>> joints;
  std::set<std::string> names;
  std::size_t values_for_labels = 0;
  for (const auto *n : s.nodes) {
    JointT<S> j;
    out.source_node_names.push_back(string(n->name));
    j.name = string(n->name);
    if (j.name.empty())
      j.name = "node_" + std::to_string(n->typed_id);
    while (!names.insert(j.name).second)
      j.name += '_' + std::to_string(n->typed_id);
    j.parent = n->parent ? int(n->parent->typed_id) : -1;
    j.rest = transform<S>(n->local_transform);
    if (n->bone)
      j.labels = {"bone"};
    if (ufbx_find_prop(&n->props, "anima_label_count")) {
      const auto count = ufbx_find_int(&n->props, "anima_label_count", 0);
      require(count >= 0 && std::uint64_t(count) <= o.max_values - values_for_labels,
              "semantic label budget exceeded");
      values_for_labels += std::size_t(count);
      j.labels.clear();
      for (std::int64_t k = 0; k < count; ++k)
        j.labels.push_back(
            string(ufbx_find_string(&n->props, ("anima_label_" + std::to_string(k)).c_str(), {})));
    }
    j.end_site = n->children.count == 0 && ufbx_find_int(&n->props, "anima_end_site", 0) != 0;
    joints.push_back(j);
  }
  if (snapshot) {
    JointT<S> root;
    root.name = "geometry";
    joints = {root};
    out.source_node_names = {root.name};
  }
  out.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  std::size_t vertices = 0, values = 0;
  for (const auto *node : s.nodes) {
    if (!node->mesh)
      continue;
    const auto &m = *node->mesh;
    require(snapshot || m.skin_deformers.count <= 1, "multiple skin deformers unsupported");
    if (!snapshot && m.cache_deformers.count) {
      require(!o.reject_unsupported_deformers,
              "cache deformers unsupported; explicitly allow omission to import base mesh");
      report.warnings.push_back(
          "Node " + string(node->name) +
          ": omitted cache deformers, retaining base mesh and skeletal animation.");
    }
    require(m.num_indices <= o.max_vertices - vertices, "expanded vertex budget exceeded");
    const std::size_t palette =
        !snapshot && m.skin_deformers.count ? m.skin_deformers.data[0]->clusters.count + 1 : 0;
    require(palette <= o.max_values && m.num_indices <= (o.max_values - values) / (palette + 16),
            "mesh scalar budget exceeded");
    const std::size_t mesh_values = m.num_indices * (palette + 16);

    if (!m.num_triangles) {
      report.warnings.push_back("Node " + string(node->name) +
                                ": skipped geometry without triangles.");
      continue;
    }
    SkinnedMeshT<S> mesh;
    mesh.name = string(m.name);
    mesh.mesh_node = snapshot ? 0 : int(node->typed_id);
    mesh.positions.resize(m.num_indices, 3);
    mesh.normals.resize(m.num_indices, 3);
    if (m.vertex_uv.exists)
      mesh.texcoords.resize(m.num_indices, 2);
    if (m.vertex_color.exists)
      mesh.colors.resize(m.num_indices, 4);
    if (!snapshot && m.vertex_tangent.exists && m.vertex_bitangent.exists)
      mesh.tangents.resize(m.num_indices, 4);
    for (std::size_t i = 0; i < m.num_indices; ++i) {
      mesh.positions.row(i) = vector<S>(ufbx_get_vertex_vec3(&m.vertex_position, i)).transpose();
      if (snapshot) {
        auto position = ufbx_get_vertex_vec3(&m.skinned_position, i);
        if (m.skinned_is_local)
          position = ufbx_transform_position(&node->geometry_to_world, position);
        mesh.positions.row(i) = vector<S>(position).transpose();
      }
      Vec3<S> n = vector<S>(ufbx_get_vertex_vec3(&m.vertex_normal, i));
      if (n.norm() > 0)
        n.normalize();
      mesh.normals.row(i) = n.transpose();
      if (mesh.texcoords.size()) {
        const auto uv = ufbx_get_vertex_vec2(&m.vertex_uv, i);
        mesh.texcoords.row(i) << S(uv.x), S(uv.y);
      }
      if (mesh.colors.size()) {
        const auto color = ufbx_get_vertex_vec4(&m.vertex_color, i);
        mesh.colors.row(i) << S(color.x), S(color.y), S(color.z), S(color.w);
      }
      if (mesh.tangents.size()) {
        Vec3<S> t = vector<S>(ufbx_get_vertex_vec3(&m.vertex_tangent, i)),
                b = vector<S>(ufbx_get_vertex_vec3(&m.vertex_bitangent, i));
        t -= n * n.dot(t);
        if (t.norm() > 0)
          t.normalize();
        mesh.tangents.template block<1, 3>(i, 0) = t.transpose();
        mesh.tangents(i, 3) = n.cross(t).dot(b) < 0 ? S(-1) : S(1);
      }
    }
    std::size_t morph_values = 0;
    if (!snapshot)
      for (const auto *deformer : m.blend_deformers)
        for (const auto *channel : deformer->channels) {
          if (!channel->keyframes.count)
            continue;
          require(channel->keyframes.count <= o.max_morph_targets - mesh.morph_targets.size(),
                  "morph target budget exceeded");
          morph_channels[mesh.mesh_node].push_back(channel);
          auto defaults = shape_weights(*channel, channel->weight);
          for (std::size_t k = 0; k < channel->keyframes.count; ++k) {
            require(m.num_indices <= (o.max_values - values) / 6, "morph value budget exceeded");
            values += m.num_indices * 6;
            morph_values += m.num_indices * 6;
            const auto *shape = channel->keyframes[k].shape;
            MorphTargetT<S> target;
            target.positions = Matrix<S>::Zero(m.num_indices, 3);
            if (shape->normal_offsets.count)
              target.normals = Matrix<S>::Zero(m.num_indices, 3);
            for (std::size_t i = 0; i < m.num_indices; ++i) {
              const auto vertex = m.vertex_indices[i];
              target.positions.row(i) =
                  vector<S>(ufbx_get_blend_shape_vertex_offset(shape, vertex)).transpose();
              auto index = ufbx_get_blend_shape_offset_index(shape, vertex);
              if (index != UFBX_NO_INDEX && index < shape->offset_weights.count)
                target.positions.row(i) *= S(shape->offset_weights[index]);
              if (target.normals.size() && index != UFBX_NO_INDEX &&
                  index < shape->normal_offsets.count)
                target.normals.row(i) = vector<S>(shape->normal_offsets[index]).transpose();
            }
            mesh.morph_targets.push_back(std::move(target));
            mesh.morph_defaults.push_back(S(defaults[k]));
          }
        }
    if (!mesh.morph_defaults.empty())
      morph_defaults[mesh.mesh_node] = mesh.morph_defaults;
    if (!snapshot && m.skin_deformers.count) {
      const auto &skin = *m.skin_deformers.data[0];
      require(skin.vertices.count == m.num_vertices, "skin vertex count mismatch");
      if (skin.skinning_method != UFBX_SKINNING_METHOD_LINEAR)
        report.warnings.push_back("Node " + string(node->name) +
                                  ": source uses non-linear skinning; imported binding weights, "
                                  "choose the supported skinning method explicitly.");
      bool fallback = false;
      for (const auto &v : skin.vertices)
        if (v.num_weights == 0)
          fallback = true;
      for (const auto *cluster : skin.clusters) {
        require(cluster->bone_node != nullptr, "skin cluster has no bone");
        mesh.joint_nodes.push_back(int(cluster->bone_node->typed_id));
        mesh.inverse_bind.push_back(matrix<S>(cluster->geometry_to_bone));
      }
      if (fallback) {
        mesh.joint_nodes.push_back(int(node->typed_id));
        mesh.inverse_bind.push_back(Mat4<S>::Identity());
        report.warnings.push_back("Node " + string(node->name) +
                                  ": unweighted vertices retain the mesh-node rigid transform.");
      }
      mesh.weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Zero(
          m.num_indices, mesh.joint_nodes.size());
      for (std::size_t i = 0; i < m.num_indices; ++i) {
        const auto &v = skin.vertices.data[m.vertex_indices.data[i]];
        if (!v.num_weights) {
          mesh.weights(i, mesh.weights.cols() - 1) = 1;
          continue;
        }
        for (std::size_t k = 0; k < v.num_weights; ++k) {
          const auto &w = skin.weights.data[v.weight_begin + k];
          require(w.cluster_index < skin.clusters.count && std::isfinite(w.weight) && w.weight >= 0,
                  "invalid skin influence");
          mesh.weights(i, w.cluster_index) += S(w.weight);
        }
        const S sum = mesh.weights.row(i).sum();
        require(std::isfinite(sum) && sum > 0, "skin vertex has zero total weight");
        report.max_weight_sum_correction =
            std::max(report.max_weight_sum_correction, std::abs(double(sum) - 1));
        mesh.weights.row(i) /= sum;
      }
    }
    std::map<int, std::vector<std::uint32_t>> faces;
    std::vector<std::uint32_t> indices(m.max_face_triangles * 3);
    for (std::size_t f = 0; f < m.faces.count; ++f) {
      const auto count = ufbx_triangulate_face(indices.data(), indices.size(), &m, m.faces.data[f]);
      const int material_index = m.face_material.count ? int(m.face_material.data[f]) : -1;
      auto &triangles = faces[material_index];
      triangles.insert(triangles.end(), indices.begin(), indices.begin() + count * 3);
    }
    for (const auto &part : faces) {
      if (part.second.empty())
        continue;
      require(morph_values <= o.max_values - values &&
                  mesh_values <= o.max_values - values - morph_values &&
                  m.num_indices <= o.max_vertices - vertices,
              "output mesh budget exceeded");
      vertices += m.num_indices;
      values += mesh_values + morph_values;
      auto primitive = mesh;
      primitive.triangles.resize(part.second.size() / 3, 3);
      for (std::size_t k = 0; k < part.second.size(); ++k)
        primitive.triangles.data()[k] = int(part.second[k]);
      const ufbx_material *mat = part.first >= 0 && std::size_t(part.first) < node->materials.count
                                     ? node->materials.data[part.first]
                                     : nullptr;
      primitive.material = material(mat, m, primitive, textures);
      if (snapshot) {
        primitive.joint_nodes.clear();
        primitive.inverse_bind.clear();
        primitive.weights.resize(0, 0);
        primitive.morph_targets.clear();
        primitive.morph_defaults.clear();
        primitive.normals = vertex_normals(primitive.positions, primitive.triangles);
        if (primitive.texcoords.size())
          primitive.tangents = vertex_tangents(primitive.positions, primitive.normals,
                                               primitive.texcoords, primitive.triangles);
      }
      validate(primitive, *out.skeleton);
      out.meshes.push_back(std::move(primitive));
      FbxMeshSource source;
      source.node = node->typed_id;
      for (std::size_t i = 0; i < m.num_indices; ++i)
        source.corners.push_back(i);
      report.meshes.push_back(std::move(source));
    }
  }
  for (const auto *stack : s.anim_stacks) {
    if (snapshot)
      break;
    ufbx_bake_opts bake{};
    bake.resample_rate = o.bake_rate;
    bake.minimum_sample_rate = o.bake_rate;
    bake.step_handling = UFBX_BAKE_STEP_HANDLING_ADJACENT_DOUBLE;
    bake.temp_allocator.memory_limit = o.max_memory_bytes;
    bake.result_allocator.memory_limit = o.max_memory_bytes;
    auto *baked = ufbx_bake_anim(&s, stack->anim, &bake, &error);
    if (!baked)
      throw failure(error);
    std::unique_ptr<ufbx_baked_anim, decltype(&ufbx_free_baked_anim)> animation(
        baked, &ufbx_free_baked_anim);
    MotionClipT<S> clip;
    clip.skeleton = out.skeleton;
    clip.name = string(stack->name);
    clip.start = baked->playback_time_begin;
    clip.end = baked->playback_time_end;
    auto contact_text = string(ufbx_find_string(&stack->props, "anima_contacts", {}));
    if (!contact_text.empty())
      out.clip_contact_annotations[out.clips.size()] = std::move(contact_text);
    const auto events = ufbx_find_int(&stack->props, "anima_event_count", 0);
    require(events >= 0 && std::uint64_t(events) <= o.max_values - values_for_labels,
            "event metadata budget exceeded");
    values_for_labels += std::size_t(events);
    for (std::int64_t k = 0; k < events; ++k) {
      const auto key = "anima_event_" + std::to_string(k);
      clip.events.push_back({string(ufbx_find_string(&stack->props, (key + "_name").c_str(), {})),
                             ufbx_find_real(&stack->props, (key + "_begin").c_str(), clip.start),
                             ufbx_find_real(&stack->props, (key + "_end").c_str(), clip.start)});
    }
    for (const auto &node : baked->nodes) {
      require(node.typed_id < out.skeleton->size(), "invalid baked node");
      vector_channel(clip, int(node.typed_id), ChannelProperty::Translation, node.translation_keys,
                     report, o);
      vector_channel(clip, int(node.typed_id), ChannelProperty::Scale, node.scale_keys, report, o);
      if (node.rotation_keys.count) {
        require(node.rotation_keys.count <= o.max_keys - report.baked_keys,
                "baked key budget exceeded");
        AnimationChannelT<S> channel;
        channel.joint = int(node.typed_id);
        channel.property = ChannelProperty::Rotation;
        channel.times.push_back(clip.start);
        for (std::size_t k = 0; k < node.rotation_keys.count; ++k)
          if (node.rotation_keys.data[k].time > clip.start &&
              node.rotation_keys.data[k].time < clip.end)
            channel.times.push_back(node.rotation_keys.data[k].time);
        if (clip.end > clip.start)
          channel.times.push_back(clip.end);
        require(channel.times.size() <= o.max_keys - report.baked_keys,
                "baked key budget exceeded");
        channel.values.resize(channel.times.size(), 4);
        for (std::size_t k = 0; k < channel.times.size(); ++k)
          channel.values.row(k) =
              rotation<S>(ufbx_evaluate_baked_quat(node.rotation_keys, channel.times[k]))
                  .coeffs()
                  .transpose();
        report.baked_keys += channel.times.size();
        clip.channels.push_back(std::move(channel));
      }
    }
    clip.morph_defaults = morph_defaults;
    for (const auto &entry : morph_channels) {
      AnimationChannelT<S> channel;
      channel.joint = entry.first;
      channel.property = ChannelProperty::MorphWeights;
      std::set<double> times{clip.start, clip.end};
      const double samples = std::ceil((clip.end - clip.start) * o.bake_rate);
      require(std::isfinite(samples) && samples >= 0 && samples <= double(o.max_keys),
              "morph sample budget exceeded");
      for (std::size_t k = 0; k < std::size_t(samples); ++k)
        times.insert(clip.start + k / o.bake_rate);
      for (const auto *c : entry.second)
        for (const auto &element : baked->elements)
          if (element.element_id == c->element_id)
            for (const auto &property : element.props)
              if (string(property.name) == "DeformPercent")
                for (const auto &key : property.keys)
                  if (key.time >= clip.start && key.time <= clip.end)
                    times.insert(key.time);
      // In-between targets are piecewise linear in the channel weight. Keep
      // target crossings, otherwise interpolation can mix both sides of a knot.
      const std::vector<double> sample_times(times.begin(), times.end());
      for (const auto *c : entry.second) {
        std::vector<double> knots{0};
        for (const auto &key : c->keyframes)
          knots.push_back(key.target_weight);
        for (std::size_t k = 1; k < sample_times.size(); ++k) {
          const double a = sample_times[k - 1], b = sample_times[k];
          const double wa = ufbx_evaluate_blend_weight(stack->anim, c, a);
          const double wb = ufbx_evaluate_blend_weight(stack->anim, c, b);
          for (double knot : knots)
            if ((wa < knot && knot < wb) || (wb < knot && knot < wa)) {
              double lo = a, hi = b;
              for (int iteration = 0; iteration < 40; ++iteration) {
                const double mid = (lo + hi) / 2,
                             wm = ufbx_evaluate_blend_weight(stack->anim, c, mid);
                if ((wb > wa && wm < knot) || (wb < wa && wm > knot))
                  lo = mid;
                else
                  hi = mid;
              }
              times.insert((lo + hi) / 2);
              require(times.size() <= o.max_keys - report.baked_keys, "morph key budget exceeded");
            }
        }
      }
      const auto width = morph_defaults.at(entry.first).size();
      require(times.size() <= o.max_keys - report.baked_keys && width <= o.max_values &&
                  times.size() <= (o.max_values - values) / width,
              "morph animation budget exceeded");
      values += times.size() * width;
      report.baked_keys += times.size();
      channel.times.assign(times.begin(), times.end());
      channel.values.resize(times.size(), width);
      for (std::size_t k = 0; k < channel.times.size(); ++k) {
        std::size_t col = 0;
        for (const auto *c : entry.second) {
          const auto weights =
              shape_weights(*c, ufbx_evaluate_blend_weight(stack->anim, c, channel.times[k]));
          for (double value : weights)
            channel.values(k, col++) = S(value);
        }
      }
      clip.channels.push_back(std::move(channel));
    }
    validate(clip);
    out.clips.push_back(std::move(clip));
  }
  report.warnings.push_back("Converted asset axes/units to right-handed Y-up metres; retained "
                            "geometry/inheritance helper nodes and triangulated polygon corners.");
  if (!out.clips.empty())
    report.warnings.push_back("Animation TRS and morph channels baked by ufbx at resample rate " +
                              std::to_string(o.bake_rate) +
                              " Hz; linear interpolation approximates nonlinear source curves.");
  out.warnings = report.warnings;
  if (!snapshot && !obj)
    restore_fbx_rig(out, s);
  validate(out);
  if (external)
    *external = std::move(report);
  return out;
}
std::vector<std::filesystem::path> detail::scene_resources(const std::filesystem::path &path,
                                                           const FbxOptions &opts,
                                                           const ObjOptions *obj) {
  std::vector<std::filesystem::path> files;
  auto read = [&] { import_scene<double>(path, opts, nullptr, obj, &files); };
  if (obj)
    inspect_export_group(path, ExportGroup::ObjSnapshot, read);
  else
    read();
  return files;
}
template <class S>
CharacterT<S> load_fbx(const std::filesystem::path &path, const FbxOptions &o, FbxReport *report) {
  return import_scene<S>(path, o, report);
}
template <class S> CharacterT<S> load_obj(const std::filesystem::path &path, const ObjOptions &o) {
  require(o.basis.allFinite() &&
              (o.basis.transpose() * o.basis).isApprox(Eigen::Matrix3d::Identity(), 1e-8),
          "OBJ basis must be orthogonal");
  CharacterT<S> out;
  inspect_export_group(path, ExportGroup::ObjSnapshot,
                       [&] { out = import_scene<S>(path, o.resources, nullptr, &o); });
  const auto b = o.basis.template cast<S>().eval();
  // OBJ nodes have identity rotations; vertices are in source object space.
  for (auto &m : out.meshes) {
    m.positions = (m.positions * b.transpose()).eval();
    if (m.normals.size())
      m.normals = (m.normals * b.transpose()).eval();
    if (m.tangents.size()) {
      m.tangents.template leftCols<3>() =
          (m.tangents.template leftCols<3>() * b.transpose()).eval();
      m.tangents.col(3) *= S(b.determinant());
    }
    if (b.determinant() < 0)
      m.triangles.col(1).swap(m.triangles.col(2));
  }
  validate(out);
  return out;
}
template CharacterT<float> load_obj(const std::filesystem::path &, const ObjOptions &);
template CharacterT<double> load_obj(const std::filesystem::path &, const ObjOptions &);
template CharacterT<float> load_fbx(const std::filesystem::path &, const FbxOptions &, FbxReport *);
template CharacterT<double> load_fbx(const std::filesystem::path &, const FbxOptions &,
                                     FbxReport *);
} // namespace anima
