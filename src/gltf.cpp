// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#include <Eigen/LU>
#include <algorithm>
#include <anima/gltf.h>
#include <anima/rotations.h>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <stb_image.h>
#include <unordered_map>
namespace anima {
namespace {
nlohmann::json anima_extras(const cgltf_extras &extras) {
  if (!extras.data)
    return nlohmann::json::object();
  const auto j = nlohmann::json::parse(extras.data);
  if (!j.is_object() || !j.contains("libanima"))
    return nlohmann::json::object();
  const auto a = j.at("libanima");
  if (!a.is_object() || a.at("version") != 1)
    throw std::runtime_error("glTF: unsupported libanima extras version");
  return a;
}
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(std::string("glTF: ") + message);
}
std::vector<unsigned char> read_file(const std::filesystem::path &p, size_t max) {
  auto size = std::filesystem::file_size(p);
  require(size <= max, "resource exceeds byte limit");
  std::vector<unsigned char> out(size);
  std::ifstream in(p, std::ios::binary);
  in.read(reinterpret_cast<char *>(out.data()), std::streamsize(size));
  require(bool(in), "cannot read resource");
  return out;
}
std::string decode_uri(std::string uri) {
  std::vector<char> x(uri.begin(), uri.end());
  x.push_back(0);
  cgltf_decode_uri(x.data());
  return x.data();
}
Matrix<double> unpack(const cgltf_accessor *a, const GltfOptions &o) {
  require(a != nullptr, "missing accessor");
  const size_t dim = cgltf_num_components(a->type);
  require(dim > 0 && a->count <= o.max_values / dim, "accessor exceeds value limit");
  std::vector<float> x(a->count * dim);
  require(cgltf_accessor_unpack_floats(a, x.data(), x.size()) == x.size(),
          "cannot unpack accessor");
  Matrix<double> out(a->count, dim);
  for (size_t i = 0; i < x.size(); ++i)
    out.data()[i] = x[i];
  require(out.allFinite(), "nonfinite accessor");
  return out;
}
const cgltf_accessor *attr(const cgltf_attribute *a, size_t count, cgltf_attribute_type type,
                           int index = 0) {
  for (size_t k = 0; k < count; ++k)
    if (a[k].type == type && a[k].index == index)
      return a[k].data;
  return nullptr;
}
std::shared_ptr<Image> image_data(const cgltf_image *im, const std::filesystem::path &path,
                                  const GltfOptions &o) {
  std::vector<unsigned char> bytes;
  if (im->buffer_view) {
    const auto *b = cgltf_buffer_view_data(im->buffer_view);
    require(b != nullptr && im->buffer_view->size <= o.max_file_bytes, "invalid image buffer");
    bytes.assign(b, b + im->buffer_view->size);
  } else if (im->uri) {
    std::string uri = im->uri;
    if (uri.rfind("data:", 0) == 0) {
      auto comma = uri.find(',');
      require(comma != std::string::npos &&
                  uri.substr(0, comma).find(";base64") != std::string::npos,
              "image data URI must be base64");
      auto data = uri.substr(comma + 1);
      require(data.size() % 4 == 0, "invalid base64 image");
      size_t n = data.size() / 4 * 3;
      if (!data.empty() && data.back() == '=')
        --n;
      if (data.size() > 1 && data[data.size() - 2] == '=')
        --n;
      require(n <= o.max_file_bytes, "image exceeds byte limit");
      void *decoded = nullptr;
      cgltf_options opts{};
      require(cgltf_load_buffer_base64(&opts, n, data.c_str(), &decoded) == cgltf_result_success,
              "invalid image base64");
      std::unique_ptr<void, decltype(&std::free)> owner(decoded, &std::free);
      bytes.assign(static_cast<unsigned char *>(decoded),
                   static_cast<unsigned char *>(decoded) + n);
    } else {
      require(uri.find(":") == std::string::npos, "remote image URI unsupported");
      bytes = read_file(path.parent_path() / decode_uri(uri), o.max_file_bytes);
    }
  } else
    throw std::runtime_error("glTF: image has no data");
  require(bytes.size() <= size_t(std::numeric_limits<int>::max()), "image encoded data too large");
  int w, h, n;
  require(stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &n) != 0 && w > 0 &&
              h > 0 && size_t(w) <= o.max_image_pixels / size_t(h),
          "invalid or excessive image dimensions");
  unsigned char *pixels = stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &n, 4);
  require(pixels != nullptr, "PNG/JPEG image decoding failed");
  std::unique_ptr<unsigned char, decltype(&stbi_image_free)> owner(pixels, &stbi_image_free);
  auto out = std::make_shared<Image>();
  out->width = w;
  out->height = h;
  out->rgba.assign(pixels, pixels + size_t(w) * h * 4);
  return out;
}
template <class S> TransformT<S> transform(const cgltf_node &n) {
  TransformT<S> t;
  if (!n.has_matrix) {
    for (int k = 0; k < 3; ++k) {
      t.translation[k] = S(n.translation[k]);
      t.scale[k] = S(n.scale[k]);
    }
    t.rotation =
        normalized(Quat<S>(S(n.rotation[3]), S(n.rotation[0]), S(n.rotation[1]), S(n.rotation[2])));
    return t;
  }
  Mat4<S> m = Eigen::Map<const Eigen::Matrix<float, 4, 4>>(n.matrix).template cast<S>();
  require(m.allFinite() && m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-5)),
          "invalid node matrix");
  t.translation = m.template block<3, 1>(0, 3);
  Mat3<S> r = m.template block<3, 3>(0, 0);
  for (int k = 0; k < 3; ++k) {
    t.scale[k] = r.col(k).norm();
    require(t.scale[k] > S(1e-8), "singular node matrix");
    r.col(k) /= t.scale[k];
  }
  if (r.determinant() < 0) {
    r.col(0) *= -1;
    t.scale[0] *= -1;
  }
  require((r.transpose() * r).isApprox(Mat3<S>::Identity(), S(1e-4)), "node matrix contains shear");
  t.rotation = normalized(Quat<S>(r));
  return t;
}
std::unique_ptr<cgltf_data, decltype(&cgltf_free)> parse_document(const std::filesystem::path &path,
                                                                  size_t max_bytes) {
  require(std::filesystem::file_size(path) <= max_bytes, "file exceeds byte limit");
  cgltf_options opts{};
  cgltf_data *raw = nullptr;
  require(cgltf_parse_file(&opts, path.string().c_str(), &raw) == cgltf_result_success,
          "parse failed");
  return {raw, &cgltf_free};
}
} // namespace
std::vector<std::filesystem::path> gltf_resources(const std::filesystem::path &path,
                                                  size_t max_bytes) {
  auto data = parse_document(path, max_bytes);
  std::set<std::filesystem::path> files;
  auto add = [&](const char *raw) {
    if (!raw)
      return;
    const std::string uri(raw);
    if (!uri.empty() && uri.find(':') == std::string::npos)
      files.insert(
          std::filesystem::absolute(path.parent_path() / decode_uri(uri)).lexically_normal());
  };
  for (size_t i = 0; i < data->buffers_count; ++i)
    add(data->buffers[i].uri);
  for (size_t i = 0; i < data->images_count; ++i)
    add(data->images[i].uri);
  return {files.begin(), files.end()};
}
template <class S>
CharacterT<S> load_gltf(const std::filesystem::path &path, const GltfOptions &o) {
  auto data = parse_document(path, o.max_file_bytes);
  cgltf_options opts{};
  auto *raw = data.get();
  auto &d = *raw;
  require(d.nodes_count > 0 && d.nodes_count <= o.max_nodes, "invalid/excessive node count");
  for (size_t k = 0; k < d.extensions_required_count; ++k) {
    std::string e = d.extensions_required[k];
    require(e == "KHR_materials_unlit" || e == "KHR_texture_transform",
            "unsupported required extension");
  }
  size_t buffer_bytes = 0;
  for (size_t k = 0; k < d.buffers_count; ++k) {
    require(d.buffers[k].size <= o.max_file_bytes - buffer_bytes, "buffers exceed byte limit");
    buffer_bytes += d.buffers[k].size;
  }
  require(cgltf_load_buffers(&opts, raw, path.string().c_str()) == cgltf_result_success,
          "buffer load failed");
  require(cgltf_validate(raw) == cgltf_result_success, "document validation failed");
  CharacterT<S> c;
  c.name = path.stem().string();
  const auto asset_extras = anima_extras(d.asset.extras);
  if (!asset_extras.empty())
    c.name = asset_extras.at("name").get<std::string>();
  std::vector<JointT<S>> nodes;
  std::set<std::string> names;
  for (size_t i = 0; i < d.nodes_count; ++i) {
    const auto &n = d.nodes[i];
    JointT<S> j;
    std::string original = n.name ? n.name : "";
    j.name = original.empty() ? "node_" + std::to_string(i) : original;
    while (!names.insert(j.name).second)
      j.name += "_" + std::to_string(i);
    j.parent = n.parent ? int(n.parent - d.nodes) : -1;
    j.rest = transform<S>(n);
    const auto node_extras = anima_extras(n.extras);
    if (!node_extras.empty()) {
      j.end_site = node_extras.at("end_site").get<bool>();
      j.labels = node_extras.at("labels").get<std::vector<std::string>>();
    }
    nodes.push_back(j);
    c.source_node_names.push_back(original);
  }
  c.skeleton = std::make_shared<const SkeletonT<S>>(std::move(nodes));
  if (!asset_extras.empty())
    c.source_node_names = asset_extras.at("source_node_names").get<std::vector<std::string>>();
  std::vector<bool> active(d.nodes_count, false);
  const cgltf_scene *scene = nullptr;
  if (o.scene >= 0) {
    require(size_t(o.scene) < d.scenes_count, "scene index out of range");
    scene = d.scenes + o.scene;
  } else
    scene = d.scene ? d.scene : (d.scenes_count ? d.scenes : nullptr);
  if (scene) {
    std::vector<const cgltf_node *> queue;
    for (size_t k = 0; k < scene->nodes_count; ++k)
      queue.push_back(scene->nodes[k]);
    for (size_t k = 0; k < queue.size(); ++k) {
      const auto *n = queue[k];
      size_t i = size_t(n - d.nodes);
      if (active[i])
        continue;
      active[i] = true;
      for (size_t j = 0; j < n->children_count; ++j)
        queue.push_back(n->children[j]);
    }
  } else
    std::fill(active.begin(), active.end(), true);
  std::unordered_map<const cgltf_image *, std::shared_ptr<Image>> images;
  std::map<int, std::vector<S>> defaults;
  size_t vertices = 0;
  for (size_t i = 0; i < d.nodes_count; ++i) {
    const auto &n = d.nodes[i];
    if (!n.mesh)
      continue;
    const size_t count = n.mesh->primitives_count ? n.mesh->primitives[0].targets_count : 0;
    std::vector<S> mw(count, S(0));
    const auto *wp = n.weights_count ? n.weights : n.mesh->weights;
    const auto wc = n.weights_count ? n.weights_count : n.mesh->weights_count;
    require(!wc || wc == count, "morph defaults count mismatch");
    for (size_t k = 0; k < wc; ++k)
      mw[k] = S(wp[k]);
    if (count)
      defaults[int(i)] = mw;
    if (!active[i])
      continue;
    require(!n.has_mesh_gpu_instancing, "GPU instance extension unsupported");
    for (size_t pi = 0; pi < n.mesh->primitives_count; ++pi) {
      const auto &p = n.mesh->primitives[pi];
      require(p.type == cgltf_primitive_type_triangles && !p.has_draco_mesh_compression,
              "only uncompressed triangles supported");
      SkinnedMeshT<S> m;
      m.mesh_node = int(i);
      m.name = c.skeleton->joints()[i].name + "/" + std::to_string(pi);
      m.morph_defaults = mw;
      auto attribute = [&](cgltf_attribute_type type, int index = 0) -> Matrix<S> {
        auto *a = attr(p.attributes, p.attributes_count, type, index);
        return a ? unpack(a, o).template cast<S>().eval() : Matrix<S>();
      };
      m.positions = attribute(cgltf_attribute_type_position);
      require(m.positions.cols() == 3 && m.positions.rows() > 0, "missing positions");
      vertices += size_t(m.positions.rows());
      require(vertices <= o.max_vertices, "vertices exceed limit");
      m.normals = attribute(cgltf_attribute_type_normal);
      m.tangents = attribute(cgltf_attribute_type_tangent);
      m.colors = attribute(cgltf_attribute_type_color);
      if (m.colors.cols() == 3) {
        Matrix<S> color = Matrix<S>::Ones(m.colors.rows(), 4);
        color.leftCols(3) = m.colors;
        m.colors = color;
      }
      Matrix<double> ix;
      if (p.indices)
        ix = unpack(p.indices, o);
      else {
        ix.resize(m.positions.rows(), 1);
        for (Eigen::Index k = 0; k < ix.rows(); ++k)
          ix(k, 0) = double(k);
      }
      require(ix.cols() == 1 && ix.rows() % 3 == 0, "invalid triangle indices");
      m.triangles.resize(ix.rows() / 3, 3);
      for (Eigen::Index k = 0; k < ix.rows(); ++k) {
        require(ix(k, 0) >= 0 && ix(k, 0) < double(m.positions.rows()) &&
                    ix(k, 0) == std::floor(ix(k, 0)),
                "triangle index out of range");
        m.triangles(k / 3, k % 3) = int(ix(k, 0));
      }
      if (n.skin) {
        const auto &skin = *n.skin;
        require(skin.joints_count > 0 &&
                    size_t(m.positions.rows()) <= o.max_values / skin.joints_count,
                "skin weight storage exceeds limit");
        Matrix<double> ib;
        if (skin.inverse_bind_matrices) {
          ib = unpack(skin.inverse_bind_matrices, o);
          require(ib.cols() == 16 && ib.rows() >= Eigen::Index(skin.joints_count),
                  "invalid inverse bind matrices");
        }
        for (size_t k = 0; k < skin.joints_count; ++k) {
          m.joint_nodes.push_back(int(skin.joints[k] - d.nodes));
          Mat4<S> bind = Mat4<S>::Identity();
          if (ib.size())
            for (int q = 0; q < 16; ++q)
              bind.data()[q] = S(ib(k, q));
          m.inverse_bind.push_back(bind);
        }
        m.weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Zero(m.positions.rows(),
                                                                           skin.joints_count);
        bool found = false;
        for (size_t a = 0; a < p.attributes_count; ++a)
          if (p.attributes[a].type == cgltf_attribute_type_joints) {
            found = true;
            auto ji = unpack(p.attributes[a].data, o);
            auto *wa = attr(p.attributes, p.attributes_count, cgltf_attribute_type_weights,
                            p.attributes[a].index);
            auto weights = unpack(wa, o);
            require(ji.rows() == m.positions.rows() && ji.cols() == 4 &&
                        weights.rows() == ji.rows() && weights.cols() == 4,
                    "invalid skin attributes");
            for (Eigen::Index v = 0; v < ji.rows(); ++v)
              for (int k = 0; k < 4; ++k) {
                require(ji(v, k) >= 0 && ji(v, k) < double(skin.joints_count) &&
                            ji(v, k) == std::floor(ji(v, k)) && weights(v, k) >= 0,
                        "invalid skin influence");
                m.weights(v, int(ji(v, k))) += S(weights(v, k));
              }
          }
        require(found, "skin has no joint influences");
        bool corrected = false;
        for (Eigen::Index v = 0; v < m.weights.rows(); ++v) {
          S sum = m.weights.row(v).sum();
          require(std::abs(sum - S(1)) < S(.01), "skin weights do not sum to one");
          corrected = corrected || std::abs(sum - S(1)) > S(1e-6);
          m.weights.row(v) /= sum;
        }
        if (corrected)
          c.warnings.push_back(m.name + ": normalized quantized skin-weight sums");
      }
      require(p.targets_count == count, "primitive morph count mismatch");
      for (size_t k = 0; k < count; ++k) {
        MorphTargetT<S> target;
        auto morph = [&](cgltf_attribute_type type) -> Matrix<S> {
          auto *a = attr(p.targets[k].attributes, p.targets[k].attributes_count, type);
          return a ? unpack(a, o).template cast<S>().eval() : Matrix<S>();
        };
        target.positions = morph(cgltf_attribute_type_position);
        target.normals = morph(cgltf_attribute_type_normal);
        target.tangents = morph(cgltf_attribute_type_tangent);
        m.morph_targets.push_back(std::move(target));
      }
      auto mapped_uv = [&](const cgltf_texture_view &view) {
        const auto &t = view.transform;
        int index = view.has_transform && t.has_texcoord ? t.texcoord : view.texcoord;
        Matrix<S> coords = attribute(cgltf_attribute_type_texcoord, index);
        if (view.has_transform && coords.cols() == 2)
          for (Eigen::Index i = 0; i < coords.rows(); ++i) {
            const double x = coords(i, 0) * t.scale[0], y = coords(i, 1) * t.scale[1];
            coords(i, 0) = S(std::cos(t.rotation) * x - std::sin(t.rotation) * y + t.offset[0]);
            coords(i, 1) = S(std::sin(t.rotation) * x + std::cos(t.rotation) * y + t.offset[1]);
          }
        return coords;
      };
      auto read_texture = [&](const cgltf_texture_view &view, std::shared_ptr<const Image> &target,
                              TextureSampler &sampler, Matrix<S> &coords) {
        if (!view.texture)
          return;
        auto *im = view.texture->image;
        require(im != nullptr, "texture requires a supported image");
        auto found = images.find(im);
        if (found == images.end())
          found = images.emplace(im, image_data(im, path, o)).first;
        target = found->second;
        if (auto *sm = view.texture->sampler)
          sampler = {int(sm->wrap_s), int(sm->wrap_t), sm->mag_filter ? int(sm->mag_filter) : 9729};
        coords = mapped_uv(view);
      };
      m.texcoords = attribute(cgltf_attribute_type_texcoord, 0);
      if (p.material) {
        const auto &a = *p.material;
        auto &b = m.material;
        b.name = a.name ? a.name : "";
        b.double_sided = a.double_sided;
        b.unlit = a.unlit;
        b.alpha_cutoff = a.alpha_cutoff;
        b.alpha_mode =
            a.alpha_mode == cgltf_alpha_mode_mask
                ? AlphaMode::Mask
                : (a.alpha_mode == cgltf_alpha_mode_blend ? AlphaMode::Blend : AlphaMode::Opaque);
        if (a.has_pbr_metallic_roughness) {
          const auto &pr = a.pbr_metallic_roughness;
          for (int k = 0; k < 4; ++k)
            b.base_color[k] = pr.base_color_factor[k];
          b.metallic = pr.metallic_factor;
          b.roughness = pr.roughness_factor;
          TextureSampler base_sampler;
          read_texture(pr.base_color_texture, b.base_color_image, base_sampler, m.texcoords);
          b.wrap_s = base_sampler.wrap_s;
          b.wrap_t = base_sampler.wrap_t;
          b.mag_filter = base_sampler.mag_filter;
          read_texture(pr.metallic_roughness_texture, b.metallic_roughness_image,
                       b.metallic_roughness_sampler, m.metallic_roughness_texcoords);
        }
        read_texture(a.normal_texture, b.normal_image, b.normal_sampler, m.normal_texcoords);
        if (b.normal_image)
          b.normal_scale = a.normal_texture.scale;
      }
      validate(m, *c.skeleton);
      c.meshes.push_back(std::move(m));
    }
  }
  for (size_t ai = 0; ai < d.animations_count; ++ai) {
    const auto &a = d.animations[ai];
    MotionClipT<S> clip;
    clip.skeleton = c.skeleton;
    clip.name = a.name ? a.name : "animation_" + std::to_string(ai);
    clip.morph_defaults = defaults;
    const auto animation_extras = anima_extras(a.extras);
    if (animation_extras.contains("contacts"))
      c.clip_contact_annotations[ai] = animation_extras.at("contacts").dump();
    const double time_offset =
        animation_extras.empty() ? 0 : animation_extras.at("time_offset").get<double>();
    require(std::isfinite(time_offset), "nonfinite animation time offset");
    for (size_t k = 0; k < a.channels_count; ++k) {
      const auto &ch = a.channels[k];
      require(ch.target_node && ch.sampler, "invalid animation target/sampler");
      require(!ch.target_node->has_matrix, "animated matrix node unsupported");
      AnimationChannelT<S> dst;
      dst.joint = int(ch.target_node - d.nodes);
      switch (ch.target_path) {
      case cgltf_animation_path_type_translation:
        dst.property = ChannelProperty::Translation;
        break;
      case cgltf_animation_path_type_rotation:
        dst.property = ChannelProperty::Rotation;
        break;
      case cgltf_animation_path_type_scale:
        dst.property = ChannelProperty::Scale;
        break;
      case cgltf_animation_path_type_weights:
        dst.property = ChannelProperty::MorphWeights;
        break;
      default:
        throw std::runtime_error("glTF: unsupported animation path");
      }
      auto times = unpack(ch.sampler->input, o), values = unpack(ch.sampler->output, o);
      require(times.cols() == 1 && times.rows() > 0, "invalid key times");
      dst.times.assign(times.data(), times.data() + times.size());
      for (auto &time : dst.times)
        time += time_offset;
      clip.end = std::max(clip.end, dst.times.back());
      const bool cubic = ch.sampler->interpolation == cgltf_interpolation_type_cubic_spline;
      dst.interpolation = cubic ? Interpolation::CubicSpline
                                : (ch.sampler->interpolation == cgltf_interpolation_type_step
                                       ? Interpolation::Step
                                       : Interpolation::Linear);
      int dim = dst.property == ChannelProperty::Rotation ? 4 : 3;
      if (dst.property == ChannelProperty::MorphWeights) {
        auto it = defaults.find(dst.joint);
        require(it != defaults.end(), "morph animation missing targets");
        dim = int(it->second.size());
      }
      require(values.size() == times.rows() * dim * (cubic ? 3 : 1),
              "animation values count mismatch");
      dst.values.resize(times.rows(), dim);
      if (cubic) {
        dst.in_tangents.resize(times.rows(), dim);
        dst.out_tangents.resize(times.rows(), dim);
      }
      for (Eigen::Index key = 0; key < times.rows(); ++key)
        for (int q = 0; q < dim; ++q) {
          const auto offset = key * dim * (cubic ? 3 : 1);
          dst.values(key, q) = S(values.data()[offset + (cubic ? dim : 0) + q]);
          if (cubic) {
            dst.in_tangents(key, q) = S(values.data()[offset + q]);
            dst.out_tangents(key, q) = S(values.data()[offset + 2 * dim + q]);
          }
        }
      clip.channels.push_back(std::move(dst));
    }
    if (!animation_extras.empty()) {
      clip.start = animation_extras.at("start").get<double>();
      clip.end = animation_extras.at("end").get<double>();
      // glTF stores float key times; libanima extras retain the original double
      // bounds. Restore matching endpoint keys after the float round trip.
      const double stored_start = double(float(clip.start-time_offset))+time_offset;
      const double stored_end = double(float(clip.end-time_offset))+time_offset;
      for (auto &channel : clip.channels) {
        if (channel.times.front()==stored_start) channel.times.front()=clip.start;
        if (channel.times.back()==stored_end) channel.times.back()=clip.end;
      }
      for (const auto &event : animation_extras.at("events"))
        clip.events.push_back({event.at("name").get<std::string>(), event.at("begin").get<double>(),
                               event.at("end").get<double>()});
    }
    validate(clip);
    c.clips.push_back(std::move(clip));
  }
  if (d.materials_count)
    c.warnings.push_back("Preview materials retain base color, alpha, metallic and roughness "
                         "factors, tangent-space normals, and metallic/roughness maps.");
  validate(c);
  return c;
}
template CharacterT<float> load_gltf(const std::filesystem::path &, const GltfOptions &);
template CharacterT<double> load_gltf(const std::filesystem::path &, const GltfOptions &);
} // namespace anima
