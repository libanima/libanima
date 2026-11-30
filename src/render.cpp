// SPDX-License-Identifier: MPL-2.0
#include "capsule_ray.h"
#include <Eigen/LU>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/mesh_collision.h>
#include <anima/render.h>
#include <anima/stick_geometry.h>
#include <cmath>
namespace anima {
namespace {
using V = Eigen::Vector3d;
constexpr double pi = 3.14159265358979323846;
double linear(double x) {
  return x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4);
}
double srgb(double x) {
  x = std::clamp(x, 0., 1.);
  return x <= .0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - .055;
}
int texel(int i, int n, int mode) {
  if (mode == 33071)
    return std::clamp(i, 0, n - 1);
  const auto period = mode == 33648 ? 2ll * n : n;
  auto at = i % period;
  if (at < 0)
    at += period;
  return int(at >= n ? period - 1 - at : at);
}
Eigen::Vector4d texture(const Image &im, Eigen::Vector2d uv, const TextureSampler &sm, bool color) {
  if (!uv.allFinite())
    throw std::domain_error("Nonfinite texture coordinates");
  const int wrap[] = {sm.wrap_s, sm.wrap_t};
  for (int j = 0; j < 2; ++j) {
    if (wrap[j] == 33071)
      uv[j] = std::clamp(uv[j], 0., 1.);
    else {
      uv[j] = std::fmod(uv[j], wrap[j] == 33648 ? 2. : 1.);
      if (uv[j] < 0)
        uv[j] += wrap[j] == 33648 ? 2. : 1.;
    }
  }
  auto fetch = [&](int x, int y) {
    const auto pos = 4 * (std::size_t(texel(y, im.height, sm.wrap_t)) * im.width +
                          texel(x, im.width, sm.wrap_s));
    Eigen::Vector4d c;
    for (int k = 0; k < 4; ++k) {
      const double v = im.rgba[pos + k] / 255.;
      c[k] = color && k < 3 ? linear(v) : v;
    }
    return c;
  };
  const double x = uv.x() * im.width - .5, y = uv.y() * im.height - .5;
  const int i = int(std::floor(x)), j = int(std::floor(y));
  if (sm.mag_filter == 9728)
    return fetch(int(std::floor(x + .5)), int(std::floor(y + .5)));
  const double fx = x - i, fy = y - j;
  return (1 - fy) * ((1 - fx) * fetch(i, j) + fx * fetch(i + 1, j)) +
         fy * ((1 - fx) * fetch(i, j + 1) + fx * fetch(i + 1, j + 1));
}
struct Hit {
  double distance = 0, alpha = 1;
  SurfaceShading shade;
};
struct Part {
  CollisionSurfaceT<double> surface;
  Matrix<double> normals, tangents, colors, uv, normal_uv, mr_uv;
  Material material;
  double opacity = 1;
};
struct StickFrame {
  Eigen::Matrix3d inverse;
  V translation, color;
  double opacity;
};
struct Stick {
  V a, b;
  double radius;
  std::size_t frame;
};
std::optional<Hit> stick_hit(const Stick &s, const StickFrame &frame, const V &origin,
                             const V &direction, double limit) {
  const V local_direction = frame.inverse * direction;
  const double scale = local_direction.stableNorm();
  const auto hit =
      detail::capsule_ray(s.a, s.b, s.radius, frame.inverse * (origin - frame.translation),
                          local_direction / scale, limit * scale);
  if (!hit)
    return {};
  Hit h;
  h.distance = hit->distance / scale;
  h.shade.point = origin + direction * h.distance;
  h.shade.normal = (frame.inverse.transpose() * hit->normal).normalized();
  h.shade.base_color = frame.color;
  h.shade.roughness = .58;
  h.alpha = frame.opacity;
  return h;
}
std::optional<Hit> mesh_hit(const Part &m, const V &origin, const V &dir, double limit) {
  const auto hit = raycast(m.surface, origin, dir, limit);
  if (!hit)
    return {};
  const auto ids = m.surface.triangles().row(hit->landmark.triangle);
  const V w = hit->landmark.barycentric;
  const auto &mat = m.material;
  auto value = [&](const Matrix<double> &field) -> Eigen::VectorXd {
    return field.row(ids[0]).transpose() * w[0] + field.row(ids[1]).transpose() * w[1] +
           field.row(ids[2]).transpose() * w[2];
  };
  Hit result;
  result.distance = hit->distance;
  auto &s = result.shade;
  s.point = hit->point;
  s.normal = value(m.normals);
  if (s.normal.squaredNorm() < 1e-20)
    s.normal = hit->normal;
  else
    s.normal.normalize();
  const bool back = dir.dot(hit->normal) > 0;
  if (back && !mat.double_sided) {
    result.alpha = 0;
    return result;
  }
  Eigen::Vector4d c = mat.base_color;
  if (m.colors.size())
    c.array() *= value(m.colors).array();
  if (mat.base_color_image)
    c.array() *=
        texture(*mat.base_color_image, value(m.uv), {mat.wrap_s, mat.wrap_t, mat.mag_filter}, true)
            .array();
  s.metallic = mat.metallic;
  s.roughness = mat.roughness;
  s.unlit = mat.unlit;
  s.base_color = c.head<3>();
  if (mat.metallic_roughness_image) {
    const auto v = texture(*mat.metallic_roughness_image, value(m.mr_uv.size() ? m.mr_uv : m.uv),
                           mat.metallic_roughness_sampler, false);
    s.roughness *= v.y();
    s.metallic *= v.z();
  }
  if (mat.normal_image) {
    const Eigen::Vector4d t = value(m.tangents);
    V tangent = t.head<3>() - s.normal * s.normal.dot(t.head<3>());
    if (tangent.squaredNorm() > 1e-16) {
      tangent.normalize();
      V n = 2 * texture(*mat.normal_image, value(m.normal_uv.size() ? m.normal_uv : m.uv),
                        mat.normal_sampler, false)
                    .head<3>() -
            V::Ones();
      n.x() *= mat.normal_scale;
      n.y() *= mat.normal_scale;
      V perturbed = tangent * n.x() + s.normal.cross(tangent) * (t.w() < 0 ? -n.y() : n.y()) +
                    s.normal * n.z();
      if (perturbed.squaredNorm() > 1e-16)
        s.normal = perturbed.normalized();
    }
  }
  if (back)
    s.normal = -s.normal;
  result.alpha = mat.alpha_mode == AlphaMode::Mask    ? double(c.w() >= mat.alpha_cutoff)
                 : mat.alpha_mode == AlphaMode::Blend ? c.w()
                                                      : 1.;
  result.alpha *= m.opacity;
  return result;
}
V ambient_light(const SurfaceShading &s) {
  const V reflected = 2 * std::max(1e-6, s.normal.dot(s.view)) * s.normal - s.view;
  const double sky = std::clamp(.5 + .5 * reflected.y(), 0., 1.);
  const V environment = (1 - sky) * V(.16, .14, .12) + sky * V(.55, .67, .85);
  return .26 * (1 - s.metallic) * s.base_color +
         s.metallic * s.base_color.cwiseProduct(environment);
}
} // namespace
V shade_surface(const SurfaceShading &s) {
  if (s.unlit)
    return s.base_color;
  const V half = s.light + s.view;
  const double nl = std::max(0., s.normal.dot(s.light)), nv = std::max(1e-6, s.normal.dot(s.view));
  const V ambient = ambient_light(s);
  if (nl == 0 || half.squaredNorm() < 1e-20)
    return ambient;
  const V h = half.normalized(),
          f0 = (1 - s.metallic) * V::Constant(.04) + s.metallic * s.base_color;
  const V fresnel = f0 + (V::Ones() - f0) * std::pow(1 - std::clamp(s.view.dot(h), 0., 1.), 5);
  const double nh = std::max(0., s.normal.dot(h)), a2 = std::max(1.6e-5, std::pow(s.roughness, 4));
  const double den = nh * nh * (a2 - 1) + 1, distribution = a2 / (pi * den * den);
  auto g = [&](double x) { return 2 * x / (x + std::sqrt(a2 + (1 - a2) * x * x)); };
  const V diffuse = (V::Ones() - fresnel).cwiseProduct(s.base_color) * ((1 - s.metallic) / pi);
  return ambient + 2.6 * s.visibility * nl *
                       (diffuse + fresnel * (distribution * g(nv) * g(nl) / (4 * nv * nl)));
}
template <class S>
Image render_scene(const std::vector<RenderInstanceT<S>> &instances, const RenderOptions &o) {
  if (o.width < 1 || o.height < 1 || std::uint64_t(o.width) * o.height > 67108864 ||
      o.indirect_bounces < 0 || o.indirect_bounces > 8 || o.indirect_samples < 1 ||
      o.indirect_samples > 256 || o.samples_per_axis < 1 || o.samples_per_axis > 16 ||
      !std::isfinite(o.vertical_fov_degrees) || o.vertical_fov_degrees <= 0 ||
      o.vertical_fov_degrees >= 175 || !o.view_direction.allFinite() || !o.up.allFinite() ||
      !o.light_direction.allFinite() || o.up.norm() < 1e-12 || o.light_direction.norm() < 1e-12 ||
      o.view_direction.norm() < 1e-12 || bool(o.eye) != bool(o.target) ||
      (o.eye && (!o.eye->allFinite() || !o.target->allFinite())) || !o.background.allFinite() ||
      !o.floor_color.allFinite() || !o.stick_color.allFinite() ||
      (o.stick_color.array() < 0).any() || (o.floor_y && !std::isfinite(*o.floor_y)) ||
      !o.max_layers)
    throw std::invalid_argument("Invalid render camera, scene, or output dimensions");
  std::vector<Part> parts;
  std::vector<Stick> sticks;
  Eigen::AlignedBox3d bounds;
  std::vector<StickFrame> frames;
  for (const auto &instance : instances) {
    const auto &pose = instance.pose;
    validate(pose);
    const auto placement = instance.placement.template cast<double>().eval();
    const Eigen::Matrix3d linear = placement.template topLeftCorner<3, 3>();
    const auto factor = linear.fullPivLu();
    const V translation = placement.template topRightCorner<3, 1>();
    const auto color = instance.stick_color.value_or(o.stick_color);
    if (!placement.allFinite() || !placement.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1)) ||
        !factor.isInvertible() || !color.allFinite() || (color.array() < 0).any() ||
        !std::isfinite(instance.opacity) || instance.opacity < 0 || instance.opacity > 1)
      throw std::invalid_argument("Invalid render instance placement, color, or opacity");
    if (!instance.opacity)
      continue;
    const Eigen::Matrix3d inv = factor.inverse();
    if (!inv.allFinite())
      throw std::invalid_argument("Unrepresentable render instance inverse");
    const auto previous = parts.size();
    if (instance.character) {
      validate(*instance.character);
      if (!compatible(*instance.character->skeleton, *pose.skeleton))
        throw std::invalid_argument("Render instance skeleton mismatch");
      for (const auto &mesh : instance.character->meshes) {
        const auto deformed = deform_mesh(mesh, pose, instance.skinning.value_or(o.skinning));
        if (!mesh.triangles.rows())
          continue;
        Part m;
        auto triangles = mesh.triangles;
        const bool reflected = linear.determinant() < 0;
        if (reflected)
          triangles.col(1).swap(triangles.col(2));
        Matrix<double> positions =
            (deformed.positions.template cast<double>() * linear.transpose()).rowwise() +
            translation.transpose();
        m.surface = CollisionSurfaceT<double>(positions, triangles);
        m.normals = (deformed.normals.template cast<double>() * inv).rowwise().normalized();
        m.opacity = instance.opacity;
        m.material = mesh.material;
        m.colors = mesh.colors.template cast<double>();
        m.uv = mesh.texcoords.template cast<double>();
        m.normal_uv = mesh.normal_texcoords.template cast<double>();
        m.mr_uv = mesh.metallic_roughness_texcoords.template cast<double>();
        m.tangents = deformed.tangents.template cast<double>();
        if (m.tangents.size()) {
          m.tangents.leftCols(3) =
              (m.tangents.leftCols(3) * linear.transpose()).eval().rowwise().normalized();
          if (reflected)
            m.tangents.col(3) *= -1;
        }
        if (m.material.normal_image &&
            (!m.tangents.size() || (m.normal_uv.size() && (m.normal_uv.rows() != m.uv.rows() ||
                                                           !m.normal_uv.isApprox(m.uv)))))
          m.tangents = vertex_tangents(m.surface.positions(), m.normals,
                                       m.normal_uv.size() ? m.normal_uv : m.uv, triangles);
        bounds.extend(m.surface.positions().colwise().minCoeff().transpose());
        bounds.extend(m.surface.positions().colwise().maxCoeff().transpose());
        parts.push_back(std::move(m));
      }
    }
    if (parts.size() == previous) {
      const std::size_t frame = frames.size();
      frames.push_back({inv, translation, color, instance.opacity});
      const V axis_extent = linear.rowwise().norm();
      auto joints = joint_positions(pose);
      const auto geo = stick_geometry(*pose.skeleton);
      for (std::size_t j = 0; j < joints.size(); ++j) {
        const int parent = pose.skeleton->joints()[j].parent;
        const V a = joints[j].template cast<double>();
        const double r = std::max(1e-4, double(geo.joint_radii[j]));
        const V center = linear * a + translation;
        const double bound_radius = std::max(r, double(geo.bone_radii[j]));
        bounds.extend((center - bound_radius * axis_extent).eval());
        bounds.extend((center + bound_radius * axis_extent).eval());
        sticks.push_back({a, a, r, frame});
        if (parent >= 0)
          sticks.push_back({joints[parent].template cast<double>(), a,
                            std::min(geo.bone_radii[parent], geo.bone_radii[j]), frame});
      }
    }
  }
  if (bounds.isEmpty()) {
    bounds.extend(V(-.5, -.5, -.5));
    bounds.extend(V(.5, .5, .5));
  }
  const double radius = std::max(1e-4, bounds.diagonal().norm() * .5),
               slope = std::tan(o.vertical_fov_degrees * pi / 360.),
               aspect = double(o.width) / o.height;
  const V target = o.target.value_or(bounds.center()),
          eye = o.eye.value_or(target + o.view_direction.normalized() * radius * 1.07 /
                                            std::sin(std::atan(slope * std::min(1., aspect))));
  if ((target - eye).norm() < 1e-12)
    throw std::invalid_argument("Camera eye coincides with target");
  const V forward = (target - eye).normalized(), right = forward.cross(o.up).normalized();
  if (!right.allFinite() || forward.cross(o.up).norm() < 1e-10)
    throw std::invalid_argument("Camera up parallel to view");
  const V top = right.cross(forward), light = o.light_direction.normalized();
  const double epsilon = std::max(radius * 1e-9, 32 * std::numeric_limits<double>::epsilon() *
                                                     (1 + bounds.center().norm()));
  auto nearest = [&](const V &origin, const V &direction, bool floor) {
    double best = std::numeric_limits<double>::max() / 4;
    std::optional<Hit> found;
    if (floor && o.floor_y && direction.y() < 0) {
      double t = (*o.floor_y - origin.y()) / direction.y();
      if (t > 0) {
        Hit hit;
        hit.distance = t;
        hit.shade.point = origin + t * direction;
        hit.shade.normal = V::UnitY();
        hit.shade.base_color = o.floor_color;
        found = hit;
        best = t;
      }
    }
    for (const auto &part : parts)
      if (auto hit = mesh_hit(part, origin, direction, best)) {
        found = hit;
        best = hit->distance;
      }
    for (const auto &stick : sticks)
      if (auto hit = stick_hit(stick, frames.at(stick.frame), origin, direction, best)) {
        found = hit;
        best = hit->distance;
      }
    return found;
  };
  auto direct = [&](SurfaceShading s, const V &direction) -> V {
    s.view = -direction;
    s.light = light;
    s.visibility = 1;
    if (o.shadows && !s.unlit && s.normal.dot(light) > 0) {
      V from = s.point + epsilon * light;
      for (std::size_t count = 0;; ++count) {
        auto obstacle = nearest(from, light, false);
        if (!obstacle)
          break;
        if (count == o.max_layers)
          throw std::length_error("Shadow depth exceeds render budget");
        s.visibility *= 1 - obstacle->alpha;
        if (s.visibility < 1e-6)
          break;
        from = obstacle->shade.point + epsilon * light;
      }
    }
    V result = o.shade ? o.shade(s) : shade_surface(s);
    if (o.indirect_bounces && !s.unlit && !o.shade)
      result -= o.indirect_specular ? ambient_light(s) : V(.26 * (1 - s.metallic) * s.base_color);
    if (!result.allFinite())
      throw std::invalid_argument("Nonfinite material shading result");
    return result;
  };
  auto random = [](std::uint32_t &state) {
    state = state * 747796405u + 2891336453u;
    const unsigned word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (double((word >> 22u) ^ word) + .5) / 4294967296.;
  };
  auto indirect = [&](SurfaceShading first, const V &incoming, std::uint32_t &rng) -> V {
    first.view = -incoming;
    V sum = V::Zero();
    for (int path = 0; path < o.indirect_samples; ++path) {
      auto surface = first;
      V weight = V::Ones();
      for (int bounce = 0; bounce < o.indirect_bounces; ++bounce) {
        if (surface.unlit)
          break;
        const V n = surface.normal;
        const double nv = n.dot(surface.view);
        if (nv <= 0)
          break;
        const double p = o.indirect_specular ? .25 + .75 * surface.metallic : 0;
        const double u = bounce ? random(rng) : (path + random(rng)) / o.indirect_samples;
        const double phi = 2 * pi * random(rng);
        const V tangent = n.unitOrthogonal(),
                ring = std::cos(phi) * tangent + std::sin(phi) * n.cross(tangent);
        const double a2 = std::max(1.6e-5, std::pow(surface.roughness, 4));
        V dir;
        if (p > 0 && random(rng) < p) {
          const double nh = std::sqrt((1 - u) / (1 + (a2 - 1) * u));
          const V half = nh * n + std::sqrt(std::max(0., 1 - nh * nh)) * ring;
          const double vh = surface.view.dot(half);
          if (vh <= 0)
            break;
          dir = 2 * vh * half - surface.view;
        } else
          dir = std::sqrt(u) * ring + std::sqrt(1 - u) * n;
        const double nl = n.dot(dir);
        if (nl <= 0)
          break;
        if (p > 0) {
          const V half = (dir + surface.view).normalized();
          const double nh = std::max(0., n.dot(half)), vh = std::max(1e-14, surface.view.dot(half));
          const double den = nh * nh * (a2 - 1) + 1, d = a2 / (pi * den * den);
          const double pdf = (1 - p) * nl / pi + p * d * nh / (4 * vh);
          const V f0 =
              (1 - surface.metallic) * V::Constant(.04) + surface.metallic * surface.base_color;
          const V f = f0 + (V::Ones() - f0) * std::pow(1 - std::clamp(vh, 0., 1.), 5);
          auto smith = [&](double x) { return 2 * x / (x + std::sqrt(a2 + (1 - a2) * x * x)); };
          const V diffuse =
              (V::Ones() - f).cwiseProduct(surface.base_color) * ((1 - surface.metallic) / pi);
          weight = weight.cwiseProduct((nl / pdf) * diffuse +
                                       (d * smith(nv) * smith(nl) / (4 * nv * pdf)) * f);
        } else
          weight = weight.cwiseProduct(surface.base_color) * (1 - surface.metallic);
        V from = surface.point + epsilon * dir;
        std::optional<Hit> hit;
        for (std::size_t layer = 0;; ++layer) {
          hit = nearest(from, dir, true);
          if (!hit)
            break;
          if (layer == o.max_layers)
            throw std::length_error("Indirect transparency exceeds render budget");
          if (hit->alpha >= 1 || random(rng) < hit->alpha)
            break;
          from = hit->shade.point + epsilon * dir;
        }
        if (!hit) {
          sum += weight.cwiseProduct(o.background);
          break;
        }
        sum += weight.cwiseProduct(direct(hit->shade, dir));
        surface = hit->shade;
        surface.view = -dir;
      }
    }
    return sum / o.indirect_samples;
  };
  auto trace = [&](const V &direction, std::uint32_t &rng) -> V {
    V origin = eye, rgb = V::Zero();
    double pass = 1;
    for (std::size_t layer = 0; layer < o.max_layers; ++layer) {
      auto h = nearest(origin, direction, true);
      if (!h)
        return rgb + pass * o.background;
      const auto &s = h->shade;
      if (h->alpha > 0) {
        V color = direct(s, direction);
        if (o.indirect_bounces && !s.unlit && (o.indirect_specular || s.metallic < 1))
          color += indirect(s, direction, rng);
        rgb += pass * h->alpha * color;
        pass *= 1 - h->alpha;
        if (pass < 1e-6)
          return rgb;
      }
      origin = s.point + epsilon * direction;
    }
    if (nearest(origin, direction, true))
      throw std::length_error("Transparent depth exceeds render budget");
    return rgb + pass * o.background;
  };
  Image out;
  out.width = o.width;
  out.height = o.height;
  out.rgba.resize(std::size_t(o.width) * o.height * 4);
  const int n = o.samples_per_axis;
  for (int y = 0; y < o.height; ++y)
    for (int x = 0; x < o.width; ++x) {
      V color = V::Zero();
      std::uint32_t rng = o.seed ^ (std::uint32_t(y) * std::uint32_t(o.width) + std::uint32_t(x));
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          const double u = (2 * (x + (i + .5) / n) / o.width - 1) * aspect * slope,
                       v = (1 - 2 * (y + (j + .5) / n) / o.height) * slope;
          color += trace((forward + u * right + v * top).normalized(), rng);
        }
      const auto at = 4 * (std::size_t(y) * o.width + x);
      for (int k = 0; k < 3; ++k)
        out.rgba[at + k] = std::uint8_t(std::lround(255 * srgb(color[k] / (n * n))));
      out.rgba[at + 3] = 255;
    }
  return out;
}
template <class S>
Image render_character(const CharacterT<S> &character, const PoseT<S> &pose,
                       const RenderOptions &options) {
  RenderInstanceT<S> instance;
  instance.character = &character;
  instance.pose = pose;
  return render_scene<S>({std::move(instance)}, options);
}
template Image render_scene(const std::vector<RenderInstanceT<float>> &, const RenderOptions &);
template Image render_scene(const std::vector<RenderInstanceT<double>> &, const RenderOptions &);
template Image render_character(const CharacterT<float> &, const PoseT<float> &,
                                const RenderOptions &);
template Image render_character(const CharacterT<double> &, const PoseT<double> &,
                                const RenderOptions &);
} // namespace anima
