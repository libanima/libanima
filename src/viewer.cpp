// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "stick_geometry.h"
#include "viewer_internal.h"
#include "viewer_shadowmap.h"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <anima/bvh.h>
#include <anima/gpu_skinning.h>
#include <anima/kinematics.h>
#include <anima/render.h>
#include <anima/rotations.h>
#include <anima/viewer.h>
#include <array>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl2.h>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <imgui.h>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

namespace anima {
struct ViewerRenderContext {
  GLFWwindow *window = nullptr;
  std::unique_ptr<GpuSkinner> skinner;
  bool gpu_unavailable = false;
  std::unique_ptr<ViewerShadowMap> shadowmap;
  bool strict = false;
  std::map<std::shared_ptr<const Image>, GLuint, std::owner_less<std::shared_ptr<const Image>>>
      textures;
  GLuint preview_texture = 0;
  std::shared_ptr<const Image> uploaded_preview;
  bool glfw = false, imgui = false, platform = false, renderer = false;
  ~ViewerRenderContext() {
    if (preview_texture)
      glDeleteTextures(1, &preview_texture);
    shadowmap.reset();
    skinner.reset();
    for (const auto &item : textures)
      glDeleteTextures(1, &item.second);
    if (renderer)
      ImGui_ImplOpenGL2_Shutdown();
    if (platform)
      ImGui_ImplGlfw_Shutdown();
    if (imgui)
      ImGui::DestroyContext();
    if (window)
      glfwDestroyWindow(window);
    if (glfw)
      glfwTerminate();
  }
};
namespace {
constexpr float panel_width = 350;
const std::array<Eigen::Vector3f, 4> colors = {
    Eigen::Vector3f(.30f, .46f, .64f), Eigen::Vector3f(.76f, .35f, .08f),
    Eigen::Vector3f(.15f, .51f, .30f), Eigen::Vector3f(.52f, .29f, .70f)};

void prepare_framebuffer(GLFWwindow *window) {
#ifdef __APPLE__
  // Cocoa can initially report retina backing dimensions even though this
  // viewer requests a non-retina OpenGL drawable. Pump the backing-property
  // update before sampling motion or invoking callbacks, rather than capturing
  // beyond the drawable and dropping the damaged animation frames afterward.
  const double deadline = glfwGetTime() + 1.;
  while (true) {
    glfwPollEvents();
    int w, h, fw, fh;
    glfwGetWindowSize(window, &w, &h);
    glfwGetFramebufferSize(window, &fw, &fh);
    if (w > 0 && h > 0 && w == fw && h == fh)
      return;
    if (glfwGetTime() >= deadline)
      throw std::runtime_error("OpenGL drawable dimensions did not settle before rendering");
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glfwSwapBuffers(window);
    glfwWaitEventsTimeout(.001);
  }
#else
  (void)window;
#endif
}

Eigen::Matrix4f camera_matrix(const Eigen::Vector3f &eye, const Eigen::Vector3f &center, float yaw) {
  const Eigen::Vector3f z = (eye - center).normalized(),
                        x(std::cos(yaw), 0, -std::sin(yaw)), y = z.cross(x);
  Eigen::Matrix4f m = Eigen::Matrix4f::Identity();
  m.block<1, 3>(0, 0) = x.transpose();
  m.block<1, 3>(1, 0) = y.transpose();
  m.block<1, 3>(2, 0) = z.transpose();
  m(0, 3) = -x.dot(eye);
  m(1, 3) = -y.dot(eye);
  m(2, 3) = -z.dot(eye);
  return m;
}
void projection(float aspect, float scale, bool orthographic) {
  if (orthographic) {
    const double half = scale * std::tan(.42);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(-half*aspect, half*aspect, -half, half, std::max(.001, double(scale)*.001),
            std::max(100., double(scale)*100.));
    return;
  }
  const float near = std::max(.001f, scale * .001f), far = std::max(100.f, scale * 100.f),
              f = 1 / std::tan(.42f);
  Eigen::Matrix4f m = Eigen::Matrix4f::Zero();
  m(0, 0) = f / aspect;
  m(1, 1) = f;
  m(2, 2) = -(far + near) / (far - near);
  m(2, 3) = -2 * far * near / (far - near);
  m(3, 2) = -1;
  glMatrixMode(GL_PROJECTION);
  glLoadMatrixf(m.data());
}
void vertex(const Eigen::Vector3d &p) {
  glVertex3d(p.x(), p.y(), p.z());
}
void lighting(bool enabled, const ViewerEnvironment &e) {
  if (enabled) {
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_LIGHT1);
    glEnable(GL_COLOR_MATERIAL);
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
    const GLfloat ambient[] = {e.ambient, e.ambient, e.ambient, 1};
    const GLfloat diffuse[] = {e.key, e.key, e.key, 1};
    const GLfloat fill[] = {e.fill, e.fill, e.fill, 1};

    glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse);

    glLightfv(GL_LIGHT1, GL_DIFFUSE, fill);
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);
    glShadeModel(GL_SMOOTH);
  } else {
    glDisable(GL_LIGHTING);
    glDisable(GL_LIGHT1);
    glDisable(GL_COLOR_MATERIAL);
  }
}
void background(const ViewerEnvironment &e) {
  if (!e.gradient)
    return;
  glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_DEPTH_BUFFER_BIT);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_LIGHTING);
  glDisable(GL_TEXTURE_2D);
  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glLoadIdentity();
  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();
  glBegin(GL_QUADS);
  glColor3fv(e.sky_bottom.data());
  glVertex2f(-1, -1);
  glVertex2f(1, -1);
  glColor3fv(e.sky_top.data());
  glVertex2f(1, 1);
  glVertex2f(-1, 1);
  glEnd();
  glPopMatrix();
  glMatrixMode(GL_PROJECTION);
  glPopMatrix();
  glMatrixMode(GL_MODELVIEW);
  glPopAttrib();
}

void ellipsoid(const Eigen::Vector3d &center, const Eigen::Vector3d &radii,
               const Eigen::Quaterniond &rotation = Eigen::Quaterniond::Identity()) {
  constexpr int rings = 16, sides = 24;
  const double pi = std::acos(-1.);
  for (int r = 0; r < rings; ++r) {
    glBegin(GL_QUAD_STRIP);
    for (int s = 0; s <= sides; ++s)
      for (int k = 0; k < 2; ++k) {
        double lat = -pi / 2 + pi * (r + k) / rings, lon = 2 * pi * s / sides;
        Eigen::Vector3d n(std::cos(lat) * std::cos(lon), std::sin(lat),
                          std::cos(lat) * std::sin(lon));
        Eigen::Vector3d normal = rotation * n.cwiseQuotient(radii).normalized(),
                        p = center + rotation * n.cwiseProduct(radii);
        glNormal3dv(normal.data());
        glVertex3dv(p.data());
      }
    glEnd();
  }
}
void rounded_bone(const Eigen::Vector3d &a, const Eigen::Vector3d &b, double radius) {
  Eigen::Vector3d d = b - a;
  if (d.norm() < 1e-8)
    return;
  d.normalize();
  Eigen::Vector3d x = d.unitOrthogonal(), y = d.cross(x);
  glBegin(GL_QUAD_STRIP);
  for (int s = 0; s <= 24; ++s) {
    double angle = 2 * std::acos(-1.) * s / 24;
    Eigen::Vector3d n = std::cos(angle) * x + std::sin(angle) * y;
    glNormal3dv(n.data());
    vertex(a + radius * n);
    vertex(b + radius * n);
  }
  glEnd();
}
void rounded_box(const Eigen::Vector3d &center, const Eigen::Matrix3d &rotation,
                 const Eigen::Vector3d &half, double radius) {
  const Eigen::Vector3d core = half.array() - radius;
  Eigen::Matrix4d model = Eigen::Matrix4d::Identity();
  model.block<3, 3>(0, 0) = rotation;
  model.block<3, 1>(0, 3) = center;
  glPushMatrix();
  glMultMatrixd(model.data());
  for (int axis = 0; axis < 3; ++axis)
    for (int sign : {-1, 1}) {
      const int u = (axis + 1) % 3, v = (axis + 2) % 3;
      const Eigen::Vector3d n = sign * Eigen::Vector3d::Unit(axis);
      glBegin(GL_QUADS);
      glNormal3dv(n.data());
      for (const auto &corner :
           std::array<std::array<int, 2>, 4>{{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}}) {
        Eigen::Vector3d p = Eigen::Vector3d::Zero();
        p[axis] = sign * half[axis];
        p[u] = corner[0] * core[u];
        p[v] = sign * corner[1] * core[v];
        vertex(p);
      }
      glEnd();
    }
  for (int bits = 0; bits < 8; ++bits) {
    Eigen::Vector3d a;
    for (int axis = 0; axis < 3; ++axis)
      a[axis] = (bits & (1 << axis)) ? core[axis] : -core[axis];
    ellipsoid(a, Eigen::Vector3d::Constant(radius));
    for (int axis = 0; axis < 3; ++axis)
      if (!(bits & (1 << axis))) {
        Eigen::Vector3d b = a;
        b[axis] = core[axis];
        rounded_bone(a, b, radius);
      }
  }
  glPopMatrix();
}
void grid(float radius, const Eigen::Vector3f &center, const ViewerEnvironment &e,
          bool over_floor) {
  if (!e.grid)
    return;
  const float spacing = e.grid_spacing > 0
                            ? e.grid_spacing
                            : std::pow(10.f, std::floor(std::log10(std::max(.01f, radius))));
  glLineWidth(1);
  glBegin(GL_LINES);
  glColor3fv(e.grid_color.data());
  const float cx = std::floor(center.x() / spacing) * spacing,
              cz = std::floor(center.z() / spacing) * spacing;
  if (over_floor) {
    const float extent = e.grid_lines * spacing;
    auto point = [&](float x, float z) {
      const float d = std::sqrt(x*x+z*z)/extent;
      const float u = std::clamp((d-.55f)/.45f,0.f,1.f);
      const float alpha = 1-u*u*(3-2*u);
      glColor4f(e.grid_color.x(),e.grid_color.y(),e.grid_color.z(),alpha);
      // Separate the overlay from the receiver instead of relying exclusively
      // on polygon offset for very large floor triangles.
      glVertex3f(cx+x, .001f, cz+z);
    };
    for (int i=-e.grid_lines;i<=e.grid_lines;++i)
      for(int j=-e.grid_lines;j<e.grid_lines;++j) {
        point(i*spacing,j*spacing);point(i*spacing,(j+1)*spacing);
        point(j*spacing,i*spacing);point((j+1)*spacing,i*spacing);
      }
    glEnd();
    return;
  }
  for (int i = -e.grid_lines; i <= e.grid_lines; ++i) {
    const float d = i * spacing;
    glVertex3f(cx + d, 0, cz - e.grid_lines * spacing);
    glVertex3f(cx + d, 0, cz + e.grid_lines * spacing);
    glVertex3f(cx - e.grid_lines * spacing, 0, cz + d);
    glVertex3f(cx + e.grid_lines * spacing, 0, cz + d);
  }
  glEnd();
}
void save_pixels(const std::filesystem::path &path, int w, int h) {
  std::vector<unsigned char> pixels(static_cast<std::size_t>(w) * h * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadBuffer(GL_BACK);
  glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
  if (glGetError() != GL_NO_ERROR)
    throw std::runtime_error("OpenGL screenshot read failed");
  std::vector<unsigned char> upright(pixels.size());
  const std::size_t stride = std::size_t(w) * 3;
  for (int y = 0; y < h; ++y)
    std::copy_n(pixels.data() + std::size_t(h - 1 - y) * stride, stride,
                upright.data() + std::size_t(y) * stride);
  write_viewer_image(path, w, h, upright);
}
} // namespace
double Viewer::Impl::duration() const {
  double d = 0;
  for (const auto &l : layers)
    d = std::max(d, l.motion.duration());
  return d;
}
void Viewer::Impl::fit() {
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()), hi = -lo;
  for (const auto &l : layers) {
    const auto pose = display_pose(l, time);
    const auto positions = joint_positions(pose);
    for (int j : visible_joints(l)) {
      lo = lo.cwiseMin(positions[j]);
      hi = hi.cwiseMax(positions[j]);
    }
    if (l.character && show_mesh)
      for (const auto &mesh : l.character->meshes) {
        const auto d = deform_mesh(
            mesh, pose, l.skinning ? SkinningMethod::DualQuaternion : SkinningMethod::LinearBlend);
        for (Eigen::Index i = 0; i < d.positions.rows(); ++i) {
          Eigen::Vector3d p = d.positions.row(i).transpose();
          lo = lo.cwiseMin(p);
          hi = hi.cwiseMax(p);
        }
      }
  }
  for (const auto &o : objects)
    if (o.visible)
      for (const auto &part : o.character.meshes) {
        const auto deformed = deform_mesh(part, rest_pose(o.character.skeleton));
        for (Eigen::Index i = 0; i < deformed.positions.rows(); ++i) {
          Eigen::Vector3d p =
              o.placement.translation +
              o.placement.rotation *
                  (o.placement.scale.cwiseProduct(deformed.positions.row(i).transpose()));
          lo = lo.cwiseMin(p);
          hi = hi.cwiseMax(p);
        }
      }
  if (!lo.allFinite() || !hi.allFinite())
    return;
  center =
      (scene_transform.translation + scene_transform.rotation * Eigen::Vector3d((lo + hi) * .5))
          .cast<float>();
  distance = std::max(.1f, static_cast<float>((hi - lo).norm()) * 1.8f);
  for (auto &c : ortho_cameras) { c.center = center; c.distance = distance; }
}
std::vector<int> Viewer::Impl::visible_joints(const Layer &layer) const {
  std::set<int> used;
  if (layer.character)
    for (const auto &mesh : layer.character->meshes)
      used.insert(mesh.joint_nodes.begin(), mesh.joint_nodes.end());
  if (used.empty()) {
    std::vector<int> visible;
    for (int j : layer.motion.skeleton->traversal()) {
      const auto &labels = layer.motion.skeleton->joints()[j].labels;
      if (std::find(labels.begin(), labels.end(), "anima:transform-helper") == labels.end())
        visible.push_back(j);
    }
    return visible;
  }
  return {used.begin(), used.end()};
}
void Viewer::Impl::skeleton(const Layer &layer, double elapsed, const Eigen::Vector3f &color,
                            float alpha) {
  if (!layer.show_skeleton)
    return;
  const auto &m = layer.motion;
  const auto pose = display_pose(layer, elapsed);
  const auto globals = forward_kinematics(pose);
  std::vector<Eigen::Vector3d> positions;
  for (const auto &g : globals)
    positions.push_back(g.block<3, 1>(0, 3));
  const auto selected = visible_joints(layer);
  std::set<int> used(selected.begin(), selected.end());
  auto parent = [&](int j) {
    int p = m.skeleton->joints()[j].parent;
    while (p >= 0 && !used.count(p))
      p = m.skeleton->joints()[p].parent;
    return p;
  };
  std::vector<Eigen::Vector3d> reference;
  if (error_colors && alpha == 1 && !layers.empty() && &layer != &layers.front() &&
      compatible(*m.skeleton, *layers.front().motion.skeleton))
    reference =
        joint_positions(sample(layers.front().motion, layers.front().motion.start + elapsed));
  auto joint_color = [&](int j) {
    Eigen::Vector3f c = color;
    if (!reference.empty()) {
      float u = float(std::clamp((positions[j] - reference[j]).norm() / error_scale, 0., 1.));
      c = (1 - u) * Eigen::Vector3f(.30f, .46f, .64f) + u * Eigen::Vector3f(.80f, .25f, .12f);
    }
    glColor4f(c.x(), c.y(), c.z(), alpha);
  };
  glColor4f(color.x(), color.y(), color.z(), alpha);
  if (!stick_figure || (alpha < 1 && !shadow_pass)) {
    glLineWidth(3);
    glBegin(GL_LINES);
    for (int j : selected) {
      joint_color(j);
      int p = parent(j);
      if (p >= 0) {
        vertex(positions[p]);
        vertex(positions[j]);
      }
    }
    glEnd();
    glPointSize(6);
    glBegin(GL_POINTS);
    for (int j : selected)
      vertex(positions[j]);
    glEnd();
    return;
  }
  const auto geometry = stick_geometry(*m.skeleton, selected);
  const double height = geometry.height, radius = geometry.body_radius;
  const auto &radii = geometry.bone_radii;
  const auto &hands = geometry.hands;
  std::set<int> palm_nodes, palm_links;
  for (const auto &h : hands) {
    palm_nodes.insert(h.palm);
    palm_links.insert(h.palm);
    for (const auto &digit : h.digits)
      palm_links.insert(digit[0]);
  }
  int head_joint = head ? layer.head_joint : -1;
  if (head && head_joint == -2)
    for (int j : selected) {
      std::string name = m.skeleton->joints()[j].name;
      std::transform(name.begin(), name.end(), name.begin(),
                     [](unsigned char c) { return char(std::tolower(c)); });
      if (name == "head" || (name.size() >= 5 && name.substr(name.size() - 5) == "_head") ||
          name == "mixamorig:head") {
        head_joint = j;
        break;
      }
    }
  lighting(environment.lighting && !shadow_pass, environment);
  for (int j : selected) {
    joint_color(j);
    int p = parent(j);
    if (p >= 0 && p != head_joint && !palm_links.count(j))
      rounded_bone(positions[p], positions[j], std::min(radii[p], radii[j]));
    if (p != head_joint && j != head_joint && !palm_nodes.count(j))
      ellipsoid(positions[j], Eigen::Vector3d::Constant(geometry.joint_radii[j]));
  }
  for (const auto &h : hands) {
    joint_color(h.palm);
    rounded_box(positions[h.palm], globals[h.palm].block<3, 3>(0, 0) * h.local_basis,
                h.half_extents(), .017 * h.scale);
  }
  if (head_joint >= 0) {
    int child = -1;
    for (int j : selected)
      if (parent(j) == head_joint && m.skeleton->joints()[j].end_site) {
        child = j;
        break;
      }
    Eigen::Vector3d up;
    double length;
    if (child >= 0) {
      up = positions[child] - positions[head_joint];
      length = up.norm();
    } else {
      int p = parent(head_joint);
      up =
          p >= 0 ? Eigen::Vector3d(positions[head_joint] - positions[p]) : Eigen::Vector3d::UnitY();
      length = .10 * height;
    }
    if (up.norm() < 1e-8)
      up = Eigen::Vector3d::UnitY();
    up.normalize();
    length = std::clamp(length, .07 * height, .13 * height);
    rounded_bone(positions[head_joint], positions[head_joint] + up * length, radius);
  }
  lighting(false, environment);
}
void Viewer::Impl::mesh(const SkinnedMesh &mesh, const Pose &pose, const Layer &layer,
                        ViewerRenderContext &context) {
  const auto method = layer.skinning ? SkinningMethod::DualQuaternion : SkinningMethod::LinearBlend;
  DeformedMesh d;
  const bool automatic = layer.backend == int(SkinningBackend::Automatic);
  bool use_gpu =
      layer.backend != int(SkinningBackend::CPU) && !(automatic && context.gpu_unavailable);
  if (use_gpu && !context.skinner) {
    try {
      context.skinner = std::make_unique<GpuSkinner>();
    } catch (const std::runtime_error &) {
      if (!automatic)
        throw;
      context.gpu_unavailable = true;
      use_gpu = false;
    }
  }
  if (use_gpu && automatic)
    use_gpu = gpu_palette_fits(mesh, context.skinner->capabilities());
  if (use_gpu)
    context.skinner->update(mesh, pose, method);
  else
    d = deform_mesh(mesh, pose, method);
  struct RenderState {
    RenderState() { glPushAttrib(GL_ALL_ATTRIB_BITS); }
    ~RenderState() { glPopAttrib(); }
  } render_state;
  const auto &mat = mesh.material;
  if (mat.base_color_image) {
    auto found = context.textures.find(mat.base_color_image);
    if (found == context.textures.end()) {
      GLuint texture;
      glGenTextures(1, &texture);
      glBindTexture(GL_TEXTURE_2D, texture);
      const auto &im = *mat.base_color_image;
      glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, im.width, im.height, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                   im.rgba.data());
      found = context.textures.emplace(mat.base_color_image, texture).first;
    }
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, found->second);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, mat.wrap_s);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, mat.wrap_t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, mat.mag_filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, mat.mag_filter);
  }
  if (!mat.double_sided) {
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
  } else
    glDisable(GL_CULL_FACE);
  if (mat.alpha_mode == AlphaMode::Mask) {
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GEQUAL, GLfloat(mat.alpha_cutoff));
  }
  if (mat.alpha_mode == AlphaMode::Blend)
    glDepthMask(GL_FALSE);
  lighting(!mat.unlit && environment.lighting, environment);
  glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, mat.double_sided ? GL_TRUE : GL_FALSE);
  if (use_gpu)
    context.skinner->draw();
  else {
    glBegin(GL_TRIANGLES);
    for (Eigen::Index f = 0; f < mesh.triangles.rows(); ++f)
      for (int k = 0; k < 3; ++k) {
        int i = mesh.triangles(f, k);
        Eigen::Vector4d color = mat.base_color;
        if (mesh.colors.size())
          color.array() *= mesh.colors.row(i).transpose().array();
        if (mat.alpha_mode == AlphaMode::Opaque)
          color.w() = 1;
        glColor4dv(color.data());
        if (mat.base_color_image)
          glTexCoord2d(mesh.texcoords(i, 0), mesh.texcoords(i, 1));
        glNormal3d(d.normals(i, 0), d.normals(i, 1), d.normals(i, 2));
        glVertex3d(d.positions(i, 0), d.positions(i, 1), d.positions(i, 2));
      }
    glEnd();
  }
  glDisable(GL_TEXTURE_2D);
  glDisable(GL_LIGHTING);
  glDisable(GL_COLOR_MATERIAL);
  glDisable(GL_CULL_FACE);
  glDisable(GL_ALPHA_TEST);
  glDepthMask(GL_TRUE);
}
void Viewer::Impl::draw_layer(std::size_t index, ViewerRenderContext &context) {
  const auto &m = mapping_motion_preview && mapping && mapping_result && index == mapping->target
                      ? mapping_result->motion
                      : layers[index].motion;
  const auto color = layers[index].color;
  if (ghosts && !mapping_reference_preview) {
    skeleton(layers[index], std::max(0., time - .2), color, .17f);
    skeleton(layers[index], std::min(m.duration(), time + .2), color, .17f);
  }
  if (trails && !mapping_reference_preview) {
    int root = m.skeleton->traversal().front();
    glLineWidth(1.5f);
    glColor4f(color.x(), color.y(), color.z(), .45f);
    glBegin(GL_LINE_STRIP);
    const auto stride = std::max<std::size_t>(1, m.frames() / 500);
    for (std::size_t f = 0; f < m.frames(); f += stride)
      vertex(m.frame(f)[root].translation);
    glEnd();
  }
  if (layers[index].character && show_mesh) {
    try {
      const auto pose = display_pose(layers[index], time);
      for (const auto &part : layers[index].character->meshes)
        mesh(part, pose, layers[index], context);
    } catch (const std::exception &e) {
      if (context.strict)
        throw;
      status = e.what();
    }
  }
  if (show_skeleton)
    skeleton(layers[index], time, color, 1);
  if (rest && layers[index].show_skeleton) {
    Layer base;
    base.motion.skeleton = m.skeleton;
    base.motion.local = rest_pose(m.skeleton).local;
    base.character = layers[index].character;
    skeleton(base, 0, Eigen::Vector3f(.48f, .51f, .55f), .25f);
  }
  if (!mapping_reference_preview && joint_trail && index == std::size_t(selected)) {
    glColor4f(color.x(), color.y(), color.z(), .7f);
    glLineWidth(2);
    glBegin(GL_LINE_STRIP);
    auto stride = std::max<std::size_t>(1, m.frames() / 500);
    for (std::size_t f = 0; f < m.frames(); f += stride)
      vertex(joint_positions(sample(m, m.start + f * m.interval))[joint]);
    glEnd();
  }
}
void Viewer::Impl::draw_objects(ViewerRenderContext &context) {
  Layer settings;
  for (const auto &o : objects)
    if (o.visible) {
      glPushAttrib(GL_POLYGON_BIT | GL_ENABLE_BIT);
      if (o.plane) {
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(1, 1);
      }
      glFrontFace(o.placement.scale.prod() < 0 ? GL_CW : GL_CCW);
      glPushMatrix();
      const auto m = o.placement.matrix();
      glMultMatrixd(m.data());
      glEnable(GL_NORMALIZE);
      try {
        for (const auto &part : o.character.meshes)
          mesh(part, rest_pose(o.character.skeleton), settings, context);
      } catch (const std::exception &e) {
        glPopMatrix();
        glPopAttrib();
        if (context.strict)
          throw;
        status = e.what();
        continue;
      }
      glDisable(GL_NORMALIZE);
      glPopMatrix();
      glPopAttrib();
    }
}
void Viewer::Impl::draw_annotations(std::size_t i, const Viewer &viewer) {
  const auto &l = layers[i];
  const auto pose = display_pose(l, time);
  const auto globals = forward_kinematics(pose);
  double size = distance * .025;
  if (axes && i == std::size_t(selected)) {
    const auto &m = globals.at(joint);
    Eigen::Vector3d p = m.block<3, 1>(0, 3);
    glLineWidth(2);
    glBegin(GL_LINES);
    for (int k = 0; k < 3; ++k) {
      glColor3f(k == 0 ? .8f : .2f, k == 1 ? .7f : .2f, k == 2 ? .8f : .2f);
      vertex(p);
      vertex(p + size * m.block<3, 1>(0, k).normalized());
    }
    glEnd();
  }
  const bool temporary_target = mapping_motion_preview && mapping && i == mapping->target;
  if (show_targets && !mapping_reference_preview && !temporary_target) {
    glLineWidth(2);
    glColor3f(.77f, .37f, .10f);
    glBegin(GL_LINES);
    for (const auto &t : viewer.world_targets(i, l.motion.start + time)) {
      Eigen::Vector3d p =
          t.position ? *t.position : Eigen::Vector3d(globals[t.joint].block<3, 1>(0, 3));
      for (int k = 0; k < 3; ++k) {
        vertex(p - Eigen::Vector3d::Unit(k) * size * .3);
        vertex(p + Eigen::Vector3d::Unit(k) * size * .3);
      }
      vertex(p);
      vertex(globals[t.joint].block<3, 1>(0, 3));
      if (t.orientation)
        for (int k = 0; k < 3; ++k) {
          vertex(p);
          vertex(p + *t.orientation * Eigen::Vector3d::Unit(k) * size);
        }
    }
    glEnd();
  }
  if (!mapping_reference_preview && !temporary_target && use_pole && i == std::size_t(selected)) {
    Eigen::Vector3d p(pole[0], pole[1], pole[2]);
    glColor3f(.5f, .3f, .65f);
    glBegin(GL_LINES);
    for (int k = 0; k < 3; ++k) {
      vertex(p - Eigen::Vector3d::Unit(k) * size * .3);
      vertex(p + Eigen::Vector3d::Unit(k) * size * .3);
    }
    glEnd();
  }
}
Viewer::Viewer() : impl_(std::make_unique<Impl>()) {}
Viewer::~Viewer() = default;
std::size_t Viewer::add_motion(const SampledMotion &m, const std::string &label) {
  validate(m);
  Impl::Layer layer;
  layer.motion = m;
  layer.original = m;
  layer.label = label.empty() ? (m.name.empty() ? "Motion" : m.name) : label;
  impl_->layers.push_back(std::move(layer));
  impl_->layers.back().color = colors[(impl_->layers.size() - 1) % colors.size()];
  impl_->fit();
  return impl_->layers.size() - 1;
}
std::size_t Viewer::add_character(const Character &c, std::size_t clip, double fps,
                                  const std::string &label) {
  validate(c);
  if (c.clips.empty()) {
    MotionClip rest;
    rest.skeleton = c.skeleton;
    rest.name = c.name;
    for (const auto &m : c.meshes)
      if (!m.morph_defaults.empty())
        rest.morph_defaults[m.mesh_node] = m.morph_defaults;
    return add_character(c, resample(rest, fps), label);
  }
  const auto index = add_character(c, resample(c.clips.at(clip), fps), label);
  impl_->layers[index].keys = c.clips.at(clip);
  return index;
}
std::size_t Viewer::add_character(const Character &c, const SampledMotion &m,
                                  const std::string &label) {
  validate(c);
  validate(m);
  if (!compatible(*c.skeleton, *m.skeleton))
    throw std::invalid_argument("Character/motion skeleton mismatch");
  const auto index = add_motion(m, label);
  impl_->layers[index].character = std::make_shared<const Character>(c);
  impl_->fit();
  return index;
}
SampledMotion &Viewer::motion(std::size_t index) {
  return impl_->layers.at(index).motion;
}
const SampledMotion &Viewer::motion(std::size_t index) const {
  return impl_->layers.at(index).motion;
}
double Viewer::time() const {
  return impl_->time;
}
void Viewer::set_time(double seconds) {
  if (!std::isfinite(seconds))
    throw std::invalid_argument("Invalid viewer time");
  impl_->time = std::clamp(seconds, 0., impl_->duration());
  for (auto &layer : impl_->layers) layer.trace_step = -1;
}
void Viewer::set_playing(bool value) {
  impl_->playing = value;
  if (value) for (auto &layer : impl_->layers) layer.trace_step = -1;
}
void Viewer::set_color(std::size_t layer, const Eigen::Vector3f &color) {
  if (!color.allFinite() || (color.array() < 0).any() || (color.array() > 1).any())
    throw std::invalid_argument("Figure color must be RGB in [0,1]");
  impl_->layers.at(layer).color = color;
}
Eigen::Vector3f Viewer::color(std::size_t layer) const {
  return impl_->layers.at(layer).color;
}
void Viewer::set_root_trails_visible(bool visible) { impl_->trails = visible; }

void Viewer::set_mesh_visible(bool value) {
  impl_->show_mesh = value;
  if (!impl_->layers.empty())
    impl_->fit();
}
void Viewer::set_deformation(std::size_t layer, SkinningMethod method, SkinningBackend backend) {
  if ((method != SkinningMethod::LinearBlend && method != SkinningMethod::DualQuaternion) ||
      (backend != SkinningBackend::CPU && backend != SkinningBackend::GPU &&
       backend != SkinningBackend::Automatic))
    throw std::invalid_argument("Unknown deformation method/backend");
  auto &l = impl_->layers.at(layer);
  l.skinning = method == SkinningMethod::DualQuaternion;
  l.backend = int(backend);
}
void Viewer::set_head_joint(std::size_t layer, int joint) {
  auto &l = impl_->layers.at(layer);
  if (joint < -2 || joint >= int(l.motion.skeleton->size()))
    throw std::out_of_range("Invalid viewer head joint");
  l.head_joint = joint;
}
void Viewer::set_skeleton_visible(bool value) {
  impl_->show_skeleton = value;
}
void Viewer::set_skeleton_visible(std::size_t layer, bool value) {
  impl_->layers.at(layer).show_skeleton = value;
}
bool Viewer::skeleton_visible(std::size_t layer) const {
  return impl_->layers.at(layer).show_skeleton;
}
void Viewer::set_overlay(bool value) {
  impl_->overlay = value;
}
namespace {
Eigen::Vector3d linear_view_color(const Eigen::Vector3f &c) {
  return c.cast<double>().unaryExpr(
      [](double x) { return x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4); });
}
} // namespace
Image Viewer::render_layer(std::size_t index, int width, int height, int samples) const {
  const auto &l = impl_->layers.at(index);
  const auto pose = impl_->display_pose(l, impl_->time);
  RenderOptions settings;
  settings.width = width;
  settings.height = height;
  settings.samples_per_axis = samples;
  settings.view_direction = (camera_position() - camera_target()).cast<double>();
  settings.shadows = impl_->environment.shadows;
  settings.light_direction = impl_->environment.light_direction.cast<double>();
  settings.skinning = l.skinning ? SkinningMethod::DualQuaternion : SkinningMethod::LinearBlend;
  settings.stick_color = linear_view_color(l.color);
  if (l.character)
    return render_character(*l.character, pose, settings);
  Character sticks;
  sticks.skeleton = pose.skeleton;
  return render_character(sticks, pose, settings);
}
Image Viewer::render_scene(int width, int height, int samples) const {
  RenderOptions options;
  options.width = width;
  options.height = height;
  options.samples_per_axis = samples;
  options.eye = camera_position().cast<double>();
  options.target = camera_target().cast<double>();
  options.vertical_fov_degrees =
      2 * .42 * 180 / std::acos(-1.); // Same perspective as the editable viewport.
  options.background = linear_view_color(impl_->environment.sky_bottom);
  options.shadows = impl_->environment.shadows;
  options.light_direction =
      impl_->scene_transform.rotation * impl_->environment.light_direction.cast<double>();
  std::vector<RenderInstance> instances;
  const auto scene = impl_->scene_transform.matrix();
  for (const auto &layer : impl_->layers) {
    RenderInstance item;
    item.placement = scene;
    item.pose = impl_->display_pose(layer, impl_->time);
    item.stick_color = linear_view_color(layer.color);
    item.skinning = layer.skinning ? SkinningMethod::DualQuaternion : SkinningMethod::LinearBlend;
    if (impl_->show_mesh && layer.character && !layer.character->meshes.empty()) {
      item.character = layer.character.get();
      instances.push_back(item);
      item.character = nullptr;
    }
    if (impl_->show_skeleton && layer.show_skeleton)
      instances.push_back(item);
    if (impl_->ghosts && layer.show_skeleton && !impl_->mapping_reference_preview) {
      item.opacity = .17;
      for (double delta : {-.2, .2}) {
        item.pose = impl_->display_pose(
            layer, std::clamp(impl_->time + delta, 0., layer.motion.duration()));
        instances.push_back(item);
      }
    }
  }
  for (const auto &object : impl_->objects)
    if (object.visible && !object.character.meshes.empty()) {
      RenderInstance item;
      item.character = &object.character;
      item.pose = rest_pose(object.character.skeleton);
      item.placement = scene * object.placement.matrix();
      instances.push_back(std::move(item));
    }
  return anima::render_scene(instances, options);
}
void Viewer::show_material_preview(std::optional<std::size_t> index) {
  auto img = std::make_shared<const Image>(index ? render_layer(*index, 384, 256, 2)
                                                 : render_scene(384, 256, 2));
  std::ostringstream label;
  label << (index ? impl_->layers.at(*index).label : "Scene") << "   " << std::fixed
        << std::setprecision(3) << impl_->time << " s";
  impl_->preview_layer = index;
  impl_->material_preview_label = label.str();
  impl_->material_preview = std::move(img);
}
void Viewer::launch(const ViewerOptions &options) {
  launch_impl(options, false);
}
void Viewer::launch_impl(const ViewerOptions &options, bool require_empty_sequence) {
  if (impl_->layers.empty())
    throw std::invalid_argument("Add a motion before launching the viewer");
  if (options.width < 640 || options.height < 360 || options.frame_limit < 0 ||
      !std::isfinite(options.fixed_step) || options.fixed_step < 0 ||
      (options.samples != 0 && options.samples != 2 && options.samples != 4 &&
       options.samples != 8))
    throw std::invalid_argument("Invalid viewer options");
  auto &s = *impl_;
  ViewerRenderContext context;
  context.strict = options.throw_on_render_error;
  if (!glfwInit())
    throw std::runtime_error("GLFW initialization failed (a window server is required)");
  context.glfw = true;
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
  glfwWindowHint(GLFW_VISIBLE, options.visible ? GLFW_TRUE : GLFW_FALSE);
  glfwWindowHint(GLFW_SAMPLES, options.samples);
  glfwWindowHint(GLFW_STENCIL_BITS, 8);
#ifdef __APPLE__
  glfwWindowHint(GLFW_COCOA_RETINA_FRAMEBUFFER, GLFW_FALSE);
#endif
  context.window =
      glfwCreateWindow(options.width, options.height, options.title.c_str(), nullptr, nullptr);
  if (!context.window)
    throw std::runtime_error("OpenGL window creation failed");
  glfwMakeContextCurrent(context.window);
  glfwSwapInterval(options.visible ? 1 : 0);
  prepare_framebuffer(context.window);
  glEnable(GL_MULTISAMPLE);
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  context.imgui = true;
  ImGui::GetIO().IniFilename = nullptr;
  ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  ImGui::StyleColorsLight();
  if (!ImGui_ImplGlfw_InitForOpenGL(context.window, true))
    throw std::runtime_error("ImGui GLFW initialization failed");
  context.platform = true;
  if (!ImGui_ImplOpenGL2_Init())
    throw std::runtime_error("ImGui OpenGL initialization failed");
  context.renderer = true;
  auto &style = ImGui::GetStyle();
  style.WindowRounding = 4;
  style.FrameRounding = 3;
  style.Colors[ImGuiCol_WindowBg] = ImVec4(.98f, .98f, .99f, 1);
  style.Colors[ImGuiCol_TitleBg] = ImVec4(.88f, .91f, .95f, 1);
  style.Colors[ImGuiCol_TitleBgActive] = ImVec4(.82f, .88f, .95f, 1);
  double previous = glfwGetTime();
  int rendered = 0;
  struct DiscardOnExit {
    Impl &viewer;
    ~DiscardOnExit() { viewer.recording.reset(); }
  } discard{s};
  if (!options.sequence.empty()) {
    if (options.sequence.string().size() >= sizeof(s.sequence_path))
      throw std::invalid_argument("Sequence path too long");
    std::strcpy(s.sequence_path, options.sequence.string().c_str());
    s.recording =
        std::make_unique<detail::FrameRecording>(options.sequence, require_empty_sequence);
    s.record_png = options.sequence_png;
    s.recorded_frames = 0;
  }
  while (!glfwWindowShouldClose(context.window)) {
    glfwPollEvents();
    const double now = glfwGetTime(),
                 dt = s.recording && options.fixed_step == 0
                          ? 1.0 / s.capture_fps
                          : (options.fixed_step > 0 ? options.fixed_step
                                                    : std::min(.1, now - previous));
    previous = now;
    if (s.playing && rendered > 0 && !s.recording_start) {
      s.time += dt * s.speed;
      const double duration = s.duration();
      if (s.time > duration) {
        if (s.loop && duration > 0)
          s.time = std::fmod(s.time, duration);
        else {
          s.time = duration;
          s.playing = false;
        }
      }
    }
    s.recording_start = false;
    if (on_frame)
      on_frame(*this, dt);
    ImGui_ImplOpenGL2_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    auto &io = ImGui::GetIO();
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_Space))
      set_playing(!s.playing);
    if (!io.WantTextInput && (io.KeyCtrl || io.KeySuper) && ImGui::IsKeyPressed(ImGuiKey_Z)) {
      if (editing())
        commit_edit();
      s.ui_edit = false;
      if (io.KeyShift)
        redo();
      else
        undo();
    }
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
      if (editing())
        cancel_edit();
      else
        select({});
    }
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left))
      s.viewport_input = false;
    if (options.show_controls && !editing() &&
        ((io.WantCaptureMouse && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) ||
         (io.WantCaptureKeyboard &&
          (io.InputQueueCharacters.Size || ImGui::IsKeyPressed(ImGuiKey_Backspace) ||
           ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_Enter) ||
           ImGui::IsKeyPressed(ImGuiKey_Space) || ImGui::IsKeyPressed(ImGuiKey_LeftArrow) ||
           ImGui::IsKeyPressed(ImGuiKey_RightArrow) || ImGui::IsKeyPressed(ImGuiKey_UpArrow) ||
           ImGui::IsKeyPressed(ImGuiKey_DownArrow))))) {
      begin_edit("Panel edit");
      s.ui_edit = true;
    }
    if (options.show_controls) {
      ImGui::SetNextWindowPos(ImVec2(0, 0));
      ImGui::SetNextWindowSize(ImVec2(panel_width, io.DisplaySize.y));
      ImGui::Begin("libanima", nullptr,
                   ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                       ImGuiWindowFlags_NoCollapse);
      ImGui::TextUnformatted("CHARACTER ANIMATION");
      ImGui::Separator();
      if (ImGui::Button(s.playing ? "Pause" : "Play"))
        set_playing(!s.playing);
      ImGui::SameLine();
      if (ImGui::Button("Reset")) {
        set_time(0);
        s.playing = false;
      }
      ImGui::SameLine();
      if (ImGui::Button("Fit"))
        s.fit();
      const double step = s.layers[s.selected].motion.interval;
      if (ImGui::Button("< Frame")) {
        set_time(s.time - step);
        s.playing = false;
      }
      ImGui::SameLine();
      if (ImGui::Button("Frame >")) {
        set_time(s.time + step);
        s.playing = false;
      }
      float time = static_cast<float>(s.time);
      if (ImGui::SliderFloat("Time (s)", &time, 0, static_cast<float>(s.duration()), "%.3f")) {
        set_time(time);
        s.playing = false;
      }
      ImGui::SliderFloat("Speed", &s.speed, .05f, 3.f, "%.2fx");
      ImGui::Checkbox("Loop", &s.loop);
      int layout_choice = int(s.layout);
      if (ImGui::Combo("View layout", &layout_choice, "Comparison\0Four views\0"))
        set_layout(ViewerLayout(layout_choice));
      ImGui::Checkbox("Orientation cube", &s.orientation_cube);
      ImGui::BeginDisabled(s.layout == ViewerLayout::FourViews);
      ImGui::Checkbox("Overlay comparison", &s.overlay);
      ImGui::EndDisabled();
      ImGui::Checkbox("Root trails", &s.trails);
      ImGui::Checkbox("Motion ghosts", &s.ghosts);
      // Detailed static/follow controls are in the Camera panel.
      ImGui::Checkbox("Stick figure", &s.show_skeleton);
      ImGui::SameLine();
      ImGui::Checkbox("Mesh", &s.show_mesh);
      ImGui::Checkbox("Rounded bones", &s.stick_figure);
      ImGui::SameLine();
      ImGui::Checkbox("Head extension", &s.head);
      ImGui::Separator();
      for (std::size_t i = 0; i < s.layers.size(); ++i) {
        const auto c = s.layers[i].color;
        ImGui::PushID(static_cast<int>(i));
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(c.x(), c.y(), c.z(), 1));
        if (ImGui::Selectable(s.layers[i].label.c_str(), s.selected == int(i))) {
          s.selected = static_cast<int>(i);
          s.joint = 0;
        }
        ImGui::PopStyleColor();
        ImGui::PopID();
      }
      s.viewport_controls(*this);
      auto &layer = s.layers[s.selected];
      if (layer.character) {
        ImGui::RadioButton("Linear skinning", &layer.skinning, 0);
        ImGui::SameLine();
        ImGui::RadioButton("DQ", &layer.skinning, 1);
        ImGui::RadioButton("CPU", &layer.backend, 0);
        ImGui::SameLine();
        ImGui::RadioButton("GPU", &layer.backend, 1);
        ImGui::SameLine();
        ImGui::RadioButton("Auto", &layer.backend, 2);
      }
      ImGui::ColorEdit3("Figure color", layer.color.data(), ImGuiColorEditFlags_NoInputs);
      if (ImGui::Button("Blue"))
        layer.color = colors.front();
      ImGui::SameLine();
      if (ImGui::Button("Gray"))
        layer.color = Eigen::Vector3f(.48f, .51f, .55f);
      ImGui::Separator();
      ImGui::Text("%zu joints | %zu frames", layer.motion.skeleton->size(), layer.motion.frames());
      ImGui::Text("%.2f fps", 1 / layer.motion.interval);
      if (ImGui::CollapsingHeader("Motion editing")) {
        ImGui::SliderInt("Radius", &s.radius, 0, 20);
        if (ImGui::Button("Smooth")) {
          try {
            auto edited = smooth(layer.motion, s.radius);
            s.snapshot(layer);
            layer.motion = std::move(edited);
            s.changed(layer);
            s.status = "Smoothing applied";
          } catch (const std::exception &e) {
            s.status = e.what();
          }
        }
        ImGui::SameLine();
        if (ImGui::Button("Restore original")) {
          layer.motion = layer.original;
          s.changed(layer);
          s.status = "Original restored";
        }
        const auto &joints = layer.motion.skeleton->joints();
        s.joint = std::clamp(s.joint, 0, int(joints.size()) - 1);
        if (ImGui::BeginCombo("Joint", joints[s.joint].name.c_str())) {
          for (std::size_t j = 0; j < joints.size(); ++j)
            if (ImGui::Selectable(joints[j].name.c_str(), s.joint == int(j)))
              s.joint = static_cast<int>(j);
          ImGui::EndCombo();
        }
        ImGui::DragFloat3("Offset (m)", s.translation, .005f);
        ImGui::DragFloat3("Rotation (deg)", s.rotation, .5f);
        if (ImGui::Button("Apply to all frames")) {
          try {
            const Eigen::Vector3d t(s.translation[0], s.translation[1], s.translation[2]),
                r = Eigen::Vector3d(s.rotation[0], s.rotation[1], s.rotation[2]) * std::acos(-1.) /
                    180.;
            auto edited = offset_joint(layer.motion, s.joint, t, from_euler(r, {0, 1, 2}));
            s.snapshot(layer);
            layer.motion = std::move(edited);
            s.changed(layer);
            s.status = "Joint offset applied";
          } catch (const std::exception &e) {
            s.status = e.what();
          }
        }
        ImGui::InputText("Export path", s.export_path, sizeof(s.export_path));
        ImGui::Checkbox("Write lossless BVH companion", &s.export_bvh_companion);
        if (ImGui::Button("Save edited motion (.bvh or .anima)")) {
          try {
            save_motion_layer(std::size_t(s.selected), s.export_path, s.export_bvh_companion);
            s.status = "Motion saved";
          } catch (const std::exception &e) {
            s.status = e.what();
          }
        }
      }
      if (ImGui::CollapsingHeader("Joint inspection")) {
        const auto pose = sample(layer.motion, layer.motion.start + s.time);
        const auto p = joint_positions(pose)[s.joint];
        ImGui::TextWrapped("%s", layer.motion.skeleton->joints()[s.joint].name.c_str());
        ImGui::Text("World: %.3f %.3f %.3f", p.x(), p.y(), p.z());
        const auto &q = pose.local[s.joint].rotation;
        ImGui::Text("q: %.3f %.3f %.3f %.3f", q.w(), q.x(), q.y(), q.z());
      }
      if (s.layers.size() == 2 &&
          compatible(*s.layers[0].motion.skeleton, *s.layers[1].motion.skeleton)) {
        const auto a = joint_positions(
                       sample(s.layers[0].motion, s.layers[0].motion.start + s.time)),
                   b = joint_positions(
                       sample(s.layers[1].motion, s.layers[1].motion.start + s.time));
        double error = 0;
        for (std::size_t j = 0; j < a.size(); ++j)
          error += (a[j] - b[j]).squaredNorm();
        ImGui::Text("Joint RMSE: %.5f m", std::sqrt(error / a.size()));
      }
      s.controls(*this);
      if (!s.status.empty())
        ImGui::TextWrapped("%s", s.status.c_str());
      if (on_controls)
        on_controls(*this);
      ImGui::Separator();
      ImGui::TextWrapped("Click: select | Alt drag: orbit | Right drag: pan\nWheel: zoom | Space: "
                         "play/pause | Ctrl/Cmd Z: undo");
      ImGui::End();
    }
    if (options.show_controls && s.material_preview) {
      bool open = true;
      ImGui::SetNextWindowPos(ImVec2(panel_width + 10, 12), ImGuiCond_FirstUseEver);
      if (ImGui::Begin("Material preview", &open, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted(s.material_preview_label.c_str());
        if (ImGui::Button("Refresh from playhead")) {
          try {
            show_material_preview(s.preview_layer ? std::optional<std::size_t>(s.selected)
                                                  : std::nullopt);
          } catch (const std::exception &e) {
            s.status = e.what();
          }
        }
        if (context.uploaded_preview != s.material_preview) {
          if (!context.preview_texture)
            glGenTextures(1, &context.preview_texture);
          glPushAttrib(GL_TEXTURE_BIT);
          glBindTexture(GL_TEXTURE_2D, context.preview_texture);
          glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
          glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
          const auto &img = *s.material_preview;
          glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height, 0, GL_RGBA,
                       GL_UNSIGNED_BYTE, img.rgba.data());
          glPopAttrib();
          context.uploaded_preview = s.material_preview;
        }
        ImGui::Image(ImTextureID(context.preview_texture),
                     ImVec2(float(s.material_preview->width), float(s.material_preview->height)));
      }
      ImGui::End();
      if (!open)
        s.material_preview.reset();
    }
    for (auto it = context.textures.begin(); it != context.textures.end();) {
      if (it->first.use_count() == 1) {
        glDeleteTextures(1, &it->second);
        it = context.textures.erase(it);
      } else
        ++it;
    }
    if (s.ui_edit && !ImGui::IsAnyItemActive() && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
      try {
        commit_edit();
      } catch (const std::exception &e) {
        s.status = e.what();
        cancel_edit();
      }
      s.ui_edit = false;
    }
    if (s.resize_requested) {
      glfwSetWindowSize(context.window, s.capture_width, s.capture_height);
      prepare_framebuffer(context.window);
      s.resize_requested = false;
    }
    int width, height;
    glfwGetFramebufferSize(context.window, &width, &height);
    if (width <= 0 || height <= 0) {
      ImGui::EndFrame();
      continue;
    }
    glViewport(0, 0, width, height);
    glClearColor(s.environment.sky_bottom.x(), s.environment.sky_bottom.y(),
                 s.environment.sky_bottom.z(), 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    background(s.environment);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    const bool clean_capture = s.capture_clean && ((s.recording && options.sequence.empty()) ||
                                                   !s.requested_capture.empty());
    const int left = (options.show_controls && !clean_capture
                          ? static_cast<int>(panel_width * width / io.DisplaySize.x)
                          : 0),
              views = s.layout == ViewerLayout::FourViews ? 4 :
                      s.overlay ? 1 : static_cast<int>(s.layers.size());
    const bool all_layers = s.overlay || s.layout == ViewerLayout::FourViews;
    for (int v = 0; v < views; ++v) {
      const bool four = s.layout == ViewerLayout::FourViews;
      const int col = four ? v % 2 : v, row = four ? v / 2 : 0;
      const int cols = four ? 2 : views, rows = four ? 2 : 1;
      const int a = left + (width-left)*col/cols, b = left+(width-left)*(col+1)/cols;
      const int top = height*row/rows, bottom = height*(row+1)/rows;
      if (b <= a || bottom <= top) continue;
      const ViewerView view = four ? (v == 3 ? ViewerView::Perspective : ViewerView(v+1))
                                   : ViewerView::Perspective;
      ViewerViewport rect{double(a)*io.DisplaySize.x/width, double(top)*io.DisplaySize.y/height,
                          double(b-a)*io.DisplaySize.x/width,
                          double(bottom-top)*io.DisplaySize.y/height, view};
      s.viewport_id = v;
      if (options.show_controls && !clean_capture) {
        s.orientation_widget(*this,rect);
        s.viewport_interaction(*this,rect,std::size_t(all_layers ? s.selected : v));
        s.navigate(*this,rect);
      }
      const auto settings = view_camera(view);
      const auto target = camera_target(view);
      const auto camera = camera_matrix(camera_position(view), target, settings.yaw);
      glViewport(a,height-bottom,b-a,bottom-top);
      // Clip lines, shadows, and annotations to their own viewport.
      glEnable(GL_SCISSOR_TEST); glScissor(a,height-bottom,b-a,bottom-top);
      background(s.environment);
      projection(static_cast<float>(b-a)/(bottom-top),settings.distance,view != ViewerView::Perspective);
      glMatrixMode(GL_MODELVIEW);
      glLoadMatrixf(camera.data());
      const auto scene = s.scene_transform.matrix();
      glMultMatrixd(scene.data());
      const auto &light = s.environment.light_direction;
      const GLfloat key_light[] = {light.x(), light.y(), light.z(), 0},
                    fill_light[] = {.8f, .3f, -.7f, 0};
      glLightfv(GL_LIGHT0, GL_POSITION, key_light);
      glLightfv(GL_LIGHT1, GL_POSITION, fill_light);
      s.draw_objects(context);
      if (s.environment.shadow_mode == ViewerShadowMode::Projected)
        s.draw_shadows(all_layers ? -1 : v);
      const auto local_center = (s.scene_transform.rotation.conjugate() *
                                 (target.cast<double>() - s.scene_transform.translation))
                                    .cast<float>()
                                    .eval();
      const bool floor = std::any_of(s.objects.begin(), s.objects.end(),
                                     [](const SceneObject &o){return o.visible && o.plane;});
      grid(settings.distance, local_center, s.environment, floor);
      if (all_layers) {
        for (std::size_t i = 0; i < s.layers.size(); ++i) {
          s.draw_layer(i, context);
          s.draw_annotations(i, *this);
        }
      } else {
        s.draw_layer(static_cast<std::size_t>(v), context);
        s.draw_annotations(v, *this);
      }
      if (s.environment.shadows && s.environment.shadow_opacity > 0 &&
          s.environment.shadow_mode == ViewerShadowMode::ShadowMap) {
        try {
          if (!context.shadowmap)
            context.shadowmap = std::make_unique<ViewerShadowMap>();
          s.draw_shadowmap(all_layers ? -1 : v, *context.shadowmap);
        } catch (const std::exception &e) {
          if (context.strict)
            throw;
          s.status = e.what();
        }
      }
      glDisable(GL_SCISSOR_TEST);
      const char *view_labels[] = {"Front", "Top", "Side", "Perspective"};
      const std::string label = four ? view_labels[v] : s.overlay ? "Overlay" : s.layers[v].label;
      if (four)
        ImGui::GetBackgroundDrawList()->AddRect(
            ImVec2(float(rect.x), float(rect.y)),
            ImVec2(float(rect.x + rect.width), float(rect.y + rect.height)),
            IM_COL32(166, 181, 197, 255));
      if (options.show_labels)
        ImGui::GetBackgroundDrawList()->AddText(ImVec2(float(rect.x) + 18, float(rect.y) + 18),
                                                IM_COL32(35, 46, 61, 255), label.c_str());
    }
    glDisable(GL_DEPTH_TEST);
    ImGui::Render();
    glViewport(0, 0, width, height);
    if (!clean_capture)
      ImGui_ImplOpenGL2_RenderDrawData(ImGui::GetDrawData());
    ++rendered;
    if (!options.capture.empty() && (options.frame_limit == 0 || rendered >= options.frame_limit))
      save_pixels(options.capture, width, height);
    if (!s.requested_capture.empty()) {
      save_pixels(s.requested_capture, width, height);
      s.requested_capture.clear();
    }
    if (s.recording) {
      std::ostringstream filename;
      filename << "frame-" << std::setw(6) << std::setfill('0') << s.recorded_frames
               << (s.record_png ? ".png" : ".ppm");
      save_pixels(s.recording->directory() / filename.str(), width, height);
      s.recording->record(s.recorded_frames++, s.time, dt);
      if (!s.playing && options.sequence.empty())
        s.finish_recording();
    }
    glfwSwapBuffers(context.window);
    if (options.frame_limit > 0 && rendered >= options.frame_limit)
      break;
  }
  if (require_empty_sequence && s.recorded_frames != std::size_t(options.frame_limit))
    throw std::runtime_error("Capture stopped before every requested frame was written");
  s.finish_recording();
}
void view(const Character &c, const ViewerOptions &options) {
  Viewer v;
  v.add_character(c);
  v.launch(options);
}
void compare(const Character &c, const SampledMotion &a, const SampledMotion &b,
             const ViewerOptions &options) {
  Viewer v;
  v.add_character(c, a, "Original");
  v.add_character(c, b, "Edited");
  v.launch(options);
}
void view(const SampledMotion &m, const ViewerOptions &options) {
  Viewer v;
  v.add_motion(m);
  v.launch(options);
}
void compare(const SampledMotion &a, const SampledMotion &b, const ViewerOptions &options) {
  Viewer v;
  v.add_motion(a, "Original");
  v.add_motion(b, "Edited");
  v.launch(options);
}
} // namespace anima
