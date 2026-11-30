// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "viewer_internal.h"
#include "viewer_shadowmap.h"
#include <GLFW/glfw3.h>
#include <anima/kinematics.h>
#include <cmath>
namespace anima {
void Viewer::Impl::draw_shadowmap(int layer, ViewerShadowMap &map) {
  struct Mesh {
    Matrix<double> points;
    Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces;
    bool fit_bounds = true;
  };
  std::vector<Mesh> meshes;
  std::vector<Eigen::Vector3d> bounds;
  if (show_mesh)
    for (std::size_t i = 0; i < layers.size(); ++i)
      if ((layer < 0 || int(i) == layer) && layers[i].character)
        for (const auto &m : layers[i].character->meshes)
          if (m.material.alpha_mode == AlphaMode::Opaque)
            meshes.push_back({deform_mesh(m, display_pose(layers[i], time),
                                          layers[i].skinning ? SkinningMethod::DualQuaternion
                                                             : SkinningMethod::LinearBlend)
                                  .positions,
                              m.triangles});
  for (const auto &o : objects)
    if (o.visible)
      for (const auto &m : o.character.meshes)
        if (m.material.alpha_mode == AlphaMode::Opaque) {
          auto p = deform_mesh(m, rest_pose(o.character.skeleton)).positions;
          for (Eigen::Index i = 0; i < p.rows(); ++i)
            p.row(i) = (o.placement.translation +
                        o.placement.rotation * o.placement.scale.cwiseProduct(p.row(i).transpose()))
                           .transpose();
          meshes.push_back({std::move(p), m.triangles, !o.plane});
        }
  // Receiver floor size must not dilute shadow resolution around the casters.
  for (const auto &m : meshes) if (m.fit_bounds)
    for (Eigen::Index i = 0; i < m.points.rows(); ++i)
      bounds.push_back(m.points.row(i));
  if (show_skeleton)
    for (std::size_t i = 0; i < layers.size(); ++i)
      if ((layer < 0 || int(i) == layer) && layers[i].show_skeleton) {
        auto p = joint_positions(display_pose(layers[i], time));
        for (const auto &v : p) {
          bounds.push_back(v + Eigen::Vector3d::Constant(.1));
          bounds.push_back(v - Eigen::Vector3d::Constant(.1));
        }
      }
  // Include the portion of each floor that receives caster shadows. Fitting
  // only the casters can clip the shadow before it reaches the ground.
  const auto casters = bounds;
  const Eigen::Vector3d light = environment.light_direction.cast<double>().normalized();
  for (const auto &o : objects) if (o.visible && o.plane) {
    const Eigen::Vector3d normal = o.placement.rotation * Eigen::Vector3d::UnitY();
    const double denominator = normal.dot(light);
    if (std::abs(denominator) < 1e-6) continue;
    for (const auto &p : casters) {
      const double t = normal.dot(p-o.placement.translation)/denominator;
      if (t >= 0) bounds.push_back(p-t*light);
    }
  }
  struct Restore {
    bool &flag;
    ~Restore() { flag = false; }
  } restore{shadow_pass};
  shadow_pass = true;
  map.apply(bounds, environment, [&] {
    glDisable(GL_LIGHTING);
    glDisable(GL_TEXTURE_2D);
    glBegin(GL_TRIANGLES);
    for (const auto &m : meshes)
      for (Eigen::Index f = 0; f < m.faces.rows(); ++f)
        for (int j = 0; j < 3; ++j) {
          int i = m.faces(f, j);
          glVertex3d(m.points(i, 0), m.points(i, 1), m.points(i, 2));
        }
    glEnd();
    if (show_skeleton)
      for (std::size_t i = 0; i < layers.size(); ++i)
        if (layer < 0 || int(i) == layer)
          skeleton(layers[i], time, Eigen::Vector3f::Zero(), 1);
  });
}
void Viewer::Impl::draw_shadows(int layer) {
  if (!environment.shadows || environment.shadow_opacity <= 0)
    return;
  struct Mesh {
    Matrix<double> points;
    Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces;
  };
  std::vector<Mesh> meshes;
  if (show_mesh)
    for (std::size_t k = 0; k < layers.size(); ++k)
      if (layer < 0 || int(k) == layer) {
        const auto &l = layers[k];
        if (l.character)
          for (const auto &m : l.character->meshes) {
            if (m.material.alpha_mode == AlphaMode::Blend)
              continue;
            meshes.push_back({deform_mesh(m, display_pose(l, time),
                                          l.skinning ? SkinningMethod::DualQuaternion
                                                     : SkinningMethod::LinearBlend)
                                  .positions,
                              m.triangles});
          }
      }
  for (const auto &o : objects)
    if (o.visible && !o.plane)
      for (const auto &m : o.character.meshes) {
        if (m.material.alpha_mode == AlphaMode::Blend)
          continue;
        auto p = deform_mesh(m, rest_pose(o.character.skeleton)).positions;
        for (Eigen::Index k = 0; k < p.rows(); ++k)
          p.row(k) = (o.placement.translation +
                      o.placement.rotation * o.placement.scale.cwiseProduct(p.row(k).transpose()))
                         .transpose();
        meshes.push_back({p, m.triangles});
      }
  glPushAttrib(GL_ALL_ATTRIB_BITS);
  struct Restore {
    bool &flag;
    ~Restore() {
      flag = false;
      glPopAttrib();
    }
  } restore{shadow_pass};
  shadow_pass = true;
  glDisable(GL_LIGHTING);
  glDisable(GL_TEXTURE_2D);
  glDisable(GL_CULL_FACE);
  glEnable(GL_STENCIL_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glDepthMask(GL_FALSE);
  const int samples = environment.shadow_samples;
  const float alpha = 1 - std::pow(1 - environment.shadow_opacity, 1.f / samples);
  for (const auto &o : objects)
    if (o.visible && o.plane) {
      Eigen::Vector3d normal = o.placement.rotation * Eigen::Vector3d::UnitY();
      Eigen::Vector4d plane;
      plane << normal, -normal.dot(o.placement.translation);
      const Eigen::Vector3d base = environment.light_direction.cast<double>().normalized();
      if (normal.dot(base) <= .05)
        continue;
      const Eigen::Vector3d u = base.unitOrthogonal(), v = base.cross(u);
      for (int k = 0; k < samples; ++k) {
        glStencilMask(0xff);
        glClearStencil(0);
        glClear(GL_STENCIL_BUFFER_BIT);
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glStencilFunc(GL_ALWAYS, 1, 0xff);
        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
        const auto m = o.placement.matrix();
        glPushMatrix();
        glMultMatrixd(m.data());
        glBegin(GL_QUADS);
        glVertex3d(-.5, 0, -.5);
        glVertex3d(-.5, 0, .5);
        glVertex3d(.5, 0, .5);
        glVertex3d(.5, 0, -.5);
        glEnd();
        glPopMatrix();
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDisable(GL_DEPTH_TEST);
        glStencilFunc(GL_EQUAL, 1, 0xff);
        glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
        const double radius = samples == 1
                                  ? 0
                                  : environment.shadow_softness * std::sqrt((k + .5) / samples),
                     angle = k * 2.399963229728653;
        Eigen::Vector4d light;
        light << base + radius * (std::cos(angle) * u + std::sin(angle) * v), 0;
        const double denominator = plane.dot(light);
        if (denominator <= .02)
          continue;
        const Eigen::Matrix4d project =
            Eigen::Matrix4d::Identity() - light * plane.transpose() / denominator;
        glPushMatrix();
        glMultMatrixd(project.data());
        glColor4f(0, 0, 0, alpha);
        if (show_skeleton)
          for (std::size_t j = 0; j < layers.size(); ++j)
            if (layer < 0 || int(j) == layer)
              skeleton(layers[j], time, Eigen::Vector3f::Zero(), alpha);
        glColor4f(0, 0, 0, alpha);
        glDisable(GL_LIGHTING);
        glBegin(GL_TRIANGLES);
        for (const auto &m : meshes)
          for (Eigen::Index f = 0; f < m.faces.rows(); ++f)
            for (int j = 0; j < 3; ++j) {
              const auto i = m.faces(f, j);
              glVertex3d(m.points(i, 0), m.points(i, 1), m.points(i, 2));
            }
        glEnd();
        glPopMatrix();
      }
    }
}
} // namespace anima
