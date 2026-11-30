// SPDX-License-Identifier: MPL-2.0
#include "viewer_shadowmap.h"
#include <GLFW/glfw3.h>
#include <cmath>
#ifndef APIENTRY
#define APIENTRY
#endif
namespace anima {
namespace {
constexpr GLenum framebuffer_target = 0x8D40, framebuffer_binding = 0x8CA6,
                 depth_attachment = 0x8D00, framebuffer_complete = 0x8CD5;
}

struct ViewerShadowMap::Impl {
#define PROC(R, N, A) R(APIENTRY *N) A = nullptr
  PROC(GLuint, CreateShader, (GLenum));
  PROC(void, ShaderSource, (GLuint, GLsizei, const char **, const GLint *));
  PROC(void, CompileShader, (GLuint));
  PROC(void, GetShaderiv, (GLuint, GLenum, GLint *));
  PROC(void, GetShaderInfoLog, (GLuint, GLsizei, GLsizei *, char *));
  PROC(void, DeleteShader, (GLuint));
  PROC(GLuint, CreateProgram, ());
  PROC(void, AttachShader, (GLuint, GLuint));
  PROC(void, LinkProgram, (GLuint));
  PROC(void, GetProgramiv, (GLuint, GLenum, GLint *));
  PROC(void, DeleteProgram, (GLuint));
  PROC(void, UseProgram, (GLuint));
  PROC(GLint, GetUniformLocation, (GLuint, const char *));
  PROC(void, Uniform1i, (GLint, GLint));
  PROC(void, Uniform1f, (GLint, GLfloat));
  PROC(void, Uniform2f, (GLint, GLfloat, GLfloat));
  PROC(void, UniformMatrix4fv, (GLint, GLsizei, GLboolean, const GLfloat *));
  PROC(void, ActiveTexture, (GLenum));
  PROC(void, GenFramebuffersEXT, (GLsizei, GLuint *));
  PROC(void, DeleteFramebuffersEXT, (GLsizei, const GLuint *));
  PROC(void, BindFramebufferEXT, (GLenum, GLuint));
  PROC(void, FramebufferTexture2DEXT, (GLenum, GLenum, GLenum, GLuint, GLint));
  PROC(GLenum, CheckFramebufferStatusEXT, (GLenum));
#undef PROC
  GLuint framebuffer = 0, texture = 0, program = 0;
  int resolution = 0;
  Impl() {
#define LOAD(N)                                                                                    \
  N = reinterpret_cast<decltype(N)>(glfwGetProcAddress("gl" #N));                                  \
  if (!N)                                                                                          \
  throw std::runtime_error("Shadow maps require OpenGL entry point gl" #N)
    LOAD(CreateShader);
    LOAD(ShaderSource);
    LOAD(CompileShader);
    LOAD(GetShaderiv);
    LOAD(GetShaderInfoLog);
    LOAD(DeleteShader);
    LOAD(CreateProgram);
    LOAD(AttachShader);
    LOAD(LinkProgram);
    LOAD(GetProgramiv);
    LOAD(DeleteProgram);
    LOAD(UseProgram);
    LOAD(GetUniformLocation);
    LOAD(Uniform1i);
    LOAD(Uniform1f);
    LOAD(Uniform2f);
    LOAD(UniformMatrix4fv);
    LOAD(ActiveTexture);
    LOAD(GenFramebuffersEXT);
    LOAD(DeleteFramebuffersEXT);
    LOAD(BindFramebufferEXT);
    LOAD(FramebufferTexture2DEXT);
    LOAD(CheckFramebufferStatusEXT);
#undef LOAD
  }
  ~Impl() {
    if (program)
      DeleteProgram(program);
    if (texture)
      glDeleteTextures(1, &texture);
    if (framebuffer)
      DeleteFramebuffersEXT(1, &framebuffer);
  }
  GLuint shader(GLenum kind, const char *source) {
    GLuint id = CreateShader(kind);
    ShaderSource(id, 1, &source, nullptr);
    CompileShader(id);
    GLint ok = 0;
    GetShaderiv(id, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char message[2048]{};
      GetShaderInfoLog(id, sizeof(message), nullptr, message);
      DeleteShader(id);
      throw std::runtime_error(std::string("Shadow shader: ") + message);
    }
    return id;
  }
  void initialize() {
    if (program)
      return;
    const char *vertex = R"GLSL(#version 120
      uniform mat4 shadowFromEye;
      varying vec4 shadowPosition;
      void main() {
        gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
        shadowPosition = shadowFromEye * gl_ModelViewMatrix * gl_Vertex;
      }
    )GLSL";
    const char *fragment = R"GLSL(#version 120
      uniform sampler2D depths;
      uniform float opacity, bias;
      uniform int samples;
      uniform vec2 softness;
      varying vec4 shadowPosition;
      void main() {
        vec3 p = shadowPosition.xyz / shadowPosition.w;
        if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z < 0.0 || p.z > 1.0)
          discard;
        vec2 dx = dFdx(p.xy), dy = dFdy(p.xy);
        float det = dx.x * dy.y - dx.y * dy.x;
        vec2 slope = abs(det) < 1e-12 ? vec2(0.0) :
          vec2(dy.y * dFdx(p.z) - dx.y * dFdy(p.z),
               dx.x * dFdy(p.z) - dy.x * dFdx(p.z)) / det;
        float b = bias;
        float occlusion = 0.0;
        for (int k = 0; k < 16; ++k) {
          if (k >= samples) break;
          float radius = samples == 1 ? 0.0 : sqrt((float(k) + 0.5) / float(samples));
          float angle = float(k) * 2.39996323;
          vec2 uv = p.xy + radius * softness * vec2(cos(angle), sin(angle));
          float receiver = p.z + dot(slope, uv - p.xy);
          occlusion += receiver - b > texture2D(depths, uv).r ? 1.0 : 0.0;
        }
        gl_FragColor = vec4(0.0, 0.0, 0.0, opacity * occlusion / float(samples));
      }
    )GLSL";
    GLuint vs = shader(GL_VERTEX_SHADER, vertex), fs = 0;
    try {
      fs = shader(GL_FRAGMENT_SHADER, fragment);
    } catch (...) {
      DeleteShader(vs);
      throw;
    }
    GLuint id = CreateProgram();
    AttachShader(id, vs);
    AttachShader(id, fs);
    LinkProgram(id);
    DeleteShader(vs);
    DeleteShader(fs);
    GLint ok = 0;
    GetProgramiv(id, GL_LINK_STATUS, &ok);
    if (!ok) {
      DeleteProgram(id);
      throw std::runtime_error("Shadow shader link failed");
    }
    program = id;
    GenFramebuffersEXT(1, &framebuffer);
    glGenTextures(1, &texture);
  }
};
ViewerShadowMap::ViewerShadowMap() : impl_(std::make_unique<Impl>()) {}
ViewerShadowMap::~ViewerShadowMap() = default;
void ViewerShadowMap::apply(const std::vector<Eigen::Vector3d> &points, const ViewerEnvironment &e,
                            const std::function<void()> &draw) {
  if (points.empty())
    return;
  auto &g = *impl_;
  g.initialize();
  GLint old_fbo, old_program, old_active, old_mode;
  glGetIntegerv(framebuffer_binding, &old_fbo);
  glGetIntegerv(GL_CURRENT_PROGRAM, &old_program);
  glGetIntegerv(GL_ACTIVE_TEXTURE, &old_active);
  glGetIntegerv(GL_MATRIX_MODE, &old_mode);
  Eigen::Matrix4d eye;
  glGetDoublev(GL_MODELVIEW_MATRIX, eye.data());
  glPushAttrib(GL_ALL_ATTRIB_BITS);
  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  struct Restore {
    Impl &g;
    GLint fbo, program, active, mode;
    ~Restore() {
      g.BindFramebufferEXT(framebuffer_target, fbo);
      g.UseProgram(program);
      glMatrixMode(GL_PROJECTION);
      glPopMatrix();
      glMatrixMode(GL_MODELVIEW);
      glPopMatrix();
      glPopAttrib();
      g.ActiveTexture(active);
      glMatrixMode(mode);
    }
  } restore{g, old_fbo, old_program, old_active, old_mode};
  g.ActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, g.texture);
  GLint maximum = 0;
  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximum);
  if (e.shadow_resolution > maximum)
    throw std::runtime_error("Shadow resolution exceeds GPU limit");
  if (g.resolution != e.shadow_resolution) {
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, e.shadow_resolution, e.shadow_resolution,
                 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const GLfloat white[]{1, 1, 1, 1};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, white);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    g.resolution = e.shadow_resolution;
  }
  g.BindFramebufferEXT(framebuffer_target, g.framebuffer);
  g.FramebufferTexture2DEXT(framebuffer_target, depth_attachment, GL_TEXTURE_2D, g.texture, 0);
  glDrawBuffer(GL_NONE);
  glReadBuffer(GL_NONE);
  if (g.CheckFramebufferStatusEXT(framebuffer_target) != framebuffer_complete)
    throw std::runtime_error("Depth shadow framebuffer is incomplete");
  Eigen::Vector3d z = e.light_direction.cast<double>().normalized();
  Eigen::Vector3d x = z.unitOrthogonal(), y = z.cross(x);
  Eigen::Matrix4d view = Eigen::Matrix4d::Identity();
  view.block<1, 3>(0, 0) = x.transpose();
  view.block<1, 3>(1, 0) = y.transpose();
  view.block<1, 3>(2, 0) = z.transpose();
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(INFINITY), hi = -lo;
  for (const auto &p : points) {
    Eigen::Vector3d q = view.block<3, 3>(0, 0) * p;
    lo = lo.cwiseMin(q);
    hi = hi.cwiseMax(q);
  }
  double pad = .03 + .03 * (hi - lo).maxCoeff();
  lo.array() -= pad;
  hi.array() += pad;
  glViewport(0, 0, e.shadow_resolution, e.shadow_resolution);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_CULL_FACE);
  glDisable(GL_ALPHA_TEST);
  glDisable(GL_STENCIL_TEST);
  glDisable(GL_TEXTURE_2D);
  glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
  glDepthMask(GL_TRUE);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LESS);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(2, 2);
  glClearDepth(1);
  glClear(GL_DEPTH_BUFFER_BIT);
  g.UseProgram(0);
  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  glOrtho(lo.x(), hi.x(), lo.y(), hi.y(), -hi.z(), -lo.z());
  Eigen::Matrix4d projection;
  glGetDoublev(GL_PROJECTION_MATRIX, projection.data());
  glMatrixMode(GL_MODELVIEW);
  glLoadMatrixd(view.data());
  draw();
  g.BindFramebufferEXT(framebuffer_target, old_fbo);
  // Restore the original camera and viewport before compositing on visible geometry.
  glMatrixMode(GL_PROJECTION);
  glPopMatrix();
  glPushMatrix();
  glMatrixMode(GL_MODELVIEW);
  glPopMatrix();
  glPushMatrix();
  glPopAttrib();
  glPushAttrib(GL_ALL_ATTRIB_BITS);
  g.ActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, g.texture);
  glDisable(GL_LIGHTING);
  glDisable(GL_CULL_FACE);
  glDisable(GL_ALPHA_TEST);
  glDisable(GL_STENCIL_TEST);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(-1, -1); // Match the visible surface despite fixed-function/shader roundoff.
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LEQUAL);
  glDepthMask(GL_FALSE);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  g.UseProgram(g.program);
  Eigen::Matrix4d bias = Eigen::Matrix4d::Identity();
  bias.diagonal().head<3>().setConstant(.5);
  bias.block<3, 1>(0, 3).setConstant(.5);
  Eigen::Matrix4f shadow = (bias * projection * view * eye.inverse()).cast<float>();
  auto uniform = [&](const char *s) { return g.GetUniformLocation(g.program, s); };
  g.UniformMatrix4fv(uniform("shadowFromEye"), 1, GL_FALSE, shadow.data());
  g.Uniform1i(uniform("depths"), 0);
  g.Uniform1i(uniform("samples"), e.shadow_samples);
  g.Uniform1f(uniform("opacity"), e.shadow_opacity);
  g.Uniform1f(uniform("bias"), e.shadow_bias);
  g.Uniform2f(uniform("softness"), e.shadow_softness / (hi.x() - lo.x()),
              e.shadow_softness / (hi.y() - lo.y()));
  draw();
}
} // namespace anima
