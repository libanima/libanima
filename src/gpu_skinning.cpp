// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "deformation_detail.h"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <anima/gpu_skinning.h>
#include <array>
#include <cstddef>
#include <limits>
#include <string>
#ifndef APIENTRY
#define APIENTRY
#endif
namespace anima {
namespace {
// Load only the GL entry points used here. The public header has no GL dependency.
struct GL {
#define PROC(R, N, A) R(APIENTRY *N) A = nullptr
  PROC(GLuint, CreateShader, (GLenum));
  PROC(void, ShaderSource, (GLuint, GLsizei, const char **, const GLint *));
  PROC(void, CompileShader, (GLuint));
  PROC(void, GetShaderiv, (GLuint, GLenum, GLint *));
  PROC(void, GetShaderInfoLog, (GLuint, GLsizei, GLsizei *, char *));
  PROC(void, DeleteShader, (GLuint));
  PROC(GLuint, CreateProgram, ());
  PROC(void, AttachShader, (GLuint, GLuint));
  PROC(void, BindAttribLocation, (GLuint, GLuint, const char *));
  PROC(void, LinkProgram, (GLuint));
  PROC(void, GetProgramiv, (GLuint, GLenum, GLint *));
  PROC(void, GetProgramInfoLog, (GLuint, GLsizei, GLsizei *, char *));
  PROC(void, DeleteProgram, (GLuint));
  PROC(void, UseProgram, (GLuint));
  PROC(GLint, GetUniformLocation, (GLuint, const char *));
  PROC(void, Uniform1i, (GLint, GLint));
  PROC(void, Uniform2f, (GLint, GLfloat, GLfloat));
  PROC(void, Uniform4fv, (GLint, GLsizei, const GLfloat *));
  PROC(void, UniformMatrix4fv, (GLint, GLsizei, GLboolean, const GLfloat *));
  PROC(void, GenBuffers, (GLsizei, GLuint *));
  PROC(void, DeleteBuffers, (GLsizei, const GLuint *));
  PROC(void, BindBuffer, (GLenum, GLuint));
  PROC(void, BufferData, (GLenum, std::ptrdiff_t, const void *, GLenum));
  PROC(void, VertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void *));
  PROC(void, EnableVertexAttribArray, (GLuint));
  PROC(void, DisableVertexAttribArray, (GLuint));
  PROC(void, GetVertexAttribiv, (GLuint, GLenum, GLint *));
  PROC(void, GetVertexAttribPointerv, (GLuint, GLenum, void **));
  PROC(void, ActiveTexture, (GLenum));
  PROC(void, GenFramebuffersEXT, (GLsizei, GLuint *));
  PROC(void, DeleteFramebuffersEXT, (GLsizei, const GLuint *));
  PROC(void, BindFramebufferEXT, (GLenum, GLuint));
  PROC(void, FramebufferTexture2DEXT, (GLenum, GLenum, GLenum, GLuint, GLint));
  PROC(GLenum, CheckFramebufferStatusEXT, (GLenum));
#undef PROC
  GL() {
#define LOAD(N)                                                                                    \
  N = reinterpret_cast<decltype(N)>(glfwGetProcAddress("gl" #N));                                  \
  if (!N)                                                                                          \
  throw std::runtime_error("Missing OpenGL entry point gl" #N)
    LOAD(CreateShader);
    LOAD(ShaderSource);
    LOAD(CompileShader);
    LOAD(GetShaderiv);
    LOAD(GetShaderInfoLog);
    LOAD(DeleteShader);
    LOAD(CreateProgram);
    LOAD(AttachShader);
    LOAD(BindAttribLocation);
    LOAD(LinkProgram);
    LOAD(GetProgramiv);
    LOAD(GetProgramInfoLog);
    LOAD(DeleteProgram);
    LOAD(UseProgram);
    LOAD(GetUniformLocation);
    LOAD(Uniform1i);
    LOAD(Uniform2f);
    LOAD(Uniform4fv);
    LOAD(UniformMatrix4fv);
    LOAD(GenBuffers);
    LOAD(DeleteBuffers);
    LOAD(BindBuffer);
    LOAD(BufferData);
    LOAD(VertexAttribPointer);
    LOAD(EnableVertexAttribArray);
    LOAD(DisableVertexAttribArray);
    LOAD(GetVertexAttribiv);
    LOAD(GetVertexAttribPointerv);
    LOAD(ActiveTexture);
    if (glfwExtensionSupported("GL_EXT_framebuffer_object")) {
      LOAD(GenFramebuffersEXT);
      LOAD(DeleteFramebuffersEXT);
      LOAD(BindFramebufferEXT);
      LOAD(FramebufferTexture2DEXT);
      LOAD(CheckFramebufferStatusEXT);
    }
#undef LOAD
  }
};
constexpr GLenum array_buffer = 0x8892, element_buffer = 0x8893, framebuffer = 0x8D40;
struct State {
  GL &g;
  GLint program = 0, array = 0, elements = 0;
  struct Attribute {
    GLint enabled, size, stride, type, normalized, buffer;
    void *pointer;
  };
  std::array<Attribute, 10> attributes{};
  explicit State(GL &gl) : g(gl) {
    glGetIntegerv(0x8B8D, &program);
    glGetIntegerv(0x8894, &array);
    glGetIntegerv(0x8895, &elements);
    for (GLuint i = 0; i < attributes.size(); ++i) {
      auto &a = attributes[i];
      g.GetVertexAttribiv(i, 0x8622, &a.enabled);
      g.GetVertexAttribiv(i, 0x8623, &a.size);
      g.GetVertexAttribiv(i, 0x8624, &a.stride);
      g.GetVertexAttribiv(i, 0x8625, &a.type);
      g.GetVertexAttribiv(i, 0x886A, &a.normalized);
      g.GetVertexAttribiv(i, 0x889F, &a.buffer);
      g.GetVertexAttribPointerv(i, 0x8645, &a.pointer);
    }
  }
  ~State() {
    for (GLuint i = 0; i < attributes.size(); ++i) {
      const auto &a = attributes[i];
      g.BindBuffer(array_buffer, GLuint(a.buffer));
      g.VertexAttribPointer(i, a.size, GLenum(a.type), GLboolean(a.normalized), a.stride,
                            a.pointer);
      if (a.enabled)
        g.EnableVertexAttribArray(i);
      else
        g.DisableVertexAttribArray(i);
    }
    g.BindBuffer(array_buffer, GLuint(array));
    g.BindBuffer(element_buffer, GLuint(elements));
    g.UseProgram(GLuint(program));
  }
};
struct TextureUnitZero {
  GL &g;
  GLint active = 0, texture = 0;
  explicit TextureUnitZero(GL &gl) : g(gl) {
    glGetIntegerv(0x84E0, &active);
    g.ActiveTexture(0x84C0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &texture);
  }
  ~TextureUnitZero() {
    glBindTexture(GL_TEXTURE_2D, GLuint(texture));
    g.ActiveTexture(GLenum(active));
  }
};
struct PixelBuffers {
  GL &g;
  GLint pack = 0, unpack = 0;
  explicit PixelBuffers(GL &gl) : g(gl) {
    glGetIntegerv(0x88ED, &pack);
    glGetIntegerv(0x88EF, &unpack);
    g.BindBuffer(0x88EB, 0);
    g.BindBuffer(0x88EC, 0);
  }
  ~PixelBuffers() {
    g.BindBuffer(0x88EB, GLuint(pack));
    g.BindBuffer(0x88EC, GLuint(unpack));
  }
};
struct Vertex {
  float position[3], normal[3], tangent[4], joints0[4], weights0[4], joints1[4], weights1[4];
  float uv[2], color[4], index;
};
const char *names[] = {"position", "normal",   "tangent", "joints0", "weights0",
                       "joints1",  "weights1", "uv",      "color",   "index"};
const int widths[] = {3, 3, 4, 4, 4, 4, 4, 2, 4, 1};
const std::size_t offsets[] = {offsetof(Vertex, position), offsetof(Vertex, normal),
                               offsetof(Vertex, tangent),  offsetof(Vertex, joints0),
                               offsetof(Vertex, weights0), offsetof(Vertex, joints1),
                               offsetof(Vertex, weights1), offsetof(Vertex, uv),
                               offsetof(Vertex, color),    offsetof(Vertex, index)};
const char *shader_body = R"GLSL(
attribute vec3 position, normal;
attribute vec4 tangent, joints0, weights0, joints1, weights1, color;
attribute vec2 uv;
attribute float index;
uniform int output_mode, has_tangents, textured, unlit, opaque;
uniform vec2 output_size;
uniform vec4 base_color;
varying vec4 result, shade, back_shade;
varying vec2 texcoord;
vec3 unit_or_zero(vec3 v) { float l=length(v); return l>0.0?v/l:vec3(0.0); }
vec4 mulq(vec4 a,vec4 b) { return vec4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz)); }
vec3 rotateq(vec4 q,vec3 v) { return v+2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
#ifdef DQ
uniform vec4 real_part[JOINTS], dual_part[JOINTS];
#else
uniform mat4 palette[JOINTS];
#endif
void main() {
  vec3 p,n,t=vec3(0.0); float handed=tangent.w;
#ifdef DQ
  float ids[8]; float ws[8];
  ids[0]=joints0.x; ids[1]=joints0.y; ids[2]=joints0.z; ids[3]=joints0.w;
  ids[4]=joints1.x; ids[5]=joints1.y; ids[6]=joints1.z; ids[7]=joints1.w;
  ws[0]=weights0.x; ws[1]=weights0.y; ws[2]=weights0.z; ws[3]=weights0.w;
  ws[4]=weights1.x; ws[5]=weights1.y; ws[6]=weights1.z; ws[7]=weights1.w;
  int reference=0;
  for(int k=1;k<8;++k) if(ws[k]>ws[reference]) reference=k;
  vec4 ref=real_part[int(ids[reference])], r=vec4(0.0), d=vec4(0.0);
  for(int k=0;k<8;++k) {
    int j=int(ids[k]); float w=ws[k]*(dot(ref,real_part[j])<0.0?-1.0:1.0);
    r+=w*real_part[j]; d+=w*dual_part[j];
  }
  float len=length(r); r/=len; d/=len; d-=r*dot(r,d);
  p=rotateq(r,position)+2.0*mulq(d,vec4(-r.xyz,r.w)).xyz;
  n=rotateq(r,normal); t=rotateq(r,tangent.xyz);
#else
  mat4 a=weights0.x*palette[int(joints0.x)]+weights0.y*palette[int(joints0.y)]
        +weights0.z*palette[int(joints0.z)]+weights0.w*palette[int(joints0.w)]
        +weights1.x*palette[int(joints1.x)]+weights1.y*palette[int(joints1.y)]
        +weights1.z*palette[int(joints1.z)]+weights1.w*palette[int(joints1.w)];
  mat3 l=mat3(a);
  vec3 c0=cross(l[1],l[2]), c1=cross(l[2],l[0]), c2=cross(l[0],l[1]);
  float determinant=dot(l[0],c0);
  p=(a*vec4(position,1.0)).xyz;
  n=mat3(c0,c1,c2)*normal/determinant;
  t=l*tangent.xyz;
  handed*=determinant<0.0?-1.0:1.0;
#endif
  n=unit_or_zero(n);
  if(has_tangents!=0) t=unit_or_zero(t-n*dot(n,t));
  if(output_mode==1) result=vec4(p,1.0);
  else if(output_mode==2) result=vec4(n,0.0);
  else result=vec4(t,handed);
  if(output_mode!=0) {
    vec2 pixel=vec2(mod(index,output_size.x),floor(index/output_size.x));
    gl_Position=vec4(2.0*(pixel+vec2(0.5))/output_size-vec2(1.0),0.0,1.0);
    gl_PointSize=1.0;
  } else gl_Position=gl_ModelViewProjectionMatrix*vec4(p,1.0);
  shade=base_color*color;
  if(opaque!=0) shade.a=1.0;
  texcoord=uv;
  back_shade=shade;
  if(unlit==0) {
    float d=dot(unit_or_zero(gl_NormalMatrix*n),unit_or_zero(gl_LightSource[0].position.xyz));
    float fill=dot(unit_or_zero(gl_NormalMatrix*n),unit_or_zero(gl_LightSource[1].position.xyz));
    vec3 ambient=gl_LightModel.ambient.rgb;
    vec3 key=gl_LightSource[0].diffuse.rgb;
    vec3 diffuse_fill=gl_LightSource[1].diffuse.rgb;
    back_shade.rgb=clamp(shade.rgb*(ambient+key*max(0.0,-d)+diffuse_fill*max(0.0,-fill)),0.0,1.0);
    shade.rgb=clamp(shade.rgb*(ambient+key*max(0.0,d)+diffuse_fill*max(0.0,fill)),0.0,1.0);
  }
}
)GLSL";
const char *fragment = R"GLSL(#version 120
uniform int output_mode, textured, unlit, opaque, double_sided;
uniform sampler2D image;
varying vec4 result, shade, back_shade;
varying vec2 texcoord;
void main() {
  if(output_mode!=0) { gl_FragColor=result; return; }
  vec4 c=double_sided!=0 && !gl_FrontFacing?back_shade:shade;
  if(textured!=0) c*=texture2D(image,texcoord);
  if(opaque!=0) c.a=1.0;
  gl_FragColor=c;
}
)GLSL";
} // namespace
struct GpuSkinner::Impl {
  GLFWwindow *context;
  GL g;
  GpuSkinningCapabilities caps;
  GLuint programs[2] = {0, 0}, buffers[2] = {0, 0}, white_texture = 0;
  std::vector<float> palette, real, dual;
  Material material;
  GLsizei count = 0, indices = 0;
  bool ready = false, tangents = false, dq = false;
  Impl() : context(glfwGetCurrentContext()) {
    if (!context)
      throw std::runtime_error("GpuSkinner requires a current GLFW context");
    GLint uniforms = 0, attribs = 0;
    glGetIntegerv(0x8B4A, &uniforms);
    glGetIntegerv(0x8869, &attribs);
    caps.max_joints = std::min(128, (uniforms - 128) / 16);
    if (caps.max_joints < 1 || attribs < 10)
      throw std::runtime_error("Insufficient GPU skinning limits");
    caps.float_readback = g.GenFramebuffersEXT && glfwExtensionSupported("GL_ARB_texture_float");
    try {
      programs[0] = program(false);
      programs[1] = program(true);
      g.GenBuffers(2, buffers);
      TextureUnitZero texture_state(g);
      PixelBuffers pixel_buffers(g);
      glPushClientAttrib(GL_CLIENT_PIXEL_STORE_BIT);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
      glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
      glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
      glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
      const unsigned char white[4] = {255, 255, 255, 255};
      glGenTextures(1, &white_texture);
      glBindTexture(GL_TEXTURE_2D, white_texture);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
      glPopClientAttrib();
      if (glGetError() != GL_NO_ERROR)
        throw std::runtime_error("GPU skinning initialization failed");
    } catch (...) {
      release();
      throw;
    }
  }
  void require_context() const {
    if (glfwGetCurrentContext() != context)
      throw std::logic_error("GpuSkinner context is not current");
  }
  void release() {
    for (auto p : programs)
      if (p)
        g.DeleteProgram(p);
    g.DeleteBuffers(2, buffers);
    if (white_texture)
      glDeleteTextures(1, &white_texture);
  }
  ~Impl() {
    if (glfwGetCurrentContext() == context)
      release();
  }
  GLuint compile(GLenum type, const std::string &source) {
    GLuint shader = g.CreateShader(type);
    const char *c = source.c_str();
    g.ShaderSource(shader, 1, &c, nullptr);
    g.CompileShader(shader);
    GLint ok = 0;
    g.GetShaderiv(shader, 0x8B81, &ok);
    if (!ok) {
      char log[4096] = {};
      g.GetShaderInfoLog(shader, sizeof(log), nullptr, log);
      g.DeleteShader(shader);
      throw std::runtime_error(std::string("Skinning shader: ") + log);
    }
    return shader;
  }
  GLuint program(bool dual_quaternion) {
    const std::string prefix = "#version 120\n#define JOINTS " + std::to_string(caps.max_joints) +
                               "\n" + (dual_quaternion ? "#define DQ\n" : "");
    GLuint v = 0, f = 0, p = 0;
    try {
      v = compile(0x8B31, prefix + shader_body);
      f = compile(0x8B30, fragment);
      p = g.CreateProgram();
      g.AttachShader(p, v);
      g.AttachShader(p, f);
      for (GLuint i = 0; i < 10; ++i)
        g.BindAttribLocation(p, i, names[i]);
      g.LinkProgram(p);
      GLint ok = 0;
      g.GetProgramiv(p, 0x8B82, &ok);
      if (!ok) {
        char log[4096] = {};
        g.GetProgramInfoLog(p, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("Skinning link: ") + log);
      }
    } catch (...) {
      if (v)
        g.DeleteShader(v);
      if (f)
        g.DeleteShader(f);
      if (p)
        g.DeleteProgram(p);
      throw;
    }
    g.DeleteShader(v);
    g.DeleteShader(f);
    return p;
  }
  GLint location(const char *name) { return g.GetUniformLocation(programs[dq ? 1 : 0], name); }
  void bind(int output_mode = 0, int width = 1, int height = 1) {
    if (!ready)
      throw std::logic_error("GpuSkinner needs a successful update");
    g.UseProgram(programs[dq ? 1 : 0]);
    g.Uniform1i(location("output_mode"), output_mode);
    g.Uniform2f(location("output_size"), float(width), float(height));
    g.Uniform1i(location("has_tangents"), tangents);
    g.Uniform1i(location("textured"), bool(material.base_color_image));
    g.Uniform1i(location("unlit"), material.unlit);
    g.Uniform1i(location("double_sided"), material.double_sided);
    g.Uniform1i(location("opaque"), material.alpha_mode == AlphaMode::Opaque);
    g.Uniform1i(location("image"), 0);
    const Eigen::Vector4f color = material.base_color.cast<float>();
    g.Uniform4fv(location("base_color"), 1, color.data());
    if (dq) {
      g.Uniform4fv(location("real_part[0]"), GLsizei(real.size() / 4), real.data());
      g.Uniform4fv(location("dual_part[0]"), GLsizei(dual.size() / 4), dual.data());
    } else
      g.UniformMatrix4fv(location("palette[0]"), GLsizei(palette.size() / 16), GL_FALSE,
                         palette.data());
    g.BindBuffer(array_buffer, buffers[0]);
    g.BindBuffer(element_buffer, buffers[1]);
    for (GLuint i = 0; i < 10; ++i) {
      g.EnableVertexAttribArray(i);
      g.VertexAttribPointer(i, widths[i], GL_FLOAT, GL_FALSE, sizeof(Vertex),
                            reinterpret_cast<void *>(offsets[i]));
    }
  }
};
GpuSkinner::GpuSkinner() : impl_(std::make_unique<Impl>()) {}
GpuSkinner::~GpuSkinner() = default;
GpuSkinningCapabilities GpuSkinner::capabilities() const {
  return impl_->caps;
}
template <class S>
void GpuSkinner::update(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose, SkinningMethod method) {
  auto &s = *impl_;
  s.require_context();
  s.ready = false;
  const auto input = detail::prepare_deformation(mesh, pose, method);
  const auto &src = input.source;
  if (input.palette.size() > std::size_t(s.caps.max_joints))
    throw std::invalid_argument("Skin palette exceeds GPU joint capacity");
  if (src.positions.rows() > 16777216 ||
      mesh.triangles.rows() > std::numeric_limits<GLsizei>::max() / 3)
    throw std::invalid_argument("Mesh exceeds GPU index capacity");
  s.dq = !mesh.joint_nodes.empty() && method == SkinningMethod::DualQuaternion;
  s.tangents = bool(src.tangents.size());
  s.material = mesh.material;
  s.palette.clear();
  s.real.clear();
  s.dual.clear();
  std::vector<Mat4<float>> float_palette;
  for (const auto &m : input.palette) {
    const Mat4<float> f = m.template cast<float>();
    if (!f.allFinite())
      throw std::domain_error("Skin matrix exceeds GPU float range");
    float_palette.push_back(f);
    s.palette.insert(s.palette.end(), f.data(), f.data() + 16);
    if (s.dq) {
      const Quat<float> r(f.block<3, 3>(0, 0));
      Quat<float> d = Quat<float>(0, f(0, 3), f(1, 3), f(2, 3)) * r;
      d.coeffs() *= .5f;
      s.real.insert(s.real.end(), r.coeffs().data(), r.coeffs().data() + 4);
      s.dual.insert(s.dual.end(), d.coeffs().data(), d.coeffs().data() + 4);
    }
  }
  std::vector<Vertex> vertices(static_cast<std::size_t>(src.positions.rows()));
  for (Eigen::Index i = 0; i < src.positions.rows(); ++i) {
    auto &v = vertices[std::size_t(i)];
    for (int k = 0; k < 3; ++k) {
      v.position[k] = float(src.positions(i, k));
      v.normal[k] = float(src.normals(i, k));
    }
    for (int k = 0; k < 4; ++k) {
      v.tangent[k] = s.tangents ? float(src.tangents(i, k)) : 0;
      v.color[k] = mesh.colors.size() ? float(mesh.colors(i, k)) : 1;
    }
    for (int k = 0; k < 2; ++k)
      v.uv[k] = mesh.texcoords.size() ? float(mesh.texcoords(i, k)) : 0;
    v.index = float(i);
    int influence = 0;
    for (Eigen::Index j = 0; j < mesh.weights.cols(); ++j)
      if (mesh.weights(i, j) > 0) {
        if (influence == 8)
          throw std::invalid_argument(
              "GPU supports eight influences; call prune_weights explicitly");
        (influence < 4 ? v.joints0 : v.joints1)[influence % 4] = float(j);
        (influence < 4 ? v.weights0 : v.weights1)[influence % 4] = float(mesh.weights(i, j));
        ++influence;
      }
    if (mesh.joint_nodes.empty())
      v.weights0[0] = 1;
    // Check the actual float linear blend, including float-range degeneracy.
    if (!s.dq) {
      Mat3<float> l = Mat3<float>::Zero();
      for (int k = 0; k < 8; ++k) {
        const int j = int((k < 4 ? v.joints0 : v.joints1)[k % 4]);
        l += (k < 4 ? v.weights0 : v.weights1)[k % 4] *
             float_palette[std::size_t(j)].block<3, 3>(0, 0);
      }
      if (!l.allFinite() || std::abs(l.determinant()) < 1e-12f)
        throw std::domain_error("Singular GPU blended normal transform");
    }
    // Avoid aliasing/padding assumptions when checking attributes.
    const float *arrays[] = {v.position, v.normal,   v.tangent, v.joints0, v.weights0,
                             v.joints1,  v.weights1, v.uv,      v.color,   &v.index};
    for (int a = 0; a < 10; ++a)
      for (int k = 0; k < widths[a]; ++k)
        if (!std::isfinite(arrays[a][k]))
          throw std::domain_error("Vertex exceeds GPU float range");
  }
  State state(s.g);
  s.g.BindBuffer(array_buffer, s.buffers[0]);
  s.g.BufferData(array_buffer, std::ptrdiff_t(vertices.size() * sizeof(Vertex)), vertices.data(),
                 0x88E8);
  s.g.BindBuffer(element_buffer, s.buffers[1]);
  s.g.BufferData(element_buffer, std::ptrdiff_t(mesh.triangles.size() * sizeof(int)),
                 mesh.triangles.data(), 0x88E4);
  if (glGetError() != GL_NO_ERROR)
    throw std::runtime_error("GPU skinning buffer upload failed");
  s.count = GLsizei(vertices.size());
  s.indices = GLsizei(mesh.triangles.size());
  s.ready = true;
}
void GpuSkinner::draw() {
  auto &s = *impl_;
  s.require_context();
  State state(s.g);
  TextureUnitZero texture_state(s.g);
  if (!s.material.base_color_image)
    glBindTexture(GL_TEXTURE_2D, s.white_texture);
  s.bind();
  s.g.Uniform1i(s.location("unlit"), s.material.unlit || !glIsEnabled(GL_LIGHTING));
  glDrawElements(GL_TRIANGLES, s.indices, GL_UNSIGNED_INT, nullptr);
  if (glGetError() != GL_NO_ERROR)
    throw std::runtime_error("GPU skinning draw failed");
}
DeformedMeshT<float> GpuSkinner::readback() {
  auto &s = *impl_;
  s.require_context();
  if (!s.ready)
    throw std::logic_error("GpuSkinner needs a successful update");
  if (!s.caps.float_readback)
    throw std::runtime_error("GPU float readback unavailable");
  State state(s.g);
  PixelBuffers pixel_buffers(s.g);
  GLint old_fbo = 0, old_texture = 0, old_active = 0, limit = 0;
  glGetIntegerv(0x8CA6, &old_fbo);
  glGetIntegerv(0x84E0, &old_active);
  s.g.ActiveTexture(0x84C0);
  glGetIntegerv(GL_TEXTURE_BINDING_2D, &old_texture);
  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &limit);
  const int width = std::min({s.count, limit, 1024}), height = (s.count + width - 1) / width;
  if (height > limit) {
    s.g.ActiveTexture(GLenum(old_active));
    throw std::runtime_error("GPU readback exceeds texture capacity");
  }
  GLuint fbo = 0, texture = 0;
  glPushAttrib(GL_ALL_ATTRIB_BITS);
  glPushClientAttrib(GL_CLIENT_PIXEL_STORE_BIT);
  auto restore = [&]() {
    s.g.BindFramebufferEXT(framebuffer, GLuint(old_fbo));
    if (fbo)
      s.g.DeleteFramebuffersEXT(1, &fbo);
    if (texture)
      glDeleteTextures(1, &texture);
    glPopClientAttrib();
    glPopAttrib();
    glBindTexture(GL_TEXTURE_2D, GLuint(old_texture));
    s.g.ActiveTexture(GLenum(old_active));
  };
  DeformedMeshT<float> out;
  try {
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, 0x8814, width, height, 0, GL_RGBA, GL_FLOAT, nullptr);
    s.g.GenFramebuffersEXT(1, &fbo);
    s.g.BindFramebufferEXT(framebuffer, fbo);
    s.g.FramebufferTexture2DEXT(framebuffer, 0x8CE0, GL_TEXTURE_2D, texture, 0);
    if (s.g.CheckFramebufferStatusEXT(framebuffer) != 0x8CD5)
      throw std::runtime_error("Incomplete GPU float framebuffer");
    glBindTexture(GL_TEXTURE_2D, s.white_texture);
    glDrawBuffer(0x8CE0);
    glReadBuffer(0x8CE0);
    for (GLenum cap : {GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE, GL_ALPHA_TEST, GL_SCISSOR_TEST,
                       GL_DITHER, GL_POINT_SMOOTH})
      glDisable(cap);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glPointSize(1);
    glViewport(0, 0, width, height);
    glPixelStorei(GL_PACK_SWAP_BYTES, GL_FALSE);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    std::vector<float> pixels(std::size_t(width) * height * 4);
    for (int mode = 1; mode <= (s.tangents ? 3 : 2); ++mode) {
      s.bind(mode, width, height);
      glDrawArrays(GL_POINTS, 0, s.count);
      glReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, pixels.data());
      if (glGetError() != GL_NO_ERROR)
        throw std::runtime_error("GPU deformation readback failed");
      auto &dst = mode == 1 ? out.positions : mode == 2 ? out.normals : out.tangents;
      dst.resize(s.count, mode == 3 ? 4 : 3);
      for (int i = 0; i < s.count; ++i)
        for (int k = 0; k < dst.cols(); ++k)
          dst(i, k) = pixels[std::size_t(i) * 4 + k];
      if (!dst.allFinite())
        throw std::domain_error("Nonfinite GPU deformation output");
    }
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return out;
}
template void GpuSkinner::update(const SkinnedMeshT<float> &, const PoseT<float> &, SkinningMethod);
template void GpuSkinner::update(const SkinnedMeshT<double> &, const PoseT<double> &,
                                 SkinningMethod);
} // namespace anima
