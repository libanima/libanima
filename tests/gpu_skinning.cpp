// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "../examples/deformation_scene.h"
#include "deformation_fixture.h"
#include <GLFW/glfw3.h>
#include <anima/gpu_skinning.h>
#ifdef ANIMA_GPU_GLTF
#include <anima/gltf.h>
#endif
#include <iomanip>
#ifndef APIENTRY
#define APIENTRY
#endif
#include <iostream>
namespace {
int checks = 0;
double max_position = 0, max_normal = 0, max_tangent = 0;
void check(bool b, const char *message) {
  ++checks;
  if (!b)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "Expected GPU rejection");
}
template <class S>
void compare(anima::GpuSkinner &gpu, const anima::SkinnedMeshT<S> &m, const anima::PoseT<S> &p,
             anima::SkinningMethod method) {
  const auto cpu = anima::deform_mesh(m, p, method);
  gpu.update(m, p, method);
  const auto out = gpu.readback();
  auto error = [](const auto &a, const auto &b) {
    return a.size() ? (a.template cast<double>() - b.template cast<double>()).cwiseAbs().maxCoeff()
                    : 0.;
  };
  const double pe = error(cpu.positions, out.positions), ne = error(cpu.normals, out.normals),
               te = error(cpu.tangents, out.tangents);
  max_position = std::max(max_position, pe);
  max_normal = std::max(max_normal, ne);
  max_tangent = std::max(max_tangent, te);
  check(pe < 3e-5, "GPU position mismatch");
  check(ne < 3e-5, "GPU normal mismatch");
  check(te < 3e-5, "GPU tangent mismatch");
}
void state_check(anima::GpuSkinner &gpu) {
  deformation_test::Fixture<double> f;
  using Gen = void(APIENTRY *)(GLsizei, GLuint *);
  using Bind = void(APIENTRY *)(GLenum, GLuint);
  using Delete = void(APIENTRY *)(GLsizei, const GLuint *);
  auto gen = reinterpret_cast<Gen>(glfwGetProcAddress("glGenBuffers"));
  auto bind = reinterpret_cast<Bind>(glfwGetProcAddress("glBindBuffer"));
  auto remove = reinterpret_cast<Delete>(glfwGetProcAddress("glDeleteBuffers"));
  GLuint buffers[2];
  gen(2, buffers);
  bind(0x88EB, buffers[0]);
  bind(0x88EC, buffers[1]);
  glViewport(2, 3, 27, 31);
  glEnable(GL_SCISSOR_TEST);
  glScissor(0, 0, 1, 1);
  glColorMask(GL_FALSE, GL_TRUE, GL_FALSE, GL_TRUE);
  glPixelStorei(GL_PACK_ROW_LENGTH, 17);
  glPixelStorei(GL_PACK_SKIP_PIXELS, 2);
  compare(gpu, f.mesh, f.pose, anima::SkinningMethod::LinearBlend);
  GLint viewport[4], value = 0;
  GLboolean mask[4];
  glGetIntegerv(GL_VIEWPORT, viewport);
  glGetBooleanv(GL_COLOR_WRITEMASK, mask);
  check(viewport[0] == 2 && viewport[1] == 3 && viewport[2] == 27 && viewport[3] == 31,
        "Viewport not restored");
  check(glIsEnabled(GL_SCISSOR_TEST) && !mask[0] && mask[1] && !mask[2] && mask[3],
        "Raster state not restored");
  glGetIntegerv(GL_PACK_ROW_LENGTH, &value);
  check(value == 17, "Pack row length not restored");
  glGetIntegerv(GL_PACK_SKIP_PIXELS, &value);
  check(value == 2, "Pack skip not restored");
  glGetIntegerv(0x88ED, &value);
  check(GLuint(value) == buffers[0], "Pack buffer not restored");
  glGetIntegerv(0x88EF, &value);
  check(GLuint(value) == buffers[1], "Unpack buffer not restored");
  bind(0x88EB, 0);
  bind(0x88EC, 0);
  remove(2, buffers);
  glPixelStorei(GL_PACK_ROW_LENGTH, 0);
  glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
  glDisable(GL_SCISSOR_TEST);
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  glViewport(0, 0, 64, 64);
}
template <class S> void run(anima::GpuSkinner &gpu) {
  using namespace anima;
  deformation_test::Fixture<S> f(8);
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Constant(3, 3, S(.07));
  morph.normals = Matrix<S>::Constant(3, 3, S(.02));
  morph.tangents = Matrix<S>::Constant(3, 3, S(.04));
  f.mesh.morph_targets = {morph};
  f.mesh.morph_defaults = {S(.4)};
  for (int frame = 0; frame < 31; ++frame) {
    const S time = S(frame) / 30;
    for (int j = 0; j < 8; ++j) {
      f.pose.local[j].rotation =
          Quat<S>(Eigen::AngleAxis<S>(S(j - 4) * time * S(.4), Vec3<S>(1, 2, 3).normalized()));
      f.pose.local[j].translation = Vec3<S>(S(-2) + S(.3) * time * j, S(1.5), S(2.2));
    }
    f.pose.morph_weights[0] = {time};
    compare(gpu, f.mesh, f.pose, SkinningMethod::LinearBlend);
    compare(gpu, f.mesh, f.pose, SkinningMethod::DualQuaternion);
  }
  for (int j = 0; j < 8; ++j)
    f.pose.local[j].scale = Vec3<S>(S(-1.4), S(.7), S(2));
  compare(gpu, f.mesh, f.pose, SkinningMethod::LinearBlend);
  rejects([&] { gpu.update(f.mesh, f.pose, SkinningMethod::DualQuaternion); });
  rejects([&] { gpu.readback(); });
  auto unskin = f.mesh;
  unskin.joint_nodes.clear();
  unskin.inverse_bind.clear();
  unskin.weights.resize(0, 0);
  compare(gpu, unskin, f.pose, SkinningMethod::LinearBlend);
  f = deformation_test::Fixture<S>(9);
  rejects([&] { gpu.update(f.mesh, f.pose); });
  f.mesh.weights = prune_weights(f.mesh.weights, 8).weights;
  compare(gpu, f.mesh, f.pose, SkinningMethod::LinearBlend);
  f = deformation_test::Fixture<S>(gpu.capabilities().max_joints + 1);
  rejects([&] { gpu.update(f.mesh, f.pose); });
  f = deformation_test::Fixture<S>();
  f.pose.local[1].scale = Vec3<S>(-1, -1, -1);
  rejects([&] { gpu.update(f.mesh, f.pose); });
  f = deformation_test::Fixture<S>();
  f.mesh.tangents.resize(0, 0);
  f.mesh.normals.resize(0, 0);
  compare(gpu, f.mesh, f.pose, SkinningMethod::LinearBlend);
}
} // namespace
int main(int argc, char **argv) {
  GLFWwindow *window = nullptr;
  try {
    if (!glfwInit())
      throw std::runtime_error("GLFW initialization failed");
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    window = glfwCreateWindow(64, 64, "GPU validation", nullptr, nullptr);
    if (!window)
      throw std::runtime_error("OpenGL context failed");
    glfwMakeContextCurrent(window);
    std::cout << glGetString(GL_RENDERER) << " | " << glGetString(GL_VERSION) << '\n';
    {
      anima::GpuSkinner gpu;
      std::cout << "Joint capacity " << gpu.capabilities().max_joints << ", influences "
                << gpu.capabilities().max_influences << '\n';
      state_check(gpu);
      run<float>(gpu);
      run<double>(gpu);
      const auto scene = deformation_scene();
      for (std::size_t f = 0; f < scene.second.frames(); ++f) {
        const auto pose = anima::sample(scene.second, f * scene.second.interval);
        compare(gpu, scene.first.meshes[0], pose, anima::SkinningMethod::LinearBlend);
        compare(gpu, scene.first.meshes[0], pose, anima::SkinningMethod::DualQuaternion);
      }
#ifdef ANIMA_GPU_GLTF
      for (int a = 1; a < argc; ++a) {
        const auto c = anima::load_gltf(argv[a]);
        for (const auto &clip : c.clips)
          for (int f = 0; f <= 30; ++f) {
            const auto pose = anima::sample(clip, clip.start + (clip.end - clip.start) * f / 30.);
            for (const auto &mesh : c.meshes)
              compare(gpu, mesh, pose, anima::SkinningMethod::LinearBlend);
          }
      }
#else
      (void)argc;
      (void)argv;
#endif
    }
    check(glGetError() == GL_NO_ERROR, "Residual OpenGL error");
    glfwDestroyWindow(window);
    glfwTerminate();
    std::cout << std::setprecision(9) << checks
              << " GPU checks passed; max absolute position/normal/tangent error " << max_position
              << " / " << max_normal << " / " << max_tangent << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    if (window)
      glfwDestroyWindow(window);
    glfwTerminate();
    return 1;
  }
}
