// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/motion_plugin.h>
#include <anima/motion_plugin_abi.h>
#include <array>
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
namespace anima {
struct MotionPlugin::Module {
#ifdef _WIN32
  HMODULE handle = nullptr;
  ~Module() {
    if (handle)
      FreeLibrary(handle);
  }
#else
  void *handle = nullptr;
  ~Module() {
    if (handle)
      dlclose(handle);
  }
#endif
  const AnimaMotionPluginV1 *descriptor = nullptr;
  std::string name;
};
MotionPlugin::MotionPlugin(const std::filesystem::path &path) {
  if (path.empty())
    throw std::invalid_argument("Empty motion plug-in path");
  auto module = std::make_shared<Module>();
  const auto filename = std::filesystem::absolute(path);
#ifdef _WIN32
  module->handle = LoadLibraryW(filename.c_str());
  if (!module->handle)
    throw std::system_error(GetLastError(), std::system_category(), "Open motion plug-in");
  auto query = reinterpret_cast<AnimaQueryMotionPluginV1>(
      GetProcAddress(module->handle, "anima_get_motion_plugin_v1"));
#else
  module->handle = dlopen(filename.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!module->handle)
    throw std::runtime_error(std::string("Open motion plug-in: ") + dlerror());
  auto query = reinterpret_cast<AnimaQueryMotionPluginV1>(
      dlsym(module->handle, "anima_get_motion_plugin_v1"));
#endif
  if (!query)
    throw std::invalid_argument("Module does not export anima_get_motion_plugin_v1");
  const auto *api = query();
  if (!api || api->abi_version != 1 || api->struct_bytes < sizeof(AnimaMotionPluginV1) ||
      !api->name || !*api->name || !api->process)
    throw std::invalid_argument("Incompatible motion plug-in descriptor");
  module->name = api->name;
  module->descriptor = api;
  module_ = std::move(module);
}
const std::string &MotionPlugin::name() const {
  if (!module_)
    throw std::logic_error("Empty motion plug-in");
  return module_->name;
}
namespace {
template <class S> AnimaTransformV1 pack(const TransformT<S> &v) {
  AnimaTransformV1 o{};
  Eigen::Map<Eigen::Vector3d>{o.translation} = v.translation.template cast<double>();
  Eigen::Map<Eigen::Vector4d>{o.rotation_xyzw} = v.rotation.coeffs().template cast<double>();
  Eigen::Map<Eigen::Vector3d>{o.scale} = v.scale.template cast<double>();
  return o;
}
template <class S> TransformT<S> unpack(const AnimaTransformV1 &v) {
  TransformT<S> o;
  o.translation = Eigen::Map<const Eigen::Vector3d>(v.translation).template cast<S>();
  o.rotation.coeffs() = Eigen::Map<const Eigen::Vector4d>(v.rotation_xyzw).template cast<S>();
  o.scale = Eigen::Map<const Eigen::Vector3d>(v.scale).template cast<S>();
  return o;
}
} // namespace
template <class S>
SampledMotionT<S> MotionPlugin::apply(const SampledMotionT<S> &motion,
                                      const std::string &parameters) const {
  if (!module_)
    throw std::logic_error("Empty motion plug-in");
  validate(motion);
  if (parameters.find('\0') != std::string::npos)
    throw std::invalid_argument("Embedded null in plug-in parameters");
  std::vector<AnimaTransformV1> transforms, rest;
  transforms.reserve(motion.local.size());
  rest.reserve(motion.skeleton->size());
  std::vector<const char *> names;
  std::vector<uint64_t> name_bytes;
  std::vector<int32_t> parents;
  for (const auto &j : motion.skeleton->joints()) {
    names.push_back(j.name.c_str());
    name_bytes.push_back(j.name.size());
    parents.push_back(j.parent);
    rest.push_back(pack(j.rest));
  }
  for (const auto &x : motion.local)
    transforms.push_back(pack(x));
  std::vector<AnimaEventV1> events;
  for (const auto &e : motion.events)
    events.push_back({e.name.c_str(), e.begin, e.end, e.name.size()});
  std::vector<AnimaMorphsV1> tracks;
  std::vector<Matrix<double>> weights;
  weights.reserve(motion.morph_weights.size());
  for (const auto &m : motion.morph_weights) {
    weights.emplace_back(m.second.template cast<double>());
    tracks.push_back({m.first, 0, static_cast<uint64_t>(m.second.cols()), weights.back().data()});
  }
  const AnimaMotionV1 view{sizeof(AnimaMotionV1), 0,
                           motion.frames(),       names.size(),
                           motion.start,          motion.interval,
                           names.data(),          name_bytes.data(),
                           parents.data(),        rest.data(),
                           transforms.data(),     events.size(),
                           tracks.size(),         events.data(),
                           tracks.data()};
  std::array<char, 512> error{};
  if (module_->descriptor->process(&view, parameters.c_str(), error.data(), error.size())) {
    error.back() = '\0';
    throw std::runtime_error(module_->name + ": " +
                             (error[0] ? error.data() : "operation rejected"));
  }
  auto result = motion;
  std::transform(transforms.begin(), transforms.end(), result.local.begin(), unpack<S>);
  for (std::size_t i = 0; i < tracks.size(); ++i)
    result.morph_weights.at(tracks[i].joint) = weights[i].template cast<S>();
  validate(result);
  return result;
}
template SampledMotionT<float> MotionPlugin::apply(const SampledMotionT<float> &,
                                                   const std::string &) const;
template SampledMotionT<double> MotionPlugin::apply(const SampledMotionT<double> &,
                                                    const std::string &) const;
} // namespace anima
