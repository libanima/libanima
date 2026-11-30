// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/inference.h>
#include <anima/rotations.h>
#include <onnxruntime_cxx_api.h>
#include <set>
namespace anima {
namespace {
ONNXTensorElementDataType ort_type(ArrayType t) {
  switch (t) {
  case ArrayType::Float32:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  case ArrayType::Float64:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
  case ArrayType::Int8:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  case ArrayType::Int16:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
  case ArrayType::Int32:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  case ArrayType::Int64:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  case ArrayType::UInt8:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  case ArrayType::UInt16:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  case ArrayType::UInt32:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
  case ArrayType::UInt64:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64;
  case ArrayType::Bool:
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
  }
  throw std::invalid_argument("Unsupported ONNX dtype");
}
ArrayType array_type(ONNXTensorElementDataType t) {
  for (auto a : {ArrayType::Float32, ArrayType::Float64, ArrayType::Int8, ArrayType::Int16,
                 ArrayType::Int32, ArrayType::Int64, ArrayType::UInt8, ArrayType::UInt16,
                 ArrayType::UInt32, ArrayType::UInt64, ArrayType::Bool})
    if (ort_type(a) == t)
      return a;
  throw std::invalid_argument("Unsupported ONNX output dtype");
}
void schema_valid(const TensorSchema &s) {
  if (s.name.empty() || s.meaning.empty())
    throw std::invalid_argument("Tensor schema requires name and meaning");
  element_bytes(s.type);
  for (auto d : s.shape)
    if (d < -1 || d == 0)
      throw std::invalid_argument("Tensor shape uses positive dimensions or -1");
}
const TensorSchema &find(const std::vector<TensorSchema> &schemas, const std::string &name) {
  for (const auto &s : schemas)
    if (s.name == name)
      return s;
  throw std::invalid_argument("Tensor not declared: " + name);
}
std::vector<double> floating_values(const NumericArray &a) {
  if (a.type == ArrayType::Float64)
    return array_values<double>(a);
  if (a.type == ArrayType::Float32) {
    auto v = array_values<float>(a);
    return std::vector<double>(v.begin(), v.end());
  }
  throw std::invalid_argument("Operation requires floating tensor");
}
void tensor_valid(const NumericArray &a, const TensorSchema &s) {
  validate(a);
  if (a.type != s.type || a.shape.size() != s.shape.size())
    throw std::invalid_argument("Tensor dtype/rank mismatch: " + s.name);
  for (std::size_t k = 0; k < a.shape.size(); ++k)
    if (a.shape[k] == 0 || (s.shape[k] >= 0 && a.shape[k] != std::size_t(s.shape[k])) ||
        a.shape[k] > std::size_t(std::numeric_limits<std::int64_t>::max()))
      throw std::invalid_argument("Tensor shape mismatch: " + s.name);
  if (a.type == ArrayType::Float32 || a.type == ArrayType::Float64)
    for (double v : floating_values(a))
      if (!std::isfinite(v))
        throw std::invalid_argument("Nonfinite tensor: " + s.name);
}
void contract_valid(const InferenceContract &c) {
  std::set<std::string> inputs, outputs, states;
  for (const auto &s : c.inputs) {
    schema_valid(s);
    if (!inputs.insert(s.name).second)
      throw std::invalid_argument("Duplicate model input");
  }
  for (const auto &s : c.outputs) {
    schema_valid(s);
    if (!outputs.insert(s.name).second)
      throw std::invalid_argument("Duplicate model output");
  }
  if (c.inputs.empty() || c.outputs.empty() || !std::isfinite(c.interval) || c.interval < 0)
    throw std::invalid_argument("Invalid inference contract");
  for (const auto &r : c.recurrent) {
    const auto &i = find(c.inputs, r.input), &o = find(c.outputs, r.output);
    tensor_valid(r.initial, i);
    if (i.type != o.type || i.shape != o.shape || !states.insert(r.input).second ||
        c.input_normalization.count(r.input))
      throw std::invalid_argument("Invalid recurrent tensor binding");
  }
  for (const auto &n : c.input_normalization) {
    const auto &s = find(c.inputs, n.first);
    if (s.type != ArrayType::Float32 && s.type != ArrayType::Float64)
      throw std::invalid_argument("Normalization requires float tensors");
    normalize_features(n.second.mean, n.second);
  }
  for (const auto &n : c.output_normalization) {
    const auto &s = find(c.outputs, n.first);
    if (s.type != ArrayType::Float32 && s.type != ArrayType::Float64)
      throw std::invalid_argument("Normalization requires float tensors");
    denormalize_features(n.second.mean, n.second);
  }
}
NumericArray normalize_tensor(const NumericArray &a, const FeatureNormalization &n, bool inverse) {
  if (a.shape.empty() || a.shape.back() != std::size_t(n.mean.size()))
    throw std::invalid_argument("Normalization requires matching last dimension");
  auto values = floating_values(a);
  const auto columns = std::size_t(n.mean.size());
  for (std::size_t row = 0; row < values.size() / columns; ++row) {
    FeatureVector v(columns);
    for (std::size_t k = 0; k < columns; ++k)
      v[k] = values[row * columns + k];
    v = inverse ? denormalize_features(v, n) : normalize_features(v, n);
    for (std::size_t k = 0; k < columns; ++k)
      values[row * columns + k] = v[k];
  }
  if (a.type == ArrayType::Float64)
    return numeric_array(values, a.shape);
  return numeric_array(std::vector<float>(values.begin(), values.end()), a.shape);
}
Json schema_json(const TensorSchema &s) {
  return {{"name", s.name}, {"type", int(s.type)}, {"shape", s.shape}, {"meaning", s.meaning}};
}
TensorSchema schema_json(const Json &j) {
  return {j.at("name").get<std::string>(), ArrayType(j.at("type").get<int>()),
          j.at("shape").get<std::vector<std::int64_t>>(), j.at("meaning").get<std::string>()};
}
} // namespace
Json encode(const InferenceContract &c) {
  contract_valid(c);
  Json j = {{"format", "libanima.inference-contract"},
            {"version", 1},
            {"interval", c.interval},
            {"length_unit", c.length_unit},
            {"up_axis", c.up_axis},
            {"forward_axis", c.forward_axis},
            {"skeleton", c.skeleton ? encode(*c.skeleton) : Json(nullptr)}};
  for (const auto *name : {"inputs", "outputs", "recurrent"})
    j[name] = Json::array();
  for (const auto &s : c.inputs)
    j["inputs"].push_back(schema_json(s));
  for (const auto &s : c.outputs)
    j["outputs"].push_back(schema_json(s));
  for (const auto &r : c.recurrent)
    j["recurrent"].push_back({{"input", r.input},
                              {"output", r.output},
                              {"type", int(r.initial.type)},
                              {"shape", r.initial.shape},
                              {"bytes", r.initial.bytes}});
  j["input_normalization"] = Json::object();
  j["output_normalization"] = Json::object();
  for (const auto &n : c.input_normalization)
    j["input_normalization"][n.first] = encode(n.second);
  for (const auto &n : c.output_normalization)
    j["output_normalization"][n.first] = encode(n.second);
  return j;
}
InferenceContract decode_inference_contract(const Json &j) {
  if (j.at("format") != "libanima.inference-contract" || j.at("version") != 1)
    throw std::invalid_argument("Unsupported inference contract");
  InferenceContract c;
  c.interval = j.at("interval");
  c.length_unit = j.at("length_unit");
  c.up_axis = j.at("up_axis");
  c.forward_axis = j.at("forward_axis");
  if (!j.at("skeleton").is_null())
    c.skeleton = decode_skeleton(j.at("skeleton"));
  for (const auto &s : j.at("inputs"))
    c.inputs.push_back(schema_json(s));
  for (const auto &s : j.at("outputs"))
    c.outputs.push_back(schema_json(s));
  for (const auto &r : j.at("recurrent")) {
    RecurrentBinding b;
    b.input = r.at("input");
    b.output = r.at("output");
    b.initial.type = ArrayType(r.at("type").get<int>());
    b.initial.shape = r.at("shape").get<std::vector<std::size_t>>();
    b.initial.bytes = r.at("bytes").get<std::vector<std::uint8_t>>();
    c.recurrent.push_back(b);
  }
  for (const auto &n : j.at("input_normalization").items())
    c.input_normalization[n.key()] = decode_normalization(n.value());
  for (const auto &n : j.at("output_normalization").items())
    c.output_normalization[n.key()] = decode_normalization(n.value());
  contract_valid(c);
  return c;
}
struct OnnxModel::Impl {
  InferenceContract contract;
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "libanima"};
  Ort::SessionOptions options;
  Ort::Session session{nullptr};
  std::vector<std::string> input_names, output_names;
  Impl(const std::filesystem::path &path, InferenceContract c, int threads)
      : contract(std::move(c)) {
    contract_valid(contract);
    if (threads < 1)
      throw std::invalid_argument("Inference thread count must be positive");
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
    env.DisableTelemetryEvents();
    session = Ort::Session(env, path.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    for (bool input : {true, false}) {
      const auto &schemas = input ? contract.inputs : contract.outputs;
      const auto count = input ? session.GetInputCount() : session.GetOutputCount();
      if (count != schemas.size())
        throw std::invalid_argument("Model/contract tensor count mismatch");
      for (std::size_t i = 0; i < count; ++i) {
        auto name = input ? session.GetInputNameAllocated(i, allocator)
                          : session.GetOutputNameAllocated(i, allocator);
        const auto &s = find(schemas, name.get());
        auto info = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
        if (info.GetONNXType() != ONNX_TYPE_TENSOR)
          throw std::invalid_argument("Only ONNX tensor inputs/outputs are supported");
        auto type = info.GetTensorTypeAndShapeInfo();
        auto shape = type.GetShape();
        if (array_type(type.GetElementType()) != s.type || shape.size() != s.shape.size())
          throw std::invalid_argument("Model/contract tensor dtype or rank mismatch");
        for (std::size_t k = 0; k < shape.size(); ++k)
          if (shape[k] >= 0 && (s.shape[k] < 0 || shape[k] != s.shape[k]))
            throw std::invalid_argument("Model/contract fixed dimension mismatch");
        (input ? input_names : output_names).push_back(name.get());
      }
    }
  }
};
OnnxModel::OnnxModel(const std::filesystem::path &p, InferenceContract c, int threads)
    : impl_(std::make_unique<Impl>(p, std::move(c), threads)) {}
OnnxModel::~OnnxModel() = default;
OnnxModel::OnnxModel(OnnxModel &&) noexcept = default;
OnnxModel &OnnxModel::operator=(OnnxModel &&) noexcept = default;
const InferenceContract &OnnxModel::contract() const {
  if (!impl_)
    throw std::logic_error("Moved-from inference model");
  return impl_->contract;
}
void OnnxModel::check_animation(const Skeleton &s, double interval, const std::string &unit,
                                const std::string &up, const std::string &forward) const {
  const auto &c = contract();
  if (!c.skeleton || !compatible(s, *c.skeleton) || !std::isfinite(interval) || interval <= 0 ||
      c.interval <= 0 || std::abs(interval - c.interval) > 1e-9 || unit != c.length_unit ||
      up != c.up_axis || forward != c.forward_axis)
    throw std::invalid_argument("Inference skeleton, coordinate, or sampling convention mismatch");
}
InferenceResult OnnxModel::run(const std::map<std::string, NumericArray> &inputs,
                               InferenceState &state) const {
  const auto &c = contract();
  auto tensors = inputs;
  std::set<std::string> recurrent;
  for (const auto &r : c.recurrent) {
    recurrent.insert(r.input);
    if (inputs.count(r.input))
      throw std::invalid_argument("Recurrent input supplied twice");
    auto s = state.tensors.find(r.input);
    tensors.emplace(r.input, s == state.tensors.end() ? r.initial : s->second);
  }
  for (const auto &s : state.tensors)
    if (!recurrent.count(s.first))
      throw std::invalid_argument("State contains undeclared recurrent tensor");
  if (tensors.size() != c.inputs.size())
    throw std::invalid_argument("Missing/extra inference inputs");
  for (const auto &s : c.inputs) {
    auto i = tensors.find(s.name);
    if (i == tensors.end())
      throw std::invalid_argument("Missing inference input: " + s.name);
    tensor_valid(i->second, s);
    auto n = c.input_normalization.find(s.name);
    if (n != c.input_normalization.end()) {
      i->second = normalize_tensor(i->second, n->second, false);
      tensor_valid(i->second, s);
    }
  }
  std::vector<Ort::Value> values;
  std::vector<const char *> names, outputs;
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  for (const auto &name : impl_->input_names) {
    auto &a = tensors.at(name);
    std::vector<std::int64_t> shape(a.shape.begin(), a.shape.end());
    values.push_back(Ort::Value::CreateTensor(memory, a.bytes.data(), a.bytes.size(), shape.data(),
                                              shape.size(), ort_type(a.type)));
    names.push_back(name.c_str());
  }
  for (const auto &name : impl_->output_names)
    outputs.push_back(name.c_str());
  const auto start = std::chrono::steady_clock::now();
  auto results = impl_->session.Run(Ort::RunOptions{nullptr}, names.data(), values.data(),
                                    values.size(), outputs.data(), outputs.size());
  InferenceResult out;
  out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  InferenceState next;
  for (std::size_t i = 0; i < results.size(); ++i) {
    if (!results[i].IsTensor())
      throw std::runtime_error("Model returned a non-tensor");
    auto info = results[i].GetTensorTypeAndShapeInfo();
    NumericArray a;
    a.type = array_type(info.GetElementType());
    for (auto d : info.GetShape()) {
      if (d < 0)
        throw std::runtime_error("Unresolved output shape");
      a.shape.push_back(std::size_t(d));
    }
    const auto n = info.GetElementCount();
    if (n > std::numeric_limits<std::size_t>::max() / element_bytes(a.type))
      throw std::length_error("Inference output overflow");
    a.bytes.resize(n * element_bytes(a.type));
    if (!a.bytes.empty())
      std::memcpy(a.bytes.data(), results[i].GetTensorRawData(), a.bytes.size());
    const auto &name = impl_->output_names[i];
    tensor_valid(a, find(c.outputs, name));
    out.outputs.emplace(name, std::move(a));
  }
  for (const auto &r : c.recurrent) {
    next.tensors[r.input] = out.outputs.at(r.output);
    tensor_valid(next.tensors[r.input], find(c.inputs, r.input));
  }
  for (const auto &n : c.output_normalization) {
    auto &a = out.outputs.at(n.first);
    a = normalize_tensor(a, n.second, true);
    tensor_valid(a, find(c.outputs, n.first));
  }
  state = std::move(next);
  return out;
}
template <class S>
PoseT<S> pose_from_tensor(const NumericArray &t, std::shared_ptr<const SkeletonT<S>> s,
                          PoseTensorEncoding encoding) {
  if (!s)
    throw std::invalid_argument("Missing inference skeleton");
  const std::size_t width = encoding == PoseTensorEncoding::TranslationQuaternionScale   ? 10
                            : encoding == PoseTensorEncoding::TranslationRotation6DScale ? 12
                                                                                         : 0;
  if (!width || t.shape.size() != 2 ||
      !((t.shape[0] == s->size() && t.shape[1] == width) ||
        (t.shape[0] == 1 && t.shape[1] == s->size() * width)))
    throw std::invalid_argument("Pose output shape/encoding mismatch");
  const auto v = floating_values(t);
  auto p = rest_pose(s);
  for (std::size_t j = 0; j < s->size(); ++j) {
    auto &l = p.local[j];
    const auto base = j * width;
    for (int k = 0; k < 3; ++k) {
      l.translation[k] = S(v[base + k]);
      l.scale[k] = S(v[base + width - 3 + k]);
    }
    if (width == 10)
      l.rotation =
          normalized(Quat<S>(S(v[base + 6]), S(v[base + 3]), S(v[base + 4]), S(v[base + 5])));
    else {
      Eigen::Matrix<S, 6, 1> r;
      for (int k = 0; k < 6; ++k)
        r[k] = S(v[base + 3 + k]);
      l.rotation = from_rotation_6d(r);
    }
  }
  validate(p);
  return p;
}
template <class S>
CurveT<S> trajectory_from_tensor(const NumericArray &t, double start, double interval) {
  if (t.shape.size() != 2 || t.shape[0] == 0 || t.shape[1] != 3 || !std::isfinite(start) ||
      !std::isfinite(interval) || interval <= 0)
    throw std::invalid_argument("Invalid trajectory tensor/grid");
  const auto v = floating_values(t);
  CurveT<S> out;
  out.values.resize(t.shape[0], 3);
  for (std::size_t f = 0; f < t.shape[0]; ++f) {
    out.times.push_back(start + f * interval);
    for (int k = 0; k < 3; ++k)
      out.values(f, k) = S(v[f * 3 + k]);
  }
  validate(out);
  return out;
}
ControllerFrame update_inference_controller(const OnnxModel &model, const FeatureVector &features,
                                            InferenceState &state, double dt,
                                            const std::string &input, const std::string &output,
                                            PoseTensorEncoding encoding) {
  const auto &c = model.contract();
  if (!c.skeleton)
    throw std::invalid_argument("Animation model contract needs skeleton");
  model.check_animation(*c.skeleton, dt);
  const auto &s = find(c.inputs, input);
  std::vector<double> values(features.data(), features.data() + features.size());
  NumericArray a;
  if (s.type == ArrayType::Float64)
    a = numeric_array(values, {1, values.size()});
  else if (s.type == ArrayType::Float32)
    a = numeric_array(std::vector<float>(values.begin(), values.end()), {1, values.size()});
  else
    throw std::invalid_argument("Controller input must be floating features");
  auto next = state;
  auto inference = model.run({{input, a}}, next);
  ControllerFrame out;
  out.pose = pose_from_tensor(inference.outputs.at(output), c.skeleton, encoding);
  state = std::move(next);
  return out;
}
template PoseT<float> pose_from_tensor(const NumericArray &,
                                       std::shared_ptr<const SkeletonT<float>>, PoseTensorEncoding);
template PoseT<double> pose_from_tensor(const NumericArray &,
                                        std::shared_ptr<const SkeletonT<double>>,
                                        PoseTensorEncoding);
template CurveT<float> trajectory_from_tensor(const NumericArray &, double, double);
template CurveT<double> trajectory_from_tensor(const NumericArray &, double, double);
} // namespace anima
