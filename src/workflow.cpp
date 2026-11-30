// SPDX-License-Identifier: MPL-2.0
#include "asset_contacts.h"
#include "file_signature.h"
#include "import_settings.h"
#include <anima/motion_input_io.h>
#include <anima/workflow.h>
#include <array>
#include <chrono>
#include <fstream>
#include <set>

namespace anima {
namespace {
void fields(const Json &j, std::initializer_list<const char *> names) {
  if (!j.is_object())
    throw std::invalid_argument("Expected an object");
  for (auto it = j.begin(); it != j.end(); ++it) {
    bool found = false;
    for (auto n : names)
      found |= it.key() == n;
    if (!found)
      throw std::invalid_argument("Unknown field: " + it.key());
  }
}
void check_value(const WorkflowValue &v) {
  std::visit(
      [](const auto &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, ImportedAsset>) {
          validate(x.motion.motion);
          if (x.character.skeleton && !compatible(*x.character.skeleton, *x.motion.motion.skeleton))
            throw std::invalid_argument("Workflow character/motion skeleton mismatch");
          if (x.motion.contacts) {
            validate(*x.motion.contacts);
            if (!compatible(*x.motion.contacts->skeleton, *x.motion.motion.skeleton))
              throw std::invalid_argument("Workflow contact/motion skeleton mismatch");
          }
        } else if constexpr (std::is_same_v<T, ContactTrack> || std::is_same_v<T, ContactSchedule>)
          validate(x);
        else if constexpr (std::is_same_v<T, FeatureDatabase>) {
          if (!x.raw.allFinite() || !x.features.allFinite() || x.raw.rows() != x.features.rows() ||
              x.frames.size() != std::size_t(x.raw.rows()))
            throw std::invalid_argument("Invalid workflow feature result");
        } else {
          for (const auto &m : x.metrics)
            for (const auto &s : m.samples)
              if (!std::isfinite(s.time) || !std::isfinite(s.value))
                throw std::invalid_argument("Nonfinite workflow measurement");
        }
      },
      v);
}
std::shared_ptr<const WorkflowValue> store_value(WorkflowValue value) {
  check_value(value);
  if (auto *a = std::get_if<ImportedAsset>(&value);
      a && a->selected_clip < a->character.clips.size())
    detail::write_take_contacts(a->character, a->selected_clip, a->motion.contacts);
  return std::make_shared<const WorkflowValue>(std::move(value));
}
} // namespace
WorkflowKind workflow_kind(const WorkflowValue &v) {
  return WorkflowKind(v.index());
}
std::filesystem::path WorkflowContext::resolve(const std::string &p) const {
  if (p.empty())
    throw std::invalid_argument("Empty workflow resource path");
  std::filesystem::path path(p);
  return path.is_absolute() ? path : directory / path;
}
Json encode(const WorkflowRecipe &r) {
  Json j = {{"format", "libanima.workflow"},
            {"version", 1},
            {"nodes", Json::array()},
            {"exports", Json::array()}};
  for (const auto &n : r.nodes)
    j["nodes"].push_back({{"id", n.id},
                          {"operation", n.operation},
                          {"inputs", n.inputs},
                          {"parameters", n.parameters}});
  for (const auto &e : r.exports) {
    Json entry = {{"node", e.node}, {"path", e.path.generic_string()}};
    if (e.write_bvh_companion)
      entry["write_bvh_companion"] = true;
    if (e.single_clip)
      entry["single_clip"] = true;
    j["exports"].push_back(std::move(entry));
  }
  return j;
}
WorkflowRecipe decode_workflow(const Json &j) {
  fields(j, {"format", "version", "nodes", "exports"});
  if (j.at("format") != "libanima.workflow" || !j.at("version").is_number_integer() ||
      j.at("version") != 1)
    throw std::invalid_argument("Unsupported workflow format/version");
  if (!j.at("nodes").is_array() || !j.at("exports").is_array())
    throw std::invalid_argument("Workflow nodes and exports must be arrays");
  WorkflowRecipe r;
  for (const auto &n : j.at("nodes")) {
    fields(n, {"id", "operation", "inputs", "parameters"});
    r.nodes.push_back({n.at("id").get<std::string>(), n.at("operation").get<std::string>(),
                       n.value("inputs", std::vector<std::string>{}),
                       n.value("parameters", Json::object())});
  }
  for (const auto &e : j.at("exports")) {
    fields(e, {"node", "path", "write_bvh_companion", "single_clip"});
    r.exports.push_back({e.at("node").get<std::string>(), e.at("path").get<std::string>(),
                         e.value("write_bvh_companion", false), e.value("single_clip", false)});
  }
  return r;
}
void WorkflowRegistry::add(const std::string &name, WorkflowOperation op) {
  if (name.empty() || !op.run || !op.validate_parameters || operations_.count(name))
    throw std::invalid_argument("Invalid or duplicate workflow operation: " + name);
  operations_.emplace(name, std::move(op));
}
void WorkflowRegistry::set_pushforward(const std::string &name, WorkflowPushforward rule) {
  at(name);
  if (!rule)
    throw std::invalid_argument("Expected workflow derivative callback");
  derivatives_[name] = std::move(rule);
}
const WorkflowPushforward &WorkflowRegistry::pushforward(const std::string &name) const {
  auto found = derivatives_.find(name);
  if (found == derivatives_.end())
    throw std::invalid_argument("Missing directional derivative rule for " + name);
  return found->second;
}
const WorkflowOperation &WorkflowRegistry::at(const std::string &name) const {
  auto it = operations_.find(name);
  if (it == operations_.end())
    throw std::invalid_argument("Unregistered workflow operation: " + name);
  return it->second;
}
std::vector<std::string> WorkflowRegistry::names() const {
  std::vector<std::string> out;
  for (const auto &x : operations_)
    out.push_back(x.first);
  return out;
}
Workflow::Workflow(WorkflowRecipe r, WorkflowRegistry registry, std::filesystem::path directory)
    : recipe_(std::move(r)), registry_(std::move(registry)), context_{std::move(directory)} {
  validate_recipe(recipe_);
}
std::size_t Workflow::index(const std::string &id) const {
  for (std::size_t i = 0; i < recipe_.nodes.size(); ++i)
    if (recipe_.nodes[i].id == id)
      return i;
  throw std::invalid_argument("Unknown workflow node: " + id);
}
void Workflow::validate_recipe(const WorkflowRecipe &r) const {
  std::map<std::string, const WorkflowNode *> nodes;
  for (const auto &n : r.nodes) {
    if (n.id.empty() || !nodes.emplace(n.id, &n).second)
      throw std::invalid_argument("Empty or duplicate workflow node: " + n.id);
    const auto &op = registry_.at(n.operation);
    if (n.inputs.size() != op.inputs.size())
      throw std::invalid_argument(n.id + ": wrong input count");
    if (!n.parameters.is_object())
      throw std::invalid_argument(n.id + ": expected parameter object");
    try {
      op.validate_parameters(n.parameters);
    } catch (const std::exception &e) {
      throw std::invalid_argument(n.id + ": " + e.what());
    }
  }
  std::map<std::string, int> state;
  std::function<void(const std::string &)> visit = [&](const std::string &id) {
    if (!nodes.count(id))
      throw std::invalid_argument("Missing workflow input: " + id);
    if (state[id] == 1)
      throw std::invalid_argument("Workflow cycle at " + id);
    if (state[id] == 2)
      return;
    state[id] = 1;
    const auto &n = *nodes.at(id);
    const auto &op = registry_.at(n.operation);
    for (std::size_t i = 0; i < n.inputs.size(); ++i) {
      visit(n.inputs[i]);
      if (registry_.at(nodes.at(n.inputs[i])->operation).output != op.inputs[i])
        throw std::invalid_argument(n.id + ": incompatible input type");
    }
    state[id] = 2;
  };
  for (const auto &n : r.nodes)
    visit(n.id);
  std::set<std::filesystem::path> paths;
  for (const auto &e : r.exports) {
    if (!nodes.count(e.node) || e.path.empty() || !paths.insert(e.path.lexically_normal()).second)
      throw std::invalid_argument("Invalid or duplicate workflow export");
  }
}
void Workflow::invalidate(const std::string &id) {
  index(id);
  std::set<std::string> changed{id};
  bool more = true;
  while (more) {
    more = false;
    for (const auto &n : recipe_.nodes)
      if (!changed.count(n.id))
        for (const auto &input : n.inputs)
          if (changed.count(input)) {
            changed.insert(n.id);
            more = true;
            break;
          }
  }
  for (const auto &n : changed) {
    cache_.erase(n);
    diagnostics_.erase(n);
  }
}
void Workflow::update(const WorkflowNode &n) {
  auto i = index(n.id);
  auto next = recipe_;
  next.nodes[i] = n;
  validate_recipe(next);
  const auto &old = recipe_.nodes[i];
  if (old.operation == n.operation && old.inputs == n.inputs && old.parameters == n.parameters)
    return;
  invalidate(n.id);
  recipe_ = std::move(next);
  invalidate(n.id);
  if (n.operation != "input_motion")
    bindings_.erase(n.id);
}
void Workflow::set_parameters(const std::string &id, const Json &p) {
  auto n = recipe_.nodes[index(id)];
  n.parameters = p;
  update(n);
}
bool Workflow::dirty(const std::string &id) const {
  index(id);
  return !cache_.count(id);
}
void Workflow::bind_motion(const std::string &id, const ImportedAsset &asset) {
  if (recipe_.nodes[index(id)].operation != "input_motion")
    throw std::invalid_argument("Bindings require input_motion");
  auto value = store_value(asset);
  invalidate(id);
  bindings_[id] = std::move(value);
}
std::shared_ptr<const WorkflowValue> Workflow::compute(const std::string &id, WorkflowRun &run,
                                                       std::set<std::string> &visited) {
  const auto &n = recipe_.nodes[index(id)];
  if (cache_.count(id)) {
    if (visited.insert(id).second)
      run.stages.push_back({id, n.operation, true, 0, diagnostics_.at(id)});
    return cache_.at(id);
  }
  WorkflowInputs inputs;
  for (const auto &in : n.inputs)
    inputs.push_back(compute(in, run, visited));
  const auto begin = std::chrono::steady_clock::now();
  try {
    std::shared_ptr<const WorkflowValue> result;
    if (n.operation == "input_motion") {
      if (!bindings_.count(id))
        throw std::invalid_argument("In-memory source has not been bound");
      result = bindings_.at(id);
    } else {
      auto evaluated = registry_.at(n.operation).run(context_, n.parameters, inputs);
      diagnostics_[id] = std::move(evaluated.diagnostics);
      result = store_value(std::move(evaluated.value));
    }
    if (workflow_kind(*result) != registry_.at(n.operation).output)
      throw std::invalid_argument("Wrong operation output type");
    cache_[id] = result;
    visited.insert(id);
    if (!diagnostics_.count(id))
      diagnostics_[id] = Json::object();
    run.stages.push_back(
        {id, n.operation, false,
         std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(),
         diagnostics_.at(id)});
    return result;
  } catch (const std::exception &e) {
    diagnostics_.erase(id);
    throw std::runtime_error("Workflow node " + id + " (" + n.operation + "): " + e.what());
  }
}
void Workflow::watch_files(const std::string &id, std::vector<std::filesystem::path> files) {
  index(id);
  for (const auto &file : files)
    if (file.empty())
      throw std::invalid_argument("Empty watched path");
  extra_files_[id] = std::move(files);
  file_versions_.erase(id);
  invalidate(id);
}
std::vector<std::filesystem::path> Workflow::input_files(const WorkflowNode &node,
                                                         bool discover) const {
  std::vector<std::filesystem::path> paths;
  if (auto it = extra_files_.find(node.id); it != extra_files_.end())
    for (const auto &p : it->second)
      paths.push_back(context_.resolve(p.string()));
  if (!discover)
    return paths;
  auto add = [&](const char *key) {
    if (node.parameters.contains(key))
      paths.push_back(context_.resolve(node.parameters.at(key)));
  };
  if (node.operation == "load_motion") {
    const auto file = context_.resolve(node.parameters.at("path"));
    const auto options = detail::resolved_import_settings(
        file, node.parameters, [&](const std::string &name) { return context_.resolve(name); });
    auto deps = asset_dependencies(file, options);
    paths.insert(paths.end(), deps.begin(), deps.end());
  } else if (node.operation == "load_schedule")
    add("path");
  else if (node.operation == "load_rotation_tracks" || node.operation == "fit_position_tracks" ||
           node.operation == "fit_position_tracks_from_motion") {
    const auto file = context_.resolve(node.parameters.at("path"));
    if (std::filesystem::is_regular_file(file)) {
      auto deps = motion_input_files(file);
      paths.insert(paths.end(), deps.begin(), deps.end());
    } else
      paths.push_back(file);
  } else if (node.operation == "time_warp" || node.operation == "retarget")
    add("map");
  return paths;
}
Workflow::FileVersions Workflow::file_versions(const WorkflowNode &node) const {
  const auto paths = input_files(node, track_files_);
  FileVersions result;
  for (const auto &file : paths) {
    const auto path = std::filesystem::absolute(file).lexically_normal();
    if (!result.count(path))
      result.emplace(path, detail::file_signature(path));
  }
  return result;
}
WorkflowRun Workflow::evaluate(const std::vector<std::string> &outputs) {
  for (const auto &id : outputs)
    index(id);
  if (track_files_ || !extra_files_.empty()) {
    std::set<std::string> seen;
    std::function<void(const std::string &)> refresh = [&](const auto &id) {
      if (!seen.insert(id).second)
        return;
      const auto &node = recipe_.nodes[index(id)];
      for (const auto &input : node.inputs)
        refresh(input);
      try {
        auto versions = file_versions(node);
        if (file_versions_[id] != versions) {
          invalidate(id);
          file_versions_[id] = std::move(versions);
        }
      } catch (...) {
        invalidate(id);
        throw;
      }
    };
    for (const auto &id : outputs)
      refresh(id);
  }
  WorkflowRun run;
  std::set<std::string> visited;
  for (const auto &id : outputs)
    run.outputs[id] = compute(id, run, visited);
  return run;
}
Json encode(const WorkflowRun &r) {
  Json j = {{"format", "libanima.workflow_run"},
            {"version", 1},
            {"stages", Json::array()},
            {"exports", r.exports}};
  for (const auto &s : r.stages)
    j["stages"].push_back({{"node", s.node},
                           {"operation", s.operation},
                           {"cached", s.cached},
                           {"seconds", s.seconds},
                           {"diagnostics", s.diagnostics}});
  return j;
}
Eigen::VectorXd
Workflow::pushforward(const std::string &output,
                      const std::map<std::string, WorkflowDirections> &parameters,
                      const std::map<std::string, Eigen::VectorXd> &source_seeds) const {
  auto run = *this;
  for (const auto &p : parameters) {
    const auto &node = recipe_.nodes[index(p.first)];
    for (const auto &seed : p.second) {
      const auto &value = node.parameters.at(Json::json_pointer(seed.first));
      if (!value.is_number() || !std::isfinite(seed.second))
        throw std::invalid_argument("Invalid workflow derivative seed");
    }
  }
  for (const auto &seed : source_seeds) {
    const auto &node = recipe_.nodes[index(seed.first)];
    if (!node.inputs.empty() || parameters.count(seed.first) || !seed.second.size() ||
        !seed.second.allFinite())
      throw std::invalid_argument(
          "Value seeds require an independent source node and finite coordinates");
  }
  run.evaluate({output});
  std::map<std::string, Eigen::VectorXd> derivatives;
  auto derive = [&](auto &&self, const std::string &id) -> const Eigen::VectorXd & {
    auto known = derivatives.find(id);
    if (known != derivatives.end())
      return known->second;
    const auto seed = source_seeds.find(id);
    if (seed != source_seeds.end())
      return derivatives.emplace(id, seed->second).first->second;
    const auto &node = recipe_.nodes[index(id)];
    const auto configured = parameters.find(id);
    const WorkflowDirections empty;
    const auto &directions = configured != parameters.end() ? configured->second : empty;
    bool active = std::any_of(directions.begin(), directions.end(),
                              [](const auto &p) { return p.second != 0; });
    WorkflowInputs values;
    std::vector<Eigen::VectorXd> inputs;
    for (const auto &parent : node.inputs) {
      inputs.push_back(self(self, parent));
      values.push_back(run.cache_.at(parent));
      active = active || inputs.back().size() != 0;
    }
    Eigen::VectorXd result;
    if (active) {
      try {
        result = registry_.pushforward(node.operation)(node.parameters, values, *run.cache_.at(id),
                                                       inputs, directions);
      } catch (const std::exception &e) {
        throw std::runtime_error("Derivative at " + id + ": " + e.what());
      }
      if (!result.size() || !result.allFinite())
        throw std::invalid_argument("Invalid workflow directional derivative at " + id);
    }
    return derivatives.emplace(id, std::move(result)).first->second;
  };
  return derive(derive, output);
}
WorkflowJacobian Workflow::parameter_jacobian(
    const std::string &output, const std::vector<WorkflowParameter> &parameters,
    const std::function<Eigen::VectorXd(const WorkflowValue &)> &observe) const {
  if (!observe)
    throw std::invalid_argument("Missing workflow observation");
  auto base = *this;
  auto value = [&](Workflow &w) {
    auto result = observe(*w.evaluate({output}).outputs.at(output));
    if (!result.size() || !result.allFinite())
      throw std::domain_error("Invalid workflow observation");
    return result;
  };
  WorkflowJacobian result;
  result.value = value(base);
  result.jacobian.resize(result.value.size(), parameters.size());
  for (std::size_t k = 0; k < parameters.size(); ++k) {
    const auto &p = parameters[k];
    const auto &node = recipe_.nodes[index(p.node)];
    const auto path = Json::json_pointer(p.path);
    const auto current = node.parameters.at(path);
    if (!current.is_number() || !std::isfinite(p.step) || p.step < 0)
      throw std::invalid_argument("Expected a finite numeric workflow parameter and step");
    double x = current.get<double>(),
           h = p.step
                   ? p.step
                   : std::cbrt(std::numeric_limits<double>::epsilon()) * std::max(1., std::abs(x));
    const double lo = x - h, hi = x + h;
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < x && x < hi) || !std::isfinite(hi - lo))
      throw std::invalid_argument("Unrepresentable parameter perturbation");
    auto perturb = [&](double v) {
      auto w = base;
      auto settings = node.parameters;
      settings.at(path) = v;
      w.set_parameters(node.id, settings);
      auto out = value(w);
      if (out.size() != result.value.size())
        throw std::domain_error("Output dimensions changed under perturbation");
      return out;
    };
    const auto lower = perturb(lo), upper = perturb(hi);
    result.jacobian.col(k) = (upper - lower) / (hi - lo);
  }
  if (!result.jacobian.allFinite())
    throw std::overflow_error("Nonfinite parameter derivative");
  return result;
}
} // namespace anima
