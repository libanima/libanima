// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "ik.h"
#include "retarget_constraints.h"
#include "temporal.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <variant>
namespace anima {
using ParameterValue = std::variant<bool, int, double>;
using ParameterValues = std::map<std::string, ParameterValue>;
struct ParameterDescriptor {
  std::string name, label, description, unit, frame;
  ParameterValue default_value;
  std::optional<double> minimum, maximum;
  bool minimum_inclusive = true, maximum_inclusive = true;
  std::vector<std::string> affects; // Derived results to recompute, not authored constraints.
};
void validate_parameter(const ParameterDescriptor &descriptor, const ParameterValue &value);
struct ParameterChanges {
  std::vector<std::string> names, affects;
  bool empty() const { return names.empty(); }
};
template <class T> struct ParameterBinding {
  ParameterDescriptor descriptor;
  std::function<ParameterValue(const T &)> read;
  std::function<void(T &, const ParameterValue &)> write;
};
/// Value semantics: the schema owns no option references. apply() validates a
/// candidate copy before assignment. Unknown names and wrong types are errors.
/// Only changed fields contribute to affects; the application owns recomputation.
template <class T> class ParameterSchema {
public:
  explicit ParameterSchema(std::vector<ParameterBinding<T>> bindings,
                           std::function<void(const T &)> check = {})
      : bindings_(std::move(bindings)), check_(std::move(check)) {
    std::set<std::string> names;
    for (const auto &b : bindings_) {
      if (b.descriptor.name.empty() || !names.insert(b.descriptor.name).second || !b.read ||
          !b.write)
        throw std::invalid_argument("Invalid parameter schema");
      validate_parameter(b.descriptor, b.descriptor.default_value);
    }
  }
  std::vector<ParameterDescriptor> descriptors() const {
    std::vector<ParameterDescriptor> out;
    for (const auto &b : bindings_)
      out.push_back(b.descriptor);
    return out;
  }
  ParameterValues values(const T &options) const {
    ParameterValues out;
    for (const auto &b : bindings_)
      out.emplace(b.descriptor.name, b.read(options));
    return out;
  }
  ParameterChanges apply(T &options, const ParameterValues &changes) const {
    T next = options;
    ParameterChanges out;
    std::set<std::string> affects;
    for (const auto &entry : changes) {
      const auto &name = entry.first;
      const auto &value = entry.second;
      auto it = std::find_if(bindings_.begin(), bindings_.end(),
                             [&](const auto &b) { return b.descriptor.name == name; });
      if (it == bindings_.end())
        throw std::invalid_argument("Unknown parameter: " + name);
      validate_parameter(it->descriptor, value);
      if (it->read(next) == value)
        continue;
      it->write(next, value);
      out.names.push_back(name);
      affects.insert(it->descriptor.affects.begin(), it->descriptor.affects.end());
    }
    if (check_)
      check_(next);
    options = std::move(next);
    out.affects.assign(affects.begin(), affects.end());
    return out;
  }

private:
  std::vector<ParameterBinding<T>> bindings_;
  std::function<void(const T &)> check_;
};
/// Bind a bool, int, or double member. Typed structs remain usable directly.
template <class T, class V>
ParameterBinding<T> parameter_member(ParameterDescriptor d, V T::*member) {
  return {std::move(d), [member](const T &o) -> ParameterValue { return o.*member; },
          [member](T &o, const ParameterValue &v) { o.*member = std::get<V>(v); }};
}
/// Scalar numerical settings. Structured joint lists, targets, maps, and solver
/// selection retain their typed APIs and are deliberately not string-converted.
const ParameterSchema<IKOptions> &ik_parameters();
const ParameterSchema<TemporalOptions> &temporal_parameters();
const ParameterSchema<ConstrainedRetargetOptions> &retarget_parameters();
} // namespace anima
