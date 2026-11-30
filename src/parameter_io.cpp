// SPDX-License-Identifier: MPL-2.0
#include <anima/io.h>
#include <limits>
namespace anima {
template <class S> Json encode_ik_trace(const IKResultT<S> &result) {
  validate(result.pose);
  Json j = {{"format", "libanima.ik_trace"},
            {"version", 1},
            {"status", int(result.status)},
            {"method", int(result.method)},
            {"skeleton", encode(*result.pose.skeleton)},
            {"steps", Json::array()}};
  for (const auto &s : result.trace) {
    Json pose = Json::array();
    for (const auto &t : s.pose.local)
      pose.push_back(encode(t));
    Json terms=Json::array();
    for(const auto &t:s.custom_terms)terms.push_back({{"name",t.name},{"unit",t.unit},{"residual",t.residual},{"objective",t.objective},{"satisfied",t.satisfied}});
    j["steps"].push_back({{"custom_terms",terms},
                          {"iteration", s.iteration},
                          {"final", s.final},
                          {"objective", s.objective},
                          {"position_residuals", s.position_residuals},
                          {"orientation_residuals", s.orientation_residuals},
                          {"limit_residuals", s.limit_residuals},
                          {"active_joints", s.active_joints},
                          {"pose", pose}});
  }
  return j;
}
template Json encode_ik_trace(const IKResultT<float> &);
template Json encode_ik_trace(const IKResultT<double> &);
Json encode(const ParameterValues &values) {
  Json j = Json::object();
  for (const auto &entry : values)
    std::visit(
        [&](auto v) {
          if (!std::isfinite(double(v)))
            throw std::invalid_argument("Nonfinite parameter");
          j[entry.first] = v;
        },
        entry.second);
  return j;
}
Json encode(const std::vector<ParameterDescriptor> &descriptors) {
  Json out = Json::array();
  for (const auto &d : descriptors) {
    Json j = {{"name", d.name},
              {"label", d.label},
              {"description", d.description},
              {"unit", d.unit},
              {"frame", d.frame},
              {"affects", d.affects},
              {"type", d.default_value.index() == 0   ? "bool"
                       : d.default_value.index() == 1 ? "int"
                                                      : "double"},
              {"default", encode(ParameterValues{{d.name, d.default_value}}).at(d.name)},
              {"minimum_inclusive", d.minimum_inclusive},
              {"maximum_inclusive", d.maximum_inclusive}};
    if (d.minimum)
      j["minimum"] = *d.minimum;
    if (d.maximum)
      j["maximum"] = *d.maximum;
    out.push_back(j);
  }
  return out;
}
ParameterValues decode_parameters(const Json &j,
                                  const std::vector<ParameterDescriptor> &descriptors) {
  if (!j.is_object())
    throw std::invalid_argument("Parameters must be a JSON object");
  ParameterValues out;
  for (auto it = j.begin(); it != j.end(); ++it) {
    auto d = std::find_if(descriptors.begin(), descriptors.end(),
                          [&](const auto &d) { return d.name == it.key(); });
    if (d == descriptors.end())
      throw std::invalid_argument("Unknown parameter: " + it.key());
    ParameterValue value;
    if (d->default_value.index() == 0 && it->is_boolean())
      value = it->get<bool>();
    else if (d->default_value.index() == 1 && it->is_number_integer()) {
      const double v = it->get<double>();
      if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
        throw std::invalid_argument("Integer parameter overflow");
      value = it->get<int>();
    } else if (d->default_value.index() == 2 && it->is_number())
      value = it->get<double>();
    else
      throw std::invalid_argument("Wrong parameter type: " + it.key());
    validate_parameter(*d, value);
    out.emplace(it.key(), value);
  }
  return out;
}
} // namespace anima
