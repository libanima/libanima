// SPDX-License-Identifier: MPL-2.0
#include <anima/viewer.h>
#include <imgui.h>
namespace anima {
bool parameter_controls(const std::vector<ParameterDescriptor> &descriptors,
                        ParameterValues &values) {
  if (values.size() != descriptors.size())
    throw std::invalid_argument("Parameter values must match the descriptors");
  for (const auto &entry : values)
    if (std::none_of(descriptors.begin(), descriptors.end(),
                     [&](const auto &d) { return d.name == entry.first; }))
      throw std::invalid_argument("Unknown parameter: " + entry.first);
  bool changed = false;
  for (const auto &d : descriptors) {
    auto &current = values.at(d.name);
    validate_parameter(d, current);
    auto candidate = current;
    bool edited = false;
    const auto label = d.label + (d.unit.empty() ? "" : " (" + d.unit + ")") + "##" + d.name;
    if (auto p = std::get_if<bool>(&candidate))
      edited = ImGui::Checkbox(label.c_str(), p);
    else if (auto p = std::get_if<int>(&candidate))
      edited = ImGui::InputInt(label.c_str(), p);
    else
      edited = ImGui::InputDouble(label.c_str(), &std::get<double>(candidate), 0, 0, "%.6g");
    if (ImGui::IsItemHovered()) {
      ImGui::BeginTooltip();
      ImGui::PushTextWrapPos(360);
      ImGui::TextUnformatted(d.description.c_str());
      if (!d.frame.empty())
        ImGui::Text("Frame: %s", d.frame.c_str());
      if (d.minimum)
        ImGui::Text("Minimum%s: %.6g", d.minimum_inclusive ? "" : " (exclusive)", *d.minimum);
      if (d.maximum)
        ImGui::Text("Maximum%s: %.6g", d.maximum_inclusive ? "" : " (exclusive)", *d.maximum);
      ImGui::PopTextWrapPos();
      ImGui::EndTooltip();
    }
    if (edited) {
      try {
        validate_parameter(d, candidate);
        changed |= candidate != current;
        current = candidate;
      } catch (const std::invalid_argument &) {
        ImGui::TextUnformatted("Value outside the valid range.");
      }
    }
  }
  return changed;
}
} // namespace anima
