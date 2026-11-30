// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#ifdef EXTENSION_WITH_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;

// Replace this callable with your own implementation. This supplied example is
// an adaptation of the library's DLS solver, not a new IK method.
struct Settings {
  double damping = .02;
};
ParameterSchema<Settings> schema() {
  ParameterDescriptor damping;
  damping.name = "damping";
  damping.label = "Damping";
  damping.description = "DLS regularization";
  damping.default_value = .02;
  damping.minimum = 0.;
  damping.minimum_inclusive = false;
  damping.affects = {"pose", "residuals"};
  return ParameterSchema<Settings>({parameter_member(damping, &Settings::damping)});
}
IKMethodAdapter make_method(Settings settings) {
  const auto native = make_ik_method<>(IKMethod::DampedLeastSquares);
  auto descriptor = native.descriptor();
  descriptor.id = "starter.adjusted_damping";
  descriptor.version = 1;
  descriptor.name = "Adjusted damping";
  descriptor.description = "Use the shared IK request and result with a chosen damping value.";
  descriptor.adaptation = "Delegates to libanima DLS; changes damping only.";
  return {descriptor, [settings](const IKRequest &request) {
            auto options = request.options;
            options.damping = settings.damping;
            return solve_ik_custom(request.initial, request.targets, request.custom_terms, options);
          }};
}
int main(int argc, char **argv) {
  try {
    const bool view = argc == 2 && std::string(argv[1]) == "--view";
    if (argc > 1 && !view)
      throw std::invalid_argument("Usage: method_starter [--view]");
#ifndef EXTENSION_WITH_VIEWER
    if (view)
      throw std::invalid_argument("Configure with EXTENSION_WITH_VIEWER=ON first");
#endif
    Settings settings;
    schema().apply(settings, {{"damping", .02}});
    auto method = make_method(settings);
    auto cases = ik_reference_cases<>();
    for (const auto &fixture : cases) {
      const auto run = method(fixture.request);
      const auto repeated = method(fixture.request);
      if (run.result.position_residuals != repeated.result.position_residuals)
        throw std::runtime_error("Identical requests produced different residuals");
      double error = 0;
      for (double r : run.result.position_residuals)
        error = std::max(error, r);
      if (error + 1e-5 < fixture.minimum_max_error)
        throw std::runtime_error("Residual below analytic reach bound");
      if (fixture.expected_reachable && error > 2e-3)
        throw std::runtime_error("Reachable reference case unresolved");
      std::cout << fixture.name << ": " << run.diagnostics.outcome << ", max position residual "
                << error << " m\n";
    }
    // Declared capability failure must happen before invoking the callback.
    auto descriptor = method.descriptor();
    descriptor.capabilities.clear();
    bool invoked = false, rejected = false;
    IKMethodAdapter restricted(descriptor, [&](const IKRequest &r) {
      invoked = true;
      return method(r).result;
    });
    try {
      restricted(cases.front().request);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected || invoked)
      throw std::runtime_error("Capability guard did not reject before dispatch");
#ifdef EXTENSION_WITH_VIEWER
    if (view) {
      const auto &fixture = cases.front();
      const auto result = method(fixture.request);
      auto recording = [](const Pose &p) {
        SampledMotion m;
        m.skeleton = p.skeleton;
        m.interval = 1. / 30;
        m.local = p.local;
        return m;
      };
      Viewer viewer;
      viewer.add_motion(recording(fixture.request.initial), "Initial");
      viewer.add_motion(recording(result.result.pose), "Custom method");
      viewer.set_color(0, {.48f, .55f, .62f});
      viewer.set_color(1, {.30f, .46f, .64f});
      viewer.set_environment(viewer_style(ViewerStyle::Studio));
      viewer.launch();
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
