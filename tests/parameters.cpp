// SPDX-License-Identifier: MPL-2.0
#include <anima/parameters.h>
#ifdef ANIMA_TEST_IO
#include <anima/io.h>
#endif
#include <iostream>
using namespace anima;
void require(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool yes = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    yes = true;
  }
  require(yes, "Expected rejection");
}
int main() {
  try {
    IKOptions o;
    const auto &s = ik_parameters();
    auto changes = s.apply(o, {{"max_iterations", 120}, {"position_tolerance", .002}});
    require(o.max_iterations == 120 && o.position_tolerance == .002, "Typed setting update");
    require(changes.names.size() == 2 && !changes.affects.empty(), "Change dependencies");
    require(s.apply(o, {{"max_iterations", 120}}).empty(), "No-op reported change");
    rejects([&] { s.apply(o, {{"damping", .1}, {"position_tolerance", -1.}}); });
    require(o.damping == .05 && o.position_tolerance == .002,
            "Invalid transaction mutated settings");
    rejects([&] { s.apply(o, {{"max_iterations", 1.2}}); });
    rejects([&] { s.apply(o, {{"unknown", 0}}); });
    rejects([&] { s.apply(o, {{"damping", std::numeric_limits<double>::infinity()}}); });
    rejects([&] { s.apply(o, {{"damping", 0.}}); });
    TemporalOptions t;
    rejects([&] { temporal_parameters().apply(t, {{"pose_weight", 0.}}); });
    temporal_parameters().apply(t, {{"velocity_weight", 0.}, {"pin_endpoints", false}});
    require(!t.pin_endpoints, "Boolean update");
    struct Custom {
      double gain = .5;
    };
    ParameterDescriptor d{"gain", "Gain", "Example gain", "", "", .5, 0, 1, true, true, {"output"}};
    ParameterSchema<Custom> custom({parameter_member(d, &Custom::gain)});
    Custom c;
    custom.apply(c, {{"gain", .8}});
    require(c.gain == .8, "External schema");
#ifdef ANIMA_TEST_IO
    auto json = encode(s.values(o));
    auto decoded = decode_parameters(json, s.descriptors());
    require(decoded == s.values(o), "JSON round trip");
    require(std::get<double>(
                decode_parameters(Json{{"damping", 1}}, s.descriptors()).at("damping")) == 1.,
            "Integer JSON to declared double");
    rejects([&] { decode_parameters(Json{{"max_iterations", 1.5}}, s.descriptors()); });
    rejects([&] { decode_parameters(Json{{"max_iterations", uint64_t(-1)}}, s.descriptors()); });
    require(encode(s.descriptors()).size() == s.descriptors().size(), "Descriptor serialization");
#endif
    std::cout << "Parameter contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
