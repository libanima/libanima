// SPDX-License-Identifier: MPL-2.0
#include "runtime_allocation_counter.h"
#include "runtime_benchmark_fixture.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
using Clock = std::chrono::steady_clock;
using namespace anima;
using namespace runtime_benchmark;
volatile double sink = 0;
template <class Frame> void observe(const Frame &frame) {
  double value = frame.root_delta.translation.x() + frame.pose.local.back().rotation.w() +
                 double(frame.events.size());
  for (const auto &morph : frame.pose.morph_weights)
    for (double weight : morph.second)
      value += weight;
  sink += value;
}
struct Timing {
  double median = 0, minimum = 0, maximum = 0;
};
Timing summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return {samples[samples.size() / 2], samples.front(), samples.back()};
}
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::vector<RuntimeInstance> instances(const PreparedRuntime &prepared, std::size_t count) {
  std::vector<RuntimeInstance> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    result.emplace_back(prepared);
  return result;
}
std::size_t verify(const RuntimeCase<double> &c, const PreparedRuntime &prepared,
                   std::size_t count) {
  auto runtime = instances(prepared, count);
  std::vector<DirectState<double>> direct(count);
  for (std::size_t step = 0; step < c.inputs.size(); ++step)
    for (std::size_t i = 0; i < count; ++i) {
      auto expected = c.update(direct[i], step);
      const auto &actual = runtime[i].update(c.inputs[step], step ? c.source->dt : 0);
      same_frame(expected, actual);
    }
  return c.inputs.size() * count;
}
template <class Instances, class Update>
Timing timed_updates(std::size_t passes, std::size_t steps, Instances make, Update update) {
  std::vector<double> samples;
  for (std::size_t pass = 0; pass < passes; ++pass) {
    auto runtime = make(); // Instance preparation excluded from update timing.
    const auto start = Clock::now();
    for (std::size_t step = 0; step < steps; ++step)
      for (auto &state : runtime)
        observe(update(state, step));
    samples.push_back(elapsed(start));
  }
  return summarize(std::move(samples));
}
template <class Instances, class Update>
runtime_allocations::Counts counted_updates(std::size_t steps, Instances make, Update update) {
  auto runtime = make(); // Caller input construction and instance storage excluded.
  runtime_allocations::Scope count;
  for (std::size_t step = 0; step < steps; ++step)
    for (auto &state : runtime)
      observe(update(state, step));
  return count.finish();
}
void row(std::ofstream &csv, const RuntimeCase<double> &c, const char *stage, const char *path,
         std::size_t count, std::size_t steps, std::size_t passes, Timing time,
         runtime_allocations::Counts allocations, std::optional<RuntimeMemoryStatistics> memory,
         std::size_t equivalent) {
  csv << family_name(c.family) << ',' << (c.compressed ? "compressed" : "sampled") << ',' << stage
      << ',' << path << ',' << count << ',' << steps << ',' << passes << ',' << time.median << ','
      << time.minimum << ',' << time.maximum << ',' << allocations.calls << ','
      << allocations.requested_bytes << ',';
  if (memory)
    csv << memory->shared_bytes;
  csv << ',';
  if (memory)
    csv << memory->instance_bytes;
  csv << ',' << equivalent << '\n';
}
void benchmark(std::ofstream &csv, const RuntimeCase<double> &c,
               const std::vector<std::size_t> &counts, std::size_t passes) {
  const auto preparation_start = Clock::now();
  auto prepared = c.prepare();
  const double preparation_ms = elapsed(preparation_start);
  // Separate allocation pass, so hooks do not distort timing measurements.
  runtime_allocations::Scope allocation_scope;
  auto counted_prepared = c.prepare();
  auto preparation_allocations = allocation_scope.finish();
  counted_prepared = {};
  row(csv, c, "shared_preparation", "prepared", 0, 0, 1,
      {preparation_ms, preparation_ms, preparation_ms}, preparation_allocations,
      prepared.memory_statistics(), 0);
  for (auto count : counts) {
    const auto construction_start = Clock::now();
    auto constructed = instances(prepared, count);
    const double construction_ms = elapsed(construction_start);
    const auto memory = constructed.front().memory_statistics();
    runtime_allocations::Scope instance_scope;
    auto counted_instances = instances(prepared, count);
    auto instance_allocations = instance_scope.finish();
    row(csv, c, "instance_preparation", "prepared", count, 0, 1,
        {construction_ms, construction_ms, construction_ms}, instance_allocations, memory, 0);
    constructed.clear();
    counted_instances.clear();
    const auto equivalent = verify(c, prepared, count);
    const auto direct_instances = [&] { return std::vector<DirectState<double>>(count); };
    const auto prepared_instances = [&] { return instances(prepared, count); };
    const auto direct_update = [&](DirectState<double> &state, std::size_t step) {
      return c.update(state, step);
    };
    const auto prepared_update = [&](RuntimeInstance &state,
                                     std::size_t step) -> const PreparedFrame & {
      return state.update(c.inputs[step], step ? c.source->dt : 0);
    };
    const auto direct_time =
        timed_updates(passes, c.inputs.size(), direct_instances, direct_update);
    const auto direct_allocations =
        counted_updates(c.inputs.size(), direct_instances, direct_update);
    row(csv, c, "updates", "direct", count, c.inputs.size(), passes, direct_time,
        direct_allocations, {}, equivalent);
    const auto prepared_time =
        timed_updates(passes, c.inputs.size(), prepared_instances, prepared_update);
    const auto prepared_allocations =
        counted_updates(c.inputs.size(), prepared_instances, prepared_update);
    row(csv, c, "updates", "prepared", count, c.inputs.size(), passes, prepared_time,
        prepared_allocations, memory, equivalent);
    std::cout << family_name(c.family) << ' ' << (c.compressed ? "compressed" : "sampled") << ", "
              << count << " instances: direct " << direct_time.median << " ms; prepared "
              << prepared_time.median << " ms; prepared C++ new calls "
              << prepared_allocations.calls << ';' << ' ' << equivalent << " equivalent frames\n";
  }
}
} // namespace
int main(int argc, char **argv) {
  try {
    std::filesystem::path output = "prepared-runtime-output";
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--quick")
        quick = true;
      else if (arg == "--output" && i + 1 < argc)
        output = argv[++i];
      else
        throw std::invalid_argument("Usage: anima_prepared_runtime [--quick] [--output directory]");
    }
    const std::size_t steps = quick ? 60 : 360, passes = quick ? 1 : 3;
    const std::vector<std::size_t> counts =
        quick ? std::vector<std::size_t>{1, 4} : std::vector<std::size_t>{1, 32};
    const auto source = fixture<double>(steps);
    std::filesystem::create_directories(output);
    std::ofstream csv(output / "runtime.csv");
    csv << std::setprecision(10)
        << "family,representation,stage,implementation,instances,steps_per_instance,timing_passes,"
           "median_ms,min_ms,max_ms,cpp_new_calls,cpp_new_requested_bytes,logical_shared_bytes,"
           "logical_instance_bytes_per_instance,equivalent_frames\n";
    for (Family family : {Family::Player, Family::Graph, Family::Machine})
      for (bool compressed : {false, true})
        benchmark(csv, RuntimeCase<double>(source, family, compressed), counts, passes);
    std::ofstream scope(output / "measurement-scope.txt");
    scope << "Synthetic workload: 48 joints, two 91-frame clips at 30 Hz (3 seconds), four morph "
             "channels, long event names, extracted root motion, and fixed input sequence. Update "
             "dt is 1/60 second; first step is zero.\n"
          << "Timing samples are whole update sequences across all instances. Median/min/max use "
          << passes
          << " passes; allocation instrumentation is disabled during timing. Preparation uses one "
             "timing pass. No speed threshold is assumed.\n"
          << "Allocation counts are one separate execution of the same preparation or update "
             "sequence. They include successful scalar, array, aligned, and nothrow C++ new "
             "requests on this thread. Requested bytes are cumulative allocation traffic, not "
             "live/peak memory. Direct malloc, Eigen internal malloc, operating system "
             "allocations, and other threads are unmeasured.\n"
          << "Inputs, fixture construction, compression, and equivalence checks are outside update "
             "measurement. The example has no renderer. Pure state predicates only read prebuilt "
             "inputs; arbitrary callbacks may allocate and are not covered by the observed count.\n"
          << "Logical storage comes from the prepared runtime's memory_statistics(). Shared bytes "
             "count clip/graph payload once; instance bytes count reserved numerical/event payload "
             "per instance. Allocator/container overhead, unused shared capacity, shared "
             "skeletons, callable objects/captures, and application input/output copies are "
             "excluded. These are not resident-memory measurements.\n"
          << "Direct rows leave logical storage fields empty because direct-path storage is not "
             "measured. Shared preparation has zero instances because one prepared snapshot serves "
             "every instance. Instance construction includes the example's outer instance vector.\n"
          << "Equivalence compares joint transforms, morph values, root ownership/delta, and every "
             "event identity/boundary/time/cycle/reverse flag on the identical sampled or "
             "compressed input. It does not compare compression quality or animation appearance.\n";
    if (!csv || !scope)
      throw std::runtime_error("Could not write runtime benchmark outputs");
    std::cout << "Wrote " << (output / "runtime.csv") << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
