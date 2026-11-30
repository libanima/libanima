// SPDX-License-Identifier: MPL-2.0
#include "../examples/runtime_allocation_counter.h"
#include "../examples/runtime_benchmark_fixture.h"
#include <iostream>
#include <limits>

namespace {
using namespace anima;
using namespace runtime_benchmark;
std::size_t frames_checked = 0, checks = 0;
void require(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
void zero(runtime_allocations::Counts counts, const char *operation, Family family, bool packed,
          std::size_t step) {
  ++checks;
  if (counts.calls)
    throw std::runtime_error(std::string(operation) + " allocated " + std::to_string(counts.calls) +
                             " C++ blocks in " + family_name(family) +
                             (packed ? " compressed" : " sampled") + " step " +
                             std::to_string(step));
}
void instrumentation() {
  void *p[8];
  runtime_allocations::Scope scope;
  p[0] = ::operator new(9);
  p[1] = ::operator new[](11);
  p[2] = ::operator new(13, std::nothrow);
  p[3] = ::operator new[](15, std::nothrow);
  p[4] = ::operator new(17, std::align_val_t(64));
  p[5] = ::operator new[](19, std::align_val_t(64));
  p[6] = ::operator new(21, std::align_val_t(64), std::nothrow);
  p[7] = ::operator new[](23, std::align_val_t(64), std::nothrow);
  auto measured = scope.finish();
  require(measured.calls == 8 && measured.requested_bytes == 128,
          "Allocation instrumentation does not cover all new forms");
  ::operator delete(p[0]);
  ::operator delete[](p[1]);
  ::operator delete(p[2], std::nothrow);
  ::operator delete[](p[3], std::nothrow);
  ::operator delete(p[4], std::align_val_t(64));
  ::operator delete[](p[5], std::align_val_t(64));
  ::operator delete(p[6], std::align_val_t(64), std::nothrow);
  ::operator delete[](p[7], std::align_val_t(64), std::nothrow);
}
template <class S> void exercise() {
  const auto source = fixture<S>(360);
  for (Family family : {Family::Player, Family::Graph, Family::Machine}) {
    for (bool packed : {false, true}) {
      RuntimeCase<S> c(source, family, packed);
      const auto prepared = c.prepare();
      RuntimeInstanceT<S> runtime(prepared);
      DirectState<S> direct;
      std::size_t event_frames = 0, transitions = 0;
      bool loop_observed = false;
      const auto before_memory = runtime.memory_statistics();
      for (std::size_t step = 0; step < c.inputs.size(); ++step) {
        const auto previous_state = direct.machine.active;
        const auto expected = c.update(direct, step);
        const PreparedFrameT<S> *actual;
        runtime_allocations::Scope scope;
        actual = &runtime.update(c.inputs[step], step ? source.dt : 0);
        const auto counted = scope.finish();
        zero(counted, "Update", family, packed, step);
        same_frame(expected, *actual);
        ++frames_checked;
        event_frames += !actual->events.empty();
        for (const auto &event : actual->events)
          loop_observed |= event.cycle != 0;
        if (family == Family::Machine && direct.machine.active != previous_state)
          ++transitions;
      }
      require(event_frames > 0, "Allocation sequence did not exercise event output");
      if (family != Family::Machine)
        require(loop_observed, "Allocation sequence did not cross a loop");
      else
        require(transitions >= 4, "Allocation sequence did not exercise repeated transitions");
      const auto after_memory = runtime.memory_statistics();
      require(before_memory.instance_bytes == after_memory.instance_bytes &&
                  before_memory.event_capacity == after_memory.event_capacity,
              "Reported reserved storage changed during updates");
      runtime_allocations::Scope reset_scope;
      runtime.reset();
      const auto reset_counts = reset_scope.finish();
      zero(reset_counts, "Reset", family, packed, 0);
      direct = {};
      for (std::size_t step = 0; step < 90; ++step) {
        const auto expected = c.update(direct, step);
        runtime_allocations::Scope scope;
        const auto &actual = runtime.update(c.inputs[step], step ? source.dt : 0);
        const auto counted = scope.finish();
        zero(counted, "Update after reset", family, packed, step);
        same_frame(expected, actual);
        ++frames_checked;
      }
      // A checkpoint may allocate when copied. Its later updates still reuse storage.
      auto checkpoint = runtime;
      auto checkpoint_state = direct;
      const auto expected = c.update(checkpoint_state, 90);
      runtime_allocations::Scope checkpoint_scope;
      const auto &checkpoint_frame = checkpoint.update(c.inputs[90], source.dt);
      const auto checkpoint_counts = checkpoint_scope.finish();
      zero(checkpoint_counts, "Checkpoint update", family, packed, 90);
      same_frame(expected, checkpoint_frame);
      ++frames_checked;
    }
  }
}
} // namespace
int main() {
  try {
    instrumentation();
    exercise<float>();
    exercise<double>();
    std::cout
        << "Prepared runtime allocation regression: " << checks << " checks; " << frames_checked
        << " equivalent frames; zero observed C++ new calls in checked updates/reset.\n"
        << "Counts exclude direct malloc, Eigen internal malloc, OS allocations, other threads, "
           "and input construction. Tested predicates only read inputs; arbitrary callbacks may "
           "allocate.\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
