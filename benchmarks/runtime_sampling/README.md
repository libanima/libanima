# Runtime sampling comparison

This optional driver compares libanima's public sampling and prepared-player APIs
with a separately supplied ozz-animation checkout. It does not add ozz-animation
as a libanima dependency. The recorded comparison uses ozz-animation 0.17.0,
revision `744eb9d99f606eda849acb0b1204f7a3dc20bca1`.

Use CMake 3.30 or later. Run these commands from the directory containing
this README and the benchmark's `CMakeLists.txt`.

```sh
cmake -S . -B build-sampling-comparison \
  -DCMAKE_BUILD_TYPE=Release -DOZZ_SOURCE_DIR=/path/to/ozz-animation \
  -DCMAKE_PREFIX_PATH=/path/to/installed/libanima
cmake --build build-sampling-comparison --parallel 4
./build-sampling-comparison/runtime_sampling data/humanoid-hands.bvh comparison-output 1 y
```

The example uses the original redistributable libanima motion retained in `data`.
The optional final arguments specify input length conversion and up axis. Supply
the actual convention of the chosen BVH. Direct-library builds can instead set
`ANIMA_CORE_LIBRARY` to a Release static library, `ANIMA_SOURCE_DIR` to its matching
source, and `ANIMA_EIGEN_INCLUDE` to the Eigen headers used by that build.

Every variant receives the same float source samples, hierarchy, and 601 query
times. The driver checks poses before timing, including ozz joint ordering and
agreement between decoded local poses and ozz model matrices. Each workload has
one warm-up and five measured passes, with one or 32 independent instances. Both
forward and deterministically reordered queries are measured, with and without
forward kinematics. Allocations for instance construction occur outside timing.
Prepared players advance on the forward trace; seeking resets the existing player
and advances from the clip start. That reset is included in seeking time.

`timing.csv` records elapsed microseconds per pose. `quality.csv` records observed
errors and clip payload sizes. `settings.txt` records preprocessing time, source
settings, and comparator revision. The driver retains ozz's default optimizer
tolerance of 0.001, virtual-joint distance of 0.1, and importer iframe interval of
10 seconds. libanima's local tolerances and character-space tolerance are recorded
separately. These settings do not guarantee identical quality; inspect the errors
alongside storage and timing.

Append `--validate-only` to check conversion and output agreement without running
timed workloads. Its report records that mode explicitly.

Memory columns identify their definitions. They exclude process memory, shared
skeletons, and instance caches; ozz's animation-size estimate and libanima's payload
accounting are not identical object-layout measurements. Native output layouts
are retained during timing. Results describe this input, compiler, hardware, and
workload, without establishing a general library ranking. Run timing after other
builds and rendering jobs finish, and retain input hashes and machine details
with the generated files.
