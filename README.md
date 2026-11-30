# libanima

libanima is a C++17 library for character animation. Use it to load and edit motion, retarget it to another skeleton, solve pose and contact constraints, deform meshes, and control playback. The numerical core runs headlessly. Optional components provide file interchange, a desktop viewer, threaded sampling, and ONNX Runtime inference.

## Download and build

Download the [0.1.0 source ZIP](https://github.com/libanima/libanima/archive/refs/tags/v0.1.0.zip) and open the extracted `libanima-0.1.0` directory, or use Git.

```sh
git clone --branch v0.1.0 https://github.com/libanima/libanima.git
cd libanima
```

You need C and C++ compilers with C++17 support, CMake 3.20 or newer, and Eigen 3.4 or newer. CMake uses an installed Eigen package when available and otherwise downloads the pinned Eigen sources. Run these commands from the library directory.

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release
cmake --build build-core --config Release --parallel
ctest --test-dir build-core -C Release --output-on-failure
cmake --install build-core --config Release --prefix "$PWD/install"
```

The default standalone build includes the numerical core, examples, and tests. To build just the core, add `-DANIMA_BUILD_EXAMPLES=OFF -DANIMA_BUILD_TESTS=OFF` to the configure command. For an offline build, provide an installed Eigen package or add `-DFETCHCONTENT_SOURCE_DIR_EIGEN=/path/to/eigen` and `-DANIMA_FETCH_DEPENDENCIES=OFF`.

## Run the starter

From the library directory, build the included application against the installation you just created.

```sh
cmake -S starter -B build-starter -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build-starter --config Release --parallel
./build-starter/anima_starter assets/reach.bvh edited.bvh
```

The application loads the supplied 121-frame, 22-joint reaching motion, smooths it, and writes `edited.bvh`. For a multi-configuration generator, the executable is under `build-starter/Release` (with a `.exe` suffix on Windows).

In your own CMake project, request the `anima` component and link it to your target.

```cmake
find_package(anima 0.1 CONFIG REQUIRED COMPONENTS anima)
target_link_libraries(my_application PRIVATE anima::anima)
```

## Optional components

Add the relevant options to the configure command. [Modules and dependencies](https://libanima.github.io/modules.html) lists their CMake targets and dependencies.

| Option | Component |
| --- | --- |
| `ANIMA_BUILD_IO` | Native bundles, JSON and array I/O, workflow execution, and the `anima` CLI when examples are enabled |
| `ANIMA_BUILD_GLTF` | glTF and GLB interchange |
| `ANIMA_BUILD_FBX` | FBX interchange |
| `ANIMA_BUILD_OBJ` | OBJ and MTL interchange |
| `ANIMA_BUILD_USD` | USD and UsdSkel interchange using a supplied OpenUSD SDK |
| `ANIMA_BUILD_VIEWER` | GLFW, OpenGL, and Dear ImGui desktop viewer, with IO enabled |
| `ANIMA_BUILD_PARALLEL` | Threaded CPU batch sampling and forward kinematics |
| `ANIMA_BUILD_ONNX` | ONNX inference using a supplied ONNX Runtime SDK and the IO component |

For example, enable `ANIMA_BUILD_VIEWER` to compare the original and edited motion in the optional desktop viewer. The [starter guide](https://libanima.github.io/starter.html) includes the viewer build and run commands. The [tutorials](https://libanima.github.io/tutorials.html) cover the example programs and their inputs. The [API reference](https://libanima.github.io/api.html) describes the public headers and functions.

## Licensing

Original libanima C++ source, examples, and build scripts use the [Mozilla Public License 2.0](LICENSE). The [third-party notices](NOTICE.txt) and the [sample asset credits](assets/khronos/ATTRIBUTION.txt) identify the applicable dependency and asset licenses.
