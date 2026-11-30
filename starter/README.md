# libanima starter project

This independent C++ application loads a BVH motion, smooths it, and saves the result. The archive includes `CMakeLists.txt`, `main.cpp`, `assets/reach.bvh`, `LICENSE`, and `NOTICE.txt`. It requires a separately installed libanima package, a C++17 compiler, and CMake 3.20 or newer.

## Install libanima

If your libanima installation provides the `anima` CMake component, go to [Build and run the starter](#build-and-run-the-starter). For a new installation, download and extract the [libanima 0.1.0 library source](https://github.com/libanima/libanima/archive/refs/tags/v0.1.0.zip), then open the extracted `libanima-0.1.0` directory. You can also get that version with Git.

```sh
git clone --branch v0.1.0 https://github.com/libanima/libanima.git
cd libanima
```

Run these commands from the library's top-level directory, which contains `CMakeLists.txt`, `include/anima/`, and `src/`.

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release
cmake --build build-core --parallel
cmake --install build-core --prefix "$PWD/install"
```

The numerical core uses Eigen. The library's CMake configuration can download its pinned dependency when no suitable installed package is found. For an offline build, supply Eigen through an installed package or `FETCHCONTENT_SOURCE_DIR_EIGEN` and set `ANIMA_FETCH_DEPENDENCIES=OFF`.

## Build and run the starter

From the extracted starter directory, replace the example installation path with your libanima installation prefix:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/absolute/path/to/libanima/install"
cmake --build build --parallel
./build/anima_starter assets/reach.bvh edited.bvh
```

The included motion has 121 frames and 22 joints. The program writes `edited.bvh` and prints its frame and joint counts. This path needs no graphics context. The commands use a single-configuration build layout, as tested on macOS; executable locations can differ with other CMake generators.

`main.cpp` calls `load_bvh()`, `smooth()`, and `save_bvh()`. Replace `assets/reach.bvh` with your own input. BVH does not declare length units; the default interprets lengths as metres. Configure `BvhOptions::unit_scale` and `basis` at the loading call when your asset uses other units or axes.

## Add the comparison viewer

Build a separate viewer-enabled installation from the libanima source directory:

```sh
cmake -S . -B build-viewer -DCMAKE_BUILD_TYPE=Release -DANIMA_BUILD_VIEWER=ON
cmake --build build-viewer --parallel
cmake --install build-viewer --prefix "$PWD/install-viewer"
```

Then return to the starter directory:

```sh
cmake -S . -B build-with-viewer -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/absolute/path/to/libanima/install-viewer" -DSTARTER_WITH_VIEWER=ON
cmake --build build-with-viewer --parallel
./build-with-viewer/anima_starter assets/reach.bvh edited.bvh --view
```

The viewer displays the original in gray and the smoothed result in blue. It needs a desktop window service and the optional viewer dependencies. Omitting `--view` runs the same executable headlessly. A core-only installation does not provide the viewer target.

If you move an installation, point `CMAKE_PREFIX_PATH` at its new location and configure a fresh application build directory so cached paths do not refer to the previous location.

## License

See `LICENSE` and `NOTICE.txt` for the original code and included asset notices. Keep these files with redistributed copies.
