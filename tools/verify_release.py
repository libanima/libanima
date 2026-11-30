#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Build/test/install/relocate a package, then build an independent consumer.

The output records the selected platform and configuration. The default build
uses installed dependencies or explicitly supplied source directories.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--work", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--ctest", default="ctest")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--enable", action="append", default=[],
                        choices=["io", "gltf", "fbx", "obj", "usd", "viewer", "parallel"])
    parser.add_argument("--configure-arg", action="append", default=[])
    parser.add_argument("--dependency-prefix", action="append", default=[])
    parser.add_argument("--from-build", type=Path,
                        help="Verify an existing build; report explicitly does not claim a clean build")
    args = parser.parse_args()
    source, work = args.source.resolve(), args.work.resolve()
    # CMake resolves prefixes from each build directory, including the relocated consumer.
    args.dependency_prefix = [str(Path(p).resolve()) for p in args.dependency_prefix]
    if args.jobs < 1 or not (source / "CMakeLists.txt").is_file():
        parser.error("Expected a libanima source directory and positive job count")
    if work.exists() and any(work.iterdir()):
        parser.error("Output directory must be empty; existing results are preserved")
    if any(not arg.startswith("-D") for arg in args.configure_arg):
        parser.error("Use --configure-arg=-DNAME=VALUE for CMake cache settings")
    work.mkdir(parents=True, exist_ok=True)
    cmake, ctest = shutil.which(args.cmake), shutil.which(args.ctest)
    if not cmake or not ctest:
        parser.error("CMake and CTest executables must be available")
    build = args.from_build.resolve() if args.from_build else work / "build"
    original, relocated = work / "install", work / "relocated"
    report = {"source": str(source), "platform": platform.platform(),
              "machine": platform.machine(), "python": platform.python_version(),
              "clean_build": args.from_build is None, "config": args.config,
              "dependency_prefixes": args.dependency_prefix,
              "commands": [], "status": "running"}
    output = work / "verification.json"

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    def run(name, command, cwd=None, env=None):
        log = work / (name + ".log")
        start = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run([str(value) for value in command], cwd=cwd, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        report["commands"].append({"stage": name, "args": list(map(str, command)),
                                   "seconds": time.monotonic() - start,
                                   "returncode": result.returncode, "log": log.name})
        save()
        if result.returncode:
            print("\n".join(log.read_text(errors="replace").splitlines()[-20:]), file=sys.stderr)
            raise RuntimeError(name + " failed; see " + str(log))
        print(name + " passed", flush=True)

    try:
        if args.from_build:
            if not (build / "CMakeCache.txt").is_file():
                raise ValueError("--from-build must contain an existing CMake configuration")
        else:
            command = [cmake, "-S", source, "-B", build,
                       "-DCMAKE_BUILD_TYPE=" + args.config, "-DANIMA_FETCH_DEPENDENCIES=OFF",
                       "-DANIMA_BUILD_TESTS=ON", "-DANIMA_BUILD_EXAMPLES=ON"]
            command += ["-DANIMA_BUILD_" + adapter.upper() + "=ON" for adapter in args.enable]
            if args.dependency_prefix:
                command += ["-DCMAKE_PREFIX_PATH=" + ";".join(args.dependency_prefix)]
            command += args.configure_arg
            run("configure", command)
        run("build", [cmake, "--build", build, "--config", args.config,
                      "--parallel", str(args.jobs)])
        run("tests", [ctest, "--test-dir", build, "-C", args.config,
                      "--output-on-failure", "--parallel", str(args.jobs)])
        run("install", [cmake, "--install", build, "--config", args.config,
                        "--prefix", original])
        original.rename(relocated)
        forbidden = [str(source / "include"), str(build), str(original)]
        for file in relocated.rglob("*.cmake"):
            content = file.read_text(errors="replace")
            if any(value in content for value in forbidden):
                raise RuntimeError("Nonrelocatable libanima path in " + str(file))
        report["installed_files"] = {
            str(file.relative_to(relocated)): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in relocated.rglob("*") if file.is_file()}
        cache = {}
        for line in (build / "CMakeCache.txt").read_text().splitlines():
            if line and not line.startswith(("#", "//")) and ":" in line and "=" in line:
                key, value = line.split("=", 1)
                cache[key.split(":", 1)[0]] = value
        def enabled(key):
            return cache.get(key, "").upper() in {"1", "ON", "TRUE", "YES", "Y"}
        if enabled("ANIMA_BUILD_EXAMPLES") and (enabled("ANIMA_BUILD_IO") or enabled("ANIMA_BUILD_VIEWER")):
            cli = relocated / cache["CMAKE_INSTALL_BINDIR"] / ("anima.exe" if os.name == "nt" else "anima")
            env = os.environ.copy()
            for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
                env.pop(key, None)
            run("installed-cli", [cli, "validate", source / "assets/reach.bvh"], cwd=work, env=env)
        prefix = ";".join([str(relocated), *args.dependency_prefix])
        # Copy just consumer source: it must not access the source include tree.
        shutil.copytree(source / "tests/consumer", work / "consumer-source")
        isolated = [cmake, "-S", work / "consumer-source", "-B", work / "core-consumer",
                    "-DANIMA_CONSUMER_CORE_ONLY=ON", "-DCMAKE_PREFIX_PATH=" + str(relocated),
                    "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF", "-DCMAKE_BUILD_TYPE=" + args.config]
        if cache.get("Eigen3_DIR") and not cache["Eigen3_DIR"].endswith("-NOTFOUND"):
            isolated.append("-DEigen3_DIR=" + cache["Eigen3_DIR"])
        isolated.extend("-DCMAKE_DISABLE_FIND_PACKAGE_" + pkg + "=ON"
                        for pkg in ("pxr", "ONNXRuntime", "OpenGL", "glfw3", "ZLIB", "Threads"))
        run("core-consumer-configure", isolated)
        run("core-consumer-build", [cmake, "--build", work / "core-consumer",
                                    "--config", args.config, "--parallel", str(args.jobs)])
        run("core-consumer-test", [ctest, "--test-dir", work / "core-consumer",
                                   "-C", args.config, "--output-on-failure"])
        run("consumer-configure", [cmake, "-S", work / "consumer-source",
                                   "-B", work / "consumer-build", "-DCMAKE_PREFIX_PATH=" + prefix,
                                   "-DCMAKE_BUILD_TYPE=" + args.config])
        run("consumer-build", [cmake, "--build", work / "consumer-build",
                               "--config", args.config, "--parallel", str(args.jobs)])
        run("consumer-test", [ctest, "--test-dir", work / "consumer-build",
                              "-C", args.config, "--output-on-failure"])
        report["status"] = "passed"
        report["scope"] = "Selected configuration on this host; external SDK prefixes retained."
        save()
        print("Verification saved to " + str(output))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        report["status"], report["error"] = "failed", str(error)
        save()
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
