# SPDX-License-Identifier: MPL-2.0
"""Exercise disk write failures through the regular motion conversion command."""
import pathlib
from functools import partial
import os
import resource
import signal
import subprocess
import sys
import tempfile


def cap_file_size(limit=512):
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))


exe, source, gltf, fbx, usd = sys.argv[1:]
formats = ["bvh", "anima"]
if gltf == "1":
    formats += ["gltf", "glb"]
if fbx == "1":
    formats += ["fbx"]
if usd == "1":
    formats += ["usd", "usda", "usdc"]

with tempfile.TemporaryDirectory() as tmp:
    folder = pathlib.Path(tmp)
    for ext in formats:
        target = folder / ("take." + ext)
        command = [exe, "convert", source, target]
        validate = [exe, "validate", target]
        for existing in (False, True):
            if existing:
                subprocess.run(command, check=True, capture_output=True)
                subprocess.run(validate, check=True, capture_output=True)
                original = target.read_bytes()
                assert len(original) > 512
            before = set(folder.iterdir())
            failure = subprocess.run(command, preexec_fn=cap_file_size, capture_output=True)
            assert failure.returncode > 0, (ext, failure.returncode, failure.stderr)
            assert set(folder.iterdir()) == before, (ext, list(folder.iterdir()))
            if existing:
                assert target.read_bytes() == original, ext
                subprocess.run(validate, check=True, capture_output=True)
        subprocess.run(command, check=True, capture_output=True)
        subprocess.run(validate, check=True, capture_output=True)
        print(f"{ext}: failed first save, preserved bytes, readback, and retry passed")

    original_path = folder / "take.bvh"
    original = original_path.read_bytes()
    link = folder / "linked.bvh"
    link.symlink_to(original_path.name)
    failed = subprocess.run([exe, "convert", source, link], preexec_fn=cap_file_size,
                            capture_output=True)
    assert failed.returncode > 0 and link.is_symlink() and original_path.read_bytes() == original
    subprocess.run([exe, "convert", source, link], check=True, capture_output=True)
    assert link.is_symlink() and original_path.read_bytes() == original
    original_path.chmod(0o444)
    if not os.access(original_path, os.W_OK):
        result = subprocess.run([exe, "convert", source, original_path], capture_output=True)
        assert result.returncode > 0 and original_path.read_bytes() == original
    original_path.chmod(0o644)
    command = [exe, "convert", source, original_path]
    writers = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               preexec_fn=cap_file_size if i % 2 else None) for i in range(4)]
    for i, writer in enumerate(writers):
        _, err = writer.communicate()
        assert (writer.returncode > 0 if i % 2 else writer.returncode == 0), err
    assert original_path.read_bytes() == original and not list(folder.glob(".libanima-save-*"))

    if gltf == "1" and usd == "1":
        fixtures = pathlib.Path(source).parent / "khronos"
        first, second = fixtures / "CesiumMan.glb", fixtures / "Fox.glb"
        reference = folder / "reference.usda"
        subprocess.run([exe, "convert", second, reference], check=True, capture_output=True)
        png = next(folder.glob("reference_textures*/*.png")).read_bytes()
        assert 512 < len(png) < reference.stat().st_size
        for ext in ["usda", "usdc"]:
            directory = folder / ext
            directory.mkdir()
            stage = directory / ("character." + ext)
            subprocess.run([exe, "convert", first, stage], check=True, capture_output=True)
            def snapshot():
                return {p.relative_to(directory): p.read_bytes() if p.is_file() else None
                        for p in directory.rglob("*")}
            original = snapshot()
            for limit in [512, len(png)]:
                fail = subprocess.run([exe, "convert", second, stage], capture_output=True,
                                      preexec_fn=partial(cap_file_size, limit))
                assert fail.returncode > 0, (ext, limit, fail.stderr)
                assert snapshot() == original, (ext, limit)
                subprocess.run([exe, "validate", stage], check=True, capture_output=True)
            stage.chmod(0o444)
            if not os.access(stage, os.W_OK):
                fail = subprocess.run([exe, "convert", second, stage], capture_output=True)
                assert fail.returncode > 0 and snapshot() == original, (ext, "replacement")
            stage.chmod(0o644)
            for _ in range(2):
                subprocess.run([exe, "convert", second, stage], check=True, capture_output=True)
            subprocess.run([exe, "validate", stage], check=True, capture_output=True)
            images = [p.read_bytes() for p in directory.rglob("*.png")]
            assert len(images) == 2 and png in images, ext
            print(f"{ext}: textured stage and PNGs preserved through image and layer write failures")
