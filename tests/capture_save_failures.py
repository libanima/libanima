# SPDX-License-Identifier: MPL-2.0
"""Force short writes, reopen the prior output, and retry the same destination."""
import binascii
import csv
import json
from functools import partial
import os
from pathlib import Path
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zlib


def cap(size):
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))


def run(*args, ok=True, limit=None, exit_code=None):
    proc = subprocess.run([sys.argv[1], *map(str, args)], capture_output=True,
                          preexec_fn=partial(cap, limit) if limit else None)
    assert proc.returncode == ((0 if ok else 1) if exit_code is None else exit_code), (args, proc.returncode, proc.stderr)


def tree(directory):
    return {p.relative_to(directory): p.read_bytes() if p.is_file() else None
            for p in directory.rglob("*")}


def check_image(path, variant):
    data = path.read_bytes()
    expected = bytes((i * 7 + i // 288 + variant * 19) % 256 for i in range(96 * 80 * 3))
    if path.suffix == ".ppm":
        assert data == b"P6\n96 80\n255\n" + expected
        return
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, pieces, kinds = 8, [], []
    while pos < len(data):
        n, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + n
        content = data[pos + 8:end]
        assert struct.unpack_from(">I", data, end)[0] == binascii.crc32(kind + content)
        if kind == b"IDAT":
            pieces.append(content)
        elif kind == b"IHDR":
            assert struct.unpack(">IIBBBBB", content) == (96, 80, 8, 2, 0, 0, 0)
        kinds.append(kind)
        pos = end + 4
    assert kinds[0] == b"IHDR" and kinds[-1] == b"IEND" and pos == len(data)
    assert zlib.decompress(b"".join(pieces)) == b"".join(
        b"\0" + expected[i:i+288] for i in range(0, len(expected), 288))


with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    for op, suffix, limit in [("map", "csv", 63), ("rigid", "csv", 32),
                               ("image", "png", 32), ("image", "ppm", 32),
                               ("session", "json", 64)]:
        target = base / f"{op}.{suffix}"

        def reopen(v):
            if op == "image":
                check_image(target, v)
            else:
                run("read-" + op, target, v)

        for existing in (False, True):
            if existing:
                run(op, target, 1)
                reopen(1)
            before = tree(base)
            run(op, target, 2, ok=False, limit=limit)
            assert tree(base) == before, (op, suffix, existing)
            if existing:
                reopen(1)
        run(op, target, 2)
        reopen(2)
        print(op, suffix, "short writes, readback, and retry passed")

    for boundary in (1, 2, 3):
        group = base / ("interrupted-" + str(boundary))
        group.mkdir()
        for name in ("first", "last"):
            (group / name).write_bytes(b"old")
        (group / "unrelated").write_bytes(b"keep")
        before = tree(group)
        run("crash-group", group, boundary, exit_code=77)
        assert (group / "first").read_bytes() == b"new"
        run("snapshot-group", group, 0)
        assert tree(group) == before, (boundary, tree(group))
        run("crash-group", group, boundary, exit_code=77)
        run("publish-group", group, 0)
        run("snapshot-group", group, 1)
        assert (group / "new").read_bytes() == b"new"
        assert (group / "unrelated").read_bytes() == b"keep"

    concurrent = base / 'concurrent'
    concurrent.mkdir()
    for name in ('first','last'):
        (concurrent/name).write_bytes(b'old')
    run("publish-snapshot", concurrent, 0)
    published = concurrent.parent / "external-snapshot"
    before_pair = [(published/name).read_bytes() for name in ("first","last")]
    with subprocess.Popen([sys.argv[1], 'pause-group', str(concurrent), '0']) as writer:
        deadline = time.monotonic() + 8
        while not (base/'writer-paused').exists():
            assert time.monotonic() < deadline and writer.poll() is None
            time.sleep(.01)
        with subprocess.Popen([sys.argv[1], 'snapshot-group', str(concurrent), '1']) as reader:
            try:
                reader.wait(timeout=.1)

                raise AssertionError('Reader passed active writer before its group was committed')
            except subprocess.TimeoutExpired:
                (base/'resume-writer').touch()
            assert reader.wait(timeout=8) == 0 and writer.wait(timeout=8) == 0

    assert [(published/name).read_bytes() for name in ("first","last")] == before_pair
    run("publish-snapshot", concurrent, 0, ok=False)

    frames = base / "sequence"
    run("frames", frames, 0, ok=False, limit=32)
    assert not frames.exists()
    run("frames", frames, 0)
    (frames / "unrelated.txt").write_text("keep")
    before = tree(frames)
    run("frames", frames, 1, ok=False, limit=256)
    assert tree(frames) == before
    protected = frames / "timing.csv"
    protected.chmod(0o444)
    if not os.access(protected, os.W_OK):
        run("frames", frames, 1, ok=False)
        assert tree(frames) == before
    protected.chmod(0o644)
    run("frames", frames, 1)
    for i in range(4):
        check_image(frames / f"frame-{i:06d}.png", i+1)
    assert (frames / "unrelated.txt").read_text() == "keep"
    with protected.open() as stream:
        assert [int(row["frame"]) for row in csv.DictReader(stream)] == list(range(4))
    folder = base / "writable-parent"
    folder.mkdir()
    run("new-frames", str(folder / "new") + "/", 0)
    existing = folder / "existing"
    existing.mkdir()
    folder.chmod(0o555)
    try:
        run("new-frames", str(existing) + "/", 0)
        check_image(existing / "frame-000000.png", 0)
    finally:
        folder.chmod(0o755)
    run("cut-write", base / "motion", 0)
    run("cut-read", base / "motion", 0)
    rollback = base / "rollback"
    rollback.mkdir()
    for existing in (False, True):
        if existing:
            (rollback / "first").write_bytes(b"original")
        before = tree(rollback)
        run("rollback", rollback, 0, ok=False)
        assert tree(rollback) == before

    # A failed child can leave bytes despite returning failure. A successful child
    # can race another writer. Neither case permits replacing their destination.
    stub = base / "encoder"
    stub.write_text("#!/bin/sh\nfor arg do out=$arg; done\nprintf partial > \"$out\"\nexit 2\n")
    stub.chmod(0o755)
    movie = base / "capture.mp4"
    run("encode", movie, 0, frames, stub, ok=False)
    assert not movie.exists()
    stub.write_text("#!/bin/sh\nfor arg do out=$arg; done\nprintf rival > \"$RIVAL_FILE\"\nprintf staged > \"$out\"\n")
    os.environ["RIVAL_FILE"] = str(movie)
    run("encode", movie, 0, frames, stub, ok=False)
    assert movie.read_bytes() == b"rival"
    movie.unlink()
    movie.symlink_to(base / "missing")
    run("encode", movie, 0, frames, stub, ok=False)
    assert movie.is_symlink() and not movie.exists()
    movie.unlink()
    ffmpeg = os.environ.get("ANIMA_TEST_FFMPEG") or shutil.which("ffmpeg")
    if ffmpeg:
        run("encode", movie, 0, frames, ffmpeg, ok=False, limit=512)
        assert not movie.exists()
        run("encode", movie, 0, frames, ffmpeg)
        original = movie.read_bytes()
        decoded = subprocess.check_output([ffmpeg, "-v", "error", "-xerror", "-i", movie,
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        size = 96 * 80 * 3
        assert len(decoded) == 4 * size
        refs = [bytes((i * 7 + i // 288 + v * 19) % 256 for i in range(size)) for v in range(1, 5)]
        for n in range(4):
            frame = decoded[n * size:(n + 1) * size]
            errors = [sum((a-b)**2 for a, b in zip(frame, ref)) for ref in refs]
            assert errors.index(min(errors)) == n, (n, errors)
        timing = subprocess.check_output([ffmpeg, "-v", "error", "-i", movie,
                                          "-f", "framemd5", "-"], text=True)
        assert "#tb 0: 1/30" in timing
        run("encode", movie, 0, frames, ffmpeg, ok=False)
        assert movie.read_bytes() == original
        movie.unlink()
        frame = frames / "frame-000001.png"
        good = frame.read_bytes()
        frame.unlink()
        run("encode", movie, 0, frames, ffmpeg, ok=False)
        frame.write_bytes(b"broken")
        run("encode", movie, 0, frames, ffmpeg, ok=False)
        assert not movie.exists()
        frame.write_bytes(good)
        run("encode", movie, 0, frames, ffmpeg)
        print("real MP4 short write, retry, four decoded frames, gap, corruption and no-overwrite passed")
    # Only durable ownership records for the saved session may survive the retry.
    for item in base.rglob(".libanima-*"):
        assert item.name == ".libanima-session.json" and item.is_file(), item
        owner = json.loads(item.read_text())
        assert owner["format"] == "libanima.session_assets" and owner["owner"] == "session.json"
        assert set(owner["files"]) == {p.name for p in item.parent.iterdir() if p != item}


    if "--render" in sys.argv[2:]:
        assert ffmpeg
        image = base / "screen.ppm"
        run("capture", image, 0)
        pixels = image.read_bytes()
        assert pixels.startswith(b"P6\n640 360\n255\n") and len(set(pixels[-640*360*3:])) > 25
        run("capture", image, 1, ok=False, limit=128)
        assert image.read_bytes() == pixels
        run("capture", image, 1)
        directory = base / "viewer-frames"
        directory.mkdir()
        run("capture-sequence", directory, 0, ok=False, limit=128)
        assert list(directory.iterdir()) == []
        run("capture-sequence", directory, 0)
        run("reuse", base / "same-viewer", 0)
        with (directory / "timing.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(x["frame"]) for x in rows] == list(range(4))
        assert all(abs(float(x["motion_time"]) - i/30) < 1e-10 for i,x in enumerate(rows))
        movie = base / "viewer.mp4"
        stub.write_text("#!/bin/sh\nfor arg do out=$arg; done\nprintf partial > \"$out\"\nexit 2\n")
        run("capture-video", movie, 0, stub, ok=False)
        retained, = base.glob("viewer-frames-*/timing.csv")
        assert len(list(retained.parent.glob("frame-*.png"))) == 4 and not movie.exists()
        run("encode", movie, 0, retained.parent, ffmpeg)
        retry = base / "retry.mp4"
        run("capture-video", retry, 0, ffmpeg)
        for rendered in (movie, retry):
            decoded = subprocess.check_output([ffmpeg, "-v", "error", "-xerror", "-i", rendered,
                                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            assert len(decoded) == 4 * 640 * 360 * 3
        print("public OpenGL screenshot, timed sequence, recoverable video, and decoded retry passed")
