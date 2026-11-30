# SPDX-License-Identifier: MPL-2.0
"""Reopen authored assets and compare the content outside the edited operation."""
import base64
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

import native_io_roundtrip as cli


def process(source, dest, operations, **options):
    cli.run("process", source, dest, cli.config("process.json", dict(options, operations=operations)))


def parallel_cli(*commands):
    jobs=[subprocess.Popen([str(cli.exe),*map(str,c)],stdout=subprocess.PIPE,stderr=subprocess.PIPE) for c in commands]
    for p in jobs:
        out,err=p.communicate(timeout=60)
        assert p.returncode==0,(out,err)
        cli.calls+=1


def concurrent_retiming(suffix):
    source=Path("concurrent-clock"+suffix)
    cli.run("convert","source.anima",source)
    def duration():
        info=cli.run("validate",source)
        fields=dict(t.split("=",1) for t in info.strip().split() if "=" in t)
        return float(fields["end"])-float(fields["start"])
    original=duration()
    options=cli.config("concurrent-speed.json",dict(operations=[dict(operation="retime",speed=2)]))
    calls=[("process",source,source,options)]*2
    parallel_cli(*calls)
    assert original>0 and abs(duration()-original/4)<1e-5,(suffix,original,duration())


def native_track(source):
    cli.run("convert", source, "readback.anima")
    return cli.meta("readback.anima")["contacts"]


def annotated_input():
    cli.run("convert", cli.root / "assets/reach.bvh", "source.anima")
    rig = cli.meta("source.anima")["skeleton"]
    track = dict(format="libanima.contacts", version=1, skeleton=rig, start=.5, end=1.5,
                 detection=None, detection_valid=True,
                 contacts=[dict(joint=1, begin=.75, end=1.25, position=[0, 1, 0], orientation_xyzw=None)])
    attach = cli.config("read.json", {"annotations": "contact.json"})
    cli.config("contact.json", track)
    cli.run("convert", "source.anima", "marked.anima", attach)
    return track


def check_track(track, start=.5, end=1.5, begin=.75, stop=1.25):
    cli.same_items([track["start"], track["end"]], [start, end])
    assert track["detection_valid"] and len(track["contacts"]) == 1, track
    record = track["contacts"][0]
    cli.same_items([record["begin"], record["end"]], [begin, stop])
    assert track["skeleton"]["joints"][record["joint"]]["name"] == cli.meta("source.anima")["skeleton"]["joints"][1]["name"]
    assert record["position"] == [0, 1, 0] and record["orientation_xyzw"] is None


def contacts_and_ownership(track):
    formats = ["anima", "bvh"]
    if cli.gltf:
        formats.extend(["gltf", "glb"])
    if cli.fbx:
        formats.append("fbx")
    if cli.usd:
        formats.extend(["usda", "usdc", "usd", "usdz"])
    for extension in formats:
        dest = "contact." + extension
        cli.run("convert", "marked.anima", dest)
        check_track(native_track(dest))
    if cli.fbx:
        # A third-party edit invalidates the native FBX ownership proof, even when it still loads.
        fbx = Path("contact.fbx")
        data = fbx.read_bytes()
        # Preserve the animated records while changing the saved bytes.
        fbx.write_bytes(data + bytes(1))
        original = cli.digest(fbx)
        cli.run("validate", fbx)
        ops = cli.config("retime-fbx.json", {"operations":[{"operation":"retime","speed":2}]})
        cli.run("process", fbx, fbx, ops, ok=False)
        assert cli.digest(fbx) == original
        cli.run("process", fbx, "edited-copy.fbx", ops)
        check_track(native_track("edited-copy.fbx"), .25, .75, .375, .625)
    primary, side = Path("contact.bvh"), Path("contact.bvh.anima")
    before = [cli.digest(primary), cli.digest(side)]
    for action in [("process", side, side, cli.config("ops.json", {"operations": [{"operation":"retime", "speed":2}]})),
                   ("convert", "source.anima", side),
                   ("workflow", cli.recipe(None, {}, side.name), ".")]:
        cli.run(*action, ok=False)
        assert [cli.digest(primary), cli.digest(side)] == before
    cli.run("validate", primary)
    # An existing archive that belongs to another BVH must also survive replacement.
    primary.write_bytes(primary.read_bytes() + b" ")
    before = [cli.digest(primary), cli.digest(side)]
    cli.run("convert", "marked.anima", primary, ok=False)
    assert [cli.digest(primary), cli.digest(side)] == before
    options = cli.config("plain.json", {"write_bvh_companion": False})
    plain = subprocess.run([cli.exe, "convert", "marked.anima", "plain.bvh", options], capture_output=True, text=True)
    assert plain.returncode == 0 and "contact" in plain.stderr and not Path("plain.bvh.anima").exists()
    destination = Path("report-dir")
    destination.mkdir()
    report = cli.config(destination / "workflow-run.json", {"author_note": "retain this"})
    before = cli.digest(report)
    cli.run("workflow", cli.recipe(None, {}, "out.anima"), destination, ok=False)
    assert cli.digest(report) == before and not (destination / "out.anima").exists()
    tail = dict(track, start=0., end=2., contacts=[dict(track["contacts"][0], begin=1.8, end=2.)])
    cli.config("contact.json", tail)
    cli.run("convert", "source.anima", "tail.anima", "read.json")
    process("tail.anima", "sampled.anima", [{"operation": "resample", "fps": 1.25}])
    cli.run("workflow", cli.recipe("resample", {"fps": 1.25}, "out.anima", "tail.anima"), "resample")
    for path in ["sampled.anima", "resample/out.anima"]:
        saved = cli.meta(path)
        check_track(saved["contacts"], 0., 2., 1.8, 2.)
        assert saved["authored_clip"]["end"] == 2.
        clock = dict(v.split("=", 1) for v in cli.run("validate", path).split() if "=" in v)
        assert int(clock["frames"]) == 3 and float(clock["end"]) == 1.6
    cli.config("contact.json", track)


def read_scene(path):
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20+n]), data[20+n:]


def write_scene(path, doc, tail):
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    header = struct.pack("<4sIII4s", b"glTF", 2, 20+len(body)+len(tail), len(body), b"JSON")
    Path(path).write_bytes(header + body + tail)


def scene_edits():
    fox = cli.root / "assets/khronos/Fox.glb"
    doc, binary = read_scene(fox)
    doc["asset"].setdefault("extras", {})["shot"] = "exterior"
    doc["cameras"] = [dict(name="Director", type="perspective", perspective=dict(yfov=.7, znear=.1))]
    doc["scenes"].append(dict(name="Director view", nodes=[len(doc["nodes"])]))
    doc["nodes"].append(dict(name="DirectorCamera", camera=0))
    doc["animations"][1]["channels"][0]["extras"] = {"author": "walk annotation"}
    write_scene("director.glb", doc, binary)
    original = cli.digest("director.glb")
    process("director.glb", "director.glb", [], clip=1)
    assert cli.digest("director.glb") == original
    process("director.glb", "director.glb", [{"operation":"retime", "speed":1.2}], clip=1)
    result, after_bin = read_scene("director.glb")
    assert binary == after_bin
    for k in doc.keys() - {"buffers", "bufferViews", "accessors", "animations"}:
        assert doc[k] == result[k], k
    for k in ["buffers", "bufferViews", "accessors"]:
        assert doc[k] == result[k][:len(doc[k])], k
    assert [a["name"] for a in result["animations"]] == ["Survey", "Walk", "Run"]
    assert result["animations"][0] == doc["animations"][0] and result["animations"][2] == doc["animations"][2]
    assert any(c.get("extras") == {"author":"walk annotation"} for c in result["animations"][1]["channels"])
    cli.run("validate", "director.glb")
    # An arbitrary extension on a glTF resource must not make it eligible as a report destination.
    cli.run("convert", "source.anima", "reference.gltf")
    path = Path("reference-buffer.csv")
    doc = json.loads(Path("reference.gltf").read_text())
    path.write_bytes(base64.b64decode(doc["buffers"][0]["uri"].split(",")[1]))
    doc["buffers"][0]["uri"] = path.name
    cli.config("reference.gltf", doc)
    before = cli.digest(path)
    cli.run("validate", "reference.gltf")
    cli.run("evaluate", "source.anima", path, cli.config("eval.json", {"reference": "reference.gltf"}), ok=False)
    assert cli.digest(path) == before
    cli.run("validate", "reference.gltf")


def interchange_side_files():
    assets = cli.root / "assets/interchange"
    dest = Path("paired-files")
    dest.mkdir()
    primary, side = dest / "clip.AmC", dest / "clip.asf"
    primary.write_bytes(b"original motion file")
    side.write_bytes(b"independently authored skeleton")
    first = [cli.digest(p) for p in (primary, side)]
    cli.run("convert", assets / "arm.amc", primary, ok=False)
    assert first == [cli.digest(p) for p in (primary, side)]
    side.write_bytes((assets / "arm.asf").read_bytes())
    cli.run("convert", assets / "arm.amc", primary)
    cli.run("validate", primary)
    if cli.obj:
        material = dest / "shot.mtl"
        texture = dest / "shot-color-0.png"
        original = [b"artist material", b"artist texture"]
        for path, data in zip([material, texture], original):
            path.write_bytes(data)
        obj = dest / "shot.obj"
        for _ in range(2):
            cli.run("snapshot", assets / "prop.obj", obj)
            assert [material.read_bytes(), texture.read_bytes()] == original
            assert "meshes=1" in cli.run("validate", obj)
            mtl = dest / obj.read_text().splitlines()[0].split()[1]
            png = dest / next(s.split()[1] for s in mtl.read_text().splitlines() if s.startswith("map_Kd "))
            assert mtl != material and png != texture and png.read_bytes().startswith(b"\x89PNG")
        assert len(list(dest.glob("shot*.mtl"))) == len(list(dest.glob("shot*.png"))) == 2

def repeated_scene_saves():
    original, binary = read_scene(cli.root / "assets/khronos/Fox.glb")
    for ext in ["GLB", "gLtF"]:
        scene = json.loads(json.dumps(original))
        dest = Path("storage." + ext)
        if ext == "GLB":
            load = lambda: read_scene(dest)[0]
            write = lambda j: write_scene(dest, j, binary)
        else:
            buf = scene["buffers"][0]
            buf["uri"] = "data:application/octet-stream;base64," + base64.b64encode(binary[8:8+buf["byteLength"]]).decode()
            load = lambda: json.loads(dest.read_text())
            write = lambda j: cli.config(dest, j)
        write(scene)
        def extent(j, take):
            return max(j["accessors"][s["input"]]["max"][0] for s in j["animations"][take]["samplers"])
        for step, take in enumerate([1, 2, 1, 2, 1, 2]):
            before = load()
            auth_time = extent(before, take)
            process(dest, dest, [{"operation":"retime","speed":1.1}], clip=take)
            after = load()
            assert abs(extent(after, take) - auth_time / 1.1) < 1e-5
            for k in ("buffers", "bufferViews", "accessors"):
                assert after[k][:len(scene[k])] == scene[k]
                if step >= 2:
                    assert len(after[k]) == len(before[k]), (ext, step, k)
            for i in set(range(3)) - {take}:
                assert before["animations"][i] == after["animations"][i]
        if ext == "GLB":
            assert read_scene(dest)[1] == binary
        # An external scene now refers to the private animation arrays. Keep its bytes and timing.
        foreign = load()
        foreign["animations"].append(dict(foreign["animations"][1], name="Externally shared"))
        write(foreign)
        process(dest, dest, [{"operation":"retime","speed":2}], clip=1)
        edited = load()
        for k in ("buffers", "bufferViews", "accessors"):
            assert edited[k][:len(foreign[k])] == foreign[k]
        assert extent(edited, 3) == extent(foreign, 3)
        cli.run("validate", dest)


def partial_observations():
    cfg = cli.config("coverage-features.json", {"joints":[1], "positions":False, "velocities":False,
                                                "root_features":False, "contacts":True})
    process("marked.anima", "repeated.anima", [{"operation":"repeat","count":2}])
    period = 121 / 60
    expected = [[.5, 1.5], [.5+period, 1.5+period]]
    formats = ["anima", "bvh"] + (["GLB"] if cli.gltf else []) + (["FBX"] if cli.fbx else []) + (["USDA"] if cli.usd else [])
    for ext in formats:
        path = "saved-repeat." + ext
        cli.run("convert", "repeated.anima", path)
        windows = native_track(path)["observation_windows"]
        assert len(windows) == len(expected)
        for actual, want in zip(windows, expected):
            cli.same_items(actual, want)
        cli.run("features", path, "coverage.csv", cfg)
        with open("coverage.csv") as f:
            rows = list(csv.DictReader(f))
        for index, value in [(0,-1), (35,0), (60,1), (120,-1), (156,0), (181,1), (240,-1)]:
            assert float(rows[index]["feature_0"]) == value, (ext, index, rows[index])
    for ext in ["anima", "animmap"]:
        path = "packed-coverage." + ext
        cli.run("compress", "repeated.anima", path)
        assert native_track(path)["observation_windows"] == cli.meta("repeated.anima")["contacts"]["observation_windows"]
    process("repeated.anima", "gap.anima", [{"operation":"crop","first":115,"last":125}])
    assert cli.meta("gap.anima").get("contacts") is None
    process("repeated.anima", "reversed.anima", [{"operation":"reverse"},{"operation":"retime","speed":2}])
    last = 241/60
    ranges = cli.meta("reversed.anima")["contacts"]["observation_windows"]
    assert len(ranges) == len(expected)
    for actual, (lo, hi) in zip(ranges, reversed(expected)):
        cli.same_items(actual, [(last-hi)/2, (last-lo)/2])
    Path("coverage-map.csv").write_text("libanima_time_map_v1,output_seconds,source_seconds\n0,0\n1,0.25\n")
    process("marked.anima", "unobserved.anima", [{"operation":"warp","mapping":"coverage-map.csv"}])
    assert cli.meta("unobserved.anima").get("contacts") is None
    process("source.anima", "detected.anima", [{"operation":"contacts","joints":[0]}])
    cli.run("features", "detected.anima", "unseen-joint.csv", cfg)
    with open("unseen-joint.csv") as f:
        assert all(float(row["feature_0"]) == -1 for row in csv.DictReader(f))
    assert cli.meta("detected.anima")["contacts"]["observed_joints"] == [0]
    historical = cli.meta("detected.anima")["contacts"]
    del historical["observed_joints"]
    cli.config("historical-contacts.json", historical)
    cli.run("convert", "source.anima", "historical.anima", cli.config("attach-historical.json", {"annotations":"historical-contacts.json"}))
    assert cli.meta("historical.anima")["contacts"]["observed_joints"] == sorted({v["joint"] for v in historical["contacts"]})
    if cli.gltf:
        cli.run("convert", "detected.anima", "detected.GLB")
        assert native_track("detected.GLB")["observed_joints"] == [0]

def keyed_edits():
    values = [0., 1., 1.01]
    vectors = [0., 0., 0., 0., 0., 0., .1, 0., 0.]
    raw = struct.pack("<12f", *(values+vectors))
    data = dict(asset={"version":"2.0"}, scenes=[{"nodes":[0]}], scene=0, nodes=[{"name":"Root"}],
                buffers=[{"byteLength":len(raw), "uri":"data:application/octet-stream;base64,"+base64.b64encode(raw).decode()}],
                bufferViews=[dict(buffer=0, byteOffset=0, byteLength=12), dict(buffer=0, byteOffset=12, byteLength=36)],
                accessors=[dict(bufferView=0, componentType=5126, type="SCALAR", count=3, min=[0], max=[1.01]),
                           dict(bufferView=1, componentType=5126, type="VEC3", count=3)],
                animations=[dict(name="reach", samplers=[dict(input=0, output=1, interpolation="LINEAR")],
                                 channels=[dict(sampler=0, target=dict(node=0, path="translation"))])])
    cli.config("source.gltf", data)
    for op, speed in [([], 1), ([{"operation":"retime", "speed":2}], 2)]:
        process("source.gltf", "edited.gltf", op)
        wf = cli.recipe("retime" if op else None, {"speed":speed}, "out.gltf", "source.gltf")
        cli.run("workflow", wf, "keyframes")
        for path in ["edited.gltf", "keyframes/out.gltf"]:
            j = json.loads(Path(path).read_text())
            take = j["animations"][0]
            assert len(take["channels"]) == 1
            sampler = take["samplers"][take["channels"][0]["sampler"]]
            for field, expected in [("input", [t / speed for t in values]), ("output", vectors)]:
                accessor = j["accessors"][sampler[field]]
                view = j["bufferViews"][accessor["bufferView"]]
                buf = base64.b64decode(j["buffers"][view["buffer"]]["uri"].split(",")[1])
                at = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
                assert accessor["count"] == 3
                cli.same_items(struct.unpack_from("<"+"f"*len(expected), buf, at), expected, 1e-6)

    # A one-centimetre excursion lies wholly between 60 Hz samples.
    times=[0.,.101,.108,.115,.5]
    x=[0.,0.,.01,0.,0.]
    encoded=struct.pack("<20f",*(times+[z for v in x for z in (v,0.,0.)]))
    data["buffers"][0]=dict(byteLength=len(encoded),uri="data:application/octet-stream;base64,"+base64.b64encode(encoded).decode())
    data["bufferViews"]=[dict(buffer=0,byteOffset=0,byteLength=20),dict(buffer=0,byteOffset=20,byteLength=60)]
    for a in data["accessors"]: a["count"]=5
    data["accessors"][0]["max"]=[.5]
    cli.config("pulse.gltf",data)
    Path("pulse-map.csv").write_text("libanima_time_map_v1,output_seconds,source_seconds\n0,0\n.25,.108\n1,.5\n")
    cases=[("crop",dict(first=3,last=24),.108),("reverse",{},.392),("resample",dict(fps=30),.108),
           ("repeat",dict(count=2),.108+31/60),("retime",dict(speed=2),.054)]
    def check_peak(path,expected,height=.01):
        doc=json.loads(Path(path).read_text())
        take=doc["animations"][0]
        ch=next(c for c in take["channels"] if c["target"]["path"]=="translation")
        samp=take["samplers"][ch["sampler"]]
        def unpack(field,n):
            a=doc["accessors"][samp[field]]; v=doc["bufferViews"][a["bufferView"]]
            buf=base64.b64decode(doc["buffers"][v["buffer"]]["uri"].split(",")[1])
            return struct.unpack_from("<"+"f"*(a["count"]*n),buf,v.get("byteOffset",0)+a.get("byteOffset",0))
        offset=take.get("extras",{}).get("libanima",{}).get("time_offset",0)
        keys=list(zip(unpack("input",1),unpack("output",3)[::3]))
        assert any(abs(t+offset-expected)<2e-6 and abs(y-height)<1e-7 for t,y in keys),(path,offset,keys,expected)
    for name,params,t in cases:
        process("pulse.gltf","pulse-edited.gltf",[dict(operation=name,**params)])
        check_peak("pulse-edited.gltf",t)
        wf=cli.recipe(name,params,"out.gltf","pulse.gltf")
        cli.run("workflow",wf,"pulse-workflow")
        check_peak("pulse-workflow/out.gltf",t)
    from math import exp
    for operation,settings,amplitude in [("smooth",{"radius":0},.01),
                                        ("smooth",{"radius":1},.01/(1+2*exp(-.5))),
                                        ("loop",{"frames":5},.01)]:
        process("pulse.gltf","subframe.gltf",[dict(operation=operation,**settings)])
        check_peak("subframe.gltf",.108,amplitude)
        cli.run("workflow",cli.recipe(operation,settings,"out.gltf","pulse.gltf"),"pulse-filter")
        check_peak("pulse-filter/out.gltf",.108,amplitude)
    process("pulse.gltf","pulse-edited.gltf",[dict(operation="reverse"),dict(operation="retime",speed=2)])
    check_peak("pulse-edited.gltf",.196)
    # Exercise both paths that publish multiple files and then reopen the result.
    cli.run("convert","pulse.gltf","pulse.bvh",cli.config("exchange.json",{"write_bvh_companion":True}))
    process("pulse.bvh","paired-reverse.gltf",[dict(operation="reverse")])
    check_peak("paired-reverse.gltf",.392)
    e=dict(id="pulse",partition="",motion=str(Path("pulse.gltf").resolve()),skeleton="",annotations="",asset="",metadata={})
    manifest=cli.config("pulse-dataset.json",dict(format="libanima.dataset",version=1,name="pulse",entries=[e]))
    cli.run("batch",manifest,"keyed-batch",cli.config("batch-options.json",{"operations":[dict(operation="reverse")]}))
    cli.run("convert","keyed-batch/motion-0.anima","batched.gltf")
    check_peak("batched.gltf",.392)
    cli.run("convert","pulse.gltf","keyed-native.anima")
    process("keyed-native.anima","pulse-edited.gltf",[dict(operation="reverse")])
    check_peak("pulse-edited.gltf",.392)
    process("pulse.gltf","pulse-edited.gltf",[dict(operation="warp",mapping="pulse-map.csv")])
    check_peak("pulse-edited.gltf",.25)
    cli.run("workflow",cli.recipe("time_warp",{"map":"pulse-map.csv"},"out.gltf","pulse.gltf"),"pulse-workflow")
    check_peak("pulse-workflow/out.gltf",.25)

def authored_contact_clock():
    cli.run("convert","marked.anima","contact-clock.gltf")
    doc=json.loads(Path("contact-clock.gltf").read_text())
    take=doc["animations"][0]["extras"]["libanima"]
    take["end"]=2.01
    begin,end=2.003,2.008
    track=take["contacts"]
    track["start"],track["end"]=begin,end
    track["contacts"][0].update(begin=begin,end=end)
    take["events"]=[dict(name="stance",begin=begin,end=end)]
    cli.config("contact-clock.gltf",doc)
    source="contact-clock.gltf"
    def check_saved(dest,expected):
        data=cli.meta(dest)
        events=data.get("authored_clip",data)["events"]
        track=data["contacts"]
        assert len(events)==len(track["contacts"])==len(expected)
        for event,c,(a,b) in zip(events,track["contacts"],expected):
            cli.same_items([event["begin"],event["end"],c["begin"],c["end"]],[a,b,a,b],1e-10)
            assert c["position"]==[0,1,0] and event["name"]=="stance"
    period=121/60
    tail=[(begin,end)]
    repeated=tail+[(begin+period,end+period)]
    mapping="tail-clock-map.csv"
    Path(mapping).write_text("libanima_time_map_v1,output_seconds,source_seconds\n1,0\n3.01,2.01\n")
    for ops,expected in [
        ([dict(operation="resample",fps=30)],tail),
        ([dict(operation="crop",first=0,last=121)],tail),
        ([dict(operation="reverse")]*2,tail),
        ([dict(operation="retime",speed=2)],[(begin/2,end/2)]),
        ([dict(operation="repeat",count=2)],repeated),
        ([dict(operation="warp",mapping=mapping,fps=30)],[(begin+1,end+1)])]:
        process(source,"tail-result.anima",ops)
        check_saved("tail-result.anima",expected)
    cli.run("workflow",cli.recipe("repeat",dict(count=2),"out.anima",source),"tail-workflow")
    check_saved("tail-workflow/out.anima",repeated)
    entry=dict(id="foot",partition="",motion=str(Path(source).resolve()),skeleton="",annotations="",asset="",metadata={})
    manifest=cli.config("tail-dataset.json",dict(format="libanima.dataset",version=1,name="tail",entries=[entry]))
    cli.run("batch",manifest,"tail-batch",cli.config("tail-stages.json",dict(operations=[dict(operation="retime",speed=2)])))
    check_saved("tail-batch/motion-0.anima",[(begin/2,end/2)])
    process(source,"tail-pair.bvh",[dict(operation="resample",fps=30)],write_bvh_companion=True)
    cli.run("convert","tail-pair.bvh","tail-reopened.anima")
    check_saved("tail-reopened.anima",tail)


def foreign_fbx_curves():
    from shared_fbx_fixture import shared_scene
    for encoding,version in [("ascii",7400),("binary",7400),("binary",7700)]:
        file=Path(f"two-takes-{encoding}-{version}.fbx")
        file.write_bytes(shared_scene(encoding,version))
        before=json.loads(cli.run("fbx-curves",file,0))
        other=json.loads(cli.run("fbx-curves",file,1))
        assert len(before)==2 and before==other
        process(file,file,[dict(operation="retime",speed=2)])
        after=json.loads(cli.run("fbx-curves",file,0))
        assert json.loads(cli.run("fbx-curves",file,1))==other
        for original,row in zip(before,after):
            assert original["id"]!=row["id"] and original["values"]==row["values"]
            cli.same_items(row["times"],[0,.25,.5],1e-8)
        assert b"retain-this-property" in file.read_bytes()

        file.write_bytes(shared_scene(encoding,version))
        changed=[v+.375 for v in before[0]["values"]]
        edits=[{"id":before[0]["id"],"values":changed}]
        cli.run("fbx-edit",file,cli.config("values.json",{"take":1,"curves":edits}))
        assert json.loads(cli.run("fbx-curves",file,0))==before
        target,untouched=json.loads(cli.run("fbx-curves",file,1))
        assert untouched==before[1]
        assert target["id"]!=before[0]["id"] and target["times"]==before[0]["times"]
        cli.same_items(target["values"],changed)
        unchanged=cli.digest(file)
        cli.run("fbx-edit",file,cli.config("values.json",{"take":1,"curves":edits}),ok=False)
        assert cli.digest(file)==unchanged
        file.write_bytes(shared_scene(encoding,version))
        cli.run("fbx-edit",file,cli.config("values.json",{"all_takes":True,"curves":edits}))
        for take in (0,1):
            row,untouched=json.loads(cli.run("fbx-curves",file,take))
            assert untouched==before[1]
            assert row["id"]==before[0]["id"]
            cli.same_items(row["values"],changed)

        # Distinct edits from two processes must both survive publication.
        file.write_bytes(shared_scene(encoding,version))
        requests=[];expected=[]
        for k,row in enumerate(before):
            values=[float(k+3),float(k+4),float(k+5)]
            opts=cli.config("parallel-values-"+str(k)+".json",{"curves":[{"id":row["id"],"values":values}]})
            expected.append(values)
            requests.append(("fbx-edit",file,opts))
        parallel_cli(*requests)
        actual=json.loads(cli.run("fbx-curves",file,0))
        assert [r["values"] for r in actual]==expected
        assert json.loads(cli.run("fbx-curves",file,1))==before

    fixtures=cli.root/".deps/ufbx/data"
    for encoding in ("ascii","binary"):
        source=fixtures/("maya_anim_interpolation_7700_"+encoding+".fbx")
        if not source.exists():
            continue
        dest=Path("authored-"+encoding+".fbx");dest.write_bytes(source.read_bytes())
        def read():
            return json.loads(cli.run("fbx-curves",dest))
        rows=read()
        edit=next(r for r in rows if len(r["values"])>2)
        altered=list(edit["values"]);altered[1]+=.25
        previous=cli.digest(dest)
        cli.run("fbx-edit",dest,cli.config("source-edit.json",{"curves":[{"id":edit["id"],"values":[1]}]}),ok=False)
        assert cli.digest(dest)==previous
        cli.run("fbx-edit",dest,cli.config("source-edit.json",{"curves":[{"id":edit["id"],"values":altered}]}))
        edited=read()
        for x,y in zip(rows,edited):
            assert x["id"]==y["id"] and x["times"]==y["times"]
            cli.same_items(y["values"],altered if x["id"]==edit["id"] else x["values"])
        process(dest,dest,[dict(operation="retime",speed=2)])
        retimed=read()
        if encoding=="binary":
            assert (len(dest.read_bytes())-140)%16==(len(source.read_bytes())-140)%16
        origin=min(t for r in edited for t in r["times"])
        for x,y in zip(edited,retimed):
            cli.same_items(x["values"],y["values"])
            cli.same_items([origin+(t-origin)/2 for t in x["times"]],y["times"],1e-8)

        # Two artist takes may deliberately reuse one animation layer. Independently
        # construct this fixture and verify the untouched take after editing its sibling.
        import copy, importlib.util, re, sys
        shared=Path("shared-"+encoding+".fbx")
        if encoding=="ascii":
            text=source.read_text()
            stack=re.search(r'(?ms)^\s*(AnimationStack: (\d+),[^\n]+\{.*?^\t})',text)
            layer=re.search(r'AnimationLayer: (\d+),',text).group(1)
            clone=stack.group(1).replace(stack.group(2),"987654321",1).replace("Take 001","Second take",1)
            text=text[:stack.end()]+"\n\t"+clone+text[stack.end():]
            text=text.replace("Connections:  {", "Connections:  {\n\tC: \"OO\","+layer+",987654321",1) if "Connections:  {" in text else re.sub(r'Connections:\s*\{',lambda m:m.group(0)+'\n\tC: "OO",'+layer+',987654321',text,count=1)
            shared.write_text(text)
        else:
            module=fixtures.parent/"misc/transmute_fbx.py"
            spec=importlib.util.spec_from_file_location("fbx_test_fixture_reader",module)
            mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
            with source.open("rb") as f: doc=mod.parse_fbx(f)
            nodes={x.name:x for x in doc.root.children}
            objects=nodes[b"Objects"].children
            stack=copy.deepcopy(next(x for x in objects if x.name==b"AnimationStack"))
            stack.values[0].value=987654321
            stack.values[1].value=stack.values[1].value.replace(b"Take 001",b"Second take")
            objects.append(stack)
            layer=next(x.values[0].value for x in objects if x.name==b"AnimationLayer")
            connections=nodes[b"Connections"].children
            connection=copy.deepcopy(next(x for x in connections if x.values[1].value==layer and x.values[0].value==b"OO"))
            connection.values[2].value=987654321;connections.append(connection)
            with shared.open("wb") as f:
                mod.binary_dump_root(f,doc.root,mod.BinaryFormat(doc.version,False),doc.footer)
        def take_curves(index):
            return json.loads(cli.run("fbx-curves",shared,index))
        left,right=take_curves(0),take_curves(1)
        assert left==right and left

        scoped=Path("selected-values-"+encoding+".fbx")
        scoped.write_bytes(shared.read_bytes())
        selected=next(x for x in left if len(x["values"])>2)
        values=list(selected["values"]);values[1]+=.75
        cli.run("fbx-edit",scoped,cli.config("scoped-values.json",{"curves":[{"id":selected["id"],"values":values}]}))
        assert json.loads(cli.run("fbx-curves",scoped,1))==right
        scoped_curves=json.loads(cli.run("fbx-curves",scoped,0))
        def binding(row):return (row["node"],row["property"],row["component"])
        by_binding={binding(x):x for x in scoped_curves}
        for old in left:
            updated=by_binding[binding(old)]
            if old["id"]==selected["id"]:
                assert updated["id"]!=old["id"] and updated["times"]==old["times"]
                cli.same_items(updated["values"],values)
            else:
                assert updated==old
        process(shared,shared,[dict(operation="retime",speed=2)])
        assert take_curves(1)==right
        for x,y in zip(left,take_curves(0)):
            assert x["id"]!=y["id"] and x["values"]==y["values"]
            cli.same_items([origin+(t-origin)/2 for t in x["times"]], y["times"],1e-8)


def usd_edits():
    cli.run("convert", "marked.anima", "camera.usda")
    marker = 'def Camera "ShotCamera"'
    with open("camera.usda", "a") as f:
        f.write("\n" + marker + "\n{\n    float focalLength = 42\n}\n")
    before = cli.digest("camera.usda")
    process("camera.usda", "camera.usda", [])
    assert cli.digest("camera.usda") == before
    process("camera.usda", "camera.usda", [{"operation":"retime", "speed":2}])
    assert marker in Path("camera.usda").read_text() and "focalLength = 42" in Path("camera.usda").read_text()
    check_track(native_track("camera.usda"), .25, .75, .375, .625)
    for form in ("local","layered"):
        dest=Path(form+".usda")
        if form=="local": dest.write_bytes(Path("camera.usda").read_bytes())
        else: dest.write_text('#usda 1.0\n( subLayers = [@camera.usda@] )\n')
        original=cli.digest("camera.usda")
        process(dest,dest,[dict(operation="reverse")])
        check_track(native_track(dest),.25,.75,.375,.625)
        if form=="local": assert marker in dest.read_text()
        else:
            assert "@camera.usda@" in dest.read_text() and original==cli.digest("camera.usda")
        process(dest,dest,[dict(operation="smooth",radius=2)])
        assert "frames=" in cli.run("validate",dest)
    # Retiming/editing a package must leave the other members byte-for-byte intact.
    import struct, zipfile
    package=Path("selected.usdz")
    with zipfile.ZipFile(package,"w",compression=zipfile.ZIP_STORED) as z:
        for name,data in [("root.usda",Path("camera.usda").read_bytes()),("assets/readme.txt",b"retain this member")]:
            member=zipfile.ZipInfo(name)
            padding=(-(z.fp.tell()+30+len(name)+4))%64
            member.extra=struct.pack("<HH",0x1986,padding)+bytes(padding)
            z.writestr(member,data)
    for op in [dict(operation="reverse"),dict(operation="retime",speed=2)]:
        process(package,package,[op])
        with zipfile.ZipFile(package) as z:
            assert z.namelist()==["root.usda","assets/readme.txt"]
            assert z.read("assets/readme.txt")==b"retain this member"
            assert marker.encode() in z.read("root.usda")
        assert "frames=" in cli.run("validate",package)
    check_track(native_track(package),.125,.375,.1875,.3125)
    if cli.gltf:
        tex_source = str(cli.root / "assets/khronos/Fox.glb")
        wf = cli.recipe(None, {}, "shared.usda", tex_source)
        doc = json.loads(wf.read_text())
        doc["exports"].append(dict(node="load", path="shared.usdc"))
        cli.run("workflow", cli.config(wf, doc), "shared-usd")
        for ext in ["usda","usdc"]:
            assert "meshes=1" in cli.run("validate", Path("shared-usd")/("shared."+ext))
        assert len(list(Path("shared-usd").glob("shared_textures_*"))) == 1
        # A later validation failure discards the staged layer and its newly created texture directory.
        rejected = Path("rejected-textures")
        rejected.mkdir()
        report = cli.config(rejected/"workflow-run.json", {"note":"keep"})
        before = cli.digest(report)
        cli.run("workflow", wf, rejected, ok=False)
        assert cli.digest(report) == before and list(rejected.iterdir()) == [report]
    for ext in ["usd", "usda", "usdc"]:
        source = str(cli.root / "assets/khronos/Fox.glb") if cli.gltf else "marked.anima"
        out = "export." + ext
        directory = Path("recipe-" + ext)
        cli.run("workflow", cli.recipe(None, {}, out, source), directory)
        validated = cli.run("validate", directory/out)
        if cli.gltf:
            assert "meshes=1" in validated
            assert list(directory.rglob("*.png")) or list(directory.rglob("*.jpg"))


def feature_outputs():
    process("marked.anima", "fast.anima", [{"operation": "retime", "speed": 2}])
    cfg = dict(joints=[1], positions=False, velocities=False, root_features=False, contacts=True, fit_rows=[20, 60, 100])
    for contacts in [True, False]:
        options = dict(cfg, contacts=contacts, positions=not contacts)
        cli.run("features", "fast.anima", "retimed-features.anima", cli.config("options.json", options))
    for ext in ["anima", "csv"]:
        cli.run("features", "marked.anima", "direct."+ext, cli.config("options.json", cfg))
    recipe = cli.recipe("features", cfg, "out.csv")
    doc = json.loads(recipe.read_text())
    doc["exports"].append(dict(node="edit", path="out.anima"))
    cli.run("workflow", cli.config(recipe, doc), "features")
    assert cli.meta("direct.anima") == cli.meta("features/out.anima")
    assert json.loads(Path("direct.csv.json").read_text()) == json.loads(Path("features/out.csv.json").read_text())
    with zipfile.ZipFile("direct.anima") as left, zipfile.ZipFile("features/out.anima") as right:
        for array in ["raw.npy", "normalized.npy"]:
            assert left.read(array) == right.read(array)
    assert Path("direct.csv").read_bytes() == Path("features/out.csv").read_bytes()
    frames = cli.meta("direct.anima")["frames"]
    with open("direct.csv") as f:
        rows = list(csv.DictReader(f))
    for index, observed, value in [(0,False,-1), (35,True,0), (60,True,1), (120,False,-1)]:
        assert frames[index]["contacts_observed"] is observed and float(rows[index]["feature_0"]) == value
    for dest in ["direct", "features/out"]:
        csv_file, side = Path(dest+".csv"), Path(dest+".csv.json")
        cli.config(side, {"author_note": "keep"})
        before = [cli.digest(csv_file), cli.digest(side)]
        if dest == "direct":
            cli.run("features", "marked.anima", csv_file, "options.json", ok=False)
        else:
            cli.run("workflow", recipe, "features", ok=False)
        assert before == [cli.digest(csv_file), cli.digest(side)]
    stale = cli.meta("marked.anima")["contacts"]
    stale["detection_valid"] = False
    cli.config("stale.json", stale)
    cli.run("convert","source.anima","stale.anima",cli.config("attach-stale.json",{"annotations":"stale.json"}))
    cli.run("features","stale.anima","pose-features.anima",cli.config("pose.json",{"joints":[1]}))
    assert all(not f["contacts_observed"] and f["contacts"] == [] for f in cli.meta("pose-features.anima")["frames"])
    cli.run("features","stale.anima","stale-features.anima","options.json", ok=False)
    # Alias the implicitly generated CSV metadata with the recipe itself.
    source = cli.config("out.csv.json", doc)
    before = cli.digest(source)
    cli.run("workflow", source, ".", ok=False)
    assert cli.digest(source) == before and not Path("out.csv").exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="anima-authored-") as directory:
        os.chdir(directory)
        contacts_and_ownership(annotated_input())
        partial_observations()
        interchange_side_files()
        concurrent_retiming(".anima")
        if cli.gltf:
            concurrent_retiming(".glb")
            repeated_scene_saves()
            scene_edits()
            keyed_edits()
            authored_contact_clock()
        if cli.fbx:
            foreign_fbx_curves()
        if cli.usd:
            concurrent_retiming(".usda")
            usd_edits()
        feature_outputs()
        print(f"{cli.calls} CLI operations passed authored-asset readback and failure checks")
