# SPDX-License-Identifier: MPL-2.0
"""Exercise the public CLI in a fresh directory, including in-place and interrupted edits."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from png_readback import image_frames

exe, root = [Path(x).resolve() for x in sys.argv[1:3]]
gltf, obj, usd = [x == "1" for x in sys.argv[3:6]]
probe = Path(sys.argv[6]).resolve() if len(sys.argv)>6 else None
fbx = len(sys.argv)>7 and sys.argv[7]=="1"
calls = 0
def run(*args, ok=True):
    global calls
    p=subprocess.run([str(exe),*map(str,args)],capture_output=True,text=True)
    calls+=1
    assert (p.returncode==0)==ok,(args,p.stdout,p.stderr)
    return p.stdout
def config(p,data):
    p=Path(p);p.write_text(json.dumps(data));return p
def meta(p):
    with zipfile.ZipFile(p) as z:return json.loads(z.read("manifest.json"))["metadata"]
def numbers(p,name):
    with zipfile.ZipFile(p) as z:data=z.read(name+".npy")
    size=struct.unpack_from("<H",data,8)[0]
    desc=ast.literal_eval(data[10:10+size].decode()); typ={"<f4":"f","<f8":"d"}[desc["descr"]]
    return [v[0] for v in struct.iter_unpack("<"+typ,data[10+size:])]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def recipe(op,params,target="edited.anima",source="marked.anima",**export):
    nodes=[dict(id="load",operation="load_motion",inputs=[],parameters={"path":source})]
    if op:nodes.append(dict(id="edit",operation=op,inputs=["load"],parameters=params))
    return config("recipe.json",dict(format="libanima.workflow",version=1,nodes=nodes,
                exports=[dict(node=nodes[-1]["id"],path=target,**export)]))
def same_items(p,q,tol=1e-8):
    assert len(p)==len(q) and all(abs(a-b)<=tol for a,b in zip(p,q)),(p,q)
def same_rig(a,b):
    assert len(a["joints"])==len(b["joints"])
    for lhs,rhs in zip(a["joints"],b["joints"]):
        assert all(lhs[k]==rhs[k] for k in ("name","parent","end_site","labels"))
        x,y=lhs["rest"],rhs["rest"]
        for k in ("translation","scale"):same_items(x[k],y[k],2e-5)
        p,q=x["rotation_xyzw"],y["rotation_xyzw"]
        if sum(v*w for v,w in zip(p,q))<0:q=[-v for v in q]
        same_items(p,q,2e-5)
def source_protection():
    motion=Path("source.anima")
    run("convert",root/"assets/reach.bvh",motion)
    e=dict(id="A",partition="",motion=str(motion.resolve()),skeleton="",annotations="",asset="",metadata={})
    manifest=dict(format="libanima.dataset",version=1,name="regression",entries=[e,dict(e,id="B")])
    plain=config("options.json",{})
    folder=Path("batch");folder.mkdir()
    src=folder/"motion-0.anima";shutil.copyfile(motion,src)
    manifest["entries"][0]=dict(e,motion=str(src.resolve()))
    trim=config("trim.json",{"operations":[{"operation":"crop","first":0,"last":8}]})
    source_hash=digest(src)
    run("batch",config("manifest.json",manifest),folder,trim,ok=False)
    assert digest(src)==source_hash and "frames=121" in run("validate",src)
    manifest["entries"][0]=e
    report=config(folder/"results.json",manifest);previous=digest(report)
    run("batch",report,folder,plain,ok=False); assert digest(report)==previous
    report.unlink();src.unlink()
    path=config("manifest.json",manifest)
    run("batch",path,folder,plain)
    previous=json.loads(report.read_text());ids={x["id"]:x["file"] for x in previous["outputs"]}
    other=folder/"personal.anima";other.write_bytes(b"unrelated work")
    manifest["entries"][0]=dict(e,motion="missing.anima")
    run("batch",config(path,manifest),folder,plain,ok=False)
    result=json.loads(report.read_text())
    assert [(x["id"],x["file"]) for x in result["outputs"]]==[("B",ids["B"])]
    assert result["failures"][0]["id"]=="A" and not (folder/ids["A"]).exists()
    assert meta(folder/ids["B"])["id"]=="B" and other.read_bytes()==b"unrelated work"
    manifest["entries"]=[e,dict(e,id="B")]
    run("batch",config(path,manifest),folder,plain)
    manifest["entries"]=[e]
    run("batch",config(path,manifest),folder,plain)
    record=json.loads(report.read_text())["outputs"]
    assert [x["id"] for x in record]==["A"]
    assert sorted(x.name for x in folder.glob("motion-*.anima"))==[record[0]["file"]]
    legacy=json.loads(report.read_text())
    legacy["outputs"][0].pop("signature")
    config(report,legacy)
    old=folder/record[0]["file"]
    run("process",old,old,config("older-edit.json",{"operations":[{"operation":"crop","first":0,"last":20}]}))
    old_hash=digest(old)
    run("batch",path,folder,plain)
    migrated=json.loads(report.read_text())
    assert len(migrated["preserved_legacy_files"])==1
    archived=folder/migrated["preserved_legacy_files"][0]
    assert digest(archived)==old_hash and "frames=20" in run("validate",archived)
    saved=folder/record[0]["file"]
    saved.chmod(0o444)
    if not os.access(saved,os.W_OK):
        before=[digest(saved),digest(report)]
        empty=dict(manifest,entries=[])
        run("batch",config(path,empty),folder,plain,ok=False)
        assert [digest(saved),digest(report)]==before
        config(path,manifest)
    saved.chmod(0o644)
    if os.name!="nt":
        backup=Path("personal-copy.anima"); saved.rename(backup); saved.symlink_to(backup.resolve())
        before=[digest(backup),digest(report)]
        run("batch",path,folder,plain,ok=False)
        assert [digest(backup),digest(report)]==before and saved.is_symlink()
        saved.unlink();backup.rename(saved)
    saved.write_bytes(b"independently edited")
    previous=digest(report)
    run("batch",path,folder,plain,ok=False);assert digest(report)==previous and saved.read_bytes()==b"independently edited"
def contacts_and_pairs():
    data=meta("source.anima")
    ct=dict(format="libanima.contacts",version=1,skeleton=data["skeleton"],start=.5,end=1.5,
            contacts=[dict(joint=1,begin=.75,end=1.25,position=[0,1,0],orientation_xyzw=None)],detection=None,detection_valid=True)
    config("contacts.json",ct)
    run("convert","source.anima","marked.anima",config("read.json",{"annotations":"contacts.json"}))
    Path("map.csv").write_text("libanima_time_map_v1,output_seconds,source_seconds\n0,0\n1,2\n")
    period=121/60
    for op,p,workflow,wp,expected in [
        ("crop",{"first":60,"last":91},"crop",{"first":60,"last":91},[1,1.25]),
        ("reverse",{},"reverse",{},[.75,1.25]),
        ("repeat",{"count":2},"repeat",{"count":2},[.75,1.25,.75+period,1.25+period]),
        ("warp",{"mapping":"map.csv","fps":60},"time_warp",{"map":"map.csv","fps":60},[.375,.625]),
        ("retime",{"speed":2},"retime",{"speed":2},[.375,.625])]:
        run("process","marked.anima","edit.anima",config("edit.json",{"operations":[dict(operation=op,**p)]}))
        run("workflow",recipe(workflow,wp),"graph")
        for path in ["edit.anima","graph/edited.anima"]:
            track=meta(path)["contacts"]
            same_items([t[k] for t in track["contacts"] for k in ["begin","end"]],expected)
            assert all(t["position"]==[0,1,0] for t in track["contacts"])
            if op=="retime":same_items([track["start"],track["end"]],[.25,.75])
    write=config("paired.json",{"write_bvh_companion":True,"operations":[]})
    read=config("pair-read.json",{"bvh_companion":True})
    for spelling in ["pair.bvh","./pair.bvh",str(Path("pair.bvh").resolve())]:
        run("process","marked.anima",spelling,write)
        run("validate",spelling,read)
        assert meta("pair.bvh.anima")["contacts"]["contacts"]==ct["contacts"]
    run("process","pair.bvh","pair.bvh",config("pair-inline.json",{"operations":[{"operation":"retime","speed":2}]}))
    assert "fps=120" in run("validate","pair.bvh",read)
    same_items([meta("pair.bvh.anima")["contacts"]["contacts"][0]["begin"]],[.375])
    run("workflow",recipe("retime",{"speed":2},"out.bvh",write_bvh_companion=True),"graph")
    assert "fps=120" in run("validate","graph/out.bvh",read)
    protected=Path("graph/unrelated.bvh.anima")
    shutil.copyfile("source.anima",protected)
    original=digest(protected)
    run("workflow",recipe(None,{},"unrelated.bvh",write_bvh_companion=True),"graph",ok=False)
    assert digest(protected)==original and not Path("graph/unrelated.bvh").exists()
    danger=recipe(None,{},"pair.bvh.anima","pair.bvh");data=json.loads(danger.read_text())
    data["nodes"][0]["parameters"]["bvh_companion"]=True
    before=[digest(x) for x in ["pair.bvh","pair.bvh.anima"]]
    run("workflow",config(danger,data),".",ok=False)
    assert [digest(x) for x in ["pair.bvh","pair.bvh.anima"]]==before
    run("validate","pair.bvh",read)
    for spelling in ["motion.csv","./motion.csv",str(Path("motion.csv").resolve())]:
        run("features","source.anima",spelling,config("feat.json",{"joints":[1]}))
        assert len(list(csv.reader(open("motion.csv"))))>1 and json.loads(Path("motion.csv.json").read_text())["normalization"]
    for spelling in ["arm.amc","./arm.amc",str(Path("arm.amc").resolve())]:
        run("convert",root/"assets/interchange/arm.amc",spelling);run("validate",spelling)
        assert Path("arm.asf").read_bytes()==(root/"assets/interchange/arm.asf").read_bytes()
    if os.name!="nt":
        held=digest("source.anima")
        Path("alias.asf").symlink_to(Path("source.anima").resolve())
        run("convert","source.anima","alias.amc",config("asf-settings.json",{"output_asf":str(root/"assets/interchange/arm.asf")}),ok=False)
        assert digest("source.anima")==held and not Path("alias.amc").exists()
def character():
    fox=root/"assets/khronos/Fox.glb"; target=Path("fox.glb");shutil.copyfile(fox,target)
    def takes(path):
        b=path.read_bytes();n=struct.unpack_from("<I",b,12)[0];return [x["name"] for x in json.loads(b[20:20+n])["animations"]]
    run("process",target,target,config("take.json",{"clip":1,"operations":[{"operation":"retime","speed":1.2}]}))
    assert takes(target)==takes(fox)==["Survey","Walk","Run"]
    for index in (0,2):
        select=config("select.json",{"clip":index}); run("convert",fox,"before.anima",select); run("convert",target,"after.anima",select)
        same_items(numbers("before.anima","local"),numbers("after.anima","local"),2e-6)
    for extension,available in [("fbx",fbx),("usda",usd)]:
        if not available:continue
        model=Path("all-takes."+extension);run("convert",fox,model)
        def samples(prefix):
            run("convert",model,prefix+".glb")
            assert takes(Path(prefix+".glb"))==["Survey","Walk","Run"]
            result=[]
            for index in range(3):
                dest=prefix+str(index)+".anima"
                run("convert",model,dest,config("select.json",{"clip":index}))
                result.append((meta(dest),numbers(dest,"local")))
            return result
        before=samples("original")
        run("convert",fox,"original-fox.anima")
        same_rig(meta("original-fox.anima")["skeleton"],before[0][0]["skeleton"])
        for attempt in range(2):
            run("process",model,model,config("edit-selected.json",{"clip":1,"operations":[{"operation":"retime","speed":1.2}]}))
            after=samples("edited")
            for i in [0,2]:
                same_rig(before[i][0]["skeleton"],after[i][0]["skeleton"])
                assert before[i][0]["interval"]==after[i][0]["interval"]
                same_items(before[i][1],after[i][1],2e-5)
            assert len(after[1][1])!=len(before[1][1])
        if extension=="usda":
            # Earlier USD files express takes solely as bindings in the animation variant set.
            legacy,count=re.subn(r"(?m)^[ \t]*custom rel anima:animations\s*\n[ \t]*append rel anima:animations\s*=\s*\[[^\]]*\]\n","",model.read_text())
            assert count==1
            Path("variant-takes.usda").write_text(legacy)
            run("convert","variant-takes.usda","variant-takes.glb")
            assert takes(Path("variant-takes.glb"))==["Survey","Walk","Run"]
            run("convert",model,"one-usd-take.glb",config("subset.json",{"usd_animations":["/Character/Animation_1"]}))
            assert takes(Path("one-usd-take.glb"))==["Walk"]
            original=digest(model)
            for selection in [{"usd_animations":["/Character/Animation_1"]},{"geometry_time":0}]:
                run("process",model,model,config("subset.json",dict(selection,operations=[])),ok=False)
                assert digest(model)==original
    run("process",fox,"single.glb",config("extract.json",{"clip":1,"single_clip":True,"operations":[]}))
    assert takes(Path("single.glb"))==["Walk"]
    body=struct.pack("<18f",0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0)
    path=Path("external.bin");path.write_bytes(body)
    face=dict(asset={"version":"2.0"},buffers=[{"uri":"external.bin","byteLength":72}],
       bufferViews=[{"buffer":0,"byteOffset":i,"byteLength":36} for i in (0,36)],
       accessors=[{"bufferView":i,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":v} for i,v in enumerate([[1,1,0],[0,0,1]])],
       meshes=[{"weights":[0],"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}],
       nodes=[{"name":"Face","mesh":0}],scenes=[{"nodes":[0]}],scene=0)
    config("external.gltf",face)
    run("face","external.gltf","face.glb",config("cues.json",{"poses":{"smile":{"Face":[.75]}},"cues":[{"pose":"smile","begin":.2,"end":.35,"attack":.05,"release":.05}]}))
    run("convert","face.glb","face.anima");node=meta("face.anima")["morph_nodes"][0]
    w=numbers("face.anima","morph_"+str(node))
    assert len(w)>=25 and max(w)==.75 and abs(w[0])+abs(w[-1])<1e-6
    previous=digest(path);run("workflow",recipe(None,{},"external.bin","external.gltf"),".",ok=False);assert digest(path)==previous
    if probe:
        res=json.loads(subprocess.check_output([probe,"cache"],text=True))
        assert res["after_edit"]==res["fresh"]=={"x_sum":1.25,"cached":False} and res["after_watched_edit"]["x_sum"]==1.75
def indirect_light():
    wall = struct.pack("<18f", *[v for y,z in [(0,-2),(1.8,-2),(1.8,2),(0,-2),(1.8,2),(0,2)]
                                for v in [-.45,y,z]])
    scene = dict(asset={"version":"2.0"}, buffers=[{"uri":"wall.bin","byteLength":len(wall)}],
                 bufferViews=[{"buffer":0,"byteLength":len(wall)}],
                 accessors=[{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3",
                             "min":[-.45,0,-2],"max":[-.45,1.8,2]}],
                 meshes=[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
                 nodes=[{"mesh":0}],scenes=[{"nodes":[0]}],scene=0,extensionsUsed=["KHR_materials_unlit"])
    Path("wall.bin").write_bytes(wall)
    camera = dict(width=96,height=80,samples_per_axis=1,eye=[2,1.8,2.5],target=[0,0,0],
                  floor_y=0,floor_color=[.32,.32,.32],background=[.02,.02,.02],
                  light_direction=[1,2,1],indirect_samples=96,seed=11)
    reds,blues={},{}
    for color,pixels in [("red",reds),("blue",blues)]:
        scene["materials"]=[{"doubleSided":True,"extensions":{"KHR_materials_unlit":{}},
                            "pbrMetallicRoughness":{"metallicFactor":0,
                            "baseColorFactor":[1,.01,.01,1] if color=="red" else [.01,.01,1,1]}}]
        src=config("wall.gltf",scene)
        for bounces in (0,1,2):
            path=Path(f"{color}-{bounces}.png")
            settings=config("camera.json",dict(camera,indirect_bounces=bounces))
            run("render",src,path,settings)
            pixels[bounces]=image_frames(path)[0][0]
            if bounces==1 and color=="red":
                run("render",src,"repeat.png",settings)
                assert digest(path)==digest("repeat.png"),"Fixed-seed render changed on replay"
    # Both scenes have the same directly lit neutral floor. Only the wall color changes.
    floor=[i for i in range(0,len(reds[0]),4)
          if reds[0][i:i+3]==blues[0][i:i+3] and reds[0][i]>80 and max(reds[0][i:i+3])-min(reds[0][i:i+3])<=1]
    assert len(floor)>1800
    for n in (1,2):
        red=sum(reds[n][i]-blues[n][i] for i in floor)/len(floor)
        blue=sum(blues[n][i+2]-reds[n][i+2] for i in floor)/len(floor)
        assert red>5 and blue>5,(n,len(floor),red,blue)
        print(f"{n} diffuse bounce(s), {len(floor)} floor pixels, red/blue change {red:.2f}/{blue:.2f} sRGB levels")
def object_pair():
    Path("source.obj").write_text("mtllib source.mtl\no Face\nusemtl test\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    Path("source.mtl").write_text("newmtl test\nKd 1 0 0\n")
    Path("cross.obj").write_text(Path("source.obj").read_text().replace("source.mtl","collision.mtl"))
    shutil.copyfile("source.mtl","collision.mtl")
    original=digest("collision.mtl")
    run("snapshot","cross.obj","collision.obj",ok=False)
    assert digest("collision.mtl")==original and not Path("collision.obj").exists()
    Path("escaped.obj").write_text(Path("source.obj").read_text().replace("source.mtl","my_20mesh.mtl"))
    shutil.copyfile("source.mtl","my_20mesh.mtl")
    original=digest("my_20mesh.mtl")
    run("snapshot","escaped.obj","my mesh.obj",ok=False)
    assert digest("my_20mesh.mtl")==original and not Path("my mesh.obj").exists()
    assets=root/"assets"/"interchange"
    shutil.copyfile(assets/"prop.obj","textured.obj")
    Path("prop.mtl").write_text((assets/"prop.mtl").read_text().replace("prop.png","figure-color-0.png"))
    shutil.copyfile(assets/"prop.png","figure-color-0.png")
    original=digest("figure-color-0.png")
    run("snapshot","textured.obj","figure.obj",ok=False)
    assert digest("figure-color-0.png")==original and not Path("figure.obj").exists() and not Path("figure.mtl").exists()
    for out in ["face.obj","./face.obj",str(Path("face.obj").resolve())]:
        run("snapshot","source.obj",out); assert Path("face.mtl").is_file() and "meshes=1" in run("validate",out)
    if probe:
        for suffix in ("","-nested"):
            assert subprocess.run([probe,"interrupt"+suffix]).returncode==77
            res=json.loads(subprocess.check_output([probe,"obj"+suffix],text=True))
            assert res["ordinary_open"]==res["explicit_recovery_and_reopen"]=={"max_x":1,"red":1,"green":0}
def analog():
    for endian,processor in [("<",84),(">",86)]:
        for floating,unsigned in [(True,False),(False,False),(False,True)]:
            pack=lambda fmt,*v:struct.pack(endian+fmt,*v)
            header=bytearray(512);header[:2]=bytes([2,80]);header[2:12]=pack("5H",0,4,11,12,0)
            header[12:24]=pack("fHHf",-1 if floating else 1,3,2,50)
            def record(name,idx,payload):return pack("bb",len(name),idx)+name.encode()+pack("H",len(payload)+2)+payload
            def param(name,kind,dims,raw):return record(name,1,pack("bB",kind,len(dims))+bytes(dims)+raw+b"\0")
            form=b"UNSIGNED" if unsigned else b"SIGNED"
            params=bytes([0,80,1,processor])+record("ANALOG",-1,b"\0")+param("USED",2,[],pack("H",2))+param("RATE",4,[],pack("f",100))
            params+=param("FORMAT",-1,[len(form)],form)+param("GEN_SCALE",4,[],pack("f",2))+param("SCALE",4,[2],pack("ff",.5,2))
            offset=40000 if unsigned else 100
            params+=param("OFFSET",2,[2],pack("HH",offset,5))+param("LABELS",-1,[3,2],b"Fx EMG")+param("UNITS",-1,[2,2],b"N mV")
            raw=[offset+1,6,offset+3,7,offset+4,8,offset+6,9]
            Path("input.c3d").write_bytes(header+params.ljust(512,b"\0")+pack("8"+("f" if floating else "H" if unsigned else "h"),*raw))
            run("analog","input.c3d","calibrated.csv")
            rows=list(csv.reader(open("calibrated.csv")))
            assert rows[0]==["time_seconds","Fx [N]","EMG [mV]"],rows
            assert len(rows)==5,rows
            for row,t,x,y in zip(rows[1:],[.2,.21,.22,.23],[1,3,4,6],[4,8,12,16]):same_items(list(map(float,row)),[t,x,y])
def subdivision():
    cage="""#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Mesh "Cube" {
    point3f[] points = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    int[] faceVertexCounts = [4,4,4,4,4,4]
    int[] faceVertexIndices = [0,3,2,1,4,5,6,7,0,1,5,4,3,7,6,2,0,4,7,3,1,2,6,5]
    uniform token subdivisionScheme = "catmullClark"
    texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "faceVarying")
    int[] primvars:st:indices = [0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3]
}
"""
    def surface(text,level):
        Path("cage.usda").write_text(text)
        run("snapshot","cage.usda","shape.obj",config("subd.json",{"geometry_time":0,"subdivision_level":level}))
        s=Path("shape.obj").read_text().splitlines()
        return [[float(x) for x in line.split()[1:4]] for line in s if line.startswith("v ")],sum(line.startswith("f ") for line in s),sum(line.startswith("vt ") for line in s)
    Path("submesh.usda").write_text(cage)
    Path("main.usda").write_text('#usda 1.0\n(\n subLayers = [@submesh.usda@]\n)\n')
    original=digest("submesh.usda")
    run("process","main.usda","submesh.usda",config("snapshot.json",{"geometry_time":0,"operations":[]}),ok=False)
    assert digest("submesh.usda")==original
    v,f,uv=surface(cage,0);assert f==12 and max(max(x) for x in v)==1
    v,f,uv=surface(cage,2);assert f==192 and uv>0 and .75<max(max(x) for x in v)<.9
    assert any(max(abs(abs(k)-.5) for k in pt)<1e-5 for pt in v)
    tetra = """#usda 1.0
def Mesh "Tetrahedron" {
    point3f[] points = [(1,1,1),(-1,-1,1),(-1,1,-1),(1,-1,-1)]
    int[] faceVertexCounts = [3,3,3,3]
    int[] faceVertexIndices = [0,2,1,0,1,3,0,3,2,1,2,3]
    uniform token subdivisionScheme = "loop"
}
"""
    v,f,_=surface(tetra,2);assert f==64 and 0<max(max(x) for x in v)<1
    v,f,_=surface(cage.replace("catmullClark","bilinear"),1);assert f==48 and max(max(x) for x in v)==1
    v,f,_=surface(cage.replace('    texCoord2f','    int[] cornerIndices = [0]\n    float[] cornerSharpnesses = [10]\n    texCoord2f'),2)
    assert any(all(abs(k+1)<1e-6 for k in pt) for pt in v)
    _,f,_=surface(cage.replace('    texCoord2f','    int[] holeIndices = [0]\n    texCoord2f'),1);assert f==40
if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="anima-roundtrip-") as directory:
        os.chdir(directory)
        source_protection();contacts_and_pairs();analog()
        if gltf: character();indirect_light()
        if obj: object_pair()
        if usd and obj: subdivision()
        print(f"{calls} native CLI calls passed preservation, readback, and calibration checks")
