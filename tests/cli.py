# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

"""Exercise public CLI artifacts, argument failures, and partial batch failure."""
import ast, base64, csv, json, os, pathlib, struct, subprocess, sys, tempfile, zipfile, zlib
exe, source, output = map(lambda p: pathlib.Path(p).resolve(), sys.argv[1:4])
output.mkdir(parents=True, exist_ok=True)
working = tempfile.TemporaryDirectory(dir=output)
output = pathlib.Path(working.name)
calls = 0

def run(*args, ok=True):
    global calls
    p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True)
    calls += 1
    assert (p.returncode == 0) == ok, (args, p.stdout, p.stderr)
    return p.stdout

def config(name, value):
    p = output / name
    p.write_text(json.dumps(value))
    return p

def metadata(p):
    with zipfile.ZipFile(p) as z:
        return json.loads(z.read('manifest.json'))['metadata']

motion = output / 'source.anima'
run('convert', source / 'assets/reach.bvh', motion)
m = metadata(motion)
assert m['id'] == 'reach' and len(m['skeleton']['joints']) == 22
run('validate', motion)
def transforms(path):
    with zipfile.ZipFile(path) as file:
        return file.read('local.npy')

# Force ZIP64 directory, entry sizes, and offsets without requiring a large fixture.
for method in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
    fixture=output/'zip64.anima'
    old_size,old_count=zipfile.ZIP64_LIMIT,zipfile.ZIP_FILECOUNT_LIMIT
    try:
        zipfile.ZIP64_LIMIT=1
        zipfile.ZIP_FILECOUNT_LIMIT=1
        with zipfile.ZipFile(motion) as original, zipfile.ZipFile(fixture,'w',method) as rebuilt:
            for name in original.namelist(): rebuilt.writestr(name,original.read(name))
    finally:
        zipfile.ZIP64_LIMIT,zipfile.ZIP_FILECOUNT_LIMIT=old_size,old_count
    run('convert',fixture,output/'zip64-back.anima')
    assert transforms(output/'zip64-back.anima')==transforms(motion)
run('compress',motion,output/'disk.animmap')
run('convert',output/'disk.animmap',output/'disk-edit.anima')
assert metadata(output/'disk-edit.anima')['id']==m['id']
run('convert',source/'assets/interchange/arm.amc',output/'acclaim-copy.amc')
assert (output/'acclaim-copy.asf').read_bytes()==(source/'assets/interchange/arm.asf').read_bytes()
run('validate',output/'acclaim-copy.amc')
simulated=output/'simulated.anima'
run('simulate',source/'assets/interchange/arm.amc',simulated,config('dynamics.json',{'fps':30,'driven_joints':['root'],'floor_y':0}))
run('validate',simulated)
valid_simulation=simulated.read_bytes()
run('simulate',motion,simulated,config('bad-dynamics.json',{'driven_joints':['missing-joint']}),ok=False)
assert simulated.read_bytes()==valid_simulation
if len(sys.argv)>6:
    plugin=pathlib.Path(sys.argv[6]).resolve()
    destination=output/'plugin.anima'
    run('plugin',motion,destination,config('plugin.json',{'module':str(plugin)}))
    run('validate',destination)
    accepted=destination.read_bytes()
    assert transforms(destination)!=transforms(motion) and metadata(destination)['id']==metadata(motion)['id']
    run('plugin',motion,destination,config('plugin.json',{'module':str(plugin),'parameters':{'reject':True}}),ok=False)
    assert accepted==destination.read_bytes()
def first_morph_weight(path, node):
    with zipfile.ZipFile(path) as archive:
        data = archive.read(f'morph_{node}.npy')
    assert data.startswith(b'\x93NUMPY\x01\x00')
    length = struct.unpack_from('<H', data, 8)[0]
    header = ast.literal_eval(data[10:10 + length].decode())
    assert header['descr'] in ('<f4', '<f8') and header['shape'][1] == 1
    return struct.unpack_from('<f' if header['descr'] == '<f4' else '<d', data, 10 + length)[0]

root_name = m['skeleton']['joints'][0]['name']
face_output = output / 'facial.anima'
def face_settings(node):
    return {'poses': {'smile': {node: [.75]}},
            'cues': [{'pose': 'smile', 'begin': 0, 'end': 0, 'attack': 0, 'release': 0}]}

settings = face_settings(root_name)
settings['neutral'] = {root_name: [0]}
run('face', motion, face_output, config('facial.json', settings))
run('validate', face_output)
assert first_morph_weight(face_output, 0) == .75 and transforms(face_output) == transforms(motion)
accepted = face_output.read_bytes()
settings['cues'][0]['pose'] = 'missing'
run('face', motion, face_output, config('facial.json', settings), ok=False)
assert face_output.read_bytes() == accepted

if len(sys.argv) > 7 and sys.argv[7] == '1':
    positions = struct.pack('<18f', 0,0,0, 1,0,0, 0,1,0, 0,0,1, 0,0,0, 0,0,0)
    uri = 'data:application/octet-stream;base64,' + base64.b64encode(positions).decode()
    fixture = config('facial.gltf', {
        'asset': {'version':'2.0'}, 'buffers':[{'byteLength':len(positions), 'uri':uri}],
        'bufferViews':[{'buffer':0, 'byteOffset':offset, 'byteLength':36} for offset in (0,36)],
        'accessors':[{'bufferView':i, 'componentType':5126, 'count':3, 'type':'VEC3',
                      'min':[0,0,0], 'max':maxima} for i,maxima in enumerate(([1,1,0],[0,0,1]))],
        'meshes':[{'weights':[0], 'primitives':[{'attributes':{'POSITION':0}, 'targets':[{'POSITION':1}]}]}],
        'nodes':[{'name':'Face','mesh':0}], 'scenes':[{'nodes':[0]}], 'scene':0})
    glb = output / 'face-animation.glb'
    run('face', fixture, glb, config('facial.json', face_settings('Face')))
    run('convert', glb, face_output)
    joints = metadata(face_output)['skeleton']['joints']
    face_node = next(i for i,j in enumerate(joints) if j['name']=='Face')
    assert first_morph_weight(face_output, face_node) == .75

axis_arrays = {}
for axis in ('x', '-x', 'y', '-y', 'z', '-z', 'file', 'auto'):
    path = source / 'assets/reach.bvh'
    settings = {'up': axis, 'unit_scale': .5, 'fps': 30}
    direct = output / 'axis-direct.anima'
    run('convert', path, direct, config('axis.json', settings))
    recipe = {'format':'libanima.workflow', 'version':1, 'nodes':[
        {'id':'source','operation':'load_motion','inputs':[],'parameters':dict(settings,path=str(path))}],
        'exports':[{'node':'source','path':'take.anima'}]}
    group = output / 'axis-recipe'
    run('workflow', config('axis-recipe.json',recipe), group)
    axis_arrays[axis] = transforms(direct)
    assert axis_arrays[axis] == transforms(group/'take.anima')
    assert metadata(direct)['skeleton'] == metadata(group/'take.anima')['skeleton']
assert len({axis_arrays[a] for a in ('x','-x','y','-y','z','-z')}) == 6
if len(sys.argv)>5 and sys.argv[5]=='1':
    usd=output/'axis.usda'
    run('convert',motion,usd)
    skel='/Character/Skeleton'
    import re
    animation=re.search(r'def SkelAnimation "([^"]+)"',usd.read_text()).group(1)
    # Exporter's animation scope is present in the binding relationship.
    path=re.search(r'rel skel:animationSource = <([^>]*?/'+re.escape(animation)+r')>',usd.read_text()).group(1)
    for rate in (19.,47.):
        settings={'fps':rate,'usd_skeleton':skel,'usd_animations':[path]}
        run('convert',usd,direct,config('usd-rate.json',settings))
        recipe['nodes'][0]['parameters']=dict(settings,path=str(usd))
        run('workflow',config('usd-workflow.json',recipe),group)
        assert transforms(direct)==transforms(group/'take.anima')
        assert abs(metadata(direct)['interval']-1/rate)<1e-12
    for key in ('usd_skeleton','usd_animations'):
        bad=dict(settings);bad[key]='/Missing' if key=='usd_skeleton' else ['/Missing']
        recipe['nodes'][0]['parameters']=dict(bad,path=str(usd))
        run('workflow',config('usd-workflow.json',recipe),group,ok=False)


def write_marker_capture(path, order, floating):
    # One marker plus one analog sample per frame. The middle marker is occluded.
    pack = lambda pattern, *values: struct.pack(order + pattern, *values)
    header = bytearray(512)
    header[:2] = bytes([2, 80])
    header[2:12] = pack('5H', 1, 1, 11, 13, 0)
    header[12:24] = pack('fHHf', -1 if floating else 1, 3, 1, 50)
    def record(name, group, payload):
        return pack('bb',len(name),group)+name.encode()+pack('H',len(payload)+2)+payload
    parameters = bytes([0,80,1,86 if order == '>' else 84])
    parameters += record('POINT',-1,bytes([0]))
    parameters += record('LABELS',1,pack('bBBB',-1,2,4,1)+b'Root'+bytes([0]))
    parameters += record('UNITS',1,pack('bBB',-1,1,2)+b'cm'+bytes([0]))
    rows = b''.join(pack('5'+('f' if floating else 'h'), x, 0, 0, residual, 711)
                    for x,residual in [(0,2), (100,-1), (20,3)])
    path.write_bytes(header+parameters.ljust(512,b'\0')+rows)

root_joint = dict(m['skeleton']['joints'][0], name='Root')
root_joint['rest'] = dict(root_joint['rest'],translation=[0,0,0])
rig = config('marker-rig.json', dict(m['skeleton'],joints=[root_joint]))
capture = output/'capture.C3D'
fit = config('marker-settings.json',{'c3d_rig':rig.name})
for order in ('<','>'):
    for floating in (True,False):
        write_marker_capture(capture,order,floating)
        run('convert',capture,output/'markers.anima',fit)
        markers=metadata(output/'markers.anima')
        assert abs(markers['start']-.2)<1e-10 and abs(markers['interval']-.02)<1e-10
        assert int(markers['metadata']['fit_position_count'])==2
        data=transforms(output/'markers.anima')
        header_bytes=struct.unpack_from('<H',data,8)[0]
        shape=ast.literal_eval(data[10:10+header_bytes].decode().strip())['shape']
        assert shape[0]==3
        values=struct.unpack_from('<30d',data,10+header_bytes)
        assert all(abs(values[i*10]-x)<1e-5 for i,x in enumerate((0,.1,.2))), values
run('validate',capture,ok=False)
run('validate',capture,config('markers-small.json',{'c3d_rig':rig.name,'max_decoded_transforms':2}),ok=False)
capture.write_bytes(capture.read_bytes()[:-1])
run('validate',capture,fit,ok=False)
annotations = {'format':'libanima.contacts','version':1,'skeleton':metadata(motion)['skeleton'],
               'start':0,'end':1,'contacts':[],'detection':None,'detection_valid':True}
settings = config('attach.json', {'annotations':'attached-contacts.json'})
config('attached-contacts.json', annotations)
annotated = output / 'annotated.anima'
run('convert', motion, annotated, settings)
original = annotated.read_bytes()
annotations['skeleton']['joints'][0]['name'] += '-other'
config('attached-contacts.json', annotations)
run('convert', motion, annotated, settings, ok=False)
assert annotated.read_bytes() == original
run('validate', annotated)
run('convert', motion, output / 'roundtrip.bvh')
run('validate', motion, config('exact-budget.json', {'max_decoded_transforms':121*22}))
for budget in (121*22-1, 0, -1, 2.5):
    run('validate', motion, config('smaller-budget.json', {'max_decoded_transforms':budget}), ok=False)
assert 'frames=121' in run('inspect', output / 'roundtrip.bvh')
ops = config('process.json', {'operations': [{'operation':'retime','speed':2}, {'operation':'resample','fps':30}]})
run('process', motion, output / 'edited.anima', ops)
assert 'frames=31' in run('inspect', output / 'edited.anima')
assert abs(metadata(output / 'edited.anima')['interval'] - 1/30) < 1e-12
config('target.json', m['skeleton'])
run('retarget', motion, output / 'retarget.anima', config('retarget.json', {'skeleton':'target.json','source_root':0,'target_root':0}))
pair=output/'paired.bvh'
run('convert',motion,pair,config('exchange-write.json',{'write_bvh_companion':True}))
run('convert',pair,output/'exact-master.anima',config('exchange-read.json',{'bvh_companion':True}))
assert metadata(output/'exact-master.anima')==metadata(motion) and transforms(output/'exact-master.anima')==transforms(motion)
pair.write_bytes(pair.read_bytes()+b'\n')
run('validate',pair,output/'exchange-read.json',ok=False)
run('validate',pair,ok=False)
run('validate',pair,config('projection.json',{'bvh_companion':False}))
run('features', motion, output / 'features.csv', config('features.json', {'joints':[8,12], 'stride':2}))
with (output / 'features.csv').open() as f:
    rows = list(csv.reader(f))
assert len(rows) == 62 and json.loads((output / 'features.csv.json').read_text())['normalization']
run('features', motion, output / 'features.anima', output / 'features.json')
assert len(metadata(output / 'features.anima')['frames']) == 61
run('evaluate', motion, output / 'metrics.json', config('evaluate.json', {'reference':'source.anima','derivatives':False}))
result = json.loads((output / 'metrics.json').read_text())
assert result['metrics'] and all(abs(s['value']) < 1e-7 for metric in result['metrics'] for s in metric['samples'])
run('evaluate', motion, output / 'metrics.csv', output / 'evaluate.json')
entry = {'id':'valid','partition':'train','motion':'source.anima','skeleton':'','annotations':'','asset':'','metadata':{}}
manifest = {'format':'libanima.dataset','version':1,'name':'cli fixture','entries':[entry]}
run('batch', config('manifest.json', manifest), output / 'batch', ops)
assert metadata(output / 'batch/motion-0.anima')['id'] == 'valid'
manifest['entries'].append(dict(entry, id='missing', motion='missing.anima'))
run('batch', config('manifest.json', manifest), output / 'partial', ops, ok=False)
summary = json.loads((output / 'partial/results.json').read_text())
assert len(summary['outputs']) == 1 and summary['failures'][0]['id'] == 'missing'

# Deny the last file of an export after the preceding files have been staged.
# Changing the inputs makes an unintended replacement observable.
def protected_pair(args, payload, report, check_readback):
    original = payload.read_bytes(), report.read_bytes()
    old_mode = report.stat().st_mode
    report.chmod(0o444)
    try:
        if not os.access(report, os.W_OK):
            run(*args, ok=False)
            assert (payload.read_bytes(), report.read_bytes()) == original, args
            check_readback()
    finally:
        report.chmod(old_mode)
    run(*args)
    assert payload.read_bytes() != original[0], args

protected_pair(('features', motion, output / 'features.csv', config('features-other.json', {'joints':[8,12], 'stride':3})),
               output / 'features.csv', output / 'features.csv.json',
               lambda: json.loads((output / 'features.csv.json').read_text())['normalization'])
manifest['entries'].pop()
protected_pair(('batch', config('batch-valid.json', manifest), output / 'batch',
                config('slower.json', {'operations':[{'operation':'retime','speed':.5}]})),
               output / 'batch/motion-0.anima', output / 'batch/results.json',
               lambda: run('validate', output / 'batch/motion-0.anima'))
recipe = {'format':'libanima.workflow','version':1,'nodes':[
    {'id':'load','operation':'load_motion','inputs':[], 'parameters':{'path':'source.anima'}},
    {'id':'speed','operation':'retime','inputs':['load'],'parameters':{'speed':2}}],
    'exports':[{'node':'speed','path':'take.anima'}]}
workflow = output / 'grouped-workflow'
run('workflow', config('workflow.json', recipe), workflow)
recipe['nodes'][1]['parameters']['speed'] = .5
protected_pair(('workflow', config('workflow.json', recipe), workflow),
               workflow / 'take.anima', workflow / 'workflow-run.json',
               lambda: run('validate', workflow / 'take.anima'))
run('process', motion, output / 'bad.anima', config('invalid.json', {'operations':[{'operation':'retime','speed':0}]}), ok=False)
assert not (output / 'bad.anima').exists()
run('features', motion, output / 'wrong.npz', ok=False)
if len(sys.argv) > 4 and sys.argv[4] == '1':
    run('convert', motion, output / 'roundtrip.FBX')
    run('validate', output / 'roundtrip.FBX')
    assert 'frames=121' in run('inspect', output / 'roundtrip.FBX')
else:
    run('convert', motion, output / 'unsupported.fbx', ok=False)
from png_readback import image_frames

camera = {'width':64,'height':56,'samples_per_axis':1,'eye':[1,1.1,3],'target':[0,1,0]}
capture = output/'capture.apng'
run('render', motion, capture, config('capture.json', dict(camera,end=.6,delay_numerator=1,delay_denominator=5)))
images, delays = image_frames(capture)
assert len(images)==4 and delays==[(1,5)]*4
for i, image in enumerate(images):
    still = output/'capture.png'
    run('render', motion, still, config('still.json', dict(camera,time=i/5)))
    assert image_frames(still)[0]==[image]
assert len(set(images))>1
print(f'{calls} CLI commands passed artifact and failure checks')
