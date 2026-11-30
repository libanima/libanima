#!/usr/bin/env python3
"""Convert a user-supplied PhaseBetweener MotionData asset for the C++ example.
Requires numpy and UnityPy. The input and derived data retain their original terms.
No network access, model execution, or Unity application is required by this converter.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import UnityPy

NAMES = ['Hips','LeftUpLeg','LeftLeg','LeftFoot','LeftToe','RightUpLeg','RightLeg',
         'RightFoot','RightToe','Spine','Spine1','Spine2','LeftShoulder','LeftArm',
         'LeftForeArm','LeftHand','Neck','Head','RightShoulder','RightArm','RightForeArm','RightHand']

def prepare(asset, output, begin, duration):
    modules = [o.read_typetree() for o in UnityPy.load(str(asset)).objects if o.type.name == 'MonoBehaviour']
    data = next(d for d in modules if 'Frames' in d)
    phases = next(d['Channels'] for d in modules if 'ChannelCount' in d)
    sensors = next(d['Sensors'] for d in modules if 'Sensors' in d)
    if data['Framerate'] != 30 or data['Scale'] != 1 or len(phases) != 5:
        raise ValueError('Expected the processed 30 Hz LaFAN1 DeepPhases asset in metres')
    bones = data['Source']['Bones']; names = [b['Name'] for b in bones]
    if any(any(abs(v)>1e-8 for v in b['Alignment'].values()) for b in bones):
        raise ValueError('This converter requires the supplied zero-alignment LaFAN1 asset')
    selected = [names.index(n) for n in NAMES]
    parents = [NAMES.index(bones[j]['Parent']) if bones[j]['Parent'] in NAMES else -1 for j in selected]
    start, end = round(begin*30), round((begin+duration)*30)
    if start<31 or end+31>=len(data['Frames']) or end<=start:
        raise ValueError('Need one second of motion on each side of the requested interval')
    frames = data['Frames']
    def matrices(f):
        return np.array([[[frames[f]['Transformations'][j][f'e{r}{c}'] for c in range(4)] for r in range(4)] for j in selected])
    def root(f):
        t=matrices(f); pos=t[0,:3,3].copy();pos[1]=0
        side1=t[1,:3,3]-t[5,:3,3];side2=t[13,:3,3]-t[19,:3,3]
        side1[1]=side2[1]=0; side1/=np.linalg.norm(side1);side2/=np.linalg.norm(side2)
        forward=-np.cross(side1+side2,[0,1,0]);forward/=np.linalg.norm(forward)
        angle=np.arctan2(forward[0],forward[2])
        return pos,angle
    records=[]
    for f in range(start-30,end+31):
        t=matrices(f);v=(t[:,:3,3]-matrices(f-1)[:,:3,3])*30
        pos,yaw=root(f);prev,_=root(f-1)
        records.append(dict(time=f/30,bones=t.tolist(),velocities=v.tolist(),root=dict(position=pos.tolist(),yaw=float(yaw),velocity=((pos-prev)*30).tolist()),contacts=[float(s['Contacts'][f]) for s in sensors],phases=[[float(c[k][f]) for k in ['RegularPhaseValues','RegularAmplitudes','RegularFrequencies','RegularOffsets']] for c in phases]))
    result=dict(format='libanima-phase-example-1',begin=begin,end=begin+duration,names=NAMES,parents=parents,frames=records,source_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),root_definition='Ground-projected hips with heading from hips and shoulders; no root-heading Gaussian filter; standard (unmirrored) motion')
    output.write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(f'{len(records)} frames written to {output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('asset',type=Path);p.add_argument('output',type=Path);p.add_argument('--begin',type=float,default=4);p.add_argument('--duration',type=float,default=2)
    a=p.parse_args();prepare(a.asset,a.output,a.begin,a.duration)
