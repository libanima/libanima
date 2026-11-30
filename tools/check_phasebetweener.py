#!/usr/bin/env python3
"""Independent NumPy feature and mixture-of-experts reference for the supplied model.
This validation helper reads ONNX parameters; it does not use ONNX Runtime.
"""
import argparse,json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

def rotation(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def reference(model,example,output):
    d=json.loads(example.read_text());frames=d['frames'];start=round((d['begin']-frames[0]['time'])*30);end=start+round((d['end']-d['begin'])*30)
    current,target=frames[start],frames[end];r=rotation(current['root']['yaw']);tr=rotation(target['root']['yaw']);rp=np.array(current['root']['position']);tp=np.array(target['root']['position'])
    x=[]
    for k in range(13):
        f=frames[start+(k-6)*5]['root'];pos=tr.T@(np.array(f['position'])-tp);direction=tr.T@rotation(f['yaw'])[:,2];vel=tr.T@np.array(f['velocity']);x.extend([pos[0],pos[2],direction[0],direction[2],vel[0],vel[2],d['end']-d['begin']-(k-6)/6])
    for f in [current,target]:
        for m,v in zip(f['bones'],f['velocities']):
            m=np.array(m);x.extend(r.T@(m[:3,3]-rp));x.extend(r.T@m[:3,2]);x.extend(r.T@m[:3,1]);x.extend(r.T@v)
    for k in range(7):x.extend(frames[start+(k-6)*5]['contacts'])
    for k in range(13):
        for p,a,f,_ in frames[min(start,start+(k-6)*5)]['phases']:
            p+=max(0,(k-6)/6)*f;x.extend([a*np.sin(2*np.pi*p),a*np.cos(2*np.pi*p)])
    assert len(x)==784
    weights={t.name:numpy_helper.to_array(t) for t in onnx.load(model).graph.initializer}
    xn=(np.array(x,dtype=np.float32)-weights['Xnorm'][0])/weights['Xnorm'][1]
    def elu(v):return np.where(v>0,v,np.expm1(np.minimum(v,0)))
    gate=xn[654:]
    for k in [1,2]:gate=elu(weights[f'GW{k}']@gate+weights[f'Gb{k}'][:,0])
    gate=weights['GW3']@gate+weights['Gb3'][:,0];gate=np.exp(gate-gate.max());gate/=gate.sum()
    y=xn[:654]
    for k in [1,2,3]:
        w=np.tensordot(gate,weights[f'EW{k}'],axes=1);b=np.tensordot(gate,weights[f'Eb{k}'],axes=1)[:,0];y=w@y+b
        if k<3:y=elu(y)
    y=y*weights['Ynorm'][1]+weights['Ynorm'][0]
    output.write_text(json.dumps(dict(features=x,prediction=y.tolist(),weights=gate.tolist()),separators=(',',':'))+'\n')
    print('Independent reference written:',output)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('example',type=Path);p.add_argument('output',type=Path);a=p.parse_args();reference(a.model,a.example,a.output)
