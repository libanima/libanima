# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

"""Original algebraic ONNX fixture. No learned weights or training claim."""
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
out=Path(__file__).resolve().parents[1]/'assets'/'models'
out.mkdir(parents=True,exist_ok=True)
base=np.array([[0,1,0, 0,0,0,1, 1,1,1, 0,.5,0, 0,0,0,1, 1,1,1, .4,0,0, 0,0,0,1, 1,1,1]],dtype=np.float32)
projection=np.zeros((3,30),dtype=np.float32)
projection[:3,:3]=np.eye(3,dtype=np.float32)
inputs=[helper.make_tensor_value_info(n,TensorProto.FLOAT,[1,3]) for n in ('features','memory')]
outputs=[helper.make_tensor_value_info('pose',TensorProto.FLOAT,[1,30]),helper.make_tensor_value_info('memory_out',TensorProto.FLOAT,[1,3])]
constants=[numpy_helper.from_array(a,n) for n,a in [('half',np.array(.5,dtype=np.float32)),('projection',projection),('base',base)]]
nodes=[helper.make_node('Mul',['features','half'],['target_half']),helper.make_node('Mul',['memory','half'],['memory_half']),helper.make_node('Add',['target_half','memory_half'],['memory_out']),helper.make_node('MatMul',['memory_out','projection'],['offset']),helper.make_node('Add',['offset','base'],['pose'])]
model=helper.make_model(helper.make_graph(nodes,'recurrent_pose_fixture',inputs,outputs,constants),producer_name='libanima',opset_imports=[helper.make_opsetid('',17)])
model.ir_version=9
onnx.checker.check_model(model)
onnx.save(model,out/'recurrent_pose.onnx')
def transform(t):return dict(translation=t,rotation_xyzw=[0,0,0,1],scale=[1,1,1])
joints=[dict(name=n,parent=p,rest=transform(t),end_site=False,labels=[]) for n,p,t in [('root',-1,[0,1,0]),('neck',0,[0,.5,0]),('tip',1,[.4,0,0])]]
def tensor(n,s,meaning):return dict(name=n,type=0,shape=s,meaning=meaning)
contract=dict(format='libanima.inference-contract',version=1,interval=1/60,length_unit='m',up_axis='+Y',forward_axis='+Z',skeleton=dict(format='libanima.skeleton',version=1,joints=joints),inputs=[tensor('features',[1,3],'Desired root translation offset in metres'),tensor('memory',[1,3],'Previous filtered root offset')],outputs=[tensor('pose',[1,30],'Complete local translation, xyzw quaternion, and scale'),tensor('memory_out',[1,3],'Updated filtered root offset')],recurrent=[dict(input='memory',output='memory_out',type=0,shape=[1,3],bytes=[0]*12)],input_normalization={},output_normalization={})
(out/'recurrent_pose.json').write_text(json.dumps(contract,indent=2)+'\n')
(out/'provenance.json').write_text(json.dumps(dict(author='Original libanima fixture',license='MIT',producer='ONNX 1.17.0',purpose='Deterministic recurrent inference integration; no learned weights',equation='memory_out = 0.5 * features + 0.5 * memory; pose root = rest root + memory_out'),indent=2)+'\n')
