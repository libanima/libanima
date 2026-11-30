# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

"""Generate our analytic interchange fixture. Not needed to build or run tests."""
from pathlib import Path
import struct,json,base64,zlib,copy
root=Path(__file__).parent/'assets';blob=bytearray();views=[];acc=[]
def view(b,stride=None):
 while len(blob)%4:blob.append(0)
 v={'buffer':0,'byteOffset':len(blob),'byteLength':len(b)}
 if stride:v['byteStride']=stride
 views.append(v);blob.extend(b);return len(views)-1
def accessor(data,typ='VEC3',ctype=5126,count=None,normalized=False):
 dim={'SCALAR':1,'VEC3':3,'VEC4':4,'VEC2':2,'MAT4':16}[typ];fmt={5126:'f',5121:'B',5123:'H'}[ctype]
 idx=view(struct.pack('<'+fmt*len(data),*data));a={'bufferView':idx,'componentType':ctype,'count':count if count is not None else len(data)//dim,'type':typ}
 if normalized:a['normalized']=True
 acc.append(a);return len(acc)-1
inter=view(struct.pack('<18f',0,0,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,1),24)
sp_i=view(b'\x02');sp_v=view(struct.pack('<3f',0,1,0));acc.extend([{'bufferView':inter,'componentType':5126,'count':3,'type':'VEC3','min':[0,0,0],'max':[1,1,0],'sparse':{'count':1,'indices':{'bufferView':sp_i,'componentType':5121},'values':{'bufferView':sp_v}}},{'bufferView':inter,'byteOffset':12,'componentType':5126,'count':3,'type':'VEC3'}]);pos,norm=0,1
uv=accessor([0,0,1,0,0,1],'VEC2');ji=accessor([0,1,0,0]*3,'VEC4',5121);we=accessor([128,127,0,0]*3,'VEC4',5121,normalized=True)
indices=accessor([0,1,2],'SCALAR',5123);ib=accessor([1,0,0,0,0,1,0,0,0,0,1,0,0,-1,0,1]+[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],'MAT4')
morph=accessor([0,0,1]*3);t=accessor([.25,1],'SCALAR');trans=accessor([0,0,0,2,0,0]);rt=accessor([0,1],'SCALAR');q=2**-.5;rot=accessor([0]*4+[0,0,0,1]+[0]*4+[0]*4+[0,0,q,q]+[0]*4,'VEC4');mt=accessor([0,.5,1],'SCALAR');mv=accessor([0,.5,1],'SCALAR')
def chunk(k,data):return struct.pack('>I',len(data))+k+data+struct.pack('>I',zlib.crc32(k+data)&0xffffffff)
png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',1,2,8,6,0,0,0))+chunk(b'IDAT',zlib.compress(b'\x00\xff\x00\x00\xff\x00\x00\x00\xff\xff'))+chunk(b'IEND',b'')
doc={'asset':{'version':'2.0','generator':'libanima analytic test fixture'},'buffers':[{'uri':'analytic.bin','byteLength':len(blob)}],'bufferViews':views,'accessors':acc,'nodes':[{'name':'root','children':[1]},{'name':'joint','translation':[0,1,0]},{'name':'mesh','mesh':0,'skin':0,'translation':[100,0,0]}],'scenes':[{'nodes':[0,2]}],'scene':0,'skins':[{'joints':[1,0],'inverseBindMatrices':ib}],'meshes':[{'weights':[.2],'primitives':[{'attributes':{'POSITION':pos,'NORMAL':norm,'TEXCOORD_0':uv,'JOINTS_0':ji,'WEIGHTS_0':we},'indices':indices,'targets':[{'POSITION':morph}],'material':0}]}],'materials':[{'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':.8},'doubleSided':True}],'textures':[{'source':0}],'images':[{'uri':'data:image/png;base64,'+base64.b64encode(png).decode()}],'animations':[{'name':'analytic','samplers':[{'input':t,'output':trans},{'input':rt,'output':rot,'interpolation':'CUBICSPLINE'},{'input':mt,'output':mv,'interpolation':'STEP'}],'channels':[{'sampler':0,'target':{'node':0,'path':'translation'}},{'sampler':1,'target':{'node':1,'path':'rotation'}},{'sampler':2,'target':{'node':2,'path':'weights'}}]}]}
(root/'analytic.bin').write_bytes(blob);(root/'analytic.gltf').write_text(json.dumps(doc,indent=2)+'\n')
data_uri=copy.deepcopy(doc);data_uri['buffers'][0]['uri']='data:application/octet-stream;base64,'+base64.b64encode(blob).decode();(root/'analytic-data.gltf').write_text(json.dumps(data_uri)+'\n')
binary=copy.deepcopy(doc);del binary['buffers'][0]['uri'];im=view(png);binary['bufferViews']=views;binary['images']=[{'bufferView':im,'mimeType':'image/png'}];binary['buffers'][0]['byteLength']=len(blob)
j=json.dumps(binary,separators=(',',':')).encode();j+=b' '*((-len(j))%4);blob+=b'\x00'*((-len(blob))%4)
out=struct.pack('<3I',0x46546c67,2,12+8+len(j)+8+len(blob))+struct.pack('<2I',len(j),0x4e4f534a)+j+struct.pack('<2I',len(blob),0x004e4942)+blob;(root/'analytic.glb').write_bytes(out)
