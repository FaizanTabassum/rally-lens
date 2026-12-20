"""Local importer for pinned RacketVision tensors. Ignore checkpoint metadata and optimizer objects."""
import hashlib, io, pickle, sys, zipfile
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]/"data/vision"
class Skip:
    def __init__(self,*args,**kwargs):pass
    def __setstate__(self,state):pass
    def __setitem__(self,*args):pass
    def append(self,*args):pass

def desc(storage,offset,shape,strides,*args):
    return (storage,offset,shape,strides)

class TensorMetadata(pickle.Unpickler):
    def find_class(self,mod,key):
        if (mod,key)==('collections','OrderedDict'):return OrderedDict
        if (mod,key)==('torch._utils','_rebuild_tensor_v2'):return desc
        if mod=='torch' and key in {'FloatStorage','LongStorage','HalfStorage'}:return key
        return Skip
    def persistent_load(self,ref):
        return ref

def weights(kind):
    file,sha={'pose':('pose-weights.pth','faab22d4c8753759a6c6d4b48241e97b560f5a1b4374ba5cd4074932801a51e2'),
              'det':('detector.pth','e6ad74371259d844b11529a64b09052edaec4277ce9ebeeca64d77b9131a19cd')}[kind]
    p=ROOT/file
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError('unexpected checkpoint')
    with zipfile.ZipFile(p) as z:
        k=next(f for f in z.namelist() if f.endswith('/data.pkl'))
        state=TensorMetadata(io.BytesIO(z.read(k))).load()['state_dict']
        for key,(storage,offset,shape,strides) in state.items():
            if key.endswith('num_batches_tracked'):continue
            assert storage[1]=='FloatStorage' and offset==0
            a=np.frombuffer(z.read(k[:-4]+'/'+str(storage[2])),'<f').reshape(shape)
            yield key,torch.from_numpy(a.copy())

class RacketNet(torch.nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.w=dict(weights(kind))
        for i,t in enumerate(self.w.values()):self.register_buffer('w'+str(i),t)

    def layer(self,x,key,stride=1,depth=False):
        w=self.w
        a=w[key+'.conv.weight']
        b=key+'.bn.'
        y=F.conv2d(x,a,stride=stride,padding=a.shape[-1]//2,groups=a.shape[0] if depth else 1)
        return F.silu(F.batch_norm(y,w[b+'running_mean'],w[b+'running_var'],w[b+'weight'],w[b+'bias']))

    def splitblock(self,x,key,n,skip=False):
        stem=self.layer(x,key+'.main_conv')
        for i in range(n):
            pre=key+'.blocks.'+str(i)
            y=self.layer(stem,pre+'.conv1')
            y=self.layer(y,pre+'.conv2.depthwise_conv',depth=True)
            y=self.layer(y,pre+'.conv2.pointwise_conv')
            stem=stem+y if skip else y
        y=torch.cat((stem,self.layer(x,key+'.short_conv')),dim=1)
        att=key+'.attention.fc'
        if att+'.weight' in self.w:
            s=F.conv2d(y.mean((2,3),keepdim=True),self.w[att+'.weight'],self.w[att+'.bias'])
            y=y*F.hardsigmoid(s)
        return self.layer(y,key+'.final_conv')

    def forward(self,x):
        for i in range(3):
            x=self.layer(x,f'backbone.stem.{i}',2 if not i else 1)
        levels=[]
        for i,n in enumerate((2,4,4,2),1):
            base=f'backbone.stage{i}.'
            x=self.layer(x,base+'0',2)
            if i==4:
                x=self.layer(x,base+'1.conv1')
                x=self.layer(torch.cat([x]+[F.max_pool2d(x,k,1,k//2) for k in [5,9,13]],1),base+'1.conv2')
            x=self.splitblock(x,base+('2' if i==4 else '1'),n,i!=4)
            if i>=2:levels.append(x)
        if self.kind=='pose':return self.pose(x)
        return self.detect(levels)

    def pose(self,x):
        w=self.w
        def norm(a,name):
            return F.normalize(a,dim=-1)*a.shape[-1]**.5*w['head.'+name+'.g']
        y=F.conv2d(x,w['head.final_layer.weight'],w['head.final_layer.bias'],padding=3).flatten(2)
        y=F.linear(norm(y,'mlp.0'),w['head.mlp.1.weight'])
        h=F.silu(F.linear(norm(y,'gau.ln'),w['head.gau.uv.weight']))
        a,b,c=h.split((512,512,128),dim=2)
        q,k=(c.unsqueeze(2)*w['head.gau.gamma']+w['head.gau.beta']).unbind(2)
        gate=F.relu((q@k.transpose(1,2))/(128**.5)).square()
        y=y*w['head.gau.res_scale.scale']+F.linear(a*(gate@b),w['head.gau.o.weight'])
        return F.linear(y,w['head.cls_x.weight']),F.linear(y,w['head.cls_y.weight'])

    def detect(self,levels):
        inner=[levels[-1]]
        for i,x in enumerate(levels[-2::-1]):
            inner[0]=self.layer(inner[0],f'neck.reduce_layers.{i}')
            merged=torch.cat([F.interpolate(inner[0],scale_factor=2),x],1)
            inner.insert(0,self.splitblock(merged,f'neck.top_down_blocks.{i}',2))
        out=[inner[0]]
        for i,skip in enumerate(inner[1:]):
            y=self.layer(out[-1],f'neck.downsamples.{i}',2)
            out.append(self.splitblock(torch.cat((y,skip),1),f'neck.bottom_up_blocks.{i}',2))
        preds=[]
        for i,x in enumerate(out):
            x=self.layer(x,f'neck.out_convs.{i}')
            for task in ('cls','reg'):
                y=x
                for j in (0,1):y=self.layer(y,f'bbox_head.{task}_convs.{i}.{j}')
                name=f'bbox_head.rtm_{task}.{i}'
                y=F.conv2d(y,self.w[name+'.weight'],self.w[name+'.bias'])
                preds.append(y.sigmoid()[:,:1] if task=='cls' else y.exp()*(8<<i))
        return tuple(preds)

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('det','pose'):
        raise SystemExit('Usage: python -m research.convert_rackets {det,pose}')
    import onnxruntime as ort
    torch.set_num_threads(3)
    kind=sys.argv[1]
    net=RacketNet(kind).eval()
    x=torch.randn(1,3,*((256,256) if kind=='pose' else (384,640)))
    path=ROOT/('racket-'+kind+'.onnx')
    with torch.no_grad():
        outputs=net(x)
        print([tuple(t.shape) for t in outputs])
        torch.onnx.export(net,x,str(path),dynamo=False,input_names=['image'],opset_version=17)
        session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
        for ref,res in zip(outputs,session.run(None,{'image':x.numpy()})):
            np.testing.assert_allclose(ref.numpy(),res,rtol=.001,atol=.0004)
