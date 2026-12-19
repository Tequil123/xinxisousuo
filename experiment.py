"""Fixed-budget augmentation study. Run from repository root; CPU only by default."""
import argparse, csv, gzip, hashlib, json, platform, time, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
POLICIES = ['clean', 'noise', 'photo', 'mixture']
FAMILIES = ['gaussian', 'brightness', 'contrast', 'blur', 'shift', 'occlusion']

def fetch(url, dest):
    if not dest.exists():
        print('DOWNLOAD', url, flush=True)
        urllib.request.urlretrieve(url, dest)
    return dest

def dataset(name):
    d = ROOT / 'data'; d.mkdir(exist_ok=True)
    if name == 'mnist':
        z = np.load(fetch('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz', d/'mnist.npz'))
        return [torch.tensor(z[k].copy()) for k in ['x_train','y_train','x_test','y_test']]
    out = []
    for split in ['train', 't10k']:
        for kind in ['images-idx3', 'labels-idx1']:
            fname = f'{split}-{kind}-ubyte.gz'
            p = fetch('https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'+fname, d/fname)
            b = gzip.decompress(p.read_bytes()); offset = 16 if 'images' in kind else 8
            a = np.frombuffer(b, np.uint8, offset=offset).copy()
            if offset == 16: a = a.reshape(-1,28,28)
            out.append(torch.tensor(a))
    return out

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                      nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(),nn.Linear(16*7*7,32),nn.ReLU(),nn.Linear(32,10))
    def forward(self,x): return self.head(self.features(x))

def augment(x, policy, gen):
    if policy == 'clean': return x
    n = len(x)
    choice = torch.randint(0,3,(n,1,1,1),generator=gen) if policy == 'mixture' else None
    noise = (x + torch.randn(x.shape,generator=gen)*torch.rand(n,1,1,1,generator=gen)*.3).clamp(0,1)
    factor = .4 + 1.2*torch.rand(n,1,1,1,generator=gen)
    offset = (torch.rand(n,1,1,1,generator=gen)-.5)*.4
    photo = ((x-x.mean((2,3),keepdim=True))*factor+x.mean((2,3),keepdim=True)+offset).clamp(0,1)
    if policy == 'noise': return noise
    if policy == 'photo': return photo
    return torch.where(choice==0,x,torch.where(choice==1,noise,photo))

def corrupt(x, family, severity, gen):
    j = severity-1
    if family == 'gaussian': return (x+torch.randn(x.shape,generator=gen)*[.1,.2,.3][j]).clamp(0,1)
    if family == 'brightness': return (x+[.15,.3,.45][j]).clamp(0,1)
    if family == 'contrast':
        m=x.mean((2,3),keepdim=True); return (m+(x-m)*[.65,.4,.2][j]).clamp(0,1)
    if family == 'blur': return F.avg_pool2d(x,[3,5,7][j],stride=1,padding=[1,2,3][j],count_include_pad=False)
    if family == 'shift':
        s=[2,4,6][j]; out=torch.zeros_like(x); out[:,:,s:,s:]=x[:,:,:-s,:-s]; return out
    if family == 'occlusion':
        out=x.clone(); size=[6,10,14][j]; start=(28-size)//2; out[:,:,start:start+size,start:start+size]=0; return out
    return x

@torch.no_grad()
def evaluate(model,x,y):
    model.eval(); correct=0; loss=0.; conf=[]; hits=[]
    for i in range(0,len(x),256):
        p=model(x[i:i+256]); target=y[i:i+256]; prob=p.softmax(1); c,pred=prob.max(1)
        hit=pred.eq(target); correct+=hit.sum().item(); loss+=F.cross_entropy(p,target,reduction='sum').item()
        conf.append(c); hits.append(hit)
    c=torch.cat(conf); h=torch.cat(hits).float(); ece=0.
    for lo in np.linspace(0,1,16)[:-1]:
        mask=(c>lo)&(c<=lo+1/15)
        if mask.any(): ece+=mask.float().mean().item()*abs(c[mask].mean().item()-h[mask].mean().item())
    return dict(accuracy=correct/len(x),nll=loss/len(x),ece=ece)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=5);p.add_argument('--train-size',type=int,default=10000)
    p.add_argument('--val-size',type=int,default=2000);p.add_argument('--test-size',type=int,default=3000)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--datasets',nargs='+',default=['mnist','fashion'])
    p.add_argument('--policies',nargs='+',default=POLICIES);p.add_argument('--out',default='results');p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    assert a.epochs > 0 and a.train_size > 0 and a.val_size > 0 and a.test_size > 0
    assert a.train_size+a.val_size <= 60000 and a.test_size <= 10000
    out=ROOT/a.out;out.mkdir(exist_ok=True); (out/'checkpoints').mkdir(exist_ok=True)
    config=dict(args=vars(a),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),parameters=sum(v.numel() for v in Net().parameters()))
    cp=out/'config.json'; source=Path(__file__).read_text()
    if cp.exists():
        if json.loads(cp.read_text()) != config or (out/'experiment_snapshot.py').read_text() != source:
            raise RuntimeError('Existing output has a different configuration or code; choose a new --out directory.')
    else:
        if list(out.glob('*.json')): raise RuntimeError('Output has results but no configuration; choose a new --out directory.')
        cp.write_text(json.dumps(config,indent=2));(out/'experiment_snapshot.py').write_text(source)
    for name in a.datasets:
        tr,ty,te,ey=dataset(name); perm=torch.randperm(len(tr),generator=torch.Generator().manual_seed(2026))
        ip=perm[:a.train_size];iv=perm[a.train_size:a.train_size+a.val_size]
        it=torch.randperm(len(te),generator=torch.Generator().manual_seed(2027))[:a.test_size]
        np.savez(out/f'{name}_indices.npz',train=ip.numpy(),val=iv.numpy(),test=it.numpy())
        x=tr[ip].float().unsqueeze(1)/255;y=ty[ip].long();vx=tr[iv].float().unsqueeze(1)/255;vy=ty[iv].long()
        tx=te[it].float().unsqueeze(1)/255;yt=ey[it].long()
        for seed in a.seeds:
            for policy in a.policies:
                dest=out/f'{name}_{seed}_{policy}.json'
                if dest.exists(): continue
                torch.manual_seed(seed); model=Net(); opt=torch.optim.Adam(model.parameters(),lr=.001)
                ordergen=torch.Generator().manual_seed(seed+1000);auggen=torch.Generator().manual_seed(seed+2000)
                history=[];best=float('inf');start=time.perf_counter();beststate=None
                for epoch in range(a.epochs):
                    model.train(); order=torch.randperm(len(x),generator=ordergen);loss_sum=0.
                    for idx in order.split(256):
                        opt.zero_grad();loss=F.cross_entropy(model(augment(x[idx],policy,auggen)),y[idx]);loss.backward();opt.step();loss_sum+=loss.item()*len(idx)
                    m=evaluate(model,vx,vy);history.append(dict(epoch=epoch+1,train_loss=loss_sum/len(x),**m))
                    if m['nll']<best:
                        best=m['nll'];beststate={k:v.detach().clone() for k,v in model.state_dict().items()};bestepoch=epoch+1
                    print(name,seed,policy,epoch+1,round(m['accuracy'],4),flush=True)
                elapsed=time.perf_counter()-start;model.load_state_dict(beststate)
                torch.save(beststate,out/'checkpoints'/f'{name}_{seed}_{policy}.pt')
                rows=[dict(family='clean',severity=0,**evaluate(model,tx,yt))]
                for family in FAMILIES:
                    for severity in [1,2,3]:
                        cg=torch.Generator().manual_seed(9000+FAMILIES.index(family)*10+severity)
                        rows.append(dict(family=family,severity=severity,**evaluate(model,corrupt(tx,family,severity,cg),yt)))
                result=dict(dataset=name,seed=seed,policy=policy,train_seconds=elapsed,best_epoch=bestepoch,history=history,metrics=rows)
                dest.write_text(json.dumps(result,indent=2));print('SAVED',dest.name,round(elapsed,1),flush=True)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'data').iterdir()) if p.is_file()}
    (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
