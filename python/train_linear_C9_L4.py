"""C9-D halo-based linear CNN-DeepONet, L4 -> L3.
Requires existing train_linear_L4.py and legacy_helpers.py in project root.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import scipy.sparse.linalg as sla
import torch
from torch import nn
from train_linear_L4 import problem
from legacy_helpers import patch_fourier_features, CoarseProjector, TorchFineEnergy

# (eta offset, xi offset), in grid order; eta increases with row index.
OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def stencil_features(A, M):
    n = A.shape[0]
    d = A.diagonal()
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError('Expected finite positive FEM diagonal')
    gy, gx = np.empty(n, int), np.empty(n, int)
    gy[M.ravel()], gx[M.ravel()] = np.indices(M.shape).reshape(2, -1)
    s = M.shape[0]
    coo = A.tocoo()
    for pos in (gx, gy):
        dist = (pos[coo.row] - pos[coo.col]) % s
        if np.any((np.minimum(dist, s-dist) > 1) & (coo.data != 0)):
            raise ValueError('Matrix contains entries outside periodic 3x3 stencil')
    rows = np.arange(n)
    features = [np.ones(n)]
    for dy, dx in OFFSETS:
        cols = M[(gy+dy)%s, (gx+dx)%s]
        features.append(np.asarray(A[rows, cols]).ravel()/d)
    return 1/d, np.stack(features), gy, gx


def halo_indices(M, ids, gy, gx):
    s = M.shape[0]
    H = np.stack([M[np.ix_((gy[k[0]]+np.arange(-2,34))%s,
                            (gx[k[0]]+np.arange(-2,34))%s)] for k in ids])
    if not np.array_equal(H[:,2:-2,2:-2].reshape(ids.shape), ids):
        raise ValueError('Halo ordering mismatch')
    return H


class LinearC9(nn.Module):
    def __init__(self, features, width=32):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(9,width,3,bias=False),
                                    nn.Conv2d(width,width,3,bias=False),
                                    nn.Conv2d(width,features,1,bias=False))
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, r_halo, trunk, stencil):
        z = self.branch(r_halo[:,None,:,:]*stencil[None,:,:,:])
        return (z.flatten(2).transpose(1,2)*trunk).sum(-1)


def correction(model, r, dinv, I, H, S, T):
    rn = r*dinv
    out = torch.zeros_like(r)
    for q in range(len(I)):
        out = out.index_copy(1,I[q],model(rn[:,H[q]],T[q],S[q]))
    return out


def fourier_modes(s):
    seen=set(); modes=[]
    for m in range(s):
        for n in range(s):
            if (m,n) in seen: continue
            partner=((-m)%s,(-n)%s)
            seen.update(((m,n),partner))
            modes.append((m,n,False))
            if partner!=(m,n): modes.append((m,n,True))
    assert len(modes)==s*s
    return modes


def normalized(A,E):
    R=(A@E.T).T
    en=np.einsum('bi,bi->b',E,R)
    if np.any(en<=0): raise ValueError('Nonpositive energy')
    scale=np.sqrt(en)[:,None]
    return R/scale,E/scale


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('matrix','coords','prolongation','verified-config','output-dir'):
        p.add_argument('--'+k,required=True)
    p.add_argument('--channels',type=int,default=32)
    p.add_argument('--fourier-modes',type=int,default=16)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--patience',type=int,default=35)
    p.add_argument('--seed',type=int,default=20261201)
    p.add_argument('--val',type=int,default=128)
    p.add_argument('--test',type=int,default=128)
    p.add_argument('--dtype',choices=['float32','float64'],default='float64')
    p.add_argument('--device',default='cpu')
    p.add_argument('--smoke-modes',type=int,default=0)
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.val,a.test)<1: p.error('Positive counts required')
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    dtype=getattr(torch,a.dtype); dev=torch.device(a.device)
    A,P,ids,M,xi,eta=problem(a); n=A.shape[0]; s=M.shape[0]
    if n!=4096 or P.shape!=(4096,1024) or ids.shape!=(4,1024): raise ValueError('Expected L4 -> L3 with four patches')
    dinv,S,gy,gx=stencil_features(A,M); H=halo_indices(M,ids,gy,gx)
    # S[:, H] is (9, patches, 36, 36); move patch axis first.
    def tensor(x): return torch.as_tensor(x,dtype=dtype,device=dev)
    S=tensor(S[:,H].transpose(1,0,2,3)); dinv=tensor(dinv)
    H=torch.as_tensor(H,device=dev); I=torch.as_tensor(ids,device=dev)
    T=tensor(np.stack([patch_fourier_features(xi[k],eta[k],a.fourier_modes) for k in ids]))
    print('Stencil channels:',S.shape,'Trunk:',T.shape,flush=True)
    proj=CoarseProjector(A,P); fine=TorchFineEnergy(A,proj,dtype,dev)
    model=LinearC9(T.shape[-1],a.channels).to(device=dev,dtype=dtype)
    def predict(r): return correction(model,r,dinv,I,H,S,T)
    def loss(R,E):
        r,e=tensor(R),tensor(E)
        return (fine(e-predict(r))/(e*r).sum(1)).mean()
    f=np.fft.fftfreq(s)*s; k2=f[:,None]**2+f[None,:]**2
    def mixtures(count):
        grid=rng.normal(size=(count,s,s)); decay=rng.uniform(0,2,size=(count,1,1))
        grid=np.fft.ifft2(np.fft.fft2(grid)*(1+k2)**(-decay/2)).real
        E=np.empty((count,n)); E[:,M.ravel()]=grid.reshape(count,n); return E
    val=normalized(A,mixtures(a.val)); test=normalized(A,rng.normal(size=(a.test,n)))
    modes=fourier_modes(s); j,i=np.indices(M.shape)
    if a.smoke_modes: modes=[modes[k] for k in rng.choice(len(modes),min(a.smoke_modes,len(modes)),replace=False)]
    def batch_modes(indices):
        E=np.empty((len(indices),n))
        for b,k in enumerate(indices):
            m,l,sine=modes[k]; phase=2*np.pi*(m*i+l*j)/s
            grid=np.sin(phase) if sine else np.cos(phase)
            E[b,M.ravel()]=grid.ravel()
        return normalized(A,E)
    print('Training directions:',len(modes),flush=True)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    best=float('inf'); stale=0; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); total=0.; order=rng.permutation(len(modes))
        for start in range(0,len(order),a.batch_size):
            idx=order[start:start+a.batch_size]; R,E=batch_modes(idx)
            opt.zero_grad(set_to_none=True); L=loss(R,E); L.backward(); opt.step()
            total+=float(L.detach())*len(idx)
        model.eval(); v=0.
        with torch.no_grad():
            for start in range(0,a.val,a.batch_size):
                R,E=(x[start:start+a.batch_size] for x in val); v+=float(loss(R,E))*len(R)
        v/=a.val; history.append([epoch,total/len(modes),v,a.lr])
        if v<best:
            best=v; stale=0
            torch.save(dict(state=model.state_dict(),width=a.channels,modes=a.fourier_modes,input_channels=9,training_patches=list(range(4)),complete_basis=not bool(a.smoke_modes),normalization='diagonal',stencil_offsets=OFFSETS,halo_width=2),out/'linear.pt')
        else: stale+=1
        print(f'epoch {epoch:4d} | train {total/len(modes):.6e} | val {v:.6e} | best {best:.6e}',flush=True)
        np.savetxt(out/'history.csv',history,delimiter=',',header='epoch,train_loss,val_loss,lr',comments='')
        if stale>=a.patience: break
    ck=torch.load(out/'linear.pt',map_location=dev,weights_only=True); model.load_state_dict(ck['state']); model.eval()
    AP=A@P; lu=sla.splu((P.T@AP).tocsc())
    def energy(E): return np.einsum('bi,bi->b',E,(A@E.T).T)
    def contraction(E):
        F=E-(P@lu.solve(AP.T@E.T)).T
        return np.sqrt(np.maximum(energy(F),0)/energy_ref)
    results={}
    with torch.no_grad():
        x,y=torch.randn(2,n,dtype=dtype,device=dev).split(1)
        lhs=predict(2*x-3*y); rhs=2*predict(x)-3*predict(y)
        results['linearity_defect']=float(torch.linalg.norm(lhs-rhs)/torch.linalg.norm(rhs).clamp_min(1e-30))
        for label,(R,E) in [('fourier_mixture',normalized(A,mixtures(a.test))),('gaussian',test)]:
            energy_ref=energy(E); D=np.concatenate([predict(tensor(R[k:k+a.batch_size])).cpu().numpy() for k in range(0,len(R),a.batch_size)])
            for name,delta in [('coarse_only',np.zeros_like(E)),('learned',D),('jacobi',(2/3)*R/A.diagonal())]:
                q=contraction(E-delta); results[label+'_'+name]=dict(mean=float(q.mean()),p95=float(np.quantile(q,.95)),max=float(q.max()))
    (out/'metrics.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))

if __name__=='__main__': main()
