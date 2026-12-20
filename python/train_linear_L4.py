"""Linear CNN-DeepONet: full Fourier error basis, projected two-grid loss."""
import argparse, json, math
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from legacy_helpers import (sha256_file, energy, CoarseProjector, TorchFineEnergy,
    patch_fourier_features, normalize_patch_angle, metric_planes, make_loader,
    assemble_patch_correction, fit_model)

class LinearSmoother(nn.Module):
    def __init__(self, features, width, channels):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(channels,width,3,padding=1,padding_mode="circular",bias=False),
            nn.Conv2d(width,width,3,padding=1,padding_mode="circular",bias=False),
            nn.Conv2d(width,features,1,bias=False))
        nn.init.zeros_(self.branch[-1].weight)
    def forward(self,r,trunk,metric):
        x=r.reshape(-1,1,32,32)
        if self.branch[0].in_channels==3:
            x=torch.cat((x,x*metric.unsqueeze(0)),dim=1)
        return (self.branch(x).flatten(2).transpose(1,2)*trunk).sum(-1)

def real_fourier_basis(M):
    """One constant/Nyquist cosine per self-conjugate mode; cos/sin otherwise."""
    s=M.shape[0]; j,i=np.indices(M.shape); seen=set(); rows=[]
    for m in range(s):
        for n in range(s):
            if (m,n) in seen: continue
            partner=((-m)%s,(-n)%s); seen.update(((m,n),partner))
            phase=2*np.pi*(m*i+n*j)/s
            for grid in ([np.cos(phase)] if partner==(m,n) else [np.cos(phase),np.sin(phase)]):
                v=np.empty(s*s); v[M.ravel()]=grid.ravel(); rows.append(v/np.linalg.norm(v))
    E=np.stack(rows); assert E.shape==(s*s,s*s)
    return E

def normalized(A,E):
    en=energy(A,E)
    if np.any(en<=0): raise ValueError('Nonpositive energy; SPD A required')
    E=E/np.sqrt(en)[:,None]
    return (A@E.T).T,E

def problem(a):
    A=sp.load_npz(a.matrix).tocsr().astype(float); P=sp.load_npz(a.prolongation).tocsr().astype(float); X=np.load(a.coords); n=len(X); s=math.isqrt(n)
    if A.shape!=(n,n) or P.shape!=(n,n//4) or s*s!=n: raise ValueError('Incompatible A/X/P')
    if np.max(np.abs((A-A.T).data),initial=0)>1e-8: raise ValueError('Nonsymmetric A')
    with np.load(a.verified_config) as z:
        if str(z['matrix_sha256'].item())!=sha256_file(a.matrix) or str(z['coords_sha256'].item())!=sha256_file(a.coords): raise ValueError('Mapping hash mismatch')
        ids=z['aligned_patch_indices']
    if ids.shape!=(n//1024,1024) or not np.array_equal(np.sort(ids.ravel()),np.arange(n)): raise ValueError('Invalid patch partition')
    xi=np.arctan2(X[:,2],X[:,0]); eta=np.arctan2(X[:,1],np.hypot(X[:,0],X[:,2])-2)
    if not np.allclose(np.hypot(np.hypot(X[:,0],X[:,2])-2,X[:,1]),1,atol=1e-8): raise ValueError('Expected R=2, r=1')
    ix=np.rint(xi*s/(2*np.pi)).astype(int)%s; iy=np.rint(eta*s/(2*np.pi)).astype(int)%s
    if len(np.unique(iy*s+ix))!=n: raise ValueError('Nonunique grid mapping')
    M=np.empty((s,s),int); M[iy,ix]=np.arange(n)
    for row in ids:
        if not np.all((np.diff(ix[row].reshape(32,32),axis=1)%s)==1) or not np.all((np.diff(iy[row].reshape(32,32),axis=0)%s)==1): raise ValueError('Patch ordering mismatch')
    return A,P,ids,M,xi,eta


def assemble_halo_correction(model, r, I, T, active, H, G):
    import torch.nn.functional as F

    d = torch.zeros_like(r)

    for q in active:
        z = r[:, H[q]].unsqueeze(1) * G[q].unsqueeze(0)

        for layer in model.branch:
            z = F.conv2d(
                z, layer.weight, bias=None, padding=0
            )

        local = (
            z.flatten(2).transpose(1, 2) * T[q]
        ).sum(-1)

        d = d.index_copy(1, I[q], local)

    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['matrix','coords','prolongation','verified-config','output-dir']: p.add_argument('--'+k,required=True)
    p.add_argument('--input-channels',type=int,choices=[1,3],default=3); p.add_argument('--channels',type=int,default=32); p.add_argument('--fourier-modes',type=int,default=16)
    p.add_argument('--train-patches',default='1,2,3,4'); p.add_argument('--epochs',type=int,default=200); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--patience',type=int,default=35); p.add_argument('--seed',type=int,default=20261201); p.add_argument('--val',type=int,default=128); p.add_argument('--test',type=int,default=128); p.add_argument('--device',default='cpu'); p.add_argument('--dtype',choices=['float32','float64'],default='float64'); p.add_argument('--smoke-modes',type=int,default=0,help='Debug only: incomplete basis'); p.add_argument('--checkpoint',help='Evaluate saved model without retraining'); a=p.parse_args(); a.init_checkpoint=None
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); dtype=getattr(torch,a.dtype); dev=torch.device(a.device)
    A,P,ids,M,xi,eta=problem(a); n=A.shape[0]
    if n != 4096 or P.shape != (4096,1024): raise ValueError("Expected L4 -> L3")
    proj=CoarseProjector(A,P)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True) if a.checkpoint else None
    if ck:
        a.channels=ck['width']; a.fourier_modes=ck['modes']; a.input_channels=ck['input_channels']; dtype=ck['state']['branch.0.weight'].dtype
    T=torch.as_tensor(np.stack([patch_fourier_features(xi[k],eta[k],a.fourier_modes) for k in ids]),dtype=dtype,device=dev)
    G=metric_planes(eta,ids,dtype,dev); I=torch.as_tensor(ids,device=dev); active=[int(k)-1 for k in a.train_patches.split(',')]
    if len(set(active))!=len(active) or any(k<0 or k>=len(ids) for k in active): raise ValueError('Invalid training patches')

    gy = np.empty(n, dtype=int)
    gx = np.empty(n, dtype=int)

    gy[M.ravel()], gx[M.ravel()] = (
        np.indices(M.shape).reshape(2, -1)
    )

    s = M.shape[0]
    halos = []

    for k in ids:
        yy = (gy[k[0]] + np.arange(-2, 34)) % s
        xx = (gx[k[0]] + np.arange(-2, 34)) % s

        halo = M[np.ix_(yy, xx)]

        if not np.array_equal(
            halo[2:-2, 2:-2].ravel(), k
        ):
            raise ValueError("Halo ordering mismatch")

        halos.append(halo)

    halos = np.stack(halos)

    H = torch.as_tensor(
        halos, dtype=torch.long, device=dev
    )

    eta_halo = eta[halos]
    g2 = 2 + np.cos(eta_halo)

    G_halo = torch.as_tensor(
        np.stack([
            np.ones_like(g2),
            3/g2 - 2,
            g2 - 2
        ], axis=1),
        dtype=dtype,
        device=dev
    )

    if a.input_channels != 3:
        raise ValueError("C3 requires three channels")

    print("Halo mapping:", H.shape, flush=True)
    print("Geometry channels:", G_halo.shape, flush=True)
    print("Active patches:", active, flush=True)

    # Random Fourier combinations with varying spectral decay, independent of training basis.
    def mixtures(count):
        s=M.shape[0]; f=np.fft.fftfreq(s)*s; k2=f[:,None]**2+f[None,:]**2
        grid=rng.normal(size=(count,s,s)); decay=rng.uniform(0,2,size=(count,1,1)); grid=np.fft.ifft2(np.fft.fft2(grid)* (1+k2)**(-decay/2)).real
        E=np.empty((count,n)); E[:,M.ravel()]=grid.reshape(count,n); return E
    val=normalized(A,mixtures(a.val)); test=normalized(A,rng.normal(size=(a.test,n)))
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    if not ck:
        if n!=4096: raise ValueError('Train on L4 (4096 DoFs)')
        E=real_fourier_basis(M)
        if a.smoke_modes: E=E[rng.choice(n,min(n,a.smoke_modes),replace=False)]
        train=normalized(A,E); del E
        print('Training directions:',len(train[0]),flush=True)
    model=LinearSmoother(T.shape[-1],a.channels,a.input_channels).to(device=dev,dtype=dtype)
    if ck: model.load_state_dict(ck['state'])
    else:
        fine=TorchFineEnergy(A,proj,dtype,dev)
        def loss(r,e):
            d=assemble_halo_correction(model,r,I,T,active,H,G_halo)
            return (fine(e-d)/(e*r).sum(1)).mean()
        state,best,history=fit_model(a,model,loss,make_loader(train,a.batch_size,dtype,True),make_loader(val,a.batch_size,dtype,False),dev)
        torch.save(dict(state=state,width=a.channels,modes=a.fourier_modes,input_channels=a.input_channels,training_patches=active,complete_basis=not bool(a.smoke_modes),training_dofs=n,halo_width=2,boundary_treatment='global_periodic_halo'),out/'linear.pt')
        np.savetxt(out/'history.csv',history,delimiter=',',header='epoch,train_loss,val_loss,lr',comments='')
    model.eval(); results={}
    with torch.no_grad():
        x=torch.randn(2,1024,dtype=dtype,device=dev); f=lambda r:model(r,T[0],G[0]); lhs=f(2*x[:1]-3*x[1:]); rhs=2*f(x[:1])-3*f(x[1:]); defect=float(torch.linalg.norm(lhs-rhs)/torch.linalg.norm(rhs).clamp_min(1e-30)); print('Linearity defect:',defect); results['linearity_defect']=defect
        for label,(R,E) in [('fourier_mixture',normalized(A,mixtures(a.test))),('gaussian',test)]:
            D=np.zeros_like(E)
            for start in range(0,len(E),a.batch_size):
                r=torch.as_tensor(R[start:start+a.batch_size],dtype=dtype,device=dev); D[start:start+len(r)]=assemble_halo_correction(model,r,I,T,range(len(ids)),H,G_halo).cpu().numpy()
            for name,d in [('coarse_only',np.zeros_like(E)),('learned',D),('jacobi',(2/3)*R/A.diagonal())]+[(f'patch_{i+1}',np.where(np.isin(np.arange(n),k)[None,:],D,0)) for i,k in enumerate(ids)]:
                q=np.sqrt(np.maximum(energy(A,proj.project(E-d)),0)/energy(A,E)); results[label+'_'+name]=dict(mean=float(q.mean()),p95=float(np.quantile(q,.95)),max=float(q.max()))
    (out/'metrics.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
if __name__=='__main__': main()
