import argparse, numpy as np, scipy.sparse as sp
from legacy_helpers import sha256_file
p=argparse.ArgumentParser(); p.add_argument('--matrix',required=True); p.add_argument('--coords',required=True); p.add_argument('--out',required=True); a=p.parse_args()
X=np.load(a.coords); n=len(X); side=int(np.sqrt(n)); assert side*side==n and side%32==0
xi=np.arctan2(X[:,2],X[:,0]); eta=np.arctan2(X[:,1],np.hypot(X[:,0],X[:,2])-2)
def idx(t):
    step=2*np.pi/side; k=np.rint(t/step).astype(int); assert np.max(np.abs(t-k*step))<1e-7; return k%side
ix,iy=idx(xi),idx(eta); assert len(np.unique(iy*side+ix))==n
M=np.empty((side,side),int); M[iy,ix]=np.arange(n)
A=sp.load_npz(a.matrix).tocoo(); assert A.shape==(n,n)
for v in (ix,iy):
    d=(v[A.row]-v[A.col])%side; assert np.all(np.isin(d,[0,1,side-1]))
# Patch IDs: xi blocks outer, eta blocks inner; verify against historical mapping before reuse.
parts=np.array([M[j:j+32,i:i+32].ravel() for i in range(0,side,32) for j in range(0,side,32)])
perm=parts.ravel(); np.savez(a.out,original_patch_indices=parts,aligned_patch_indices=parts,permutation=perm,inverse_permutation=np.argsort(perm),matrix_sha256=sha256_file(a.matrix),coords_sha256=sha256_file(a.coords),major_radius=2.)
print('Verified grid and stencil:',side,parts.shape)
