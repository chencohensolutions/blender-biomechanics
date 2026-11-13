import sys, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
cs=load_addon_module('chain_solver')
S=sys.argv[1]
V=dict(np.load(f'{S}/spine_verts.npz')); DV=dict(np.load(f'{S}/disc_verts.npz'))
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
chain=['sacrum']+list(reversed(L))
def plane(p):
    c=p.mean(0); w,E=np.linalg.eigh(np.cov((p-c).T)); n=E[:,0]; return (n if n[2]>0 else -n), c
for f in sys.argv[2:]:
    z=np.load(f) if f!='scan' else np.load(sys.argv[3]); names=list(z['names'])
    def M(k):
        if f=='scan': return np.eye(4)
        j=names.index('sacrum' if k=='sacrum' else 'vertebrae_'+k); a,b=z['start'][j],z['end'][j]
        R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); X=np.eye(4); X[:3,:3]=R1@R0.T; X[:3,3]=b[:3]-X[:3,:3]@a[:3]; return X
    side=[];slip=[]
    for lower,upper in zip(chain[:-1],chain[1:]):
        disc=f'disc_{upper}_{"S1" if lower=="sacrum" else lower}'
        if disc not in DV or lower=='sacrum': continue
        d=cKDTree(DV[disc]); U=V[upper][d.query(V[upper])[0]<2.5]; Lw=V[lower][d.query(V[lower])[0]<2.5]
        Mu,Ml=M(upper),M(lower); U=U@Mu[:3,:3].T+Mu[:3,3]; Lw=Lw@Ml[:3,:3].T+Ml[:3,3]
        nU,cU=plane(U); nL,cL=plane(Lw)
        side.append(np.degrees(np.arcsin(np.cross(nU,nL)[1])))
        slip.append((cU-cL)[0]*1000)
    side=np.array(side); slip=np.array(slip)
    print(f"{f.split('/')[-1]:22s} side tilt between neighbours: mean |{np.abs(side).mean():.1f}| deg, max {np.abs(side).max():.1f};  sideways slip: mean |{np.abs(slip).mean():.1f}| mm, max {np.abs(slip).max():.1f}")
