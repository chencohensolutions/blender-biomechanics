import sys, json, numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S=sys.argv[1]
V={**dict(np.load(f'{S}/spine_verts.npz')), **dict(np.load(f'{S}/head_verts.npz'))}; DV=dict(np.load(f'{S}/disc_verts.npz'))
cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6'); piv=rc.centers_from_package(meta,arr)
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
chain=['sacrum']+list(reversed(L))
def plane(p):
    c=p.mean(0); w,E=np.linalg.eigh(np.cov((p-c).T)); n=E[:,0]; return (n if n[2]>0 else -n), c
def align(a,b):
    v=np.cross(a,b); c=a@b; k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+k+k@k/(1+c)
T={'sacrum':np.eye(4)}; report=[]
for lower,upper in zip(chain[:-1],chain[1:]):
    disc=f'disc_{upper}_{"S1" if lower=="sacrum" else lower}'
    R=np.eye(3)
    if disc in DV:
        d=cKDTree(DV[disc])
        U=V[upper][d.query(V[upper])[0]<2.5]; Lw=V[lower][d.query(V[lower])[0]<2.5]
        if len(U)>30 and len(Lw)>30:
            nU,cU=plane(U); nL,cL=plane(Lw)
            R=align(nU,nL)
            wedge=np.degrees(np.arccos(np.clip(nU@nL,-1,1)))
            e=Ro.from_matrix(R).as_euler('xyz',degrees=True)
            # front/back and left/right disc height difference before, over the endplate span
            ap=(np.ptp(Lw[:,1])); lat=np.ptp(Lw[:,0])
            report.append(f'{upper}-{lower}: endplates {wedge:4.1f} deg apart (front/back {e[0]:+5.1f}, side {e[1]:+5.1f}); disc height difference ~{np.radians(abs(e[0]))*ap*1000:3.1f} mm front-back, {np.radians(abs(e[1]))*lat*1000:3.1f} mm side')
    p=piv['vertebrae_'+upper]; M=np.eye(4); M[:3,:3]=R; M[:3,3]=p-R@p
    T[upper]=T[lower]@M
print('\n'.join(report))
out={'vertebrae_'+k:v for k,v in T.items() if k!='sacrum'}; out['skull']=T['C1']
np.savez(f'{S}/stack_targets.npz', **out)
pts={k:(T[k][:3,:3]@V[k].mean(0)+T[k][:3,3]) for k in L}
s0=V['sacrum'].mean(0)
print('C7 over sacrum: before', np.round((V['C7'].mean(0)-s0)[:2]*1000), 'after', np.round((pts['C7']-s0)[:2]*1000), '(x side, y front/back mm)')
