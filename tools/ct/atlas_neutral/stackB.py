import sys, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
cs=load_addon_module('chain_solver'); cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
S,TG,PO,OUT=sys.argv[1:5]
G=dict(np.load(TG)); P=G['P']; Pinv=np.linalg.inv(P); z=np.load(PO); names=list(z['names'])
V=dict(np.load(f'{S}/spine_verts.npz')); DV=dict(np.load(f'{S}/disc_verts.npz'))
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6'); piv=rc.centers_from_package(meta,arr)
def D(k):
    j=names.index(k); a,b=z['start'][j],z['end'][j]
    R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); X=np.eye(4); X[:3,:3]=R1@R0.T; X[:3,3]=b[:3]-X[:3,:3]@a[:3]; return X
def tf(M,v): return v@M[:3,:3].T+M[:3,3]
def plane(p):
    c=p.mean(0); w,E=np.linalg.eigh(np.cov((p-c).T)); n=E[:,0]; return (n if n[2]>0 else -n)
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
chain=['sacrum']+list(reversed(L)); W={'sacrum':np.eye(4)}
for lower,upper in zip(chain[:-1],chain[1:]):
    disc=f'disc_{upper}_{lower}'; ang=0.0
    if disc in DV:
        d=cKDTree(DV[disc]); U=V[upper][d.query(V[upper])[0]<2.5]; Lw=V[lower][d.query(V[lower])[0]<2.5]
        nU=plane(tf(W[lower]@D('vertebrae_'+upper),U)); nL=plane(tf(W[lower]@D('vertebrae_'+lower),Lw))
        ang=np.arcsin(np.clip(np.cross(nU,nL)[1],-1,1))     # side tilt about the front-back axis
    p=tf(W[lower]@D('vertebrae_'+upper),np.array([piv['vertebrae_'+upper]]))[0]
    R=Ro.from_rotvec([0,ang,0]).as_matrix(); M=np.eye(4); M[:3,:3]=R; M[:3,3]=p-R@p
    W[upper]=M@W[lower]
    print(f'{upper}-{lower}: side tilt removed {np.degrees(ang):+.1f} deg')
for k in list(G):
    if k=='P': continue
    if k.startswith('vertebrae_'): lv=k[10:]
    elif k=='skull': lv='C1'
    elif k.startswith('rib_'): lv='T'+k.split('_')[-1]
    else: continue
    G[k]=Pinv@W[lv]@P@G[k]
np.savez(OUT,**G)
s0=tf(D('sacrum'),np.array([V['sacrum'].mean(0)]))[0]; c7=tf(W['C7']@D('vertebrae_C7'),np.array([V['C7'].mean(0)]))[0]
print('C7 sideways from sacrum after: %.0f mm'%((c7-s0)[0]*1000))
