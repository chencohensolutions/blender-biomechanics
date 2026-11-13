import sys, json, numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S,TG,PO,OUT=sys.argv[1:5]
exec(open(f'{S}/atlas_lib.py').read())
cs=load_addon_module('chain_solver')
G=dict(np.load(TG)); P=G['P']; Pinv=np.linalg.inv(P); z=np.load(PO); names=list(z['names'])
def D(k):
    j=names.index(k); a,b=z['start'][j],z['end'][j]
    R0=cs.quat_to_matrix(a[3:]); R1=cs.quat_to_matrix(b[3:]); X=np.eye(4); X[:3,:3]=R1@R0.T; X[:3,3]=b[:3]-X[:3,:3]@a[:3]; return X
def tf(M,v): return v@M[:3,:3].T+M[:3,3]
V=dict(np.load(f'{S}/spine_verts.npz'))
mid=np.mean([tf(D('vertebrae_'+l),V[l])[:,0].mean() for l in ['T4','T8','L3']])
st=tf(D('sternum'),np.load(f'{S}/sternum_verts.npz')['sternum'])
def symplane(v):
    v=sub(v,6000); c=v.mean(0); p=v-c; tree=cKDTree(p)
    def cost(x):
        n=Ro.from_rotvec([0,x[1],x[0]]).apply([1.,0,0]); q=p-2*np.outer(p@n-x[2],n); d,_=tree.query(q); return np.mean(np.minimum(d,0.01)**2)
    b=min((minimize(cost,[y0,0,0],method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-13,maxiter=600)) for y0 in np.radians([-15,0,15])),key=lambda r:r.fun)
    n=Ro.from_rotvec([0,b.x[1],b.x[0]]).apply([1.,0,0]); return n, c+b.x[2]*n, np.sqrt(b.fun)*1000
n,pt,r=symplane(st); c=st.mean(0)
ex=np.array([1.,0,0]); v_=np.cross(n,ex); cc=n@ex; k=np.array([[0,-v_[2],v_[1]],[v_[2],0,-v_[0]],[-v_[1],v_[0],0]]); R=np.eye(3)+k+k@k/(1+cc)
A=np.eye(4); A[:3,:3]=R; A[:3,3]=c-R@c; newpt=R@(pt-c)+c; A[0,3]+=mid-newpt[0]
print(f'sternum: tilt/turn {np.degrees(np.arccos(np.clip(n@ex,-1,1))):.1f} deg, off midline {(pt[0]-mid)*1000:.1f} mm (mirror rms {r:.1f})')
G['sternum']=Pinv@A@D('sternum')
np.savez(OUT,**G)
