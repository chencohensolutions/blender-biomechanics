import sys, json, numpy as np, trimesh
from scipy.spatial import cKDTree
sys.path.insert(0,'tools')
from _addon_import import load_addon_module
S=sys.argv[1]; MODE=sys.argv[2]
import os, glob
# The Google Drive "spine" folder: $SPINE_DRIVE, else the first Google Drive account under ~/Library/CloudStorage.
SPINE = os.environ.get('SPINE_DRIVE') or next(iter(sorted(glob.glob(os.path.expanduser('~/Library/CloudStorage/GoogleDrive-*/My Drive/spine')))), '')
A = SPINE + '/segmentation/atlas/meshes'
idx=json.load(open(A+'/index.json'))
fit=json.load(open('biomechanics_cache/atlas_fit_zanatomy/atlas_fit.json'))
M=np.array(fit['matrix_atlas_to_ct']).reshape(4,4)
V=np.load(f'{S}/spine_verts.npz')
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]
aname={'C1':'Atlas (C1)','C2':'Axis (C2)'}
def atlas(name):
    m=trimesh.load(A+'/'+idx[name]); v=np.asarray(m.vertices); return v@M[:3,:3].T+M[:3,3]
def sub(v,n=4000):
    return v if len(v)<=n else v[np.random.default_rng(0).choice(len(v),n,replace=False)]
def kabsch(P,Q):
    pc,qc=P.mean(0),Q.mean(0); H=(P-pc).T@(Q-qc); U,_,Vt=np.linalg.svd(H); D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R=Vt.T@D@U.T; return R, qc-R@pc
def icp(src,dst,iters=60):
    """rigid transform moving src onto dst; dst scaled about its centroid to src's size first"""
    src=sub(src); dst=sub(dst,8000)
    sc=np.sqrt(((src-src.mean(0))**2).sum(1).mean()/((dst-dst.mean(0))**2).sum(1).mean())
    dst=dst.mean(0)+(dst-dst.mean(0))*sc
    tree=cKDTree(dst); R=np.eye(3); t=dst.mean(0)-src.mean(0)
    for _ in range(iters):
        p=src@R.T+t; d,j=tree.query(p); keep=d<=np.quantile(d,0.9)
        R,t=kabsch(src[keep],dst[j[keep]])
    rms=np.sqrt((tree.query(src@R.T+t)[0]**2).mean())*1000
    return R,t,rms,sc
rot={}
for lv in L+['sacrum']:
    a=atlas('Sacrum' if lv=='sacrum' else aname.get(lv,'Vertebra '+lv))
    R,t,rms,sc=icp(V[lv],a)
    ang=np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
    rot[lv]=R; print(f'{lv:6s} ICP rms {rms:4.1f} mm  rot {ang:5.1f} deg  atlas size x{1/sc:.2f}',flush=True)
if MODE=='standing':
    rot['sacrum']=np.load(f'{S}/pelvis_R.npy')
# pivots from the package (neutral)
cp=load_addon_module('chain_package'); rc=load_addon_module('rotation_center')
meta,arr=cp.load_package('biomechanics_cache/ct_chain_package_fullbody_6')
piv=rc.centers_from_package(meta,arr)
chain=['sacrum']+list(reversed(L))  # bottom-up
SMOOTH={}
if MODE=='standing':
    from scipy.spatial.transform import Rotation as Ro
    ang=[]
    for lower,upper in zip(chain[:-1],chain[1:]):
        q=Ro.from_matrix(rot[lower].T@rot[upper]).as_quat(); ang.append(2*np.arctan2(q[0],q[3]))
    ang=np.array(ang)
    # per-level fits are noisy (2-3 deg) and C6 is a partial mesh: smooth over 5 levels (sum kept
    # per region) so the curve, not the noise, is copied
    k=np.ones(5)/5; sm=np.convolve(np.pad(ang,2,mode='edge'),k,mode='valid'); sm*=ang.sum()/sm.sum() if abs(sm.sum())>1e-9 else 1
    for (lower,upper),a in zip(zip(chain[:-1],chain[1:]),sm): SMOOTH[upper]=a
    print('sagittal per level deg', np.round(np.degrees(ang),1)); print('smoothed', np.round(np.degrees(sm),1))
T={'sacrum':np.eye(4)}
for lower,upper in zip(chain[:-1],chain[1:]):
    dR=rot[lower].T@rot[upper]            # atlas-vs-CT rotation of upper relative to lower
    if MODE=='coronal':
        # swing-twist about the lateral (x) axis: drop the flexion/extension twist, keep side bend + axial turn
        from scipy.spatial.transform import Rotation as Ro
        q=Ro.from_matrix(dR).as_quat()  # x,y,z,w
        tw=np.array([q[0],0,0,q[3]]); tw/=np.linalg.norm(tw)
        dR=(Ro.from_quat(q)*Ro.from_quat(tw).inv()).as_matrix()
    elif MODE=='standing':
        # keep only the flexion/extension (twist about x) from the atlas; the scan keeps its own
        # side bend and axial turn at every level
        from scipy.spatial.transform import Rotation as Ro
        dR=Ro.from_rotvec([SMOOTH[upper],0,0]).as_matrix()
    c=piv['vertebrae_'+upper]
    Rot=np.eye(4); Rot[:3,:3]=dR; Rot[:3,3]=c-dR@c
    T[upper]=T[lower]@Rot
    ang=np.degrees(np.arccos(np.clip((np.trace(dR)-1)/2,-1,1)))
    print(f'  {upper:4s} relative change {ang:4.1f} deg, moves {np.linalg.norm(T[upper][:3,:3]@V[upper].mean(0)+T[upper][:3,3]-V[upper].mean(0))*1000:5.1f} mm')
np.savez(f'{S}/atlas_targets_{MODE}.npz', **{'vertebrae_'+k:v for k,v in T.items() if k!='sacrum'})
