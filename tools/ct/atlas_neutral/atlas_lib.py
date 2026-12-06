from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
import os, glob
# The Google Drive "spine" folder: $SPINE_DRIVE, else the first Google Drive account under ~/Library/CloudStorage.
SPINE = os.environ.get('SPINE_DRIVE') or next(iter(sorted(glob.glob(os.path.expanduser('~/Library/CloudStorage/GoogleDrive-*/My Drive/spine')))), '')
A = SPINE + '/segmentation/atlas/meshes'
idx=json.load(open(A+'/index.json'))
fit=json.load(open('biomechanics_cache/atlas_fit_zanatomy/atlas_fit.json'))
M=np.array(fit['matrix_atlas_to_ct']).reshape(4,4)
_cache={}
def atlas(name):
    if name not in _cache:
        m=trimesh.load(A+'/'+idx[name]); v=np.asarray(m.vertices); _cache[name]=v@M[:3,:3].T+M[:3,3]
    return _cache[name]
def thin(v,cell=0.003):
    k=np.floor(v/cell).astype(np.int64); _,i=np.unique(k,axis=0,return_index=True); return v[np.sort(i)]
def sub(v,n=4000):
    v=thin(v)
    return v if len(v)<=n else v[np.random.default_rng(0).choice(len(v),n,replace=False)]
def kabsch(P,Q):
    pc,qc=P.mean(0),Q.mean(0); H=(P-pc).T@(Q-qc); U,_,Vt=np.linalg.svd(H); D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R=Vt.T@D@U.T; return R, qc-R@pc
def icp(src,dst,iters=60):
    src=sub(src); dst=sub(dst,8000)
    sc=np.sqrt(((src-src.mean(0))**2).sum(1).mean()/((dst-dst.mean(0))**2).sum(1).mean())
    dst=dst.mean(0)+(dst-dst.mean(0))*sc
    tree=cKDTree(dst); R=np.eye(3); t=dst.mean(0)-src.mean(0)
    for _ in range(iters):
        p=src@R.T+t; d,j=tree.query(p); keep=d<=np.quantile(d,0.9); R,t=kabsch(src[keep],dst[j[keep]])
    return R,t,np.sqrt((tree.query(src@R.T+t)[0]**2).mean())*1000,sc
def angle(R): return np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
def euler(R): return Ro.from_matrix(R).as_euler('xyz')
def axis(v):
    w,Vv=np.linalg.eigh(np.cov((v-v.mean(0)).T)); a=Vv[:,2]
    return a if a[2]>0 else -a
def swing(a,b):
    v=np.cross(a,b); c=a@b; k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+k+k@k/(1+c)
def icp_init(src,dst,R0,iters=80):
    src=sub(src); dst=sub(dst,8000)
    sc=np.sqrt(((src-src.mean(0))**2).sum(1).mean()/((dst-dst.mean(0))**2).sum(1).mean())
    dst=dst.mean(0)+(dst-dst.mean(0))*sc
    tree=cKDTree(dst); R=R0; t=dst.mean(0)-R0@src.mean(0)
    for _ in range(iters):
        p=src@R.T+t; d,j=tree.query(p); keep=d<=np.quantile(d,0.9); R,t=kabsch(src[keep],dst[j[keep]])
    return R,t,np.sqrt((tree.query(src@R.T+t)[0]**2).mean())*1000,sc
def icp_long(src,dst):
    best=None
    for tw in np.radians(np.arange(0,360,30)):
        a=axis(src); R0=swing(a,axis(dst))@Ro.from_rotvec(a*tw).as_matrix()
        r=icp_init(src,dst,R0)
        if best is None or r[2]<best[2]: best=r
    return best
