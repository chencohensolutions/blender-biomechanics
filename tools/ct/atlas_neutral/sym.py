import numpy as np, sys
from scipy.spatial import cKDTree
from scipy.optimize import minimize
d=np.load(sys.argv[1])
L=[f'C{i}' for i in range(1,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]+['sacrum']
res={}
def rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
for lv in L:
    v=d[lv]; c=v.mean(0); p=v-c
    if len(p)>6000: p=p[np.random.default_rng(0).choice(len(p),6000,replace=False)]
    tree=cKDTree(p)
    def cost(x):
        yaw,roll,off=x
        R=ry(roll)@rz(yaw)   # sagittal-plane normal n = R @ ex
        n=R@np.array([1.0,0,0])
        q=p-2*np.outer(p@n-off,n)
        dd,_=tree.query(q); return np.mean(np.minimum(dd,0.01)**2)
    best=None
    for y0 in np.radians([-20,-10,0,10,20]):
        r=minimize(cost,[y0,0,0],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-12,maxiter=400))
        if best is None or r.fun<best.fun: best=r
    yaw,roll,off=best.x
    res[lv]=(np.degrees(yaw),np.degrees(roll),off*1000,np.sqrt(best.fun)*1000)
    print(f'{lv:7s} yaw {np.degrees(yaw):6.1f} roll {np.degrees(roll):6.1f} planeoff {off*1000:5.1f}mm rms {np.sqrt(best.fun)*1000:.2f}',flush=True)
np.save(sys.argv[2], np.array([[*res[l]] for l in L]))
