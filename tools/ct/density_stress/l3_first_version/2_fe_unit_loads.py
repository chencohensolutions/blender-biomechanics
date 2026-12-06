"""L3 inverse remodelling: which habitual loads best explain the CT density, and where L3 is compressed / stretched."""
import numpy as np, time, sys
from scipy.ndimage import map_coordinates, label, binary_fill_holes
import scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import nnls
H=float(sys.argv[1]) if len(sys.argv)>1 else 1.5
g=np.load('l3_grid.npz'); hu1=g['hu']; sdf1=g['sdf']; o=g['origin']
# element grid at H mm
n=np.floor((np.array(hu1.shape)-1)*1.0/H).astype(int)
ijk=np.indices(n).reshape(3,-1).T
cent=(ijk+0.5)*H  # mm in 1mm-grid index units (h=1)
sd=map_coordinates(sdf1,cent.T,order=1,cval=99); HUe=map_coordinates(hu1,cent.T,order=1,cval=-1000)
inside=(sd<0).reshape(n)
lab,k=label(inside); sizes=np.bincount(lab.ravel()); sizes[0]=0; inside=lab==sizes.argmax()
E_idx=np.argwhere(inside); ne=len(E_idx)
hu=HUe.reshape(n)[inside]
rho=np.clip(0.0008*hu,0.02,1.4)            # g/cm3 K2HPO4-equivalent (phantomless guess)
E=np.clip(-34.7+3230*rho,20,None)          # MPa, Kopperdahl & Keaveny vertebral law
# nodes
corner=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
allnodes=(E_idx[:,None,:]+corner[None]).reshape(-1,3)
uniq,inv=np.unique(allnodes,axis=0,return_inverse=True); conn=inv.reshape(ne,8); nn=len(uniq)
X=uniq*H+o  # LPS mm
print(f'H={H} elems {ne} nodes {nn} dof {3*nn}')
# reference hex8 stiffness (E=1, nu=0.3)
nu=0.3; lam=nu/((1+nu)*(1-2*nu)); mu=0.5/(1+nu)
D=np.zeros((6,6)); D[:3,:3]=lam; D[np.arange(3),np.arange(3)]+=2*mu; D[3:,3:]=np.eye(3)*mu
s=np.array([-1,1,1,-1,-1,1,1,-1]); t=np.array([-1,-1,1,1,-1,-1,1,1]); r=np.array([-1,-1,-1,-1,1,1,1,1])
def Bmat(xi,eta,ze):
    dN=np.stack([s*(1+t*eta)*(1+r*ze),t*(1+s*xi)*(1+r*ze),r*(1+s*xi)*(1+t*eta)],0)/8*(2/H)
    B=np.zeros((6,24))
    for a in range(8):
        dx,dy,dz=dN[:,a]; c=3*a
        B[0,c]=dx;B[1,c+1]=dy;B[2,c+2]=dz;B[3,c]=dy;B[3,c+1]=dx;B[4,c+1]=dz;B[4,c+2]=dy;B[5,c]=dz;B[5,c+2]=dx
    return B
gp=1/np.sqrt(3); Ke=np.zeros((24,24))
for a in (-gp,gp):
  for b in (-gp,gp):
    for c in (-gp,gp):
      B=Bmat(a,b,c); Ke+=B.T@D@B*(H/2)**3
B0=Bmat(0,0,0)
dofs=(3*conn[:,:,None]+np.arange(3)).reshape(ne,24)
rows=np.repeat(dofs,24,1).ravel(); cols=np.tile(dofs,(1,24)).ravel(); vals=(E[:,None,None]*Ke[None]).ravel()
K=sp.coo_matrix((vals,(rows,cols)),shape=(3*nn,3*nn)).tocsc()
# ---- regions (grid: x=+left, y=+posterior, z=+superior)
ec=E_idx*H+H/2+o
zc=ec[:,2]
# canal: hole in mid-height axial slab
mid=np.median(zc[ec[:,1]<np.percentile(ec[:,1],40)])
body_front=None
filled=binary_fill_holes(inside,structure=np.ones((3,3,1)))
canal=filled&~inside
cz=np.argwhere(canal)
canal_y=cz[:,1].min()*H+o[1] if len(cz) else np.percentile(ec[:,1],45)
cx=np.median(cz[:,0])*H+o[0] if len(cz) else np.median(ec[:,0])
print('canal front y',canal_y,'mid x',cx)
body=ec[:,1]<canal_y-1
# node classification: top/bottom free faces of columns
occ=set(map(tuple,E_idx))
def faces(sel,dz):
    nodes=set()
    top=[4,5,6,7] if dz>0 else [0,1,2,3]
    for e in np.where(sel)[0]:
        i,j,k=E_idx[e]
        if (i,j,k+dz) not in occ: nodes.update(conn[e,top])
    return np.array(sorted(nodes))
bz=zc[body]; ztop,zbot=bz.max(),bz.min()
sup_end=faces(body&(zc>ztop-6),+1); inf_end=faces(body&(zc<zbot+6),-1)
post=~body
pz=zc[post]
# superior articular processes: top of posterior elements, lateral of midline
sap=post&(zc>pz.max()-7)&(np.abs(ec[:,0]-cx)>7)
iap=post&(zc<pz.min()+7)&(np.abs(ec[:,0]-cx)>4)
sapL=faces(sap&(ec[:,0]>cx),+1); sapR=faces(sap&(ec[:,0]<cx),+1)
iapn=faces(iap,-1)
yp=ec[post,1]; sp_tip=np.unique(conn[post&(ec[:,1]>yp.max()-6)].ravel())
xl=ec[post,0]; tpL=np.unique(conn[post&(ec[:,0]>xl.max()-6)].ravel()); tpR=np.unique(conn[post&(ec[:,0]<xl.min()+6)].ravel())
print('regions nodes: sup_end',len(sup_end),'inf_end',len(inf_end),'sapL',len(sapL),'sapR',len(sapR),'iap',len(iapn),'spinous',len(sp_tip),'tpL',len(tpL),'tpR',len(tpR))
fixed=np.unique(np.concatenate([inf_end,iapn]))
def dist_force(nodes,w,dirv,total=1.0):
    F=np.zeros(3*nn); w=np.clip(w,0,None); w=w/w.sum()
    d=np.asarray(dirv,float); d/=np.linalg.norm(d)
    for a in range(3): F[3*nodes+a]=total*w*d[a]
    return F
P=X[sup_end]; pc=P.mean(0); ry=P[:,1]-pc[1]; rx=P[:,0]-pc[0]; Ry=np.abs(ry).max(); Rx=np.abs(rx).max()
cases={}
cases['body: even compression']=dist_force(sup_end,np.ones(len(P)),[0,0,-1])
cases['body: front-loaded (bending forward)']=dist_force(sup_end,1-ry/Ry,[0,0,-1])
cases['body: back-loaded (bending back)']=dist_force(sup_end,1+ry/Ry,[0,0,-1])
cases['body: left-loaded']=dist_force(sup_end,1+rx/Rx,[0,0,-1])
cases['body: right-loaded']=dist_force(sup_end,1-rx/Rx,[0,0,-1])
F=np.zeros(3*nn); tang=np.stack([-ry,rx,0*rx],1); tang/=np.maximum(np.linalg.norm(tang,axis=1,keepdims=True),1e-9)
for a in range(3): F[3*sup_end+a]=tang[:,a]/len(P)
cases['body: twist']=F
cases['left facet: L2 pushes down and forward']=dist_force(sapL,np.ones(len(sapL)),[0,-1,-1])
cases['right facet: L2 pushes down and forward']=dist_force(sapR,np.ones(len(sapR)),[0,-1,-1])
cases['spinous process pulled down (multifidus)']=dist_force(sp_tip,np.ones(len(sp_tip)),[0,0.3,-1])
cases['spinous process pulled up (ligaments)']=dist_force(sp_tip,np.ones(len(sp_tip)),[0,0.3,1])
cases['left transverse process pulled down (QL/psoas)']=dist_force(tpL,np.ones(len(tpL)),[0.3,0,-1])
cases['right transverse process pulled down (QL/psoas)']=dist_force(tpR,np.ones(len(tpR)),[-0.3,0,-1])
names=list(cases); Fm=np.stack([cases[k] for k in names],1)
free=np.setdiff1d(np.arange(3*nn),(3*fixed[:,None]+np.arange(3)).ravel())
t0=time.time(); lu=spl.splu(K[free][:,free].tocsc()); U=np.zeros_like(Fm); U[free]=lu.solve(Fm[free]); print('solve',time.time()-t0)
# element stress per case (centre), SED
ue=U[dofs]                                   # ne,24,nc
eps=np.einsum('ij,ejc->eic',B0,ue)           # ne,6,nc
sig=E[:,None,None]*np.einsum('ij,ejc->eic',D,eps)
sed=0.5*np.einsum('eic,eic->ec',sig,eps)     # MPa (per N^2)
# fit away from loaded/fixed regions
loaded=np.unique(np.concatenate([sup_end,inf_end,sapL,sapR,iapn,sp_tip,tpL,tpR]))
near=np.zeros(nn,bool); near[loaded]=True
from scipy.spatial import cKDTree
dl=cKDTree(X[loaded]).query(ec)[0]
use=dl>3.0
d_exp=1.19
target=rho**d_exp
A=sed[use]; b=target[use]
sc=A.mean(0); beta,res=nnls(A/sc,b); beta=beta/sc
pred=sed@beta
cc=np.corrcoef(np.log(pred[use]+1e-30),np.log(target[use]))[0,1]
alpha=np.sqrt(beta)
# relative magnitudes: normalise so the body cases sum to 1000 N-equivalent
share=alpha/alpha.sum()
print('fit log-corr',round(cc,3))
for nm,a_,s_ in sorted(zip(names,alpha,share),key=lambda z:-z[2]): print(f'  {s_*100:5.1f}%  {nm}')
# uniform-load baseline for comparison
b1=nnls((A[:,:1]/sc[0]),b)[0]; cc1=np.corrcoef(np.log(A[:,0]+1e-30),np.log(b))[0,1]
print('baseline even compression only, log-corr',round(cc1,3))
# combined habitual stress (simultaneous superposition)
S=np.einsum('eic,c->ei',sig,alpha)
T=np.zeros((ne,3,3)); T[:,0,0]=S[:,0];T[:,1,1]=S[:,1];T[:,2,2]=S[:,2];T[:,0,1]=T[:,1,0]=S[:,3];T[:,1,2]=T[:,2,1]=S[:,4];T[:,0,2]=T[:,2,0]=S[:,5]
w,v=np.linalg.eigh(T)   # ascending: w[:,0] most compressive
s3,s1=w[:,0],w[:,2]
signed=np.where(np.abs(s3)>=np.abs(s1),s3,s1)
np.savez_compressed(f'l3_fe_{H}.npz',ec=ec,E=E,rho=rho,hu=hu,s1=s1,s3=s3,signed=signed,dir3=v[:,:,0],dir1=v[:,:,2],
    sed_cases=sed,sd=sd.reshape(n)[inside],sedfit=pred,target=target,use=use,alpha=alpha,names=np.array(names),cc=cc,body=body,sig_cases=sig.astype(np.float32))
print('compression-dominated elems %.0f%%'%(100*(signed<0).mean()))
