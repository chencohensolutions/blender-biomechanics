import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
f=np.load('l3_fe_1.5.npz'); sed=f['sed_cases']; rho=f['rho']; use=f['use']; sd=f['sd']; names=list(f['names']); body=f['body']; ec=f['ec']; sig=f['sig_cases'].astype(float)
d=2.0; m=use&(sd<-1.0); t=rho**d
A=sed[m]/t[m,None]; w=np.where(body[m],1/body[m].sum(),1/(~body[m]).sum())**0.5
sc=A.mean(0); beta=nnls((A/sc)*w[:,None],w)[0]/sc; pred=sed@beta
corr={reg:float(np.corrcoef(np.log(pred[rm]),np.log(t[rm]))[0,1]) for reg,rm in (('body',m&body),('posterior',m&~body),('all',m))}
alpha=np.sqrt(beta); share=alpha/alpha.sum()
cyc=np.array(['twist' in n for n in names])
S=np.einsum('eic,c->ei',sig,np.where(cyc,0,alpha))
T=np.zeros((len(S),3,3)); T[:,0,0]=S[:,0];T[:,1,1]=S[:,1];T[:,2,2]=S[:,2];T[:,0,1]=T[:,1,0]=S[:,3];T[:,1,2]=T[:,2,1]=S[:,4];T[:,0,2]=T[:,2,0]=S[:,5]
wv,vv=np.linalg.eigh(T); s3,s1=wv[:,0],wv[:,2]
signed=np.where(-s3>=s1,s3,s1)
scale=np.percentile(np.abs(signed),97); val=np.clip(signed/scale,-1,1)   # -1 = most compressed, +1 = most stretched
mesh=np.load('/mnt/user-data/uploads/Projects/blender-biomechanics/biomechanics_cache/a5ad22a37422430f626c893a_proxy20000.npz')
V=mesh['vertices']*1000; Fc=mesh['triangles']
kd=cKDTree(ec); _,j=kd.query(V,k=4); vval=val[j].mean(1)
np.savez_compressed('l3_compression_tension.npz',vertices_lps_m=mesh['vertices'],vertex_value=vval,elem_centre_lps_mm=ec,elem_value=val,
    elem_s3_dir=vv[:,:,0],elem_s1_dir=vv[:,:,2],load_names=np.array(names),load_share=share)
json.dump({'fit_log_corr':corr,'density_exponent':d,'load_share_percent':{n:round(float(x)*100,1) for n,x in zip(names,share)},
  'note':'value -1 = most compressed, +1 = most stretched (combined habitual load, twist excluded as it reverses)'},open('l3_summary.json','w'),indent=1)
print(json.dumps(corr), [(n,round(float(x)*100)) for n,x in sorted(zip(names,share),key=lambda z:-z[1])])
print('vertex value: compressed %.0f%%, stretched %.0f%%'%(100*(vval<-0.1).mean(),100*(vval>0.1).mean()))
cmap=plt.get_cmap('RdBu')   # low (compression) red, high (tension) blue
fc=cmap((vval[Fc].mean(1)+1)/2)
views=[('Front (anterior)',0,-90),('Back (posterior)',0,90),('Left side',0,0),('From above',90,-90),('From below',-90,-90),('Back-left 3/4',20,45)]
fig=plt.figure(figsize=(18,11))
cen=V.mean(0); R=np.abs(V-cen).max()
for i,(tt,el,az) in enumerate(views):
    ax=fig.add_subplot(2,3,i+1,projection='3d')
    pc=Poly3DCollection(V[Fc],facecolors=fc,edgecolors='none',linewidths=0); ax.add_collection3d(pc)
    # simple shading
    nrm=np.cross(V[Fc[:,1]]-V[Fc[:,0]],V[Fc[:,2]]-V[Fc[:,0]]); nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-12
    el_r,az_r=np.radians(el),np.radians(az); cam=np.array([np.cos(el_r)*np.cos(az_r),np.cos(el_r)*np.sin(az_r),np.sin(el_r)])
    shade=0.55+0.45*np.abs(nrm@cam); c2=fc.copy(); c2[:,:3]*=shade[:,None]; pc.set_facecolor(c2)
    ax.set_xlim(cen[0]-R,cen[0]+R); ax.set_ylim(cen[1]-R,cen[1]+R); ax.set_zlim(cen[2]-R,cen[2]+R)
    ax.view_init(el,az); ax.set_box_aspect((1,1,1)); ax.axis('off'); ax.set_title(tt,fontsize=14)
sm=plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(-1,1)); cb=fig.colorbar(sm,ax=fig.axes,shrink=0.5,pad=0.02)
cb.set_ticks([-1,0,1]); cb.set_ticklabels(['most compressed','neutral','most stretched'])
fig.suptitle('L3: where the bone is compressed (red) and stretched (blue), inferred from its CT density',fontsize=16)
plt.savefig('/mnt/project-files/l3-stress/l3_compression_tension_views.png',dpi=90,bbox_inches='tight')
# interior slices
g=np.load('l3_grid.npz'); o=g['origin']; hu=g['hu']
fig,ax=plt.subplots(1,3,figsize=(18,6))
def slab(axis,c,ttl,a,xl,yl):
    sel=np.abs(ec[:,axis]-c)<0.8
    oth=[k for k in range(3) if k!=axis]
    a.scatter(ec[sel,oth[0]],ec[sel,oth[1]],c=val[sel],cmap=cmap,vmin=-1,vmax=1,s=38,marker='s')
    # principal compression direction ticks
    dd=vv[sel][:,:,0][:,oth]; p=ec[sel][:,oth]; k=np.arange(len(p))%3==0
    a.quiver(p[k,0],p[k,1],dd[k,0],dd[k,1],headwidth=0,headlength=0,headaxislength=0,pivot='mid',scale=40,width=0.003,color='k',alpha=0.6)
    a.set_aspect('equal'); a.set_title(ttl); a.set_xlabel(xl); a.set_ylabel(yl)
cx=np.median(ec[:,0]); zb=np.median(ec[body,2])
slab(0,cx,'Mid-sagittal cut (front left, back right)',ax[0],'front  <-  y (mm)  ->  back','z (mm), up = head')
slab(2,zb,'Axial cut mid-body (seen from above)',ax[1],'x (mm), + = left','front  <-  y  ->  back')
slab(1,np.median(ec[body,1]),'Coronal cut through body (seen from front)',ax[2],'x (mm), + = left','z (mm)')
ax[0].invert_xaxis() if False else None
fig.colorbar(sm,ax=ax,shrink=0.7).set_ticks([-1,0,1])
fig.suptitle('Inside L3: red compressed, blue stretched; black ticks = direction of main compression (should follow the trabeculae)',fontsize=14)
plt.savefig('/mnt/project-files/l3-stress/l3_compression_tension_cuts.png',dpi=85,bbox_inches='tight')
