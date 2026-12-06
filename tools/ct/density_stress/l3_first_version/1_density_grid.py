import numpy as np, nrrd
from scipy.ndimage import map_coordinates
U='/mnt/user-data/uploads/Projects/'
f=np.load(U+'blender-biomechanics/biomechanics_cache/a5ad22a37422430f626c893a_proxy20000_1mm.npz')
org=f['origin']*1000; sdf=f['values']*1000  # mm
print('sdf grid', sdf.shape, org, 'inside vox', (sdf<0).sum())
h=1.0
idx=np.indices(sdf.shape).reshape(3,-1).T
pts=org+idx*h  # LPS mm
vols={}
for s in ['601_axial','602_coronal','603_sagittal']:
    a,hd=nrrd.read(U+f'ct_runs/ct2021/series/{s}.nrrd')
    D=hd['space directions']; o=hd['space origin']
    ijk=np.linalg.solve(D.T,(pts-o).T)
    v=map_coordinates(a.astype(np.float32),ijk,order=1,cval=-1000)
    vols[s]=v.reshape(sdf.shape); print(s, D.diagonal(), np.percentile(v[(sdf.ravel()<0)],[5,50,95]))
fused=np.median(np.stack(list(vols.values())),0)
np.savez_compressed('l3_grid.npz',hu=fused,sdf=sdf,origin=org,h=h,**{k:v for k,v in vols.items()})
m=sdf<0
print('fused inside HU pct', np.percentile(fused[m],[5,25,50,75,95]))
# muscle/fat reference outside
sh=(sdf>3)&(sdf<15); print('shell HU pct',np.percentile(fused[sh],[5,25,50,75,95]))
