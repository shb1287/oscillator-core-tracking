"""Disjoint circular density cores from a persistence-pruned merge hierarchy.

Labels: -1 phase-unobservable, 0 background, 1.. snapshot-local core.
Null calibration and the branch-relative cut are explicit, shared settings.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.special import i0e
from . import density_tree as ds
PACKAGE = Path(__file__).resolve().parents[1]
HERE = PACKAGE / 'data/calibration'
GRID=720;GRID_X=np.linspace(-np.pi,np.pi,GRID,endpoint=False)
_NULLS={}

def density(theta,kappa=18.):
    theta=np.asarray(theta,float)
    return np.exp(kappa*(np.cos(GRID_X[:,None]-theta[None,:])-1)).mean(axis=1)/(2*np.pi*i0e(kappa))

def calibrate(nmax=800,draws=1024,kappa=18.,seed=20261103):
    """Exact-grid shared-prefix uniform calibration for every N=3..nmax."""
    path=HERE/f'null_k{float(kappa):g}_G{GRID}_B{draws}_seed{seed}.json'
    if path.exists():
        o=json.loads(path.read_text('utf-8'))
        if o['nmax']>=nmax:return o
    rng=np.random.default_rng(seed);ranges=np.zeros((draws,nmax),float)
    norm=2*np.pi*i0e(kappa)
    for b in range(0,draws,8):
        m=min(8,draws-b);th=rng.uniform(-np.pi,np.pi,(m,nmax))
        z=np.exp(kappa*(np.cos(GRID_X[None,None,:]-th[:,:,None])-1))/norm
        np.cumsum(z,axis=1,out=z);z/=np.arange(1,nmax+1)[None,:,None]
        ranges[b:b+m]=np.ptp(z,axis=2)
        if b%128==0:print('NULL',b,'/',draws,'Nmax',nmax,flush=True)
    thresholds=np.quantile(ranges,.95,axis=0,method='higher')
    o=dict(kappa=kappa,grid=GRID,draws=draws,seed=seed,nmax=nmax,quantile=.95,
           quantile_method='higher',null='iid uniform circular phases; shared prefixes for every N',
           statistic='maximum elder-rule persistence = max density minus min density',
           thresholds={str(n):float(thresholds[n-1]) for n in range(3,nmax+1)})
    path.write_text(json.dumps(o,indent=2),encoding='utf-8');return o

def threshold(n,kappa=18.):
    key=float(kappa)
    if key not in _NULLS or _NULLS[key]['nmax']<n:_NULLS[key]=calibrate(max(800,n),kappa=key)
    return _NULLS[key]['thresholds'][str(n)]

def _arc(f,level,p):
    g=len(f);dl=1;dr=1
    while dl<g and f[(p-dl)%g]>level:dl+=1
    while dr<g and f[(p+dr)%g]>level:dr+=1
    a=p-dl;fa=f[a%g];fb=f[(a+1)%g];left=a+(level-fa)/(fb-fa)
    b=p+dr-1;fa=f[b%g];fb=f[(b+1)%g];right=b+(fa-level)/(fa-fb)
    return left,right

def extract(theta,valid=None,kappa=18.,branch_fraction=.5,minimum_size=3,return_details=False):
    theta=np.asarray(theta,float)
    valid=np.isfinite(theta) if valid is None else np.asarray(valid,bool)&np.isfinite(theta)
    labels=np.full(len(theta),-1,np.int16);ids=np.flatnonzero(valid);n=len(ids);labels[ids]=0
    details=dict(cores=[],n_valid=n)
    if n<minimum_size:return (labels,details) if return_details else labels
    f=density(theta[ids],kappa);peaks,valleys,constant=ds.extrema(f)
    if constant:return (labels,details) if return_details else labels
    for j,p in enumerate(peaks):p['mode_id']=f'M{j+1:03d}'
    ds._tree(f,peaks,valleys)
    cut=threshold(n,kappa);kept=[p for p in peaks if p['prominence']>cut]
    kept.sort(key=lambda p:p['index']);occupied=np.zeros(len(theta),bool)
    for j,p in enumerate(kept):
        if len(kept)==1:merge=float(f.min())
        else:
            pp=kept[j-1]['index'];nn=kept[(j+1)%len(kept)]['index'];ii=p['index']
            left=f[(pp+np.arange((ii-pp)%GRID+1))%GRID].min()
            right=f[(ii+np.arange((nn-ii)%GRID+1))%GRID].min()
            merge=float(max(left,right))
        level=merge+branch_fraction*(p['height']-merge)
        a,b=_arc(f,level,p['index']);u=((theta[ids]+np.pi)%(2*np.pi))/(2*np.pi)*GRID
        jj=ids[((u-a)%GRID)<(b-a)]
        if len(jj)<minimum_size:continue
        if np.any(occupied[jj]):raise AssertionError('Selected branch cores must be disjoint')
        g=len(details['cores'])+1;labels[jj]=g;occupied[jj]=True
        details['cores'].append(dict(label=g,size=len(jj),peak_phase=p['position_rad'],
             peak_height=p['height'],persistence=p['prominence'],merge_level=merge,core_level=level,
             left_grid=a,right_grid=b,width_rad=(b-a)/GRID*2*np.pi))
    details.update(density=f,null_threshold=cut,retained_modes=len(kept))
    return (labels,details) if return_details else labels

def allocation(a,b):
    a=np.asarray(a,int);b=np.asarray(b,int);assert a.shape==b.shape
    out=[]
    for g in np.unique(a):
        for h in np.unique(b):
            ids=np.flatnonzero((a==g)&(b==h))
            if len(ids):out.append(dict(source=int(g),target=int(h),count=len(ids),ids=(ids+1).tolist()))
    assert sum(x['count'] for x in out)==len(a)
    return out

if __name__ == '__main__':
    calibrate()
