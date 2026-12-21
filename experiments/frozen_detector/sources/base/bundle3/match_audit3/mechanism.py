"""Diagnostic only: does a method selectively undo same-component explanations?
The matched sample is fixed with C, U and original pointers before using any new
method scores. Requires NumPy, SciPy and pandas. All arrays are N x 32 x 32.
"""
from pathlib import Path
from dataclasses import dataclass
import json,math
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

RATIO=1.25
KEY=['dataset','category','trial','image','scene','region']
PAIR_COLS=KEY+['images','i_a','i_b','peer_a','peer_b','C_a','C_b','U_a','U_b','log_gap']
RATE_COLS=['same_undo_pct','control_undo_pct','net_pp']
COV_COLS=['n_orig_same','n_eligible_same','n_eligible_control','pairs']
WARN="Ground truth is for diagnosis only. Do not pass this object to inference."

@dataclass
class Context:
    dataset:str
    category:str
    root:object
    U:np.ndarray
    index:np.ndarray
    region:np.ndarray
    same:np.ndarray
    peer_clean:np.ndarray
    scenes:tuple
    samples:tuple
    # Full mask geometry is kept only in evaluation contexts loaded from disk.
    touch:object=None
    clean:object=None
    native_regions:object=None

def _grid(arr,shape=None):
    a=np.asarray(arr)
    if a.ndim==2:a=a[None]
    if a.ndim!=3 or a.shape[1:]!=(32,32) or (shape is not None and a.shape!=shape):
        raise ValueError(f'Expected N x 32 x 32, got {a.shape} vs {shape}')
    if not np.isfinite(a).all():raise ValueError('Non-finite scores')
    return a

def context_from_flags(dataset,category,U,index,region,same,peer_clean,scenes=None,root=None):
    """region>=0 denotes a uniquely assigned recipient component within its image.
    Use -1 for background, ambiguous multi-component or unknown targets.
    same marks original pairs whose endpoints touch a common native component.
    peer_clean must mark only peers intersecting no defect in any component.
    Ambiguous recipients may have same=True for coverage, but never enter a pair.
    'scenes' is the scene id for each image (group different illumination views).
    """
    u=_grid(U)
    if np.min(u)<0:raise ValueError('Negative squared-distance cost')
    ids=_grid(index,u.shape)
    reg=_grid(region,u.shape)
    if ids.dtype.kind not in 'iu' or reg.dtype.kind not in 'iu':
        raise ValueError('Expected integer index and component labels')
    if ids.min()<0 or ids.max()>=1024:raise ValueError('Invalid spatial pointer')
    p=np.arange(1024,dtype=np.int64).reshape(1,32,32)
    if np.any(np.maximum(abs(ids//32-p//32),abs(ids%32-p%32))<=2):
        raise ValueError('Original peer must be outside the excluded 5 by 5 neighborhood')
    s=_grid(same,u.shape).astype(bool);b=_grid(peer_clean,u.shape).astype(bool)
    if (s&b).any():raise ValueError('Contradictory flags')
    if scenes is None:scenes=list(range(len(u)))
    if len(scenes)!=len(u):raise ValueError('Scene list and image count do not match')
    groups=[]
    for k,v in enumerate(reg.reshape(len(u),-1)):
        for lab in np.unique(v[v>=0]):
            groups.append((k,int(lab),np.flatnonzero(v==lab)))
    return Context(dataset,category,root,u,ids,reg,s,b,tuple(str(s) for s in scenes),tuple(groups))

def load_context(root,category):
    """Read the supplied archive format. Assumes masks have area-positive coverage."""
    root=Path(root);name=category;record=json.loads((root/'protocol/manifest.json').read_text())[name]
    meta=record['test'];dataset=record['dataset']
    frames=[q['file'] for q in meta]
    if category.lower() in ('ksdd1','ksdd2'):
        scenes=[str(q['group']) for q in meta]
    else:
        scenes=[Path(f).stem.split('_')[0] if dataset=='ad2' else f for f in frames]
    m=len(frames)
    with np.load(root/'dev'/(name+'_self.npz')) as z:
        u=z['near']*.5;index=z['index']
    idx=index.reshape(m,1024)
    with np.load(root/'runs'/name/'labels.npz') as z:
        masks=z['gt']
    if masks.shape!=(m,448,448):raise ValueError('Expected 448 x 448 masks')
    touch=masks.reshape(m,32,14,32,14).any((2,4)).reshape(m,1024)
    if not np.array_equal(touch.any(1),[bool(q['bad']) for q in meta]):
        raise ValueError('Image/GT label mismatch')
    other=np.take_along_axis(touch,idx,axis=1)
    with np.load(root/'geometry'/(name+'.npz')) as g:
        if g['names'].tolist()!=frames or int(g['side'])!=448:
            raise ValueError('Mask geometry order mismatch')
        pos=g['positions'].astype(np.int64);bd=g['boundaries']
    assignments=np.zeros_like(idx,np.int32)
    region=np.full_like(idx,-1,np.int32)
    same=np.zeros_like(touch)
    native_regions=[]
    for k,(i,j) in enumerate(zip(bd[:-1],bd[1:])):
        cells=pos[i:j];im=cells[0]//(448*448)
        if not (cells//(448*448)==im).all():raise ValueError('Region crosses images')
        patches=np.unique((cells//448%448//14)*32+cells%448//14)
        native_regions.append((int(im),patches))
        assignments[im,patches]+=1;region[im,patches]=k
        same[im,patches]|=np.isin(idx[im,patches],patches)
    region[(assignments!=1)|(~touch)]=-1
    same &=touch&other
    clean=(~other)&(np.take_along_axis(assignments,idx,axis=1)==0)
    ctx=context_from_flags(dataset,category,u,index,region.reshape(u.shape),
        same.reshape(u.shape),clean.reshape(u.shape),scenes=scenes,root=root)
    ctx.touch=touch.reshape(u.shape)
    ctx.clean=((~touch)&(assignments==0)).reshape(u.shape)
    ctx.native_regions=tuple(native_regions)
    return ctx

def _assignment(a,b,x,h):
    """Maximum-cardinality one-to-one matching, then minimize sum of maximum log discrepancies."""
    if not a.size or not b.size:return []
    discrepancy=np.maximum(abs(np.log(x[a,None]/x[None,b])),
                            abs(np.log(h[a,None]/h[None,b])))
    ok=discrepancy<=math.log(RATIO)
    if not ok.any():return []
    # A rejected edge costs more than the maximum sum for every admissible edge.
    big=1025*(1+math.log(RATIO))
    ia,ib=linear_sum_assignment(np.where(ok,discrepancy,big))
    accepted=ok[ia,ib]
    return zip(a[ia[accepted]],b[ib[accepted]],discrepancy[ia[accepted],ib[accepted]])

def match(ctx,trial,C=None):
    """Return two DataFrames. Lock the pairs here BEFORE looking at the new method.
    'coverage' has one row per eligible region plus one row per trial for
    original unfiltered same count. Any method using this diagnostic MUST NOT
    use these flags or pairs in its prediction.
    """
    if C is None:
        if ctx.root is None:raise ValueError('Provide C when not using an archived root')
        with np.load(Path(ctx.root)/'runs'/ctx.category/str(trial)/'paired.npz') as z:C=z['extra']
    m=len(ctx.U)
    x=_grid(C,ctx.U.shape).reshape(m,-1).astype(np.float64)
    u=ctx.U.reshape(m,-1).astype(np.float64)
    ids=ctx.index.reshape(m,-1);same=ctx.same.reshape(m,-1);clean=ctx.peer_clean.reshape(m,-1)
    h=x-u
    prefix=[ctx.dataset,ctx.category,trial]
    coverage=[prefix+[-1,'',-1,int((same&(h>0)).sum()),0,0,0]]
    rows=[]
    for k,r,ix in ctx.samples:
        z=ix[h[k,ix]>0]
        a=z[same[k,z]];b=z[clean[k,z]]
        if not (len(a)+len(b)):continue
        key=prefix+[k,ctx.scenes[k],r]
        entries=list(_assignment(a,b,x[k],h[k]))
        coverage.append(key+[0,len(a),len(b),len(entries)])
        for i,j,d in entries:
            rows.append(key+[m,i,j,ids[k,i],ids[k,j],x[k,i],x[k,j],u[k,i],u[k,j],d])
    return pd.DataFrame(rows,columns=PAIR_COLS),pd.DataFrame(coverage,columns=KEY+COV_COLS)

def score(pairs,methods):
    """Per-pair percentages. 'methods' maps method name to a grid in the units of C.
    Does not require new scores between Joint and C. Clipping explicitly counts
    only the fraction of the original reduction restored. Extra excursions are
    outside the scope of this test.
    """
    if not methods:raise ValueError('At least one method required')
    cols=KEY+['i_a','i_b','model']+RATE_COLS
    if pairs.empty:return pd.DataFrame(columns=cols)
    if len(pairs[['dataset','category','trial']].drop_duplicates())!=1:
        raise ValueError('Score each trial independently')
    m=int(pairs.images.iloc[0]);r=pairs.image.to_numpy(int)
    tables=[]
    for key,arr in methods.items():
        z=_grid(arr,(m,32,32)).reshape(m,-1)
        def g(side):
            i=pairs['i_'+side].to_numpy(int)
            v=pairs['U_'+side].to_numpy(float)
            c=pairs['C_'+side].to_numpy(float)
            return 100*np.clip((z[r,i].astype(float)-v)/(c-v),0,1)
        a=g('a');b=g('b')
        out=pairs[KEY+['i_a','i_b']].copy()
        out['model']=key;out['same_undo_pct']=a;out['control_undo_pct']=b;out['net_pp']=a-b
        tables.append(out)
    return pd.concat(tables,ignore_index=True)[cols]

def summarise(outputs,coverage,models=None):
    """Return (products,datasets). Micro counts but macro rate estimates.
    First pool within a region and trial. Then give equal weight to contributing
    references for that region, regions for that image, views for that scene,
    scenes for that product, and products for that dataset. No imputation.
    """
    if models is None:models=sorted(outputs.model.unique())
    models=list(models)
    if not models:raise ValueError('Specify models when there are no matched pairs.')
    keys=['dataset','category']
    if coverage.duplicated(KEY).any():raise ValueError('Duplicate coverage input')
    d=coverage.groupby(keys)[COV_COLS].sum().reset_index()
    use=coverage[coverage.pairs>0]
    for field,units in [('matched_regions',['image','region']),('matched_images',['image']),('matched_scenes',['scene']),('matched_trials',['trial'])]:
        a=use[keys+units].drop_duplicates().groupby(keys).size().rename(field)
        d=d.join(a,on=keys)
        d[field]=d[field].fillna(0).astype(int)
    count_columns=COV_COLS+['matched_regions','matched_images','matched_scenes','matched_trials']
    prod=d.merge(pd.DataFrame({'model':models}),how='cross')
    if not outputs.empty:
        if set(outputs.model.unique())!=set(models):raise ValueError('Method set changed')
        if outputs.duplicated(KEY+['i_a','i_b','model']).any():raise ValueError('Duplicate pair scores')
        g=outputs.groupby(KEY+['model']).size()
        expect=use[KEY+['pairs']].merge(pd.DataFrame({'model':models}),how='cross').set_index(KEY+['model']).pairs
        if not g.sort_index().equals(expect.sort_index()):raise ValueError('Methods must use the same matched sample')
        if (outputs[RATE_COLS].isna().any().any()):raise ValueError('Non-finite summary values')
        z=outputs
        for by in [['scene','image','region','trial'],['scene','image','region'],['scene','image'],['scene'],[]]:
            z=z.groupby(keys+['model']+by,as_index=False)[RATE_COLS].mean()
        prod=prod.merge(z,on=keys+['model'],how='left')
    else:
        if d.pairs.sum()>0:raise ValueError('Matched pairs have no scores')
        for col in RATE_COLS:prod[col]=np.nan
    by=prod.groupby(['dataset','model'])
    total=by[count_columns].sum().join(by[RATE_COLS].mean())
    total['products']=by.size();total['matched_products']=by.net_pp.count()
    total['positive_products']=by.net_pp.agg(lambda v:(v>1.e-9).sum())
    total['negative_products']=by.net_pp.agg(lambda v:(v< -1.e-9).sum())
    total=total.reset_index()
    for f in (prod,total):
        f['coverage_of_same_pct']=100*f.pairs/f.n_orig_same.replace(0,np.nan)
        f['coverage_of_unique_same_pct']=100*f.pairs/f.n_eligible_same.replace(0,np.nan)
    return prod,total
