"""Offline evaluation. Configuration, fit, and predictions are separate from target annotations."""
from io3 import *
import cv2,gc,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'match_audit3'))
import mechanism,light
from native_tools import score448,background,native_pro
from evaluate import scores,roc_auc_score
from check import components,replay
cv2.setNumThreads(1)
def assess(a,y,reg,g):
    assert a.shape==(len(y),32,32) and np.isfinite(a).all() and (a>=0).all()
    x=score448(a)
    s=scores(x.reshape(-1,448,448))
    per=[]
    p=native_pro(x,*g,details=per)
    del x
    assert abs(np.mean(per)-p)<1.e-7
    auc=100*roc_auc_score(y,s)
    a1,b=replay(a,reg)
    assert abs(auc-a1)<1.e-7
    return dict(auroc=auc,pro01=b,native01=p),s,per
def archive(folder,cat,keys):
    # Only model inputs are archived here. Capture all five references independently.
    r=Path('..',folder);a=Path('evidence',cat+'.npz')
    s=np.load(r/'dev'/(cat+'_self.npz'))
    u=.5*s['near'];ix=s['index']
    with np.load(dest(cat)) as d:
        err=float(abs(d['baseline'].reshape(u.shape)-u).max())
        mism=int((d['nearest'].reshape(ix.shape)!=ix).sum())
        assert err<.005
        t={k:d[k] for k in keys if k not in ('baseline','nearest')}
    t.update(baseline=u.reshape(len(u),-1),nearest=ix.reshape(len(ix),-1),maxerr=np.asarray(err),mismatches=np.asarray(mism))
    for k,name,src in [('c','extra','paired'),('cl','corrected_local','paired'),('author','local_author','author')]:
        t[k]=np.stack([np.load(r/'runs'/cat/str(i)/(src+'.npz'))[name] for i in range(5)])
    save(a,**t);emit('archived',folder,cat,err,mism)
def source(root,cat,k):
    z=dict(np.load(Path('evidence',cat+'.npz')))
    return z
def output(root,cat,dataset,out,methods):
    d=json.load(open(root/'protocol/manifest.json'))[cat]
    files=[v['file'] for v in d['test']]
    n=len(files);z=source(root,cat,None)
    u=z['baseline'].reshape(n,32,32);idx=z['nearest'].reshape(n,32,32)
    ctx=mechanism.load_context(root,cat);ctx.dataset=dataset
    assert np.array_equal(u,ctx.U) and np.array_equal(idx,ctx.index)
    gt=np.load(root/'runs'/cat/'labels.npz')['gt'];y=gt.any((1,2))
    assert np.array_equal(y,[v['bad'] for v in d['test']])
    reg=components(gt);del gt
    g=np.load(root/'geometry'/(cat+'.npz'))
    assert g['names'].tolist()==files
    t=pd.read_csv(root/'runs'/cat/'test.csv');assert t.file.tolist()==files
    geo=(background(g['shape'],448,g['positions'],g['mass']),g['positions'],g['mass'],g['boundaries'])
    keys=geo[1][geo[3][:-1]]//(448*448)
    destdir=Path(out)/cat;destdir.mkdir(exist_ok=True,parents=True)
    # One reference at a time. No labels, product ids or masks are passed to the rule.
    for i,ref in enumerate(d['support']):
        p=destdir/str(i);p.mkdir(exist_ok=True)
        if (p/'done').is_file():continue
        c=z['c'][i];cl=z['cl'][i]
        cases=methods(c,z)
        pairs,cov=mechanism.match(ctx,i,c)
        predictions={k:v[0] for k,v in cases.items()}
        sa=mechanism.score(pairs,predictions)
        details=[dict(**light.audit(ctx,i,c,a,j),model=k) for k,(a,j) in cases.items() if j is not None]
        benchmark={'Author':z['author'][i],'C':c,'Fixed':.5*(c+u),'CL_pair':np.minimum(cl,u)}
        predictions.update(benchmark)
        img=pd.DataFrame(dict(dataset=dataset,category=cat,trial=i,image=np.arange(n),scene=t.scene.astype(str).values,file=files,y=y.astype(int)))
        regions=pd.DataFrame(dict(dataset=dataset,category=cat,trial=i,image=keys,region=np.arange(len(keys)),pixels=np.add.reduceat(geo[2],geo[3][:-1])))
        prev=root/'runs'/cat/str(i)/'metrics.csv'
        ctrl=pd.read_csv(prev).set_index('model') if prev.is_file() else None
        records=[]
        for k,x in predictions.items():
            res,im,per=assess(x,y,reg,geo)
            if ctrl is not None and k in ctrl.index:
                for name,v in res.items():assert abs(v-ctrl.at[k,name])<1e-6,(name,k,v,ctrl.at[k,name])
            img[k]=im;regions[k]=per
            records.append(dict(dataset=dataset,category=cat,trial=i,reference=ref,model=k,**res))
        for name,data in [('runs',pd.DataFrame(records)),('images',img),('regions',regions),('pairs',pairs),('coverage',cov),('restored',sa),('donor',pd.DataFrame(details))]:
            data.to_csv(p/(name+'.csv'),index=False)
        (p/'done').touch()
        emit('assessed',dataset,cat,i)
    del z,ctx,geo;gc.collect()
def ranking(img,scores):
    rows=[]
    for (ds,c),g in img.groupby(['dataset','category']):
        for k in scores:
            q=g.pivot(index='image',columns='trial',values=k).values
            y=g[g.trial==0].sort_values('image').y.values.astype(bool)
            vs=q[y,None,:]-q[None,~y,:]
            v=(vs>0)+.5*(vs==0)
            lo=v.min(2).mean()*100;hi=v.max(2).mean()*100
            weak=v.mean((0,1)).min()*100
            assert lo<=weak+1e-7
            rows.append(dict(dataset=ds,category=c,model=k,robust_pair=lo,unstable_pair=hi-lo,worst=weak))
    return pd.DataFrame(rows)
def collect(parts,out):
    p=Path(out);p.mkdir(exist_ok=True,parents=True)
    def gather(name):
        def pieces():
            for cat in parts:
                for i in range(5):
                    f=Path('parts',cat,str(i));assert (f/'done').is_file()
                    r=pd.read_csv(f/(name+'.csv'))
                    if len(r):yield r
        return pd.concat(pieces(),ignore_index=True)
    r=gather('runs');img=gather('images')
    m=list(r.model.unique());k=['dataset','category','model']
    q=ranking(img,m)
    a=r.groupby(k).agg(worst=('auroc','min'),auroc=('auroc','mean'),pro01=('pro01','mean'),native01=('native01','mean')).reset_index()
    t=a.merge(q,on=k,validate='one_to_one',suffixes=('','_test'))
    assert np.allclose(t.worst,t.worst_test,atol=1.e-7,rtol=0)
    t=t.drop(columns='worst_test');avg=t.groupby(['dataset','model']).mean(numeric_only=True).reset_index()
    rest=gather('restored');cov=gather('coverage');prod,ds=mechanism.summarise(rest,cov)
    donor=gather('donor')
    agg=donor.groupby(['dataset','model'])[[j for j in donor if j.endswith(('_mass','_n'))]].sum().reset_index()
    for name,base,after in [('fixed','same_old','same_fixed'),('actual','same_old','actual_same'),('normal','normal_old','normal_new'),('clean','clean_old','clean_new')]:
        agg[name+'_removed_pct']=100*(1-agg[after+'_mass']/agg[base+'_mass'].replace(0,np.nan))
    ids=['dataset','category','trial','scene','image','file','y']
    long=img.melt(id_vars=ids,value_vars=m,var_name='model',value_name='score')
    for name,v in [('runs',r),('products',t),('summary',avg),('mechanism_by_product',prod),('mechanism',ds),('donor',donor),('donor_total',agg),('coverage',cov)]:
        v.to_csv(p/(name+'.csv'),index=False)
    for name,v in [('images',long),('regions',gather('regions')),('matched',gather('pairs')),('restoration',rest)]:
        v.to_csv(p/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    emit('complete',parts,len(r),len(long))
