from choose12 import *
from frozen12 import from_top_mean
def run():
    allsc=[];runs=[];audit=[];maps=[];rank_records=[]
    choice=(OUT/'candidate.txt').read_text().strip()
    prev=pd.read_csv('pool11/tables/scores.csv.gz',float_precision='round_trip').set_index(['category','ref','scene','view'])
    hist=pd.read_csv('pool11/tables/maps.csv').sort_values(['category','ref']).reset_index(drop=True)
    for gr in ['first','second']:
        for f in sorted((TMP11/gr).glob('*.sha.csv')):
            maps.append(pd.read_csv(f).assign(group=gr))
        for c,t,res,u in read_scores(gr,[choice]):
            past=prev.loc[u.set_index(prev.index.names).index]
            assert np.array_equal(u.overlap,past.overlap)
            for k in ('R10','offset','R11','flat'):
                np.testing.assert_allclose(past[k],res[k],rtol=0,atol=1.e-12)
            with np.load(TMP11/gr/(c+'_'+str(t)+'.npz')) as d:
                frozen=from_top_mean(d['vals'][:,0],d['vals'][:,5],selfref(c)[t])
                assert np.array_equal(frozen,res['offset'])
            sc={k:res[k] for k in ['R10','offset','R11']};sc['calibrated']=res[choice]
            r,ranks=score_episode(sc,u)
            runs.append(r.assign(category=c,ref=t,group=gr))
            x=u.drop(columns=['score','model']).assign(group=gr)
            for j,k in enumerate(sc):
                x[k]=sc[k];x.loc[x.bad,'rank_'+k]=ranks[:,j]
            allsc.append(x)
    new=pd.concat(maps).sort_values(['category','ref']).reset_index(drop=True)
    pd.testing.assert_frame_equal(hist,new)
    write(new,'heatmaps')
    a=pd.concat(allsc,ignore_index=True)
    r=pd.concat(runs)
    write(r,'by_reference')
    summaries=[];cats=[];passed=True
    for gr,v in r.groupby('group'):
        s,b=reduce_stats(v)
        summaries.append(s.reset_index().assign(group=gr))
        cats.append(b.reset_index().assign(group=gr))
        d1=s.loc['calibrated','worst']-s.loc['offset','worst']
        d2=s.loc['calibrated','located']-s.loc['R11','located']
        passed=passed and bool(d1>0 and d2>0)
        audit.append(dict(group=gr,worst_gain_over_offset=d1,located_gain_over_R11=d2,passed=bool(d1>0 and d2>0)))
    m=pd.concat(summaries)
    write(m,'main');write(pd.concat(cats),'by_category');write(pd.DataFrame(audit),'decision')
    method='calibrated' if passed else 'offset'
    a['frozen']=a[method]
    (OUT/'final.json').write_text(json.dumps(dict(localizer='R10 joint',scorer=method,candidate=choice,selected_candidate=passed,
            checked_heatmap_batches=len(new),checked_pairs=len(a),checks=audit),indent=2)+'\n')
    a.to_csv(OUT/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(m.round(4).to_string(index=False));print('FINAL',method)
if __name__=='__main__':run()
