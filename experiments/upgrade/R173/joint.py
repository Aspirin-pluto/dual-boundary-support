"""Compare each predeclared change under matching frozen tests. No selection, no data edits."""
from pathlib import Path
from statistics import mean
import math,os,csv,json
os.chdir(Path(__file__).resolve().parent)
def read(name):
    with open(name+'.csv',newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,items):
    with open('analysis/'+name+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def retrieve(table,**kw):
    ls=[r for r in table if all(r[k]==v for k,v in kw.items())]
    assert len(ls)==1,(len(ls),kw)
    return ls[0]
methods=['Near','Context','Marginal','Center','Ring']
contrasts=read('analysis/contrasts')
loo=read('analysis/leave_one_out')
intervals=read('analysis/intervals')
prods=read('analysis/contrasts_product')
data=[];strict=[]
for m in methods:
    root='decision/'+('test_Near' if m=='Near' else 'run_'+m)+'/'
    lots=read(root+'lots')
    s=retrieve(read(root+'summary'),panel='all')
    a=retrieve(read(root+'opportunity_summary'),panel='all')
    assert s['GO']==a['GO'] and len(lots)==33 and int(s['applied_rows_down'])==0
    for p in ('62','94'):
        t=retrieve(contrasts,panel=p,method=m,control='BB')
        one=dict(method=m,panel=p)
        sub=[r for r in loo if r['panel']==p and r['method']==m and r['control']=='BB']
        assert len(sub)==9
        for f in ['delta_auc','delta_pro','delta_worst','delta_ap','delta_pixel','delta_fpr90','fixed','introduced','net','both_up','down_refs','delta_hits']:
            one[f]=float(t[f])
        for k in ['delta_auc','delta_pro','delta_worst','net']:
            one[k+'_loo_min']=min(float(r[k]) for r in sub)
            if k!='net':
                ci=retrieve(intervals,panel=p,method=m,control='BB',metric=k,resample='product')
                one[k+'_p025']=float(ci['p025'])
                one[k+'_p975']=float(ci['p975'])
        one['all_positive']=int(all(one[k]>1.e-10 for k in ['delta_auc','delta_pro','delta_worst','net']))
        one['loo_positive']=int(all(one[k+'_loo_min']>1.e-10 for k in ['delta_auc','delta_pro','delta_worst','net']))
        one['ci_positive']=int(all(one[k+'_p025']>1.e-10 for k in ['delta_auc','delta_pro','delta_worst']))
        data.append(one)
    row=dict(method=m)
    for p in ('62','94'):
        e=retrieve(data,panel=p,method=m)
        for k in ['delta_auc','delta_pro','delta_worst','net','both_up','all_positive','loo_positive','ci_positive']:
            row['R'+p+'_'+k]=e[k]
    for k in ['full','GO','FP','FN','Original','Count','Exact','raw_harm','raw_rows_down','applied_rows_down','applied_rows_up']:
        row[k]=int(s[k])
    for k in ['direct_delta','applied_delta','safe_ceiling','missed','signed_slack']:
        row[k]=float(a[k])
    row['worst_gain']=float(s['applied_W'])
    row['labels_per_approval']=row['Exact']/row['GO'] if row['GO'] else ''
    row['strict_both_panels']=row['R62_all_positive']*row['R94_all_positive']
    row['gain_over_near']=row['applied_delta']-(strict[0]['applied_delta'] if strict else row['applied_delta'])
    row['absolute_floor']=row['GO']/(33*5)
    assert row['applied_delta']+1e-9>=row['absolute_floor']
    assert row['safe_ceiling']+1e-9>=row['applied_delta']
    strict.append(row)
    print(m,'direct',round(row['direct_delta'],5),'approved',row['GO'],'of',row['full'],'cost',row['Exact'],'result',round(row['applied_delta'],5),'max',round(row['safe_ceiling'],5),'pass',row['strict_both_panels'])
save('joint',strict);save('visual_gates',data)
# Distinguish any +1 result by consistently signed gain on shared product identities.
shared=[]
for m in methods:
    def get(p):return {r['product']:r for r in prods if r['method']==m and r['control']=='BB' and r['panel']==p}
    u,v=get('62'),get('94')
    assert len(u.keys()&v.keys())==6
    for c in sorted(u.keys()&v.keys()):
        row=dict(method=m,product=c)
        for p,records in [('62',u),('94',v)]:
            for k in ['delta_auc','delta_pro','delta_worst','net']:
                row[p+'_'+k]=float(records[c][k])
        row['both_twice']=int(all(row[p+'_'+k]>1e-10 for p in ('62','94') for k in ['delta_auc','delta_pro']))
        row['safe_twice']=int(row['both_twice'] and min(row[p+'_delta_worst'] for p in ('62','94'))>=-1e-10)
        shared.append(row)
save('repeated_products',shared)
