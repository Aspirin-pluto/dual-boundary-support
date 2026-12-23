from pathlib import Path as P
import json,hashlib,os,sys,time,collections,subprocess
here=P.cwd()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(p,data):
    b=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=1).encode()
    if p.exists():assert p.read_bytes()==b,p
    else:
        temp=p.with_suffix('.new');temp.write_bytes(b);temp.replace(p)
if __name__=='__main__':
    assert __debug__
    raw=here/'private'
    rows=read(raw/'mv.json')+read(raw/'visa.json')
    print('Rows',len(rows),list(rows[0]),flush=True)
    assert all(x['role'] in ['test','support'] for x in rows)
    refs={x['rgb'] for x in rows if x['role']=='support'}
    tests={x['rgb'] for x in rows if x['role']=='test'}
    assert len(refs)==190 and not refs&tests,('cross overlap',len(refs),len(refs&tests))
    groups=collections.defaultdict(list)
    for x in rows:groups[x['dataset'],x['product']].append(x)
    assert collections.Counter(k[0] for k in groups)=={'mvtec':15,'visa':12,'mpdd':6,'loco':5}
    assert collections.Counter(x['dataset'] for x in rows if x['role']=='test')=={'mvtec':1725,'visa':2162,'mpdd':458,'loco':1568}
    jobs=[]
    for (d,p),members in sorted(groups.items(),key=lambda it:len(it[1])):
        t=sorted(members,key=lambda x:(x['role']!='support',x['i']));n=len(t)-5
        assert [v['role'] for v in t]==['support']*5+['test']*n
        assert [v['i'] for v in t]==list(range(5))+list(range(n))
        assert all(not int(v['bad']) for v in t[:5])
        job='j'+sha((d+'/'+p).encode())[:10]
        w=here/'jobs'/job;base=w/'inputs/impeller'
        (base/'images').mkdir(parents=True,exist_ok=True)
        files=[]
        for r in t:
            fn=f"images/{r['role']}_{int(r['i']):03d}.JPG"
            buf=P(r['path']).read_bytes()
            assert sha(buf)==r['sha256']
            if (base/fn).exists():assert sha((base/fn).read_bytes())==r['sha256']
            else:(base/fn).write_bytes(buf)
            files.append(r['sha256']+'  '+fn+'\n')
        b=''.join(files).encode('ascii');(base/'selected.sha256').write_bytes(b)
        dump(w/'groups.json',{'impeller':sha(b)})
        jobs.append(dict(id=job,n=n,dataset=d,product=p,selected=sha(b)))
        print('Anonymous input',job,d,p,n,flush=True)
    assert len({j['id'] for j in jobs})==38
    dump(raw/'jobs.json',jobs)
    print('REFERENCE_QUERY_DISJOINT',len(refs),len(tests),'checks passed',flush=True)
