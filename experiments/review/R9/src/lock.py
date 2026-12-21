"""First execute A per product. Do not read a B result to choose an A action."""
from core import PathModel
from files import *
def decide(z,answer,export=False):
    model=PathModel(*z)
    d=model.both(answer)
    if export:
        d['narrow']=model.narrow(d['select'],answer)
    return d
def main(extra):
    check(P,'DATA.sha256','PROTOCOL.sha256','extension/DATA.sha256')
    check(P/'acquire','selection.sha256')
    check(P/'extension/acquire','selection.sha256')
    if not extra:
        a=[];done=[]
        for c in CATS:
            z=full(P,c);y=truth(P,c)
            file=P/'results/first'/(c+'.json')
            save(file,decide(parts(z,0),lambda i:int(y[i]),True));a.append(file)
        seal('FIRST',[P/'PROTOCOL.sha256']+a)
        check(P,'FIRST.sha256')
        for c,af in zip(CATS,a):
            z=full(P,c);y=truth(P,c)
            d=decide(parts(z,1),lambda i:int(y[i+32]))
            q=P/'results/actions'/(c+'.json')
            save(q,dict(product=c,A=read(af),B=d));done.append(q)
        seal('ACTIONS',[P/'PROTOCOL.sha256',P/'FIRST.sha256']+done)
    else:
        done=[]
        for f,c,i in extension_units():
            z=full(f,c);y=truth(f,c)
            path=P/'extension/results'/(extension_name(c,i)+'.json')
            records=[decide(parts(z,j),lambda k:int(y[32*j+k])) for j in range(2)]
            save(path,dict(product=c,shard=i,records=records));done.append(path)
        seal('EXTENSION',[P/'PROTOCOL.sha256',P/'protocol/carried.json']+done)
    print('Sealed',len(done),'bundles. Extra',extra)
if __name__=='__main__':
    import sys
    main('--extension' in sys.argv)
