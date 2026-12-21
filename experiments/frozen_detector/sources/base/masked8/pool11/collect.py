from reuse import *
import cv2,hashlib
cv2.setNumThreads(1)
def gather(c,group):
    dest=TMP11/group;dest.mkdir(exist_ok=True,parents=True)
    a=old(group);hashes=[]
    for t,F,x,T,A,p,b,o,q,r,fields in episodes(c,group):
        rows=[];low=[];values=[]
        for j,h in enumerate(F):
            flat=h.ravel()
            ix=np.argpartition(flat,-dense8.K)[-dense8.K:]
            v=flat[ix];h0=v.min()
            mask=np.zeros(h.size,'u1');mask[ix]=1
            n,ids=cv2.connectedComponents(mask.reshape(h.shape),connectivity=8)
            labels=ids.ravel()[ix]-1
            assert labels.min()==0
            y,k=ix//448,ix%448
            i32=(y//14)*32+k//14;i64=(y//7)*64+k//7
            def avg(vals):return np.bincount(labels,weights=vals)/N
            def max_(vals):
                arr=np.zeros(n-1)
                np.maximum.at(arr,labels,vals)
                return arr
            N=np.bincount(labels)
            B=dense(x[j:j+1]).ravel()[ix]
            D=dense(A[j:j+1]).ravel()[ix]
            R=v-B;J=np.maximum(0.,v-(B+D))
            lo,hi=np.quantile(x[j],[.5,.95])
            std=x[j].std()
            u,A2=np.partition(v,[dense8.K-196,dense8.K-49])[-196:].mean(),np.partition(v,-49)[-49:].mean()
            fog=(T[j]-x[j]).ravel()[i32]
            pv=p[j].ravel()[i64]
            e=b[7][j].ravel()[i32]/np.maximum(1e-6,b[-2])
            episode=np.stack([N,avg(v),max_(v),avg(B),max_(B),avg(R),max_(R),avg(J),max_(J),
                               avg(fog),avg(pv),avg(e),avg(y),avg(k)],axis=1)
            rows.append(episode)
            values.append([float(v.mean()),h0,u,A2,v.max(),lo,hi,std,x[j].mean(),x[j].max(),
                    float(x[j].std()),J.sum()/dense8.K,R.sum()/dense8.K,B.mean(),np.mean(v-h0),n-1])
            low.append(cv2.resize(h,(64,64),interpolation=cv2.INTER_AREA))
        assert np.array_equal(np.array(values)[:,0],verify(c,t,F,a))
        hashes.append([c,t,len(F),int(a[(a.category==c)&(a.ref==t)].overlap.sum()),hashlib.sha256(memoryview(np.ascontiguousarray(F))).hexdigest()])
        np.savez(dest/(c+'_'+str(t)+'.npz'),vals=np.array(values),regions=np.concatenate(rows),low=np.array(low),x=x,T=T,
                 fine=A,raw=p,cost=b[0],single=b[3],nn=b[4],ctx=b[7],scale=b[-2],per_ref=b[-1])
        print('ok',c,t,flush=True)
    pd.DataFrame(hashes,columns=['category','ref','n','overlap','map_digest']).to_csv(dest/(c+'.sha.csv'),index=False)
if __name__=='__main__':
    for c in sys.argv[2:]:gather(c,sys.argv[1])
