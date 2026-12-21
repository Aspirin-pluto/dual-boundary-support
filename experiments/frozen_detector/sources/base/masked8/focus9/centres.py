"""Keep the actual subcell index of every 4x4 maximum. Check the original evidence for exact identity."""
from predict import *
def pick(d,f):
    (w,V),threshold,scale=f
    H,Y=d
    z=(Y-H@w)@V
    e=np.zeros((256,256),'f')
    e[2:-2,2:-2]=np.sqrt(np.einsum('ij,ij->i',z,z)).reshape(252,252)
    blocks=e.reshape(64,4,64,4).transpose(0,2,1,3).reshape(64,64,16)
    return np.maximum(0.,(blocks.max(-1)-threshold)/scale).astype('f2'),blocks.argmax(-1)
def extract(c):
    from eval8 import jobs
    _,ds,r,q=jobs()[c];assert ds=='ad2'
    src=json.loads((SOURCE/'selection.json').read_text())[c]
    fits=[fit(describe(image(row))) for row in src[:5]]
    z=np.load(ROOT/'ring'/(c+'.npz'))['z']
    ids=np.zeros_like(z,dtype='u1')
    for j,row in enumerate(src[len(r):]):
        d=describe(image(row))
        for t,m in enumerate(fits):
            v,k=pick(d,m)
            assert np.array_equal(v,z[t,j])
            ids[t,j]=np.where(v>0,k,0)
    np.savez_compressed(ROOT/'ring'/(c+'_ids.npz'),ids=ids)
    print(c,len(q),flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:extract(c)
