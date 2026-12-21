"""Read the evidence for direct and context-relative departures from one normal colour law."""
from inputs10 import *
def read_one(path,c,span=range(5)):
    d=np.load(path/(c+'.npz'))
    assert list(d['refs'])==list(span)
    return d['z'].astype('f'),d['peaks'].astype('f'),d['ids']
def sources10(dst,c):
    if dst.name not in ('direct','joint','repeat','repeat_direct'):
        return [read_one(dst,c)]
    repeat=dst.name.startswith('repeat')
    src=BASE/'other' if repeat else BASE
    span=range(5,10) if repeat else range(5)
    law=np.load(src/'trust'/(c+'.npy'))
    use=(2*law[:,:,0]<law[:,:,1])
    out=[]
    for method in (['no_ring'] if dst.name.endswith('direct') else ['no_ring','region']):
        z,p,ids=read_one(src/method,c,span)
        z[~use]=0
        out.append((z,p,ids))
    return out
