"""Two fixed score-domain interventions. Inputs contain no annotations."""
import numpy as np

DOWN=('Protect','Post','Shift','Mass')
UP=('Restore','Self','Moved','Equal')
METHODS=DOWN+UP
def outside(x):
    n=len(x)
    v=np.median(x.reshape(n,2,224,2,224),axis=(2,4)).reshape(n,4)
    u=np.stack([np.median(np.delete(v,j,axis=1),axis=1) for j in range(4)],axis=1)
    return u.reshape(n,2,2).repeat(224,1).repeat(224,2)

def shift(x):
    return np.roll(x,(224,224),(1,2))
def pos(x):
    return np.maximum(x,0)
def mass(x):
    return x.sum((1,2),dtype='f8',keepdims=True)
def match(x,k):
    y=k*(mass(x)/np.maximum(mass(k),1e-30)).astype('f4')
    assert np.allclose(mass(x),mass(y),atol=1e-5,rtol=2e-6)
    return y

def maps(a,b,d,g):
    ratio=(a.mean((1,2))/b.mean((1,2)))[:,None,None]
    b=b*ratio
    g=g*ratio
    H=.5*(a+b)
    yield 'BB',H
    x,y=pos(d-a),pos(g-b)
    gap=np.abs(a-b)
    e=outside(np.abs(d-g))
    weak=a<=b
    margin=gap-e
    cut=.5*pos(margin-np.where(weak,x,y))
    yield 'Protect',H-cut
    yield 'Post',H-.5*pos(margin)
    yield 'Shift',H-.5*pos(margin-np.where(weak,shift(x),shift(y)))
    yield 'Mass',H-match(cut,gap)
    del e,weak,margin,cut,gap
    u,v=pos(x-outside(x)),pos(y-outside(y))
    m,n=pos(d-outside(d)),pos(g-outside(g))
    r,s=np.minimum(u,n),np.minimum(v,m)
    yield 'Restore',H+.5*(r+s)
    yield 'Self',H+.5*(u+v)
    yield 'Moved',H+.5*(np.minimum(u,shift(n))+np.minimum(v,shift(m)))
    yield 'Equal',H+.5*(match(r,x)+match(s,y))
