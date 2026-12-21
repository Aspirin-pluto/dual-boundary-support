"""Exact ranking limits for a mean over the K largest cells. Only NumPy required."""
import numpy as np
from dataclasses import dataclass
import argparse, json

@dataclass
class Curve:
    k: int
    j: np.ndarray
    sums: np.ndarray
    @property
    def original(self):
        return float(self.sums.max()/self.k)
    def score(self, eps):
        if not np.isfinite(eps) or eps < 0:
            raise ValueError('A finite nonnegative amplitude is required.')
        return float((self.sums+self.j*eps).max()/self.k)
    def first_tie(self, target):
        if not np.isfinite(target) or target <= self.original:
            raise ValueError('Target must be finite and higher than the initial score.')
        pos=self.j>0
        if not pos.any():
            return float('inf'),0
        t=(target*self.k-self.sums[pos])/self.j[pos]
        ix=np.argmin(t)
        return float(t[ix]),int(self.j[pos][ix])

def _prefix(x,k):
    if x.size>k:
        x=np.partition(x,-k)[-k:]
    return np.r_[0.,np.cumsum(np.sort(x)[::-1],dtype=np.float64)]

def curve(d,omega,k):
    """Inputs are a map, a mask of permitted sites (not just changed sites), and K."""
    d=np.asarray(d,dtype=np.float64)
    m=np.asarray(omega)
    if d.shape!=m.shape or not np.isin(m,[0,1]).all() or not np.isfinite(d).all():
        raise ValueError('Use a finite map and a binary mask of identical shape.')
    if not isinstance(k,(int,np.integer)) or not 1<=k<=d.size:
        raise ValueError('K must be an integer in [1,n].')
    m=m.astype(bool)
    p,q=_prefix(d[m],k),_prefix(d[~m],k)
    j=np.arange(max(0,k+1-len(q)),len(p))
    return Curve(int(k),j,p[j]+q[k-j])

def observed(d,h,omega,k):
    """Exchange identity, cutoff test, and sharp limit at the realized amplitude."""
    v=curve(d,omega,k)
    if np.shape(h)!=np.shape(d):
        raise ValueError('The before and after maps must have identical shape.')
    d=np.asarray(d,dtype=np.float64).ravel()
    h=np.asarray(h,dtype=np.float64).ravel()
    mask=np.asarray(omega,dtype=bool).ravel()
    if not np.isfinite(h).all() or (h<d).any() or (h[~mask]!=d[~mask]).any():
        raise ValueError('The update must be finite, nonnegative and confined to the mask.')
    i=np.argpartition(d,-k)[-k:]
    theta=d[i].min()
    out=mask.copy()
    out[i]=False
    b=np.sort(h[out & (h>theta)])[::-1][:k]
    a=np.sort(h[i])[:len(b)]
    lower=(h[i]-d[i]).sum()/k
    exact=lower+np.maximum(b-a,0).sum()/k
    upper=lower+(b-theta).sum()/k
    eps=float((h-d).max())
    return dict(base=v.original,actual=v.original+float(exact),lower=float(lower),
                delta=float(exact),upper=float(upper),amp=eps,ceiling=v.score(eps),
                editable=int(mask.sum()),changed=int((h!=d).sum()))

def oracle_auc(base,ceiling,has_sites,bad):
    """Within ONE product and ONE reference. Values are percent, ties half a win."""
    base,ceiling=np.asarray(base,float),np.asarray(ceiling,float)
    bad,sites=np.asarray(bad),np.asarray(has_sites)
    if (base.ndim!=1 or any(x.shape!=base.shape for x in (ceiling,bad,sites))
        or not np.isfinite([base,ceiling]).all() or not np.isin(bad,[0,1]).all()
        or not np.isin(sites,[0,1]).all() or np.unique(bad).size!=2
        or np.any(ceiling<base-1e-9) or np.any(np.abs(ceiling[sites==0]-base[sites==0])>1e-9)):
        raise ValueError('Use aligned score, ceiling, editable and label vectors with both labels present.')
    bad=bad.astype(bool)
    def auc(s):
        diff=s[bad,None]-base[None,~bad]
        return float(100*((diff>0).mean()+.5*(diff==0).mean()))
    return dict(direct=auc(base),capped=auc(ceiling),uncapped=auc(np.where(sites,np.inf,base)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('maps',help='npz containing D and omega and optionally H')
    parser.add_argument('--k',type=int,required=True)
    parser.add_argument('--target',type=float,help='fixed, strictly higher normal score')
    parser.add_argument('--amp',type=float,help='optional amplitude specified before any update')
    o=parser.parse_args()
    with np.load(o.maps,allow_pickle=False) as f:
        v=curve(f['D'],f['omega'],o.k)
        ans=dict(base=v.original)
        if 'H' in f: ans.update(observed(f['D'],f['H'],f['omega'],o.k))
        if o.amp is not None: ans['specified_limit']=v.score(o.amp)
        if o.target is not None:
            a,n=v.first_tie(o.target)
            ans.update(tie_amplitude=None if np.isinf(a) else a,editable_in_topk=n)
        print(json.dumps(ans,indent=2,allow_nan=False))
if __name__=='__main__':main()
