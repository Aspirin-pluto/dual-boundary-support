"""Retrospective fixed-quota capacity analysis. No maximizing action is retained."""
from fractions import Fraction as F
from pathlib import Path as P
import sys, math, os
if not __debug__: raise RuntimeError('Assertions must be enabled')
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
ROOT=P(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'R165/frozen/R9/src'))
from paths6 import curve,doubled
FIELDS=('P','G','I','E','U','S','A','B')
GAPS=('capacity_gap','lot_gap','tail_gap','family_gap','gate_gap','action_gap')

def selection(values,k):
    """Score/rank descending, fractional inclusion across the cutoff tie."""
    assert 0<=k<=len(values)
    if k==0:return [F(0)]*len(values)
    cutoff=sorted(values,reverse=True)[math.ceil(k)-1]
    frac=F(k-sum(v>cutoff for v in values),values.count(cutoff))
    assert 0<frac<=1
    w=[frac if v==cutoff else F(int(v>cutoff)) for v in values]
    assert sum(w)==k
    return w

def gain(values,y,k):
    return sum((s for s,pos in zip(selection(values,k),y) if pos),F(0))

def hits(rank,y,quota):
    """Exact per-state hits. Return scaled integers and a common unit."""
    states,m,n=rank.shape
    assert m==5 and n==len(y)==len(rank[0,0]) and len(quota)==m
    unit=math.lcm(*range(1,n+1))*math.lcm(*(F(k).denominator for k in quota))
    cols=[]
    for r,k in enumerate(quota):
        x=rank[:,r,:]
        if k==0:
            cols.append([0]*states);continue
        j=n-math.ceil(k)
        cut=np.partition(x,j,axis=1)[:,j,None]
        above=x>cut
        equal=x==cut
        parts=zip((above@y).tolist(),(equal@y).tolist(),above.sum(1).tolist(),equal.sum(1).tolist())
        budget=int(k*unit)
        row=[]
        for a,b,c,d in parts:
            assert 0<budget-c*unit<=d*unit and (budget-c*unit)%d==0
            row.append(a*unit+b*((budget-c*unit)//d))
        cols.append(row)
    return list(zip(*cols)),unit

def limits(old,near,y,quota,actual):
    """Full double-gate feasibility and oracle bounds. Never return witnesses."""
    n=len(y);p=sum(y)
    assert 0<p<n and len(quota)==5
    yv=np.asarray(y,dtype=np.int64)
    H,C=[np.asarray(v,np.float64) for v in (old,near)]
    Z,_,_,_=curve(H,H-C)
    assert np.array_equal(Z[0],doubled(H)) and np.array_equal(Z[-1],doubled(C))
    W=(Z@yv-p*(p-1)).tolist()
    top,unit=hits(Z,yv,quota)
    first=W[0]
    target=min(first)+math.ceil(F(p*(n-p),50))
    required=sum(1<<r for r in range(5) if first[r]<target)
    assert required
    b=free=safe=sum(top[0])
    legal=False
    for w,v in zip(W,top):
        ok=sum(1<<r for r in range(5) if w[r]>=max(target,first[r]))
        # Shared strength within a state. Enumerate 31 nonempty subsets.
        value=[b]
        for mask in range(1,32):
            bit=mask&-mask
            r=bit.bit_length()-1
            z=value[mask^bit]+v[r]-top[0][r]
            value.append(z)
            free=max(free,z)
            if (mask&required)==required and (mask&~ok)==0:
                legal=True
                safe=max(safe,z)
    base=F(b,unit)
    assert base==sum(gain(x,y,k) for x,k in zip(old,quota))
    # Use only the prior, already signed audit record for A; never maximize it.
    mask=int(actual['mask']); t=F(actual['t'] or 0)
    assert 0<=mask<=31 and 0<=t<=1
    approved=0
    win=[]
    for r,(bb,nn,k) in enumerate(zip(old,near,quota)):
        tau=t if mask&(1<<r) else F(0)
        scores=[F(a)-tau*F(a-c) for a,c in zip(bb,nn)]
        win.append(sum(int(s>u)+int(s>=u) for s,g in zip(scores,y) if g for u,h in zip(scores,y) if not h))
        approved+=gain(scores,y,k)
    if mask:
        assert legal and min(win)>=target and all(a>=b0 for a,b0 in zip(win,first))
    else: assert win==first and approved==base
    assert free>=safe>=max(b,approved*unit)
    return dict(states=len(Z),full_go=int(legal),B=base,A=approved,S=F(safe,unit),U=F(free,unit)),first

def product(name,bb,near,y,actions,checks,plans):
    n=len(y); k=math.ceil(F(n,10))
    assert len(bb)==len(near)==5 and all(len(x)==n for x in bb+near)
    assert set(y)<={0,1} and n>0
    kept=[selection(row,k) for row in bb]
    rows=[]
    for j,start in enumerate(range(0,n,32)):
        sl=slice(start,start+32)
        truth=y[sl]; p=sum(truth)
        full=len(truth)==32
        eligible=full and 0<p<len(truth)
        old=[v[sl] for v in bb]
        cand=[v[sl] for v in near]
        quota=[sum(col[sl]) for col in kept]
        base=sum(sum(w*t for w,t in zip(col[sl],truth)) for col in kept)
        assert base==sum(gain(x,truth,q) for x,q in zip(old,quota))
        ideal=sum(min(q,p) for q in quota)
        assert base<=ideal
        key=f'panel:{name}:{j}:Near:select'
        signed=0
        if full:
            check=checks[key]
            assert bool(check['eligible'])==eligible and check['positives']==p
            action=actions[key]['exact']
            signed=int(action['terminal']=='GO')
            assert signed==int(bool(action['mask']))
        if eligible:
            info,first=limits(old,cand,truth,quota,action)
            assert info['states']==plans[key]['states']
            assert check['base_wins2']==first and check['full_go']==bool(info['full_go'])
            assert info['B']==base and ideal>=info['U']
        else:
            assert not signed
            info=dict(states='',full_go='',B=base,A=base,S=base,U=base)
        rows.append(dict(product=name,lot=j,images=len(truth),defects=p,
                         eligible=int(eligible),slots=sum(quota),signed=signed,
                         I=ideal,E=ideal if eligible else base,**info))
    total=dict(product=name,images=n,defects=sum(y),refs=5,slots=5*k,
               cut_tie_refs=sum(any(0<w<1 for w in col) for col in kept),
               complete=n//32,eligible=sum(x['eligible'] for x in rows),
               full_go=sum(x['full_go'] or 0 for x in rows),signed=sum(x['signed'] for x in rows),
               P=5*sum(y),G=5*min(sum(y),k))
    for f in FIELDS[2:]:total[f]=sum(row[f] for row in rows)
    for label,a,b in zip(GAPS,FIELDS,FIELDS[1:]):
        total[label]=total[a]-total[b]
        assert total[label]>=0
    assert total['S']>=total['B'] and sum(row['slots'] for row in rows)==total['slots']
    assert sum(total[g] for g in GAPS)==total['P']-total['A']
    total['safe_gain']=total['S']-total['B']
    total['actual_gain']=total['A']-total['B']
    for f in ('B','A','S'):
        total[f+'_recall_pct']=float(F(100*total[f],total['P'])) if total['P'] else ''
    return total,rows
