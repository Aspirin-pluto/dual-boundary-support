from pathlib import Path
import sys,os,time,json,numpy as np
P=Path('..');B=P/'bundle3'
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def load(path):
 with np.load(path) as d:return dict(d)
def save(f,**data):
 f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
 t=f.with_suffix('.tmp.npz');np.savez_compressed(t,**data);t.replace(f)
def jobs():
 out={}
 for root,ds,raw in [('reliable','ad2','freshdata'),('holdout','loco','loco'),('externalfit',None,'external3'),('mtfit','mt','mt3')]:
  for cat,t in json.load(open(B/root/'protocol/manifest.json')).items():
   refs=[(P/'reliable/selection' if ds=='ad2' else P/raw)/f for f in t['support']]
   qs=[P/raw/q['file'] for q in t['test']]
   if ds=='ad2':
    hist=json.load(open('history.json'))[cat]
    refs.extend([P/raw/f for f in hist])
   out[cat]=(B/root,ds or cat,refs,qs)
 return out
def base(cat):
 z=load(B/'context3/evidence'/(cat+'.npz'))
 if cat=='mt':z.update(load(B/'context3/evidence/mt_blind.npz'))
 if jobs()[cat][1]=='ad2':
  h=load(B/'context3/evidence'/(cat+'_previous.npz'))
  z['c']=np.concatenate([z['c'],h['c']])
 return z
