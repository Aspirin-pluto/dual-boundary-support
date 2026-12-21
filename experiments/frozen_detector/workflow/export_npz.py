"""Ordinal score export only; no labels available to this code."""
from pathlib import Path
import csv, gzip,sys,numpy as np
p=Path(sys.argv[1]);c=sys.argv[2]
with gzip.open(p/(c+'.csv.gz'),'rt') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==320 and all('bad' not in q for q in rows)
def read(name):
    return np.asarray([float(row[name]) for row in rows]).reshape(5,64)
np.savez(p/'bridge.npz', H=read('H'), M=read('med_x'), F=read('F'), g=np.array([r['enabled']=='True' for r in rows]).reshape(5,64))
