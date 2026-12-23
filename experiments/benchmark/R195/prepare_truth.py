"""From the private workspace, check the prediction seal before building evaluation masks."""
import hashlib
import json
import sys
from pathlib import Path as P

from PIL import Image
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(job_id):
    if not __debug__:
        raise RuntimeError("Run without -O")
    j, = [entry for entry in read(P("private/jobs.json")) if entry["id"] == job_id]
    w = P("jobs") / job_id
    rec = read(w / "bb_done.json")
    assert rec["config"]["groups"]["impeller"] == j["selected"]
    assert sha(w / "inputs/impeller/selected.sha256") == j["selected"]
    assert rec["config"]["n"] == j["n"]
    for name in ("bb_maps.npy", "bb_scores64.npy"):
        assert sha(w / name) == rec["outputs"][name], name
    source=P('private')/('visa.json' if j['dataset']=='visa' else 'mv.json')
    items=sorted([r for r in read(source) if (r['dataset'],r['product'],r['role'])==(j['dataset'],j['product'],'test')],key=lambda r:r['i'])
    lines=(w/'inputs/impeller/selected.sha256').read_text().splitlines()[5:]
    assert len(items)==len(lines)==j['n']
    mask=np.zeros((j['n'],448,448),np.uint8);y=np.zeros(j['n'],np.uint8)
    for i,r in enumerate(items):
        assert i==r['i'] and r['sha256']==lines[i].split()[0]
        y[i]=r['bad']
        if not y[i]:continue
        for f in (r['mask'] if isinstance(r['mask'],list) else [r['mask']]):
            with Image.open(f) as m:
                a=np.asarray(m.resize((448,448),Image.Resampling.NEAREST))
                mask[i]|=(a>0 if a.ndim==2 else (a[:,:,:3]>0).any(-1)).astype('u1')
        assert mask[i].any(),(j,i,'empty 448 mask')
    with (w / "truth.npz").open("xb") as stream:
        np.savez_compressed(stream, y=y, mask=mask)


if __name__ == "__main__":
    main(sys.argv[1])
