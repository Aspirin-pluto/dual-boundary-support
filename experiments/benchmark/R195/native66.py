"""Frozen R11 Base / Free on variable unlabeled queries. No target annotations at inference."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from forward import runmod, material
from reuse import restore, render, dense

cv2.setNumThreads(1)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def top(a):
    y = a.ravel()
    return float(y[np.argpartition(y, -2007)[-2007:]].mean())


def main(c):
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    start = time.monotonic()
    root = Path(os.environ["R66"]).resolve()
    w = root / "work66"
    spec = json.loads((w/".ready66.json").read_bytes())
    assert c in spec["groups"] and all(sha(root/k) == v for k,v in spec["code"].items())
    src = w / "transfer27/runs" / c
    assert sha(src/"readout.py") == spec["sources"]["archived_readout.py"]
    assert sha(w/"transfer27/forward.py") == spec["sources"]["archived_forward.py"]
    N=int(os.environ["N95"])
    model = runmod(c)
    assert model.E == src and model.N == N
    assert all(set(x) == {"file"} for x in model.INVENTORY["test"])
    assert not (src/"computed/geometry.npz").exists()
    meta = json.loads((src/"large/cache/software.json").read_bytes())
    identity = meta["inputs"]
    assert identity["weights"] == "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b"
    assert identity["angles"] == "df7a15f28c1a582d6aaaa8e579d5a4105df5654ae9080ad657c5a9653a9da7e1"
    assert meta["hardware"]["extractor"] == sha(w/"r66_gpu_large.py")
    p = w/"anonymous"/c/"selected.sha256"
    assert sha(p) == spec["groups"][c]
    ids = [line.split()[0] for line in p.read_text().splitlines()]
    assert identity["references"] + identity["queries"] == ids
    dest = root/"native"/c
    dest.mkdir(parents=True, exist_ok=True)
    assert not dest.is_symlink() and dest.resolve().is_relative_to(root)
    # Check the R12 renderer and readout independently, as in R11/score.py.
    guard = {t: (digest(H), s.copy()) for t,H,s,q1,q3 in model.predict()}
    assert set(guard) == set(range(5))
    files = {}
    audit = []
    for t, _, x, T, price, parts, q1, q3, pack in material(c, model):
        b, xx, tt, o, q, r = pack
        free = np.minimum(T, np.minimum(b[3], b[4]))
        assert T.shape == x.shape == free.shape == (N,32,32)
        assert np.all(free <= x+1e-4) and np.all(x <= T+1e-4)
        gate = int(q3 <= 2*q1)
        out = dict(gate=np.int64(gate), q1=np.float64(q1), q3=np.float64(q3))
        checks = {}
        for name, z in (("Guard", x), ("Base", T), ("Free", free)):
            z = z.astype("f")
            first, H = restore(b, z, T, o, q, r, *parts[0])
            for field in parts[1:]:
                render(first, H, dense(T), dense(z), price, *field)
            del first
            assert H.shape == (N,448,448) and H.dtype == np.float32 and np.isfinite(H).all()
            raw = np.array([top(a) for a in H], dtype=np.float64)
            med = np.quantile(z, .5, axis=(1,2))
            default = raw - med * float(gate)
            checks[name] = dict(heat=digest(H), grid=digest(z), scores=digest(default))
            if name == "Guard":
                assert digest(H) == guard[t][0]
                np.testing.assert_array_equal(default, guard[t][1])
            else:
                out[name] = H
                prefix = "base_" if name == "Base" else ""
                out[prefix+"raw"] = raw
                out[prefix+"default"] = default
                # Recover the actual offset via the R61 subtraction path.
                out[prefix+"bias"] = raw - default
                np.testing.assert_allclose(raw-default, med * gate, rtol=1e-6, atol=1e-7)
        target = dest/f"ref{t}.npz"
        tmp = target.with_suffix(".npz.part")
        with tmp.open("wb") as f:
            np.savez(f, **out)
        tmp.replace(target)
        files[target.name] = sha(target)
        audit.append(dict(ref=t, gate=gate, q1=float(q1), q3=float(q3), hashes=checks))
        print("SEALED R66", c, t, "gate", gate, "Base/Free and original Guard parity", flush=True)
        del out,H
    assert len(files) == len(audit) == 5
    rec = dict(product=c, n=N, selected=spec["groups"][c], inputs=ids, files=files, references=audit,
               staged=sha(w/".ready66.json"), encoder=meta, large=sha(src/"large/cache/checks.json"),
               small=sha(src/"small/out/small_log.json"), elapsed_s=time.monotonic()-start)
    tmp = dest/"done.json.part"
    tmp.write_text(json.dumps(rec, sort_keys=True, allow_nan=False))
    tmp.replace(dest/"done.json")
    print("R66 NATIVE PASS", c, len(files), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
