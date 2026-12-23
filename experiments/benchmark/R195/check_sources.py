"""Verify the count adaptations for the frozen R11 workflow."""
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "bootstrap.py": "19b288c0695705c9ce9db089cc227c852e471e05c3d97e249f306a0b41d30733",
    "prepare.py": "daa1a5917753a76dd4a3d219cc9a4e2e0350d8ddc86ba340b81f4fd86b217b30",
    "extra8.py": "39fe92c0bfee0a8af1c5350ecab4ed2d582b868278cca1b19e47badc7c84de1f",
    "archived_readout.py": "6a156267ea8f4883e8d26db317ffb0c90fd41a3bb60f4c367dca0551be1aeec4",
    "archived_forward.py": "45ef4512658c0bb8e5843bfef171d2b4994a37bee4ec478ed7fd9bf1c5a7aad0",
    "gpu_large.py": "9d2316aef8318e8da93aa9bf8fa1ca656ff74212fae212c5b6339c2d1346e89d",
}
PATCH = {
    "prepare.py": [("range(64)", "range(36)")],
    "gpu_large.py": [("len(queries) == 64", "len(queries) == 36"),
                     ("len(set(refs + queries)) == 69", "len(set(refs + queries)) == 41"),
                     ("64 distinct queries", "36 distinct queries"),
                     ('sig["queries"])) == 69', 'sig["queries"])) == 41')],
    "extra8.py": [("data.shape==(64,32,32,1024)", "data.shape==(36,32,32,1024)"),
                  ("rec['n']==64", "rec['n']==36"), ("x.shape==(64,32,32)", "x.shape==(36,32,32)")],
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def derived(name, path):
    assert sha(path) == PINS[name], (name, sha(path))
    code = path.read_text()
    for before, after in PATCH[name]:
        assert code.count(before) == 1, (name, before)
        if after!='36 distinct queries':
            after=after.replace('36','int(os.environ["N95"])').replace('41','(5+int(os.environ["N95"]))')
        else:after='N95 distinct queries'
        code = code.replace(before, after)
    # Keep repeated tests, while rejecting all support/query overlap.
    if name == 'prepare.py':
        before = "assert len(set(f.split()[0] for f in files))==len(files)"
        assert code.count(before)==1
        code = code.replace(before, "hids=[f.split()[0] for f in files]\nassert len(set(hids[:5]))==5 and set(hids[:5]).isdisjoint(hids[5:])")
    if name == 'gpu_large.py':
        before = 'len(set(sig["references"] + sig["queries"])) == (5+int(os.environ["N95"]))'
        assert code.count(before)==1
        code = code.replace(before, 'len(set(sig["references"]))==5 and set(sig["references"]).isdisjoint(sig["queries"])')
    compile(code, name, "exec")
    return code


if __name__ == "__main__":
    # Verify the archived tree and the generated variable-size adaptations only.
    assert __debug__
    src = ROOT.parents[1] / "frozen_detector"
    for name, h in PINS.items():
        f = src/name if name == "gpu_large.py" else src/"workflow"/name
        assert sha(f) == h, f
        if name in PATCH:
            derived(name, f)
    print("PASS 6 frozen sources and verified count adaptations")
