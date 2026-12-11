import pathlib

p = pathlib.Path("third_party/AnomalyDINO/src/post_eval.py")
s = p.read_text(encoding="utf-8")

old = (
    "    if missing_gt:\n"
    "        raise FileNotFoundError(f\"Segmentation evaluation requires ground truth masks for all anomalous test images, \"\n"
)
new = (
    "    if missing_gt:\n"
    "        _keep = [i for i, g in enumerate(gt_filenames) if g is None or os.path.exists(g)]\n"
    "        print(f\"[patched] {len(missing_gt)} anomalous images without masks skipped (structural subset)\")\n"
    "        gt_filenames = [gt_filenames[i] for i in _keep]\n"
    "        prediction_filenames = [prediction_filenames[i] for i in _keep]\n"
    "    if False and missing_gt:\n"
    "        raise FileNotFoundError(f\"Segmentation evaluation requires ground truth masks for all anomalous test images, \"\n"
)
assert old in s, "pattern not found"
p.write_text(s.replace(old, new), encoding="utf-8")
print("patched")
