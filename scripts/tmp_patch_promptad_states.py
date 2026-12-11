import pathlib

root = pathlib.Path(r"_promptad/repo/PromptAD")

ap = root / "ad_prompts.py"
s = ap.read_text(encoding="utf-8")
if "class_state_abnormal_generic" not in s:
    s += (
        "\n\n# Fallback states for datasets whose class names are not in the MVTec/VisA\n"
        "# banks (e.g. MPDD, LOCO). The template only needs a defect phrase; the class\n"
        "# name is substituted into '{}'. This is part of our reimplementation.\n"
        "class_state_abnormal_generic = [\n"
        "    '{} with hole',\n"
        "    '{} with color stain',\n"
        "    '{} with metal contamination',\n"
        "    '{} with crack',\n"
        "    '{} with deformation',\n"
        "]\n"
    )
    ap.write_text(s, encoding="utf-8")

m = root / "model.py"
t = m.read_text(encoding="utf-8")
old = (
    "        state_anomaly1 = state_anomaly + class_state_abnormal[classname]\n"
)
new = (
    "        from .ad_prompts import class_state_abnormal_generic\n"
    "        if classname not in class_state_abnormal:\n"
    "            print(f'[patched] no class state for {classname!r}; using generic defect states')\n"
    "        state_anomaly1 = state_anomaly + class_state_abnormal.get(\n"
    "            classname, class_state_abnormal_generic)\n"
)
assert old in t, "state line not found"
m.write_text(t.replace(old, new), encoding="utf-8")
print("patched")
