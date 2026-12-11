import pathlib

p = pathlib.Path(r"_promptad/repo/PromptAD/model.py")
s = p.read_text(encoding="utf-8")

bad = (
    "        import os as _os\n"
    "    _ckpt = _os.environ.get('PROMPTAD_CKPT')\n"
    "    model, _, _ = CLIPAD.create_model_and_transforms(model_name=backbone, pretrained=(_ckpt or pretrained_dataset), precision = self.precision)\n"
)
good = (
    "        import os as _os\n"
    "        _ckpt = _os.environ.get(\"PROMPTAD_CKPT\")\n"
    "        model, _, _ = CLIPAD.create_model_and_transforms(\n"
    "            model_name=backbone, pretrained=(_ckpt or pretrained_dataset), precision=self.precision)\n"
)
assert bad in s, "pattern not found"
p.write_text(s.replace(bad, good), encoding="utf-8")
print("fixed")
