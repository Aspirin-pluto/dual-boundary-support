import pathlib

p = pathlib.Path(r"scripts/make_table_docx.py")
s = p.read_text(encoding="utf-8")
assert '"91.1b†"' in s
s = s.replace('"91.1b†"', '"91.1†b"')
s = s.replace('"88.3b†"', '"88.3†b"')
p.write_text(s, encoding="utf-8", newline="")
print("ok")
