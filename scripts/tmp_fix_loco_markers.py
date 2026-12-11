import pathlib

md = pathlib.Path(r"docs/tables/T1_big_table.md")
s = md.read_text(encoding="utf-8")
s = s.replace(
    "| | | MVTec LOCO | 73.0 | 91.1† | **75.1** | – | 69.5† | <u>74.1</u> |",
    "| | | MVTec LOCO | 73.0 | **91.1†** | <u>75.1</u> | – | 69.5† | 74.1 |",
)
s = s.replace(
    "| | | MVTec LOCO | – | 88.3† | – | – | – | 67.4 |",
    "| | | MVTec LOCO | – | **88.3†** | – | – | – | <u>67.4</u> |",
)
md.write_text(s, encoding="utf-8")

sc = pathlib.Path(r"scripts/make_table_docx.py")
t = sc.read_text(encoding="utf-8")
t = t.replace(
    '("MVTec LOCO", "73.0", "91.1†", "75.1b", "–", "69.5†", "74.1u"),',
    '("MVTec LOCO", "73.0", "91.1b†", "75.1u", "–", "69.5†", "74.1"),',
)
t = t.replace(
    '("MVTec LOCO", "–", "88.3†", "–", "–", "–", "67.4"),',
    '("MVTec LOCO", "–", "88.3b†", "–", "–", "–", "67.4u"),',
)
sc.write_text(t, encoding="utf-8")
print("markers fixed")
