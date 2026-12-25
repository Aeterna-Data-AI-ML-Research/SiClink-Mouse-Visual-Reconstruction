"""Regenerate siclink-task3-fusion.ipynb from siclink_task3_fusion.py (cells split on '# %%' markers)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
src = (HERE / "siclink_task3_fusion.py").read_text().split("\n")
cells, cur, kind = [], [], None


def flush():
    if kind is None:
        return
    lines = cur[:]
    while lines and not lines[-1].strip():
        lines.pop()
    if kind == "markdown":
        lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
    text = [ln + "\n" for ln in lines]
    if text:
        text[-1] = text[-1].rstrip("\n")
    cell = dict(cell_type=kind, metadata={}, source=text)
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


for ln in src:
    if ln.startswith("# %%"):
        flush()
        kind, cur = ("markdown" if "[markdown]" in ln else "code"), []
    else:
        cur.append(ln)
flush()
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
(HERE / "siclink-task3-fusion.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(len(cells), "cells")
