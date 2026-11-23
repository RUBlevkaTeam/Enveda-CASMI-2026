"""Опись /dav/public/h_plus атласа ICEBERG (только списки файлов, без скачивания; EXPERIMENTS §192).

  .venv/bin/python scripts/atlas_dav_index.py

Формулы — таблица NP + COCONUT, 157–1159 Да; для нужных папок C<n>/H<m> один PROPFIND Depth 1 в секунду через curl --netrc-file (файл доступа создан
пользователем, здесь не читается). Запросы только под /dav/public/h_plus, без перенаправлений. → /mnt/raid/ashot/gen/ext/iceberg_atlas/dav_index_h_plus.parquet
"""
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
BASE = "https://iceberg-ms.mit.edu/dav/public/h_plus"
MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473, Si=27.9769265325, B=11.0093054, Se=79.9165213)


def parse(f):
    return {e: int(n) if n else 1 for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f)}


def main():
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["formula"]).formula.dropna().astype(str)
    cq = pd.read_parquet(AT / "coconut_queue.parquet")
    col = "formula" if "formula" in cq.columns else None
    if col is None:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        sm = [c for c in cq.columns if "smiles" in c][0]
        cf = cq[sm].map(lambda s: (lambda m: CalcMolFormula(m) if m is not None else None)(Chem.MolFromSmiles(s))).dropna()
    else:
        cf = cq[col].dropna().astype(str)
    cnt = Counter(n) + Counter(cf)
    want = {}
    for f, k in cnt.items():
        if "+" in f or "-" in f:
            continue
        p = parse(f)
        if not set(p) <= set(MONO) or "C" not in p or "H" not in p:
            continue
        m = sum(MONO[e] * c for e, c in p.items())
        if 157 <= m <= 1159:
            want[f] = (k, m, p["C"], p["H"])
    dirs = sorted({(c, h) for _, _, c, h in want.values()})
    print("формул", len(want), "папок", len(dirs), flush=True)
    rows, bad, t0 = [], Counter(), time.time()
    for i, (c, h) in enumerate(dirs):
        u = f"{BASE}/C{c if c > 1 else ''}/H{h if h > 1 else ''}/"
        r = subprocess.run(["curl", "-s", "-m", "120", "--netrc-file", os.path.expanduser("~/.netrc-iceberg"), "-X", "PROPFIND", "-H", "Depth: 1", "-w", "\n%{http_code}", u], capture_output=True, text=True)
        body, _, code = r.stdout.rpartition("\n")
        bad[code] += 1
        if code in ("401", "403", "429", "502", "503"):
            print("ответ", code, u, flush=True)
            if code in ("401", "403"):
                break
            time.sleep(60)
        for x in re.findall(r"<(?:\w+:)?response\b.*?</(?:\w+:)?response>", body, re.S):
            hr = re.search(r"href>(.*?)</", x)
            s = re.search(r"getcontentlength[^>]*>(\d+)<", x)
            if hr and s:
                f = unquote(hr.group(1)).rsplit("/", 1)[-1]
                if f.endswith(".mgf"):
                    rows.append((f[:-4], int(s.group(1))))
        if i % 200 == 0:
            print(i, len(rows), dict(bad), f"{time.time() - t0:.0f} с", flush=True)
        time.sleep(1.0)
    d = pd.DataFrame(rows, columns=["formula", "bytes"]).drop_duplicates("formula")
    d["want"] = d.formula.isin(want)
    d["np_structures"] = d.formula.map(lambda f: want[f][0] if f in want else 0)
    d["mass"] = d.formula.map(lambda f: want[f][1] if f in want else float("nan"))
    d.to_parquet(AT / "dav_index_h_plus.parquet")
    w = d[d.want]
    print("файлов в папках", len(d), "нужных формул найдено", len(w), "из", len(want), "| объём %.1f ГБ" % (w.bytes.sum() / 1e9), dict(bad))
    for q in (0.5, 0.8, 0.9, 0.95):
        s = w.sort_values("np_structures", ascending=False)
        k = int((s.np_structures.cumsum() <= q * s.np_structures.sum()).sum())
        print(f"формулы, покрывающие {int(100 * q)}% природных структур: {k}, объём {s.bytes.head(k).sum() / 1e9:.1f} ГБ")


if __name__ == "__main__":
    main()
