"""Опись /dav/public/h_plus атласа ICEBERG (только списки файлов, без скачивания; EXPERIMENTS §192).
Раскладка: C<n>/H<m>/ — формулы без кислорода, C<n>/O<k>/H<m>/ — с кислородом (первая опись 23.11 папки O пропустила). Ключ --sample: 400 самых
весомых папок и 300 случайных (оценка объёма); без ключа — все нужные папки.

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
            want[f] = (k, m, p["C"], p["H"], p.get("O", 0))
    import random
    import sys
    weight = Counter()
    for k, _, c, h, o in want.values():
        weight[(c, o, h)] += k
    dirs = [d for d, _ in weight.most_common()]
    n_all = len(dirs)
    if "--sample" in sys.argv:
        random.seed(0)
        dirs = dirs[:400] + random.sample(dirs[400:], 300)
    if "--top" in sys.argv:
        dirs = dirs[: int(sys.argv[sys.argv.index("--top") + 1])]
        print("доля природных структур в выбранных папках %.1f%%" % (100 * sum(weight[x] for x in dirs) / sum(weight.values())), flush=True)
    print("папок всего", n_all, "к обходу", len(dirs), flush=True)
    print("формул", len(want), "папок", len(dirs), flush=True)
    rows, bad, t0 = [], Counter(), time.time()
    sizes = {}
    for i, (c, o, h) in enumerate(dirs):
        n_ = lambda e, k: f"{e}{k if k > 1 else ''}"  # noqa: E731
        u = f"{BASE}/{n_('C', c)}/" + (f"{n_('O', o)}/" if o else "") + f"{n_('H', h)}/"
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
                    if f[:-4] in want:
                        sizes.setdefault((c, o, h), []).append((f[:-4], int(s.group(1))))
        if i % 100 == 0:
            print(i, len(rows), dict(bad), f"{time.time() - t0:.0f} с", flush=True)
        time.sleep(1.0)
    d = pd.DataFrame(rows, columns=["formula", "bytes"]).drop_duplicates("formula")
    d["want"] = d.formula.isin(want)
    d["o"] = d.formula.str.contains("O")
    d["np_structures"] = d.formula.map(lambda f: want[f][0] if f in want else 0)
    d["mass"] = d.formula.map(lambda f: want[f][1] if f in want else float("nan"))
    d.to_parquet(AT / ("dav_index_sample.parquet" if "--sample" in sys.argv else "dav_index_top.parquet" if "--top" in sys.argv else "dav_index_h_plus.parquet"))
    if "--sample" in sys.argv:
        top = dirs[:400]
        gb = lambda ds: sum(b for x in ds for _, b in sizes.get(x, [])) / 1e9  # noqa: E731
        cov = sum(weight[x] for x in top) / sum(weight.values())
        rnd = dirs[400:]
        est = gb(rnd) / len(rnd) * (n_all - 400)
        print(f"400 весомых папок: доля природных структур {100 * cov:.1f}%, объём {gb(top):.1f} ГБ (только нужные формулы); 300 случайных: {gb(rnd):.1f} ГБ -> на остальные {n_all - 400} папок ~{est:.0f} ГБ")
    w = d[d.want]
    print("файлов в папках", len(d), "нужных формул найдено", len(w), "из", len(want), "| объём %.1f ГБ" % (w.bytes.sum() / 1e9), dict(bad))
    for q in (0.5, 0.8, 0.9, 0.95):
        s = w.sort_values("np_structures", ascending=False)
        k = int((s.np_structures.cumsum() <= q * s.np_structures.sum()).sum())
        print(f"формулы, покрывающие {int(100 * q)}% природных структур: {k}, объём {s.bytes.head(k).sum() / 1e9:.1f} ГБ")


if __name__ == "__main__":
    main()
