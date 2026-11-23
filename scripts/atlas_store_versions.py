"""Сверка версий хранилища атласа (EXPERIMENTS §187, поправка): вложены ли они и совпадают ли спектры общих ключей; что
происходит с найденными заменами на НАСТОЯЩИХ версиях хранилища (не на случайной модели покрытия).

  .venv/bin/python scripts/atlas_store_versions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from alead_store_check import TEST  # noqa: E402
from casmi import alead, isdb  # noqa: E402

AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")


def main():
    files = sorted(AT.glob("store_versions/*/*.npz")) + [AT / "atlas_store_np.npz"]
    st = {}
    for f in files:
        name = f.parent.name if "store_versions" in str(f) else f.stem
        st[name] = isdb.Store(str(f))
        print(f"{name}: {f.name}, ключей", {m: len(v[0]) for m, v in st[name].d.items()}, flush=True)
    names = list(st)
    ref = "v2"
    assert ref in st, names
    kr = [str(k) for k in st[ref].d["pos"][0]]
    for n in names:
        if n == ref:
            continue
        kn = {str(k) for k in st[n].d["pos"][0]}
        common = [k for k in kr if k in kn]
        same = diff = 0
        cs = []
        for k in common:
            a, b = st[ref].get("pos", k), st[n].get("pos", k)
            if len(a[0]) == len(b[0]) and np.allclose(a[0], b[0], atol=1e-3) and np.allclose(a[1], b[1], atol=1e-3):
                same += 1
            else:
                diff += 1
                cs.append(isdb.cosine(a, b))
        print(f"{ref} → {n}: общих ключей {len(common)} из {len(kr)}; спектр совпал у {same}, отличается у {diff}" + (f" (косинус старого с новым: медиана {np.median(cs):.3f}, < 0.9 у {int((np.array(cs) < 0.9).sum())})" if cs else ""), flush=True)
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        test = pd.read_parquet(ROOT / TEST[which])
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        ra = P.ranks(sub, ans, kc)
        lists = {str(m): v.split(";") for m, v in zip(sub.molecule_id, sub.smiles)}
        res = {}
        for n in names:
            _, rep = alead.apply_layer(sub, test, st[n], lib, [], gap2=0.75, log=lambda *a: None)
            res[n] = {r["molecule_id"]: r for r in rep["rows"]}
            sw = [r for r in rep["rows"] if r.get("swapped")]
            good = [r["molecule_id"] for r in sw if kc.get(lists[r["molecule_id"]][r["top"]]) == ans.get(r["molecule_id"])]
            lost = [r["molecule_id"] for r in sw if ra.get(r["molecule_id"]) == 1]
            print(f"[{which}] {n}: списков с ≥ 3 оценёнными {rep['scored_lists']}, замен {len(sw)}, найдено {len(good)} {good}, потеряно {len(lost)}", flush=True)
        for m, r in res[ref].items():
            if r.get("swapped") and kc.get(lists[m][r["top"]]) == ans.get(m):
                print(f"   верная замена {m} в {ref}: " + " | ".join(f"{n}: оценено {res[n][m].get('scored')}, вершина {res[n][m].get('top')}, отрыв {res[n][m].get('gap2')}" for n in names))


if __name__ == "__main__":
    main()
