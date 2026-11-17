"""Какая часть пользы слоя атласа (casmi.alead) достижима при неполном хранилище — по источникам кандидатов (EXPERIMENTS §124).

  .venv/bin/python scripts/alead_coverage.py

На Kaggle спектры есть только у загруженных структур: таблица NP вне train в порядке числа организмов (scripts/atlas_np_fetch.py).
Кандидаты списков псевдотестов делятся на классы: Q1 — таблица NP вне train, организмов ≥ 2 (первые ≈ 39 тыс. очереди); Q2 — таблица NP
вне train, один организм (остальные ≈ 97 тыс.); T — таблица NP, структура из train; вне таблицы NP: Xtr — train, C1 / C2 — COCONUT
с организмом / без, X — прочее (ярус PubChem).
Ответ псевдотеста считается «не из train» (как новая молекула теста): Q1 / Q2 по числу организмов, если он есть в таблице, иначе X.
Слой прогоняется на хранилищах Q1, Q1+Q2, Q1+Q2+T и полном (все скачанные кандидаты).
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402
from casmi import alead, isdb  # noqa: E402

STORE = "/mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store_pseudo.npz"
TEST = {"R1h": ("artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "", "artifacts/pseudo_h/answers.csv"),
        "R1t/l/n": ("artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet", "r1t_", "artifacts/pseudo_e180/answers.csv")}


def sub_store(z, keep, path):
    out = {}
    for m in ("pos", "neg"):
        if f"{m}_keys" not in z:
            continue
        keys, off = z[f"{m}_keys"], z[f"{m}_off"]
        idx = [i for i, k in enumerate(keys.tolist()) if k in keep]
        lens = [int(off[i + 1] - off[i]) for i in idx]
        sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx]) if idx else np.zeros(0, int)
        out[f"{m}_keys"] = keys[idx]
        out[f"{m}_off"] = np.concatenate([[0], np.cumsum(lens)]).astype(off.dtype)
        out[f"{m}_mz"], out[f"{m}_w"] = z[f"{m}_mz"][sel], z[f"{m}_w"][sel]
    np.savez(path, **out)
    return isdb.Store(path)


def main():
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "in_casmi_train", "n_organisms"])
    n["org"] = n.n_organisms.fillna(0)
    n = n.sort_values("org", ascending=False).drop_duplicates("ik14")
    org, tr = dict(zip(n.ik14, n.org)), dict(zip(n.ik14, n.in_casmi_train))
    import pyarrow.dataset as ds
    train = set(ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14"]).column(0).unique().to_pylist())
    co = pd.read_csv("/mnt/raid/ashot/gen/ext/coconut/coconut_csv-11-2026.csv", usecols=["standard_inchi_key", "organisms"], low_memory=False)
    co["k"], co["o"] = co.standard_inchi_key.str[:14], co.organisms.notna()
    coco = co.groupby("k").o.max().to_dict()      # COCONUT: ключ → есть ли организм
    z = np.load(STORE, allow_pickle=False)
    allk = set(z["pos_keys"].tolist()) | (set(z["neg_keys"].tolist()) if "neg_keys" in z else set())
    tmp = Path(tempfile.mkdtemp())
    for name, (run, answers) in U.SETS.items():
        tp, pre, af = TEST[name]
        L, ans, lib = U.load(run, answers)
        a = pd.read_csv(ROOT / af)
        ans_std = {str(k) for k in a.ik14} if "ik14" in a else set()

        def cls(k):
            if k not in org:      # вне таблицы NP: train / COCONUT с организмом / COCONUT без организма / прочее (ярус PubChem)
                if k in train and k not in ans_std:
                    return "Xtr"
                return ("C1" if coco[k] else "C2") if k in coco else "X"
            if tr[k] and k not in ans_std:
                return "T"
            return "Q1" if org[k] >= 2 else "Q2"

        c = pd.Series({k: cls(k) for k in allk})
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / tp)
        if pre:
            sub = sub[sub.molecule_id.str.startswith(pre)]
            te = te[te.molecule_id.astype(str).str.startswith(pre)]
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
        kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}

        def rr(v, k):
            ks = []
            for s in v.split(";"):
                x = kc.get(s)
                if x and x not in ks:
                    ks.append(x)
            return 1 / (ks.index(k) + 1) if k in ks[:25] else 0.0

        base = pd.Series({m: rr(v, ans[m]) for m, v in zip(sub.molecule_id, sub.smiles) if m in ans})
        print(f"== {name}{' (r1t)' if pre else ''}: молекул {len(base)}, MRR {base.mean():.4f}; ключей в хранилище по классам {c.value_counts().to_dict()}; "
              f"ответы по классам {pd.Series({k: cls(k) for k in ans_std}).value_counts().to_dict()}")
        for label, classes in (("Q1 (загружено сейчас)", {"Q1"}), ("Q1+Q2 (вся очередь)", {"Q1", "Q2"}), ("Q1+Q2+T (+ NP из train)", {"Q1", "Q2", "T"}),
                               ("… + COCONUT с организмом", {"Q1", "Q2", "T", "C1"}), ("… + весь COCONUT", {"Q1", "Q2", "T", "C1", "C2"}),
                               ("… + train вне NP", {"Q1", "Q2", "T", "C1", "C2", "Xtr"}),
                               ("полное (+ ярус PubChem)", {"Q1", "Q2", "T", "C1", "C2", "Xtr", "X"})):
            st = sub_store(z, set(c.index[c.isin(classes)]), tmp / "s.npz")
            for gap in (0.75, 0.5):
                res, rep = alead.apply_layer(sub, te, st, lib, gap2=gap, require_lead=True, log=lambda *x: None)
                new = pd.Series({m: rr(v, ans[m]) for m, v in zip(res.molecule_id, res.smiles) if m in ans})
                d = new - base
                sw = [r["molecule_id"] for r in rep["rows"] if r["swapped"] and r["molecule_id"] in base.index]
                elig = sum(1 for r in rep["rows"] if r.get("scored", 0) >= 3)
                print(f"   {label:28s} отрыв ≥ {gap:4.2f}: списков с ≥ 3 скорами {elig:3d}, замен {len(sw):2d}, претендент верен {int((new[sw] == 1).sum()):2d}, "
                      f"верный лидер потерян {int((base[sw] == 1).sum()):2d}, Δ {d.sum():+.2f} RR")


if __name__ == "__main__":
    main()
