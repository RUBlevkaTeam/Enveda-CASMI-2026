"""Из каких пулов приходят кандидаты списков форка вне таблицы NP (EXPERIMENTS §124): train, COCONUT, прочее.

  .venv/bin/python scripts/alead_pools.py

Списки псевдотестов R1h и R1t (первые 25 кандидатов), ключ — первый блок InChIKey. Классы: Q — таблица NP вне train (очередь загрузки атласа),
T — таблица NP и train, tr — train вне таблицы NP, coco — COCONUT вне таблицы NP и вне train, other — ничего из перечисленного.
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402

PRE = {"R1h": "", "R1t/l/n": "r1t_"}


def ik(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def main():
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "in_casmi_train"])
    np_tr, np_q = set(n.ik14[n.in_casmi_train]), set(n.ik14[~n.in_casmi_train])
    train = set(ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14"]).column(0).unique().to_pylist())
    coco = set(pd.read_parquet("/mnt/raid/ashot/gen/ext/coconut/key14_collections.parquet").iloc[:, 0])
    print("train", len(train), "COCONUT", len(coco), "NP вне train", len(np_q), "NP в train", len(np_tr))

    def cls(k, is_ans):
        if k in np_q or (is_ans and (k in np_tr)):
            return "Q"
        if k in np_tr:
            return "T"
        if k in train and not is_ans:
            return "tr"
        if k in coco:
            return "coco"
        return "other"

    for name, (run, answers) in U.SETS.items():
        pre = PRE[name]
        L, ans, lib = U.load(run, answers)
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
        kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
        rows = []
        for m, v in zip(sub.molecule_id, sub.smiles):
            if m not in ans or (pre and not m.startswith(pre)) or lib.get(m, 0) >= 0.9:
                continue
            ss = v.split(";")[:25]
            mk = [kc.get(s) for s in ss]
            has = ans[m] in mk
            for r, (s, k) in enumerate(zip(ss, mk), 1):
                rows.append((m, r, cls(ik(s), k == ans[m]), has, k == ans[m]))
        t = pd.DataFrame(rows, columns=["m", "rank", "cls", "has", "is_ans"])
        print(f"== {name}{' (r1t)' if pre else ''}: небиблиотечных списков {t.m.nunique()}, с ответом в списке {t[t.has].m.nunique()}")
        for label, q in (("лидер, все списки", t[t['rank'] == 1]), ("лидер, ответ в списке", t[(t['rank'] == 1) & t.has]),
                         ("места 1–5, ответ в списке", t[(t['rank'] <= 5) & t.has]), ("места 1–25, все списки", t), ("ответы (где есть)", t[t.is_ans])):
            print(f"   {label:28s} n={len(q):5d} ", (q.cls.value_counts(normalize=True).reindex(["Q", "T", "tr", "coco", "other"]).fillna(0) * 100).round(0).astype(int).to_dict())


if __name__ == "__main__":
    main()
