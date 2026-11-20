"""Слой атласа на R1h при покрытии, которое реально даёт очередь загрузки на заданный момент (EXPERIMENTS §147; уточнение §144).

  .venv/bin/python scripts/alead_cover2.py

В §144 покрытие прореживалось случайно. Здесь для каждого кандидата списков R1h, чья структура стоит в очереди NP ∪ COCONUT, берётся
время появления файла потока 1 (каталог запросов атласа, имя = sha1(аддукт|SMILES очереди)); кандидат «покрыт» на момент T, если файл
потока создан не позже T и структура есть в хранилище (ответ сервера ok). Отрицательный режим на скрытом тесте не покрыт вовсе
(поток качает только [M+H]+) — в замере он пуст. Срезы: 17.11 05:19 UTC (хранилище 33 тыс., t495a = 0.501), 19.11 18:10 UTC
(88.8 тыс., t495x = 0.494), сейчас, и вся очередь.
"""
import calendar
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
import unique_fork_pseudo as U  # noqa: E402
from casmi import alead, isdb  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")
AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
RUN, ANS, TEST = "R1h", None, "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet"
CUTS = [("17.11 05:19 (33 тыс.)", "2026-11-17 05:19"), ("19.11 18:10 (88.8 тыс.)", "2026-11-19 18:10"), ("сейчас", None)]


def ts(s):
    return calendar.timegm(time.strptime(s, "%Y-%m-%d %H:%M"))


def main():
    full = isdb.Store(str(AT / "atlas_store_pseudo.npz"))
    pos = full.d["pos"]
    want = set(pos[0])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["smiles", "mono_mass"])
    n = n[n.mono_mass.between(100, 1200)]
    c = pd.read_parquet(AT / "coconut_queue.parquet", columns=["key14", "smiles"])
    first, in_queue = {}, set()
    def take(key, smi):
        if key not in want:
            return
        in_queue.add(key)
        p = A.path(smi, "[M+H]+")
        if p.exists():
            t = p.stat().st_mtime
            first[key] = min(first.get(key, 1e18), t)
    for s in n.smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            take(Chem.MolToInchiKey(m)[:14], s)
    for k, s in zip(c.key14.astype(str), c.smiles):
        take(k, s)
    cur = set(np.load(ROOT / "artifacts/kaggle/casmi_atlas_store/atlas_store.npz")["pos_keys"].tolist())
    print(f"ключей [M+H]+ в хранилище псевдотеста {len(want)}; в очереди {len(in_queue)}; файл потока 1 уже есть у {len(first)}, "
          f"из них в текущем хранилище (ответ ok) {len(set(first) & cur)}", flush=True)
    run, answers = U.SETS["R1h"]
    L, ans, lib = U.load(run, answers)
    sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
    te = pd.read_parquet(ROOT / TEST)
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
    b0 = sub.set_index("molecule_id").smiles
    rows = [(name, {k for k, t in first.items() if k in cur and (cut is None or t <= ts(cut))}) for name, cut in CUTS]
    rows.append(("вся очередь, только [M+H]+", set(in_queue)))
    for name, keys in rows:
        for gap in (0.75, 0.5):
            st = isdb.Store.__new__(isdb.Store)
            st.d = {"pos": ({k: i for k, i in pos[0].items() if k in keys}, pos[1], pos[2], pos[3])}
            res, rep = alead.apply_layer(sub, te, st, lib, gap2=gap, require_lead=True, log=lambda *x: None)
            new = pd.Series({m: rr(v, ans[m]) for m, v in zip(res.molecule_id, res.smiles) if m in ans})
            d = new - base
            ch = [m for m in d.index if res.set_index("molecule_id").smiles[m] != b0[m]]
            print(f"  {name:>28} | покрыто ключей {len(keys):5d} | порог {gap}: замен {len(ch)}, претендент верен {int((new[ch] == 1).sum())}, "
                  f"верный лидер потерян {int(((base[ch] == 1) & (new[ch] < 1)).sum())}, ΔRR {d.sum():+.2f}", flush=True)


if __name__ == "__main__":
    main()
