"""Слой атласа на R1h: первый срез покрытия, восстановленный по порядку обхода рабочей очереди (EXPERIMENTS §148; проверка §147).

  .venv/bin/python scripts/alead_cover3.py

§147 считал кандидата покрытым, если файл кэша для SMILES очереди создан не позже T. Кэш общий с загрузчиками псевдотестов
(atlas_r1h.py, atlas_wide.py): файл мог появиться потому, что этот SMILES запрашивался для самого R1h, а не потому, что до него дошла
очередь. Здесь первый срез (17.11 05:19 UTC, хранилище 33 тыс.) восстанавливается только по порядку: первый запуск потока шёл по таблице
NP вне train по убыванию числа организмов (136 203 структуры, код — git e765e4f); позиция N на момент T — последняя позиция, до которой
файлы созданы не позже T плотно (≥ 90% в окне 500). Покрыто = ключи первых N позиций, у которых сервер ответил ok.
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
T1 = calendar.timegm(time.strptime("2026-11-17 05:19", "%Y-%m-%d %H:%M"))
TEST = "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet"


def main():
    full = isdb.Store(str(AT / "atlas_store_pseudo.npz"))
    pos = full.d["pos"]
    want = set(pos[0])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["scorer_key", "smiles", "in_casmi_train", "n_organisms", "mono_mass"])
    n = n[~n.in_casmi_train & n.mono_mass.between(100, 1200)].sort_values("n_organisms", ascending=False).drop_duplicates("scorer_key")
    smiles = n.smiles.tolist()
    mt = np.array([(lambda p: p.stat().st_mtime if p.exists() else np.inf)(A.path(s, "[M+H]+")) for s in smiles])
    before = mt <= T1
    w = 500
    dens = np.convolve(before.astype(float), np.ones(w) / w, mode="valid")
    N = int(np.max(np.nonzero(dens >= 0.9)[0])) + w if (dens >= 0.9).any() else 0
    # файлы «не от очереди»: созданы заметно раньше, чем соседи по порядку (очередь идёт подряд, время растёт с позицией)
    run_max = np.maximum.accumulate(np.where(np.isfinite(mt[:N]), mt[:N], 0))
    early = np.isfinite(mt[:N]) & (mt[:N] < np.median(mt[:2000][np.isfinite(mt[:2000])]) - 3600)
    print(f"очередь первого запуска {len(smiles)}; позиция на 17.11 05:19 UTC: N = {N}; файлов не позже T среди первых N: {int(before[:N].sum())}, "
          f"за пределами N: {int(before[N:].sum())}; созданных раньше начала потока (первые N): {int(early.sum())}", flush=True)
    v2 = set(np.load(AT / "store_versions/v2/atlas_store.npz")["pos_keys"].tolist())
    key = {}
    for i, s in enumerate(smiles):
        if i < N or before[i]:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                key[i] = Chem.MolToInchiKey(m)[:14]
    by_order = {k for i, k in key.items() if i < N} & v2
    by_mtime = {k for i, k in key.items() if before[i]} & v2          # как в §147, но только таблица NP (COCONUT тогда в очереди не было)
    outside = {k for i, k in key.items() if i >= N and before[i]} & v2 & want
    print(f"ключей в хранилище v2 по порядку (первые N): {len(by_order)}; кандидатов R1h среди них: {len(by_order & want)}; "
          f"по времени файла: {len(by_mtime & want)}; из них за пределами N (покрыты только загрузчиком псевдотеста): {len(outside)}", flush=True)
    # сейчас: позиции первого запуска + всё, что очередь (NP и COCONUT) докачала после T, кроме окна замера широких списков 17.11 19:58–21:10
    w0, w1 = (calendar.timegm(time.strptime(x, "%Y-%m-%d %H:%M")) for x in ("2026-11-17 19:58", "2026-11-17 21:10"))
    cur = set(np.load(ROOT / "artifacts/kaggle/casmi_atlas_store/atlas_store.npz")["pos_keys"].tolist())
    later = set()
    nall = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["smiles", "mono_mass"])
    nall = nall[nall.mono_mass.between(100, 1200)]
    c = pd.read_parquet(AT / "coconut_queue.parquet", columns=["key14", "smiles"])
    def late(s):
        p = A.path(s, "[M+H]+")
        if not p.exists():
            return False
        x = p.stat().st_mtime
        return x > T1 and not (w0 <= x <= w1)
    for s in nall.smiles:
        if late(s):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                later.add(Chem.MolToInchiKey(m)[:14])
    for k, s in zip(c.key14.astype(str), c.smiles):
        if k in want and late(s):
            later.add(k)
    now = (by_order | later) & cur
    print(f"сейчас: кандидатов R1h, покрытых очередью: {len(now & want)} (первые N: {len(by_order & want)}, докачано позже: {len((later & cur & want) - by_order)})", flush=True)
    run, answers = U.SETS["R1h"]
    L, ans, lib = U.load(run, answers)
    sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
    te = pd.read_parquet(ROOT / TEST)
    ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}

    def rr(v, k):
        ks = []
        for s in v.split(";"):
            x = kc.get(s) or U._mkey(s)
            if x and x not in ks:
                ks.append(x)
        return 1 / (ks.index(k) + 1) if k in ks[:25] else 0.0

    base = pd.Series({m: rr(v, ans[m]) for m, v in zip(sub.molecule_id, sub.smiles) if m in ans})
    b0 = sub.set_index("molecule_id").smiles
    for name, keys in (("по порядку очереди (первые N)", by_order), ("сейчас, только очередь", now), ("по времени файла, таблица NP", by_mtime)):
        for gap in (0.75, 0.5):
            st = isdb.Store.__new__(isdb.Store)
            st.d = {"pos": ({k: i for k, i in pos[0].items() if k in keys}, pos[1], pos[2], pos[3])}
            res, rep = alead.apply_layer(sub, te, st, lib, gap2=gap, require_lead=True, log=lambda *x: None)
            r1 = res.set_index("molecule_id").smiles
            new = pd.Series({m: rr(v, ans[m]) for m, v in zip(res.molecule_id, res.smiles) if m in ans})
            d = new - base
            ch = [m for m in d.index if r1[m] != b0[m]]
            det = "; ".join(f"{m}: {base[m]:.2f}→{new[m]:.2f}" for m in ch)
            print(f"  {name:>30} | ключей кандидатов {len(keys & want):4d} | порог {gap}: замен {len(ch)}, претендент верен {int((new[ch] == 1).sum())}, "
                  f"верный лидер потерян {int(((base[ch] == 1) & (new[ch] < 1)).sum())}, ΔRR {d.sum():+.2f} | {det}", flush=True)


if __name__ == "__main__":
    main()
