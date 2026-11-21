"""Шаг 3 проверки «свои синтетические спектры как обучающие данные» (EXPERIMENTS §161): данные обучения MSNet с симуляцией
для кандидатов настоящих списков базы на псевдотестах R1t и R1h.

  CASMI_R1H_RUN=artifacts/pseudo_h/run2 .venv/bin/python scripts/sim_build_r1.py     # → /mnt/raid/ashot/gen/fpnet_data_sim3

База — fpnet_data_simB (реальные спектры train + спектры атласа 6 287 природных структур train, scripts/sim_build_data.py).
Добавляются спектры атласа [M+H]+ для всех покрытых кандидатов списков (стадия `pre_apex_extlib`) тех молекул R1t / R1h, у которых
ответ есть в списке и есть спектр [M+H]+ — ответов и не ответов одинаково, как было бы в бою: симуляция для вселенной кандидатов,
без знания ответа. Строки — энергии, ближайшие к 20 / 40 / 60 эВ, и их сумма; каждая дважды, с токенами Orbitrap и timsTOF
(запросы R1t — timsTOF). Кандидаты вне целей обучения получают новые номера целей (отпечаток каноничного таутомера, как
targets.npy; строки decoy_idx = −1). Реальных спектров ответов в обучении нет: R1t и R1h — структуры вне train.
Таблица кандидатов для оценки — r1_cands.parquet (set, molecule_id, место в списке, smiles, key, target, has_sim, is_answer).
"""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
import sim_build_data as S  # noqa: E402
from casmi import fpnet  # noqa: E402
from casmi.msnet_infer import taut_morgan_bits  # noqa: E402

BASE = Path("/mnt/raid/ashot/gen/fpnet_data_simB")
OUT = Path("/mnt/raid/ashot/gen/fpnet_data_sim3")
K = fpnet.K_PEAKS


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = json.loads((BASE / "info.json").read_text())
    toks, H = [info["instruments"].index(t) for t in ("orbitrap", "timsTOF")], fpnet.adduct_code("[M+H]+")
    meta = pd.read_parquet(BASE / "meta.parquet")
    keys = pd.read_parquet(BASE / "target_keys.parquet").metric_key
    tix = {k: i for i, k in enumerate(keys.values)}
    targets = np.load(BASE / "targets.npy")
    cands, recs, skipped = [], {}, 0
    for name in ("r1t", "r1h"):
        A.SET = name
        js, ans, kc, _, _ = A.jobs()
        for m, ads, lst in js:
            if "[M+H]+" not in ads or ans[m] in tix:     # якоря R1h (класс 1, 33 молекулы) — структуры train, в проверку не идут
                skipped += ans[m] in tix
                continue
            for r, s in enumerate(lst):
                k = kc.get(s)
                if not k:
                    continue
                if s not in recs:
                    rec = json.load(gzip.open(A.path(s, "[M+H]+"), "rt")) if A.path(s, "[M+H]+").exists() else {}
                    recs[s] = rec if rec.get("ok") and rec.get("spectra") and rec.get("precursor_mz") else None
                cands.append(dict(set=name, molecule_id=m, rank=r + 1, smiles=s, key=k, has_sim=recs[s] is not None, is_answer=k == ans[m]))
    c = pd.DataFrame(cands)
    print("пропущено молекул с ответом из train:", skipped, flush=True)
    assert not c[c.is_answer].key.isin(tix).any(), "ответ псевдотеста среди целей обучения"
    new = c[~c.key.isin(tix)].drop_duplicates("key")
    bits, ok = taut_morgan_bits(new.smiles.tolist(), jobs=8)
    assert ok.all(), int((~ok).sum())
    # сверка упаковки отпечатка с targets.npy на кандидатах, которые уже есть среди целей
    old = c[c.key.isin(tix)].drop_duplicates("key").head(300)
    if len(old):
        b2, ok2 = taut_morgan_bits(old.smiles.tolist(), jobs=8)
        ref = np.unpackbits(targets[[tix[k] for k in old.key]], axis=1, bitorder="little")
        same = (b2[ok2] == ref[ok2]).all(1).mean()
        print(f"сверка отпечатков с targets.npy: совпали полностью у {100 * same:.1f}% из {int(ok2.sum())}", flush=True)
        assert same > 0.9
    for i, k in enumerate(new.key):
        tix[k] = len(keys) + i
    c["target"] = c.key.map(tix).astype(int)
    targets2 = np.concatenate([targets, np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")])
    di = np.load(BASE / "decoy_idx.npy")
    np.save(OUT / "decoy_idx.npy", np.concatenate([di, np.full((len(new), di.shape[1]), -1, di.dtype)]))
    np.save(OUT / "targets.npy", targets2)
    pd.DataFrame({"metric_key": list(keys.values) + new.key.tolist()}).to_parquet(OUT / "target_keys.parquet")
    mzs, its, lens, rows = [], [], [], []
    for s, k in c[c.has_sim].drop_duplicates("key")[["smiles", "key"]].itertuples(index=False):
        rec = recs[s]
        for mz, it, ce in S.sim_rows(rec):
            x, y = fpnet.top_peaks(mz, it, float(rec["precursor_mz"]), K)
            if len(x) < 3:
                continue
            for tok in toks:
                mzs.append(x), its.append(y), lens.append(len(x))
                rows.append(dict(pmz=float(rec["precursor_mz"]), adduct=H, instr=tok, pol=1, fold=1, target=tix[k], env=0, n_peaks=len(x), ok=True, ce=ce))
    add = pd.DataFrame(rows)
    off = np.load(BASE / "offsets.npy")
    np.save(OUT / "offsets.npy", np.concatenate([off[:-1], off[-1] + np.concatenate([[0], np.cumsum(lens)])]).astype(np.int64))
    np.save(OUT / "mz.npy", np.concatenate([np.load(BASE / "mz.npy", mmap_mode="r")] + mzs).astype(np.float32))
    np.save(OUT / "it.npy", np.concatenate([np.load(BASE / "it.npy", mmap_mode="r")] + its).astype(np.float16))
    np.save(OUT / "ce.npy", np.concatenate([np.load(BASE / "ce.npy"), np.array(add.ce.tolist(), np.float32)]))
    add = add.drop(columns="ce")
    add["row_id"] = np.arange(len(add)) + int(meta.row_id.max()) + 1
    pd.concat([meta, add[meta.columns].astype(meta.dtypes.to_dict())], ignore_index=True).to_parquet(OUT / "meta.parquet")
    for f in ("decoy_fps.npy", "info.json", "decoys_pc.json", "sim_structures.parquet"):
        if not (OUT / f).exists():
            os.symlink((BASE / f).resolve(), OUT / f)
    c.to_parquet(OUT / "r1_cands.parquet")
    g = c.groupby("set")
    print(pd.DataFrame({"молекул": g.molecule_id.nunique(), "кандидатов": g.size(), "с симуляцией": g.has_sim.sum(),
                        "ответов с симуляцией": c[c.is_answer].groupby("set").has_sim.sum(), "ответов": c[c.is_answer].groupby("set").size()}))
    print(f"{OUT}: новых целей {len(new)}, строк симуляции кандидатов {len(add)} (на {c[c.has_sim].key.nunique()} структур, два токена); всего строк {len(meta) + len(add)}", flush=True)


if __name__ == "__main__":
    main()
