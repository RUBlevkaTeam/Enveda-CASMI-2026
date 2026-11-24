"""Хранилище спектров атласа ICEBERG в формате casmi.isdb.Store из кэша запросов (EXPERIMENTS §117, §124).

  .venv/bin/python scripts/build_atlas_store.py [--out /mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store.npz] [--sets np r1h r1t]

Источники пар (SMILES, аддукт): np — таблица NP (включая структуры train) и очередь COCONUT (scripts/atlas_np_fetch.py, [M+H]+) плюс
файлы по формулам (только с --fz: scripts/atlas_formula_fetch.py, iceberg_atlas/fz_plus/*.npz и fz_dav/*.npz, [M+H]+); r1h, r1t — кандидаты списков псевдотестов
(scripts/atlas_r1h.py). Ключ — первый блок InChIKey из ответа сервера; спектр — максимум по энергиям, 150 пиков, sqrt, норма 1.
Сборка накопительная: разобранные файлы кэша запоминаются (iceberg_atlas/store_acc_<наборы>_*.npz и _done.txt), повторный запуск
читает только новые. Последняя строка вывода содержит число ключей хранилища — её читает ночной скрипт.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402

MODES = {"[M+H]+": "pos", "[M-H]-": "neg"}
AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")


def pairs(sets):
    if "np" in sets:
        n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["smiles"])
        for s in n.smiles:      # и структуры train (atlas_np_fetch.py --train-first, §124); без файла в кэше пара пропускается
            yield s, "[M+H]+"
        cq = AT / "coconut_queue.parquet"
        if cq.exists():
            for s in pd.read_parquet(cq, columns=["smiles"]).smiles:
                yield s, "[M+H]+"
    for name in ("r1h", "r1t"):
        if name in sets:
            A.SET = name
            js, *_ = A.jobs()
            for _, ads, lst in js:
                for ad in ads:
                    for s in lst:
                        yield s, ad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store.npz")
    ap.add_argument("--sets", nargs="+", default=["np", "r1h", "r1t"])
    ap.add_argument("--fz", action="store_true", help="добавить файлы по формулам (массы 700–1200 Да; в тесте предшественник ≤ 460.2 — не нужны, §128)")
    a = ap.parse_args()
    tag = "-".join(sorted(a.sets))
    done_p = AT / f"store_acc_{tag}_done.txt"
    done = set(done_p.read_text().split()) if done_p.exists() else set()
    new = {m: {} for m in MODES.values()}
    seen, n_files, n_ok = set(), 0, 0
    for s, ad in pairs(a.sets):
        p = A.path(s, ad)
        if p.name in done or p.name in seen or not p.exists():
            continue
        seen.add(p.name)
        n_files += 1
        rec = json.load(gzip.open(p, "rt"))
        if not rec.get("ok") or not rec.get("inchikey"):
            continue
        sp = A.spectrum(rec)
        if sp is None:
            continue
        new[MODES[ad]].setdefault(rec["inchikey"][:14], sp)
        n_ok += 1
    out, cnt = {}, {}
    for m, d in new.items():
        acc_p = AT / f"store_acc_{tag}_{m}.npz"
        if acc_p.exists():
            z = np.load(acc_p, allow_pickle=False)
            keys, off, mz, w = z["keys"].tolist(), z["off"], z["mz"], z["w"]
        else:
            keys, off, mz, w = [], np.zeros(1, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)
        have = set(keys)
        add = [k for k in sorted(d) if k not in have]
        if add:
            keys = keys + add
            off = np.concatenate([off, off[-1] + np.cumsum([len(d[k][0]) for k in add])]).astype(np.int64)
            mz = np.concatenate([mz] + [d[k][0].astype(np.float32) for k in add])
            w = np.concatenate([w] + [d[k][1].astype(np.float32) for k in add])
            np.savez(str(acc_p) + ".part.npz", keys=np.array(keys, dtype="U14"), off=off, mz=mz, w=w)
            Path(str(acc_p) + ".part.npz").rename(acc_p)
        if m == "pos" and "np" in a.sets and a.fz:      # файлы по формулам: все изомеры PubChem тяжёлых формул; ключи из запросов имеют приоритет
            have = set(keys)
            fk, fl, fm, fw = [], [], [], []
            for p in sorted((AT / "fz_plus").glob("*.npz")) + sorted((AT / "fz_dav").glob("*.npz")):      # fz_dav — поток atlas_dav_fetch (§196, §202)
                if p.name.endswith(".part.npz"):
                    continue
                z = np.load(p, allow_pickle=False)
                zk, zo = z["keys"].tolist(), z["off"]
                for i, k in enumerate(zk):
                    if k not in have:
                        have.add(k)
                        fk.append(k)
                        fl.append(int(zo[i + 1] - zo[i]))
                        fm.append(z["mz"][zo[i]:zo[i + 1]])
                        fw.append(z["w"][zo[i]:zo[i + 1]])
            if fk:
                keys = keys + fk
                off = np.concatenate([off, off[-1] + np.cumsum(fl)]).astype(np.int64)
                mz, w = np.concatenate([mz] + fm), np.concatenate([w] + fw)
            cnt["по формулам"] = len(fk)
        out[f"{m}_keys"], out[f"{m}_off"], out[f"{m}_mz"], out[f"{m}_w"] = np.array(keys, dtype="U14"), off, mz, w
        cnt[m] = len(keys)
    with open(done_p, "a") as f:      # после сохранения накопителей: при сбое файлы разберутся заново
        f.write("".join(x + "\n" for x in seen))
    np.savez_compressed(a.out, **out)
    print("новых файлов", n_files, "со спектром", n_ok, "по формулам", cnt.pop("по формулам", 0), cnt, "→", a.out, round(Path(a.out).stat().st_size / 1e6, 1), "МБ")


if __name__ == "__main__":
    main()
