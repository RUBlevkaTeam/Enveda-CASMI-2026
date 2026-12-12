"""Судья для вставок яруса VT, вариант 1а: атлас (полное хранилище) на 50 структурах яруса (EXPERIMENTS §228, идея 1 из §227).

  OMP_NUM_THREADS=8 .venv/bin/python scripts/vt_judge_bench.py

Прогоны pseudo3 p509b (h 333, tln 146 молекул), `vt_lists.json`: 50 структур яруса в порядке автора. Ответ ищется по ключу метрики
(keys — первый блок InChIKey, как у атласа; ответ — P.answers). Судьи: z(косинус атласа) и смеси «место автора + w·z(атлас)».
Критерий закрытия (зафиксирован до счёта, §227): нет судьи с ≥ 3 дополнительными первыми местами без потерь там, где ответ у автора первый.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import alead, isdb  # noqa: E402

FULL = Path("/mnt/raid/ashot/gen/ext/atlas_store_full/atlas_store_full.npz")
RUNS = {"h": "p509b_h", "t": "p509b_tln"}
W = (0.25, 0.5, 1.0, 2.0)


def main():
    st = isdb.Store(str(FULL))
    tot = {}
    for which, run in RUNS.items():
        vt = json.load(open(f"/mnt/raid/ashot/gen/pseudo3/{run}/x/vt_lists.json"))
        test = pd.read_parquet(ROOT / f"artifacts/kaggle/casmi_c3ins_pseudo/{which}_test.parquet")
        ans = P.answers(P.SETS[which][1])
        te = test[test["adduct"].isin(list(isdb.MODES))]
        groups = {}
        for (m, ad), g in te.groupby([te["molecule_id"].astype(str), "adduct"]):
            groups.setdefault(m, {})[isdb.MODES[str(ad)]] = g.to_dict("records")
        cache = {}
        n_in, n_cov, cov_c = 0, 0, []
        res = {"author": [0, 0], **{f"atlas": [0, 0]}, **{f"mix{w}": [0, 0] for w in W}}
        lost = {k: 0 for k in res}
        for m, v in vt.items():
            keys = [str(k)[:14] for k in v["keys"]]
            a = ans.get(m)
            akey = a if (isinstance(a, str) and len(a) == 14 and a.isupper()) else None
            if akey is None:
                continue
            if akey not in keys:
                continue
            n_in += 1
            r0 = keys.index(akey)
            cos = alead.scores(v["smiles"], groups.get(m, {}), st, cache) if m in groups else np.full(len(keys), np.nan)
            ok = np.isfinite(cos)
            cov_c.append(ok.mean())
            n_cov += bool(ok[r0])
            z = np.where(ok, (cos - np.nanmean(cos)) / (np.nanstd(cos) + 1e-9), 0.0) if ok.sum() >= 3 else np.zeros(len(keys))
            orders = {"author": np.arange(len(keys)), "atlas": np.argsort(-z, kind="stable")}
            base = -np.log1p(np.arange(len(keys)))          # место автора как оценка
            for w in W:
                orders[f"mix{w}"] = np.argsort(-(base + w * z), kind="stable")
            for k, o in orders.items():
                rk = int(np.where(o == r0)[0][0])
                res[k][0] += rk == 0
                res[k][1] += 1.0 / (rk + 1)
                lost[k] += (r0 == 0 and rk != 0)
        print(f"== {which}: молекул {len(vt)}, ответ среди 50 структур яруса {n_in}, у ответа есть спектр атласа {n_cov}, "
              f"доля кандидатов со спектром атласа {np.mean(cov_c) if cov_c else 0:.2f}")
        for k, (n1, rr) in res.items():
            print(f"   {k:8s}: ответ первым {n1:3d}, сумма 1/место {rr:6.2f}, потеряно первых (у автора было 1-м) {lost[k]}")
            t = tot.setdefault(k, [0, 0.0, 0]); t[0] += n1; t[1] += rr; t[2] += lost[k]
    print("== всего")
    for k, (n1, rr, lo) in tot.items():
        print(f"   {k:8s}: первым {n1:3d}, сумма 1/место {rr:6.2f}, потеряно {lo}")


if __name__ == "__main__":
    main()
