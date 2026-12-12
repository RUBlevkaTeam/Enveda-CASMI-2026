"""Слой атласа: «страховка 2-м местом» при среднем отрыве (EXPERIMENTS §225).

  OMP_NUM_THREADS=8 .venv/bin/python scripts/atlas_rank2_check.py

Боевой слой меняет лидера при отрыве атласа gap2 ≥ 0.75. Гипотеза (теория решений для MRR): при отрыве ниже порога кандидат атласа
верен реже лидера, но чаще, чем нынешний 2-й; ставить его 2-м — верная находка даёт 1/2 − 1/r, ошибка стоит только сдвига мест 2+ на
одно (ответ на 2-м → 3-м: −1/6), лидер не трогается. Псевдотесты h / t / k (списки c3ins, хранилище 33k), точный ΔRR по сумме наборов:
база = замены при gap2 ≥ 0.75; варианты — плюс вставка 2-м при g ≤ gap2 < 0.75 (и, для сравнения, при любом gap2 ≥ g без замены).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import alead, isdb  # noqa: E402

SRC = ROOT / "artifacts/kaggle/casmi_c3ins_pseudo"
SWAP = 0.75
GS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def rr(lst, a, kc):
    for i, s in enumerate(lst[:25]):
        if kc.get(s) == a:
            return 1.0 / (i + 1)
    return 0.0


def main():
    st = isdb.Store(str(next((ROOT / "artifacts/kaggle/casmi_atlas_store_33k").glob("*.npz"))))
    tot = {g: [0, 0.0, 0, 0] for g in GS}
    nmol = 0
    for which in "htk":
        sub = pd.read_csv(SRC / f"{which}_lists.csv", dtype=str, keep_default_na=False)[["molecule_id", "smiles"]]
        ans = P.answers(P.SETS[which][1])
        test = pd.read_parquet(SRC / f"{which}_test.parquet")
        lm = pd.read_csv(SRC / f"{which}_libmax.csv", dtype={"molecule_id": str})
        lib = {m: float(v) for m, v in zip(lm.molecule_id, lm.library_max)}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        lists = {str(m): v.split(";") for m, v in zip(sub.molecule_id, sub.smiles)}
        _, rep = alead.apply_layer(sub, test, st, lib, [], gap2=0.0, log=lambda *a: None)
        rows = [r for r in rep["rows"] if r.get("top") not in (None, 0) and r.get("gap2") is not None]
        nmol += len(sub)
        print(f"== {which}: молекул {len(sub)}, списков с кандидатом атласа не на 1-м месте {len(rows)}")
        for g in GS:
            n, d, up, down = 0, 0.0, 0, 0
            for r in rows:
                if not (g <= r["gap2"] < SWAP):
                    continue
                m = r["molecule_id"]; L = lists[m]; t = r["top"]
                if t == 1:
                    continue                      # уже 2-й
                new = [L[0], L[t]] + [x for j, x in enumerate(L) if j not in (0, t)]
                a = ans.get(m)
                x0, x1 = rr(L, a, kc), rr(new, a, kc)
                n += 1; d += x1 - x0; up += x1 > x0; down += x1 < x0
            print(f"   вставка 2-м при {g:.1f} ≤ gap2 < {SWAP}: списков {n:3d}, ΔRR {d:+.3f} (лучше {up}, хуже {down})")
            t_ = tot[g]; t_[0] += n; t_[1] += d; t_[2] += up; t_[3] += down
    print(f"== всего (h + t + k, {nmol} молекул)")
    for g in GS:
        n, d, up, down = tot[g]
        print(f"   g {g:.1f}: списков {n:3d}, ΔRR {d:+.3f} (лучше {up}, хуже {down}), ΔMRR {d / nmol:+.4f}")


if __name__ == "__main__":
    main()
