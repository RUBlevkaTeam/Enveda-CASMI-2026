"""Сиды скорера в нейро-смеси форка: проверка кода ячейки и стадии консенсуса на псевдотесте (EXPERIMENTS §135).

  OMP_NUM_THREADS=4 .venv/bin/python <dir>/seeds_scores.py <kit> <kit>/final_model.pt,<seed finals...> \
      artifacts/x1/fork_pseudo_v3_full/frozen_candidate_evidence.parquet artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet <out.parquet> cpu
  .venv/bin/python scripts/fork_seeds_blend.py <out.parquet>

Первый чекпойнт — публичная модель кита: её столбцы сверяются с neural_public.parquet самого форка (проверка, что
kaggle_seeds_scores.py считает то же, что neural_scores.py форка). Остальные — сиды. Функция смеси берётся из текста ячейки
make_fork_seeds.py. Финальные модели (и публичная, и сиды) видели структуры псевдотеста в обучении, поэтому Δ MRR здесь — проверка
«ничего не ломается» и размера перестановок, а не оценка пользы. «Наша» модель этого прогона форка — bgunshui v2, не v80.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fork_neural_blend as F  # noqa: E402
import make_fork_seeds as M  # noqa: E402

KEY = ["molecule_id", "smiles"]


def main(path):
    ns = dict(pd=pd, np=np)
    exec(re.search(r"def seeds_blend\(.*?\n\n\n", M.CELL, re.S).group(0), ns)
    a = pd.read_parquet(F.RUN / "neural_public.parquet").set_index(KEY)
    b = pd.read_parquet(F.RUN / "neural_ours.parquet").set_index(KEY).reindex(a.index)
    c = pd.read_parquet(path).set_index(KEY).reindex(a.index)
    fork = pd.read_parquet(F.RUN / "neural_candidate_features.parquet").set_index(KEY).reindex(a.index)
    act = a.neural_ok.astype(bool) & c.seeds_ok.fillna(False).astype(bool)
    d = (c.score_0 - a.neural_score)[act]
    rho = [np.corrcoef(g.score_0.rank(), a.neural_score.loc[g.index].rank())[0, 1] for _, g in c[act].groupby(level=0) if len(g) > 2]
    print(f"сверка с форком (публичная модель): кандидатов {int(act.sum())}, |Δ score| медиана {d.abs().median():.5f}, макс {d.abs().max():.4f}; "
          f"ранговая корреляция по молекулам: медиана {np.median(rho):.4f}, мин {np.min(rho):.4f}; seeds_ok ложно у молекул "
          f"{int((~c.seeds_ok.fillna(False).astype(bool)).groupby(level=0).any().sum())}, neural_ok ложно у {int((~a.neural_ok.astype(bool)).groupby(level=0).any().sum())}")
    k = sum(col.startswith("score_") for col in c.columns)
    seeds = c.drop(columns=[f"{p}_0" for p in ("score", "cos", "fp", "std")]).rename(
        columns={f"{p}_{i}": f"{p}_{i - 1}" for p in ("score", "cos", "fp", "std") for i in range(1, k)})
    variants = {"форк (как есть)": fork.neural_score}
    for mode in ("half", "equal"):
        new, kk, n = ns["seeds_blend"](a, b, seeds, mode)
        variants[f"сиды {mode} ({kk})"] = new.neural_score
    ans = F.answers()
    base = pd.read_csv(F.RUN / "submission_baseline0465.csv", dtype=str, keep_default_na=False)
    add = pd.read_parquet(F.TEST, columns=["molecule_id", "adduct"]).groupby("molecule_id").adduct.first()
    hh = {m for m, x in add.items() if x in ("[M+H]+", "[M-H]-")}
    ref = None
    for label, sc in variants.items():
        r, lists = {}, {}
        for mid, text in base.itertuples(index=False):
            sm = text.split(";")
            g = fork.loc[mid]
            active = bool(g.processed.iloc[0]) and bool(g.neural_ok.all())
            s = sc.loc[mid].reindex(sm).to_numpy(dtype=float)
            new = [sm[i] for i in F.custom_order(s)] if active else sm
            lists[mid] = new
            if mid in ans:
                r[mid] = F.rr(new, ans[mid])
        if ref is None:
            ref, ref_l = r, lists
        ch = sum(lists[m] != ref_l[m] for m in lists)
        lead = sum(lists[m][0] != ref_l[m][0] for m in lists)
        hs = [m for m in r if m in hh]
        dv = np.array([r[m] - ref[m] for m in r])
        print(f"  {label:18s} MRR все {np.mean(list(r.values())):.4f} ({len(r)}) | HH {np.mean([r[m] for m in hs]):.4f} ({len(hs)}) | списков изменено {ch}, "
              f"лидер сменён {lead} | лучше / хуже {int((dv > 0).sum())} / {int((dv < 0).sum())}")
        for tag in ("r1t", "r1l", "r1n"):
            t = [m for m in r if m.startswith(tag)]
            print(f"      {tag}: {np.mean([r[m] for m in t]):.4f} (Δ {np.mean([r[m] - ref[m] for m in t]):+.4f}, n {len(t)})", end="")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
