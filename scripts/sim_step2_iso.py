"""Шаг 2, строгая проверка (EXPERIMENTS §161): кандидаты — только структуры, у которых в обучении B есть спектры атласа.

  /mnt/raid/ashot/gen/venv/bin/python scripts/sim_step2_iso.py [--device cuda:0]

В основной оценке (sim_step2_eval.py) декои — изомеры PubChem без симуляции, то есть спектр атласа в обучении был только у верной
структуры: выигрыш B может быть «у кого есть симуляция, тот и ответ». Здесь верная структура фолда 0 ранжируется против изомеров
той же формулы из набора симуляции (все они были целями со спектрами атласа в обучении B; изомеры из фолдов 1–3 — ещё и с реальными
спектрами, у всех трёх моделей). Это ближе к бою: в тесте симуляция была бы у всех кандидатов-природных соединений.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi import fpnet, msnet  # noqa: E402
import sim_step2_eval as E  # noqa: E402

NP = "/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt", default="msnet_f0.pt")
    a = ap.parse_args()
    D, K = E.DATA, E.K
    meta = pd.read_parquet(D / "meta.parquet")
    keys = pd.read_parquet(D / "target_keys.parquet").metric_key
    offsets = np.load(D / "offsets.npy")
    MZ, IT, CE = np.load(D / "mz.npy", mmap_mode="r"), np.load(D / "it.npy", mmap_mode="r"), np.load(D / "ce.npy", mmap_mode="r")
    targets = np.load(D / "targets.npy", mmap_mode="r")
    INSTR = json.loads((D / "info.json").read_text())["instruments"]
    H = fpnet.adduct_code("[M+H]+")
    ss = pd.read_parquet(E.G / "fpnet_data_simB/sim_structures.parquet")
    n = pd.read_parquet(NP, columns=["scorer_key", "formula"]).drop_duplicates("scorer_key").set_index("scorer_key").formula
    ss["formula"] = n.reindex(keys.values[ss.target.values]).values
    grp = ss.groupby("formula").target.agg(list)
    iso = {t: [x for x in grp[f] if x != t] for t, f in zip(ss.target, ss.formula)}
    f0 = {int(t): int(f) for t, f in zip(ss.target, ss.fold)}
    cand = {t: v for t, v in iso.items() if f0[t] == 0 and v}
    print(f"структур фолда 0 с изомерами в наборе симуляции: {len(cand)} из {int((ss.fold == 0).sum())}; изомеров на структуру (медиана) "
          f"{int(np.median([len(v) for v in cand.values()]))}", flush=True)
    real = meta[meta.ok & (meta.fold == 0) & (meta.adduct == H) & meta.target.isin(set(cand))]
    q = real.sample(frac=1, random_state=0).groupby(["target", "instr"]).head(3).sort_index()
    models = {k: msnet.load_model(p / a.ckpt, a.device) for k, p in E.MODELS.items()}
    rows = []
    for t, g in q.groupby("target"):
        c = cand[t]
        cb = np.concatenate([E.unpack(targets[t])[None], E.unpack(targets[np.array(c)])])
        for r in g.itertuples():
            o, k = int(offsets[r.Index]), int(min(r.n_peaks, K))
            enc = {"mz": np.zeros((1, K), np.float32), "it": np.zeros((1, K), np.float16), "pmz": np.array([r.pmz], np.float64),
                   "adduct": np.array([H], np.int64), "instr": np.array([r.instr], np.int64), "pol": np.array([1], np.int64),
                   "ce": np.array(CE[r.Index], np.float32)[None]}
            enc["mz"][0, :k], enc["it"][0, :k] = MZ[o:o + k], IT[o:o + k]
            rec = dict(t=int(t), instr=INSTR[int(r.instr)], n_iso=len(c), iso_f0=sum(f0[x] == 0 for x in c))
            for name, m in models.items():
                s = msnet.score_molecule(m, enc, cb, a.device)["emb"]
                rec[name] = int(1 + (s[1:] >= s[0]).sum())
            rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_parquet(E.G / "sim_step2/ranks_iso.parquet")
    brng = np.random.default_rng(1)

    def block(title, x):
        if x.t.nunique() < 30:
            return
        m = x.assign(**{k: 1 / x[k] for k in E.MODELS}, **{k + "1": (x[k] == 1) for k in E.MODELS}).groupby("t")[[*E.MODELS, *[k + "1" for k in E.MODELS]]].mean()
        nc = x.groupby("t").n_iso.first() + 1
        rand = nc.map(lambda c: sum(1 / i for i in range(1, int(c) + 1)) / c).mean()
        print(f"\n== {title}: структур {len(m)}, запросов {len(x)}, кандидатов (медиана) {int(nc.median())}, случайный порядок MRR {rand:.3f}")
        print("   " + " | ".join(f"{k}: MRR {m[k].mean():.4f}, 1-е {100 * m[k + '1'].mean():.1f}%" for k in E.MODELS))
        for p, q_ in (("B", "C"), ("B", "A"), ("C", "A")):
            dl = m[p] - m[q_]
            b = brng.integers(0, len(dl), size=(10000, len(dl)))
            lo, hi = np.percentile(dl.values[b].mean(1), [2.5, 97.5])
            print(f"   {p} − {q_}: {dl.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], структур лучше / хуже {int((dl > 0).sum())} / {int((dl < 0).sum())}")

    block("верная против изомеров с симуляцией, все", d)
    block("… все изомеры — тоже из фолда 0 (у всех кандидатов только симуляция)", d[d.iso_f0 == d.n_iso])
    block("… среди изомеров есть структуры фолдов 1–3 (у них ещё и реальные спектры)", d[d.iso_f0 < d.n_iso])
    block("… изомеров ≥ 3", d[d.n_iso >= 3])


if __name__ == "__main__":
    main()
