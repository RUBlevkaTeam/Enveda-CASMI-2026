"""Шаг 2 проверки «свои синтетические спектры как обучающие данные» (EXPERIMENTS §161): сравнение моделей на реальных спектрах.

  /mnt/raid/ashot/gen/venv/bin/python scripts/sim_step2_eval.py [--device cuda:0] [--ckpt msnet_f0.pt]

Модели (один рецепт и сид, все без реальных спектров структур фолда 0): A — база `msnet_pc/f0_mlp_pc`; B — плюс спектры атласа
(`msnet_sim/f0_simB`); C — те же структуры-цели, но спектры атласа переставлены (`msnet_sim/f0_simC`).
Запросы — реальные [M+H]+ спектры train структур фолда 0, по одному спектру на запрос (до 3 на структуру и прибор, одни и те же
строки для всех моделей); кандидаты — верная структура + ≤ 31 изомер PubChem (decoy_* из fpnet_data_pc).
Наборы: «sim» — 1 603 структуры фолда 0, которые B и C видели только через строки атласа; «прочие» — случайные 1 500 структур
фолда 0 без строк атласа (контроль: не стало ли хуже там, где симуляции нет).
Критерий §161: польза симуляции = MRR(B) − MRR(C) на «sim», парный бутстреп по структурам.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import fpnet, msnet  # noqa: E402

DATA = Path("/mnt/raid/ashot/gen/fpnet_data_pc")
G = Path("/mnt/raid/ashot/gen")
MODELS = {"A": G / "msnet_pc/f0_mlp_pc", "B": G / "msnet_sim/f0_simB", "C": G / "msnet_sim/f0_simC"}
OUT = G / "sim_step2"
K = fpnet.K_PEAKS


def unpack(a):
    return np.unpackbits(np.asarray(a, np.uint8), axis=-1, bitorder="little").astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt", default="msnet_f0.pt")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(DATA / "meta.parquet")
    offsets = np.load(DATA / "offsets.npy")
    MZ, IT, CE = np.load(DATA / "mz.npy", mmap_mode="r"), np.load(DATA / "it.npy", mmap_mode="r"), np.load(DATA / "ce.npy", mmap_mode="r")
    targets = np.load(DATA / "targets.npy", mmap_mode="r")
    dec_idx, dec_fps = np.load(DATA / "decoy_idx.npy", mmap_mode="r"), np.load(DATA / "decoy_fps.npy", mmap_mode="r")
    INSTR = json.loads((DATA / "info.json").read_text())["instruments"]
    H = fpnet.adduct_code("[M+H]+")
    ss = pd.read_parquet(G / "fpnet_data_simB/sim_structures.parquet")
    sim_all, sim0 = set(ss.target), set(ss.target[ss.fold == 0])
    real = meta[meta.ok & (meta.fold == 0) & (meta.adduct == H)]
    rng = np.random.default_rng(0)
    other = [t for t in real.target.unique() if t not in sim_all]
    other_pub = set(real.target[(real.env == 0) & ~real.target.isin(sim_all)].unique())
    pick = set(rng.choice(sorted(other_pub), 1500, replace=False).tolist())
    print(f"структур фолда 0 с реальным [M+H]+: только симуляция {len(sim0 & set(real.target))}, прочих {len(other)} (публичных {len(other_pub)})", flush=True)
    q = real[real.target.isin(sim0 | pick)]
    q = q.sample(frac=1, random_state=0).groupby(["target", "instr"]).head(3).sort_index()
    print(f"запросов {len(q)} по {q.target.nunique()} структурам", flush=True)
    rows = []
    models = {n: msnet.load_model(p / a.ckpt, a.device) for n, p in MODELS.items()}
    print({n: {k: m.meta.get(k) for k in ("epoch", "step")} for n, m in models.items()}, flush=True)
    for j, (t, g) in enumerate(q.groupby("target")):
        di = np.asarray(dec_idx[t])
        di = di[di >= 0]
        if len(di) < 3:
            continue
        cb = np.concatenate([unpack(targets[t])[None], unpack(dec_fps[np.sort(di)])])
        for r in g.itertuples():
            o, k = int(offsets[r.Index]), int(min(r.n_peaks, K))
            enc = {"mz": np.zeros((1, K), np.float32), "it": np.zeros((1, K), np.float16), "pmz": np.array([r.pmz], np.float64),
                   "adduct": np.array([H], np.int64), "instr": np.array([r.instr], np.int64), "pol": np.array([1], np.int64),
                   "ce": np.array(CE[r.Index], np.float32)[None]}
            enc["mz"][0, :k], enc["it"][0, :k] = MZ[o:o + k], IT[o:o + k]
            rec = dict(t=int(t), set="sim" if t in sim0 else "прочие", instr=INSTR[int(r.instr)], env=int(r.env), n_dec=len(di))
            for n, m in models.items():
                s = msnet.score_molecule(m, enc, cb, a.device)
                rec[n] = int(1 + (s["emb"][1:] >= s["emb"][0]).sum())
                rec[n + "_ll"] = int(1 + (s["ll"][1:] >= s["ll"][0]).sum())
            rows.append(rec)
        if (j + 1) % 1000 == 0:
            print(j + 1, flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(OUT / f"ranks_{Path(a.ckpt).stem}.parquet")
    brng = np.random.default_rng(1)

    def ci(x):
        b = brng.integers(0, len(x), size=(10000, len(x)))
        m = x.values[b].mean(1)
        return np.percentile(m, [2.5, 97.5])

    def block(title, x):
        if x.t.nunique() < 30:
            return
        m = x.assign(**{n: 1 / x[n] for n in MODELS}, **{n + "1": (x[n] == 1) for n in MODELS}).groupby("t")[[*MODELS, *[n + "1" for n in MODELS]]].mean()
        print(f"\n== {title}: структур {len(m)}, запросов {len(x)}")
        print("   " + " | ".join(f"{n}: MRR {m[n].mean():.4f}, 1-е {100 * m[n + '1'].mean():.1f}%" for n in MODELS))
        for p, q_ in (("B", "C"), ("B", "A"), ("C", "A")):
            dlt = m[p] - m[q_]
            lo, hi = ci(dlt)
            print(f"   {p} − {q_}: {dlt.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], структур лучше / хуже {int((dlt > 0).sum())} / {int((dlt < 0).sum())}")

    for s in ("sim", "прочие"):
        x = d[d.set == s]
        block(f"набор «{s}», все приборы", x)
        for ins in ("orbitrap", "qtof", "other"):
            block(f"набор «{s}», {ins}", x[x.instr == ins])
    ll = d.assign(**{n: d[n + "_ll"] for n in MODELS})
    block("набор «sim», скор по битам отпечатка (ll) вместо эмбеддинга", ll[ll.set == "sim"])


if __name__ == "__main__":
    main()
