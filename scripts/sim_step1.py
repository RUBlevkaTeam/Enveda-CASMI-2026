"""Шаг 1 проверки «свои синтетические спектры как обучающие данные» (EXPERIMENTS §161): читает ли сеть, обученная на
реальных спектрах, предсказанные спектры так же, как реальные.

  .venv/bin/python scripts/sim_step1.py [--device cuda:0] [--limit N]

Модель — наш MSNet `msnet_pc/f0_mlp_pc/msnet_f0.pt` (§91): обучен без структур фолда 0, негативы — изомеры PubChem.
Структуры — природные соединения train из фолда 0 (сеть их не видела), для которых в кэше атласа ICEBERG есть [M+H]+
(scripts/atlas_np_fetch.py --train-first). Задача для каждого спектра — поставить верную структуру выше ≤ 31 изомера PubChem той же
формулы (decoy_* из fpnet_data_pc: 16 ближайших по Танимото + 15 случайных) — тот же контроль iso_mrr, что при обучении.
Сравниваются по одному спектру на запрос: реальные [M+H]+ этой структуры из train (по приборам) и спектры атласа (одна энергия или
сумма энергий; токен прибора перебирается, потому что «прибора» у симуляции нет).
Спектры атласа — выход модели, обученной на NIST'23: здесь только локальный замер осуществимости, в отправку они не идут.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
from casmi import fpnet, msnet  # noqa: E402

DATA = Path("/mnt/raid/ashot/gen/fpnet_data_pc")
MODEL = Path("/mnt/raid/ashot/gen/msnet_pc/f0_mlp_pc/msnet_f0.pt")
NP = "/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet"
OUT = Path("/mnt/raid/ashot/gen/sim_step1")
K = fpnet.K_PEAKS


def unpack(a):
    return np.unpackbits(np.asarray(a, np.uint8), axis=-1, bitorder="little").astype(np.float32)


def enc_one(mz, it, pmz, instr, ce):
    a, b = fpnet.top_peaks(np.asarray(mz, float), np.asarray(it, float), pmz, K)
    e = {"mz": np.zeros((1, K), np.float32), "it": np.zeros((1, K), np.float16), "pmz": np.array([pmz], np.float64),
         "adduct": np.array([fpnet.adduct_code("[M+H]+")], np.int64), "instr": np.array([instr], np.int64),
         "pol": np.array([1], np.int64), "ce": np.asarray(ce, np.float32)[None]}
    e["mz"][0, :len(a)], e["it"][0, :len(b)] = a, b
    return e


def sim_variants(rec):
    """Запись атласа → {имя: (mz, it, ce-признаки)}: три одиночные энергии (низкая, средняя, высокая) и сумма всех."""
    sp = sorted(((float(e), p) for e, p in rec["spectra"] if p), key=lambda x: x[0])
    if not sp:
        return {}

    def agg(peaks):
        d = {}
        for mz, v in peaks:
            k = round(mz, 4)
            d[k] = d.get(k, 0.0) + v
        return np.array(sorted(d)), np.array([d[k] for k in sorted(d)])

    out, es = {}, [e for e, _ in sp]
    for name, i in (("низкая", len(sp) // 6), ("средняя", len(sp) // 2), ("высокая", len(sp) - 1 - len(sp) // 6)):
        mz, it = agg(sp[i][1])
        out[name] = (mz, it, [es[i] / 100, es[i] / 100, es[i] / 100, 1.0])
    d = {}
    for _, peaks in sp:
        mz, it = agg(peaks)
        mx = it.max() or 1.0
        for m, v in zip(mz, it / mx):
            k = round(float(m), 2)
            d[k] = max(d.get(k, 0.0), v)
    out["сумма"] = (np.array(sorted(d)), np.array([d[k] for k in sorted(d)]), [np.mean(es) / 100, es[0] / 100, es[-1] / 100, 1.0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    model = msnet.load_model(MODEL, a.device)
    print("модель", MODEL.name, {k: model.cfg.get(k) for k in ("cand", "max_spectra", "d")}, "meta", {k: v for k, v in model.meta.items() if k in ("fold", "epoch", "step")}, flush=True)
    meta = pd.read_parquet(DATA / "meta.parquet")
    keys = pd.read_parquet(DATA / "target_keys.parquet").metric_key
    tix = pd.Series(np.arange(len(keys)), index=keys.values)
    offsets = np.load(DATA / "offsets.npy")
    MZ, IT, CE = np.load(DATA / "mz.npy", mmap_mode="r"), np.load(DATA / "it.npy", mmap_mode="r"), np.load(DATA / "ce.npy", mmap_mode="r")
    targets = np.load(DATA / "targets.npy", mmap_mode="r")
    dec_idx, dec_fps = np.load(DATA / "decoy_idx.npy", mmap_mode="r"), np.load(DATA / "decoy_fps.npy", mmap_mode="r")
    INSTR = json.loads((DATA / "info.json").read_text())["instruments"]
    H = fpnet.adduct_code("[M+H]+")

    n = pd.read_parquet(NP, columns=["scorer_key", "smiles", "in_casmi_train", "mono_mass", "n_organisms"])
    n = n[n.in_casmi_train & n.mono_mass.between(100, 1200) & n.scorer_key.isin(tix.index)]
    n = n.sort_values("n_organisms", ascending=False).drop_duplicates("scorer_key")
    n = n[fpnet.fold_of(n.scorer_key) == 0]
    n["path"] = [A.path(s, "[M+H]+") for s in n.smiles]
    n = n[[p.exists() for p in n.path]]
    print(f"структур NP train в фолде 0 с записью атласа: {len(n)}", flush=True)
    if a.limit:
        n = n.iloc[:a.limit]
    real = meta[meta.ok & (meta.fold == 0) & (meta.adduct == H) & meta.target.isin(set(tix[n.scorer_key].values))]
    by_t = {t: g for t, g in real.groupby("target")}
    rows = []

    def rank(enc, cb):
        s = msnet.score_molecule(model, enc, cb, a.device)
        return {k: int(1 + (v[1:] >= v[0]).sum()) for k, v in s.items()}

    for j, r in enumerate(n.itertuples(index=False)):
        t = int(tix[r.scorer_key])
        di = np.asarray(dec_idx[t])
        di = di[di >= 0]
        if len(di) < 3:
            continue
        cb = np.concatenate([unpack(targets[t])[None], unpack(dec_fps[np.sort(di)])])
        rec = json.load(gzip.open(r.path, "rt"))
        if not rec.get("ok") or not rec.get("spectra"):
            continue
        base = dict(t=t, mass=float(r.mono_mass), n_dec=len(di))
        for name, (mz, it, ce) in sim_variants(rec).items():
            for tok in ("orbitrap", "timsTOF", "qtof", "other"):
                rows.append(dict(base, kind="sim", var=name, tok=tok, n_peaks=int((it > 0).sum()), **rank(enc_one(mz, it, rec["precursor_mz"], INSTR.index(tok), ce), cb)))
        g = by_t.get(t)
        if g is not None:
            for ins, gi in g.groupby("instr"):
                for row in gi.sample(min(len(gi), 3), random_state=int(rng.integers(1 << 30))).itertuples():
                    o, k = int(offsets[row.Index]), int(min(row.n_peaks, K))
                    enc = enc_one(np.asarray(MZ[o:o + k]), np.asarray(IT[o:o + k], np.float32), float(row.pmz), int(ins), np.asarray(CE[row.Index]))
                    rows.append(dict(base, kind="real", var=INSTR[int(ins)], tok=INSTR[int(ins)], n_peaks=k, **rank(enc, cb)))
        if (j + 1) % 500 == 0:
            print(f"{j + 1}/{len(n)}", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(OUT / "ranks.parquet")
    rand = d.drop_duplicates("t").n_dec.map(lambda c: sum(1 / i for i in range(1, c + 2)) / (c + 1)).mean()
    print(f"\nструктур {d.t.nunique()}, случайный порядок: MRR {rand:.3f}")

    def line(title, x):
        m = x.groupby("t")[["emb", "ll", "cos"]].agg(lambda v: (1 / v).mean())
        t1 = x.groupby("t").emb.agg(lambda v: (v == 1).mean())
        print(f"{title:44s} структур {len(m):5d} | emb MRR {m.emb.mean():.3f} top-1 {t1.mean():.3f} | ll MRR {m.ll.mean():.3f} | cos MRR {m.cos.mean():.3f} | пиков (медиана) {int(x.n_peaks.median())}")

    print("— реальные спектры [M+H]+, по приборам")
    for v, x in d[d.kind == "real"].groupby("var"):
        line(f"реальный, {v}", x)
    print("— спектры атласа (структуры все)")
    for (v, tok), x in d[d.kind == "sim"].groupby(["var", "tok"]):
        line(f"атлас, энергия {v}, токен {tok}", x)
    for ins in ("orbitrap", "qtof", "timsTOF"):
        ts = set(d[(d.kind == "real") & (d["var"] == ins)].t)
        if len(ts) < 50:
            continue
        print(f"— парно: структуры с реальным спектром {ins} ({len(ts)})")
        line(f"реальный, {ins}", d[(d.kind == "real") & (d["var"] == ins)])
        s = d[(d.kind == "sim") & d.t.isin(ts)]
        best = s.groupby(["var", "tok"]).emb.agg(lambda v: (1 / v).mean()).sort_values(ascending=False)
        for (v, tok) in list(best.index[:3]) + [best.index[-1]]:
            line(f"атлас, энергия {v}, токен {tok}", s[(s["var"] == v) & (s.tok == tok)])


if __name__ == "__main__":
    main()
