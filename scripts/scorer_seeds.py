"""Нейро-скорер форка локально: сиды и усреднение по возмущённым копиям спектра (EXPERIMENTS §135).

Код обучения чужой и публичный: кит Saner Turhaner `sanpier/casmi-spectrum-model-v1` (Apache-2.0), рецепт `popwenman/casmi26-scorer-train-v80`
(конфиг кита, эпох 80, правка псевдонима normalized_smiles в prepare.py). Запускается локально по просьбе пользователя 18.11
(«сделать все 4 пункта локально на гпу»). Копия кита: /mnt/raid/ashot/gen/ext/sanpier_v1; здесь — только обёртка.

  .venv/bin/python scripts/scorer_seeds.py structures --jobs 16         # структуры train пулом (RDKit 2026.03.3 — как у кита), ≈ 10 мин
  .venv/bin/python scripts/scorer_seeds.py prepare                       # спул пиков и отпечатков (1 поток)
  /mnt/raid/ashot/gen/venv/bin/python scripts/scorer_seeds.py train --seed 1 --gpu 0    # стадия с отложенными структурами + дообучение на всём
  /mnt/raid/ashot/gen/venv/bin/python scripts/scorer_seeds.py eval --gpu 0 [--n 5000] [--tta 8]

Разбиение на обучение / отложенные структуры задаёт prepare (сид кита 20261023) и оно одно для всех сидов: меняется только случайность
обучения. eval считает на отложенных структурах диагностику кита (ответ среди 256 кандидатов: та же формула, затем близкая масса) для
каждого сида, для среднего по сидам и для усреднения по возмущённым копиям спектра (джиттер интенсивностей, как в обучении).
Столбцы i<сид> / iens — место ответа только среди кандидатов той же формулы (молекулы, где таких ≥ 5).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT_SRC = Path("/mnt/raid/ashot/gen/ext/sanpier_v1/casmi_spectrum_model_v1")
WORK = Path("/mnt/raid/ashot/gen/scorer_seeds")
KIT, CACHE = WORK / "kit", WORK / "cache"
BASE_SEED = 20261023


def kit():
    """Копия кода кита с правкой рецепта v80 (псевдоним normalized_smiles)."""
    KIT.mkdir(parents=True, exist_ok=True)
    for name in ("features.py", "model.py", "train.py", "prepare.py", "config.json"):
        if not (KIT / name).exists():
            shutil.copy2(KIT_SRC / name, KIT / name)
    p = KIT / "prepare.py"
    s = p.read_text()
    old, new = "'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']"
    if old in s:
        p.write_text(s.replace(old, new))
    sys.path.insert(0, str(KIT))


def config(seed=BASE_SEED, out=None):
    cfg = json.loads((KIT / "config.json").read_text())
    cfg.update(train_path=str(ROOT / "data/train.parquet"), work=str(CACHE), output=str(out or WORK / f"seed_{seed}"), epochs=80, holdout_hours=5.0,
               refit_hours=6.0, external_paths=[], seed=seed)
    return cfg


def _structure(s):
    from features import structure
    try:
        return s, structure(s, 2048)
    except (ValueError, RuntimeError):
        return s, None


def structures(jobs):
    """Ключ, канонический SMILES, формула, масса и отпечаток кита для всех SMILES train — пулом процессов (у кита это один поток, ≈ 2 ч)."""
    kit()
    import pickle
    from multiprocessing import Pool
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    u = set()
    for b in pq.ParquetFile(ROOT / "data/train.parquet").iter_batches(batch_size=65536, columns=["normalized_smiles"]):
        u.update(str(x) for x in b.column(0).to_pylist())
    u = sorted(u)
    out = {}
    with Pool(jobs) as pool:
        for k, (s, v) in enumerate(pool.imap_unordered(_structure, u, chunksize=200)):
            out[s] = v
            if (k + 1) % 20000 == 0:
                print(k + 1, "из", len(u), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "structures.pkl", "wb") as f:
        pickle.dump(out, f, protocol=4)
    print("структур", len(out), "негодных", sum(v is None for v in out.values()), flush=True)


def prepare():
    kit()
    import pickle
    import prepare as P
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    cfg = config()
    assert cfg["seed"] == BASE_SEED     # сид здесь задаёт отложенные структуры — один на все прогоны
    pre = pickle.load(open(WORK / "structures.pkl", "rb"))
    orig = P.structure

    def cached(s, nbits=2048):          # тот же результат, что у structure() кита, но из предрасчёта
        if s in pre:
            if pre[s] is None:
                raise ValueError("Invalid structure")
            return pre[s]
        return orig(s, nbits)
    P.structure = cached
    print(json.dumps(P.prepare(cfg))[:600], flush=True)


def train(seed, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    kit()
    import train as T
    cfg = config(seed)
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    res = T.run(cfg)
    (out / "training_result.json").write_text(json.dumps(res, indent=2))
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    for name in ("model.py", "features.py"):
        shutil.copy2(KIT / name, out / name)
    print("TRAIN_RESULT", seed, json.dumps(res), flush=True)


def evaluate(gpu, n, tta, sigma, stage):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    kit()
    import numpy as np
    import pandas as pd
    import torch
    import train as T
    from model import SpectrumCandidateModel
    cfg = config()
    cfg["max_validation_molecules"] = n
    data = T.Data(cfg)
    dev = torch.device("cuda")
    cands = T.candidate_sets(data, cfg)
    src = data.spec.source.values
    seeds = sorted(int(p.name.split("_")[1]) for p in WORK.glob("seed_*") if (p / stage).exists())
    print("сиды", seeds, "отложенных молекул", len(cands), "файл", stage, flush=True)
    models = {}
    for s in seeds:
        m = SpectrumCandidateModel(cfg).to(dev)
        m.load_state_dict(torch.load(WORK / f"seed_{s}" / stage, map_location=dev, weights_only=True)["state_dict"])
        models[s] = m.eval()
    pub = None
    if (KIT_SRC / stage).exists() and stage.startswith("best"):      # публичная модель кита (16 эпох): то же разбиение, отложенных она не видела
        pub = SpectrumCandidateModel(cfg).to(dev)
        pub.load_state_dict(torch.load(KIT_SRC / stage, map_location=dev, weights_only=True)["state_dict"])
        pub.eval()
    g = torch.Generator(device=dev).manual_seed(0)

    def jitter(x):
        it = (x[:, :, 1].square() * torch.exp(sigma * torch.randn(x[:, :, 1].shape, device=dev, generator=g))).clamp_min(0)
        it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        x = x.clone()
        x[:, :, 1] = it.sqrt()
        x[:, :, 2] = torch.log1p(100 * it) / np.log(101)
        return x

    def score(m, b, fp, copies):
        """Скор кандидатов как в validate(): среднее по спектрам; copies > 0 — ещё и среднее по возмущённым копиям каждого спектра."""
        x, ln, meta, ad = b
        zs, ps = [], []
        for c in range(max(copies, 1)):
            z, p = m.encode_spectra(jitter(x) if copies else x, ln, meta, ad)
            zs.append(z)
            ps.append(p)
        z, p = torch.cat(zs).mean(0), torch.cat(ps).mean(0)
        return (m.encode_molecules(fp) @ z) / cfg["temperature"] + cfg["fp_score_weight"] * (fp @ p) / cfg["fp_bits"]

    rows = []
    with torch.inference_mode():
        for k, (i, ids) in enumerate(cands.items()):
            sr = data.by_mol[i]
            sr = sr[src[sr] == 0][:64]
            if not len(sr):
                continue
            b = data.batch(sr, dev)
            fp = torch.tensor(np.asarray(data.fp[ids]), device=dev, dtype=torch.float32)
            plain = {s: score(m, b, fp, 0) for s, m in models.items()}
            aug = {s: score(m, b, fp, tta) for s, m in models.items()} if tta else {}

            def rank(v):
                v = v.float().cpu().numpy()
                return 1 + int(np.sum(v[1:] >= v[0]))

            def zs(v):
                return (v - v.mean()) / v.std().clamp_min(1e-6)
            r = dict(mol=int(i), n_spec=len(sr), n_cand=len(ids), same_formula=int(np.sum(data.mol.formula.values[ids[1:]] == data.mol.formula.values[i])),
                     adducts="+".join(sorted({str(a) for a in data.adduct[sr]})))
            for s in seeds:
                r[f"s{s}"] = rank(plain[s])
                if tta:
                    r[f"t{s}"] = rank(aug[s])
            for kk in range(2, len(seeds) + 1):
                r[f"ens{kk}"] = rank(sum(zs(plain[s]) for s in seeds[:kk]))
            if pub is not None:                 # постановка базы: 0.5 z(публичная) + 0.5 z(наша); наша — один сид (как v80) или сумма z сидов
                zp = zs(score(pub, b, fp, 0))
                fam = zs(sum(zs(plain[s]) for s in seeds))
                r["pub"] = rank(zp)
                for s in seeds:
                    r[f"b{s}"] = rank(0.5 * zp + 0.5 * zs(plain[s]))
                r["pub_fam"] = rank(0.5 * zp + 0.5 * fam)
                r["pub_eq"] = rank(zp + sum(zs(plain[s]) for s in seeds))
            iso = torch.tensor(data.mol.formula.values[ids] == data.mol.formula.values[i], device=dev)     # только изомеры ответа (и сам ответ)
            if int(iso.sum()) >= 6:
                for s in seeds:
                    r[f"i{s}"] = rank(plain[s][iso])
                r["iens"] = rank(sum(zs(plain[s]) for s in seeds)[iso])
                if pub is not None:             # z считается по всем кандидатам, место — среди изомеров
                    for s in seeds:
                        r[f"ib{s}"] = rank((0.5 * zp + 0.5 * zs(plain[s]))[iso])
                    r["ipub_fam"] = rank((0.5 * zp + 0.5 * fam)[iso])
            if tta and len(seeds) > 1:
                r["ens_tta"] = rank(sum(zs(aug[s]) for s in seeds))
            rows.append(r)
            if (k + 1) % 500 == 0:
                print(k + 1, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(WORK / f"eval_{stage.split('_')[0]}_{n}_tta{tta}.csv", index=False)

    def mrr(c):
        v = d[c].dropna()
        return float((1 / v).where(v <= 25, 0).mean())
    cols = [c for c in d.columns if c[0] in "steibp" and c not in ("same_formula",)]
    print("молекул", len(d), "| кандидатов (медиана)", int(d.n_cand.median()), "| той же формулы (медиана)", int(d.same_formula.median()))
    for c in cols:
        print(f"  {c:10s} MRR@25 {mrr(c):.4f}  top-1 {float((d[c].dropna() == 1).mean()):.4f}  молекул {int(d[c].notna().sum())}")
    single = [mrr(f"s{s}") for s in seeds]
    if pub is not None:
        base = [mrr(f"b{s}") for s in seeds]
        print(f"постановка базы (публичная + один сид): среднее {np.mean(base):.4f}, σ {np.std(base):.4f}; публичная + пять сидов {mrr('pub_fam'):.4f}")
        if "ipub_fam" in d:
            ib = [mrr(f"ib{s}") for s in seeds]
            print(f"  то же среди изомеров: среднее {np.mean(ib):.4f}, σ {np.std(ib):.4f}; публичная + пять сидов {mrr('ipub_fam'):.4f}")
            v = d.dropna(subset=["ipub_fam"])
            for s in seeds:
                print(f"  сид {s}: лучше / хуже у ансамбля {int((v.ipub_fam < v[f'ib{s}']).sum())} / {int((v.ipub_fam > v[f'ib{s}']).sum())}")
    print(f"одиночные сиды: среднее {np.mean(single):.4f}, разброс (σ) {np.std(single):.4f}, мин {min(single):.4f}, макс {max(single):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["structures", "prepare", "train", "eval"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.08)
    ap.add_argument("--stage", default="best_validation_model.pt")
    a = ap.parse_args()
    if a.cmd == "structures":
        structures(a.jobs)
    elif a.cmd == "prepare":
        prepare()
    elif a.cmd == "train":
        train(a.seed, a.gpu)
    else:
        evaluate(a.gpu, a.n, a.tta, a.sigma, a.stage)
