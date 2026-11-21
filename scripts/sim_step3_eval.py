"""Шаг 3 проверки «свои синтетические спектры как обучающие данные» (EXPERIMENTS §161): переранжирование настоящих списков базы.

  CASMI_R1H_RUN=artifacts/pseudo_h/run2 /mnt/raid/ashot/gen/venv/bin/python scripts/sim_step3_eval.py [--device cuda:0]

Списки — стадия `pre_apex_extlib` базы 0.495 на R1t (Enveda-180 вне train, timsTOF) и R1h (природные вне train), молекулы с
ответом в списке и спектром [M+H]+ (таблица r1_cands.parquet из scripts/sim_build_r1.py). Модели (один рецепт MSNet):
  A  — без симуляции (`msnet_pc/f0_mlp_pc`), A1 — она же с другим зерном (разброс между запусками);
  B  — со спектрами атласа природных структур train, но без кандидатов списков (общее знакомство с симуляцией);
  B3 — B плюс спектры атласа всех покрытых кандидатов этих списков, ответов и не ответов одинаково.
Сравнение: место ответа по скору модели внутри списка; слияние со списком 1/(3 + место в списке) + 0.5/(3 + место по модели);
прямой косинус запроса со спектром атласа кандидата (слой §124) — то, что симуляция даёт без обучения.
Токен прибора запросов: R1t — timsTOF (как в файле); R1h — в файле псевдотеста стоит timsTOF, реальные приборы Orbitrap / Q-TOF:
основной вариант — orbitrap, второй — other.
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
from casmi.msnet_infer import molecule_embedding  # noqa: E402
from isdb_npx import match, query_spectrum  # noqa: E402

G = Path("/mnt/raid/ashot/gen")
D = G / "fpnet_data_sim3"
MODELS = {"A": G / "msnet_pc/f0_mlp_pc", "A1": G / "msnet_sim/f0_base_s1", "B": G / "msnet_sim/f0_simB", "B3": G / "msnet_sim/f0_sim3"}


def rank_of(score, i0):
    return int(1 + (np.delete(score, i0) >= score[i0]).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt", default="msnet_f0.pt")
    a = ap.parse_args()
    c = pd.read_parquet(D / "r1_cands.parquet")
    targets = np.load(D / "targets.npy", mmap_mode="r")
    models = {k: msnet.load_model(p / a.ckpt, a.device) for k, p in MODELS.items() if (p / a.ckpt).exists()}
    print("модели:", {k: m.meta.get("epoch") for k, m in models.items()}, flush=True)
    rows = []
    for name in ("r1t", "r1h"):
        A.SET = name
        _, _, _, _, te = A.jobs()
        te = te[te.adduct == "[M+H]+"].assign(_m=te.molecule_id.astype(str))
        for tok in (["timsTOF"] if name == "r1t" else ["orbitrap", "other"]):
            for m, g in c[c.set == name].groupby("molecule_id"):
                g = g.sort_values("rank")
                q = te[te._m == m]
                if not len(q):
                    continue
                enc = fpnet.encode_rows(q.assign(instrument_type=tok))
                bits = torch.as_tensor(np.unpackbits(np.asarray(targets[g.target.values]), axis=1, bitorder="little").astype(np.float32), device=a.device)
                i0 = int(np.flatnonzero(g.is_answer.values)[0])
                rl = g["rank"].to_numpy()
                rec = dict(set=name, tok=tok, m=m, n=len(g), list=int(rl[i0]), ans_sim=bool(g.has_sim.values[i0]), cover=float(g.has_sim.mean()))
                for k, mod in models.items():
                    with torch.no_grad():
                        s = (mod.embed_candidates(bits, None) @ molecule_embedding(mod, enc, a.device)).cpu().numpy()
                    rm = 1 + np.argsort(np.argsort(-s, kind="stable"), kind="stable")
                    rec[k] = int(rm[i0])
                    f = 1 / (3 + rl) + 0.5 / (3 + rm)
                    rec[k + "_fus"] = rank_of(f, i0)
                # прямой косинус со спектром атласа (кандидат без спектра — как слой: остаётся на своём месте, z = 0)
                qs = query_spectrum(q.to_dict("records"))
                cos = np.full(len(g), np.nan)
                for i, (s_, hs) in enumerate(zip(g.smiles, g.has_sim)):
                    if hs:
                        sp = A.spectrum(json.load(gzip.open(A.path(s_, "[M+H]+"), "rt")))
                        if sp is not None:
                            cos[i] = match(qs, sp)[0]
                ok = np.isfinite(cos)
                if ok.sum() >= 2:
                    rc = np.full(len(g), np.nan)
                    rc[ok] = 1 + np.argsort(np.argsort(-cos[ok], kind="stable"), kind="stable")
                    f = 1 / (3 + rl) + np.where(ok, 0.5 / (3 + np.nan_to_num(rc, nan=1.0)), 0.5 / (3 + rl))
                    rec["cos_fus"] = rank_of(f, i0)
                    rec["cos"] = int(rc[i0]) if ok[i0] else 0
                else:
                    rec["cos_fus"], rec["cos"] = int(rl[i0]), 0
                rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_parquet(G / "sim_step2/step3_ranks.parquet")
    rng = np.random.default_rng(0)
    names = list(models)

    def block(title, x):
        if len(x) < 15:
            return
        n = len(x)
        rr = lambda col: (1 / x[col].where(x[col] > 0)).fillna(0)  # noqa: E731
        print(f"\n== {title}: молекул {n}, длина списка (медиана) {int(x.n.median())} | список как есть: MRR {rr('list').mean():.4f}, 1-е {int((x.list == 1).sum())}")
        print("   только скор модели:   " + " | ".join(f"{k}: MRR {rr(k).mean():.4f}, 1-е {int((x[k] == 1).sum())}" for k in names))
        print("   слияние со списком:   " + " | ".join(f"{k}: MRR {rr(k + '_fus').mean():.4f}, 1-е {int((x[k + '_fus'] == 1).sum())}" for k in names)
              + f" | косинус атласа: MRR {rr('cos_fus').mean():.4f}, 1-е {int((x.cos_fus == 1).sum())}")
        b = rng.integers(0, n, size=(10000, n))
        for p, q_ in (("B3", "A"), ("B3", "B"), ("B", "A"), ("A1", "A")):
            if p not in models or q_ not in models:
                continue
            for suf, lab in (("", "скор"), ("_fus", "слияние")):
                dl = (rr(p + suf) - rr(q_ + suf)).to_numpy()
                lo, hi = np.percentile(dl[b].mean(1), [2.5, 97.5])
                print(f"   {p} − {q_} ({lab}): {dl.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], молекул лучше / хуже {int((dl > 0).sum())} / {int((dl < 0).sum())}", end="")
            print()
        if "B3" in models:
            dl = (rr("B3_fus") - rr("cos_fus")).to_numpy()
            lo, hi = np.percentile(dl[b].mean(1), [2.5, 97.5])
            print(f"   B3 слияние − косинус атласа слияние: {dl.mean():+.4f} [{lo:+.4f}; {hi:+.4f}]; B3 слияние − список: {(rr('B3_fus') - rr('list')).mean():+.4f}, "
                  f"верных лидеров потеряно / найдено {int(((x.list == 1) & (x.B3_fus != 1)).sum())} / {int(((x.list != 1) & (x.B3_fus == 1)).sum())}")

    block("R1t (timsTOF)", d[d.set == "r1t"])
    for tok in ("orbitrap", "other"):
        x = d[(d.set == "r1h") & (d.tok == tok)]
        block(f"R1h, токен {tok}: у ответа есть симуляция", x[x.ans_sim])
        block(f"R1h, токен {tok}: у ответа симуляции нет (NIST / нет записи)", x[~x.ans_sim])
    block("вместе: R1t + R1h (orbitrap), у ответа есть симуляция", d[((d.set == "r1t") | (d.tok == "orbitrap")) & d.ans_sim])


if __name__ == "__main__":
    main()
