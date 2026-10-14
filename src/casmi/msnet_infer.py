"""Скоры MSNet для кандидатов: молекула (её спектры) × SMILES кандидатов → косинус би-энкодера.

Биты кандидата — Morgan r2 2048 каноничного таутомера, как цели обучения (scripts/build_fingerprints.py --taut).
Спектры молекулы режутся на группы по max_spectra (модель обучена на 1–4 спектрах), эмбеддинги групп усредняются;
модели фолдов — тоже. Скрипт для форка E006 (свой процесс: пакет casmi E006 — другой) и для псевдотеста:

  python -m casmi.msnet_infer --models <папка с msnet_f*.pt> --test test.parquet --cands cands.json --out scores.json
  # cands.json: {molecule_id: [SMILES, …]} → scores.json: {molecule_id: {SMILES: скор}}
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi import fpnet
from casmi.msnet import MSNet, load_model


def taut_morgan_bits(smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """→ (биты [n, 2048] uint8, разобран ли SMILES [n] bool)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fpnet.N_BITS)
    te = rdMolStandardize.TautomerEnumerator()
    out = np.zeros((len(smiles), fpnet.N_BITS), np.uint8)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            m = te.Canonicalize(m)
        except Exception:  # noqa: BLE001 — как при сборке целей: остаётся исходная молекула
            pass
        out[i] = gen.GetFingerprintAsNumPy(m).astype(np.uint8)
        ok[i] = True
    return out, ok


def load_models(d: Path, device="cpu") -> list[MSNet]:
    ms = [load_model(p, device) for p in sorted(Path(d).glob("msnet_f*.pt")) if re.fullmatch(r"msnet_f\d+", p.stem)]
    if not ms:
        raise FileNotFoundError(f"нет msnet_f*.pt в {d}")
    return ms


@torch.no_grad()
def molecule_embedding(model: MSNet, enc: dict[str, np.ndarray], device="cpu") -> torch.Tensor:
    """Нормированный эмбеддинг молекулы: среднее по группам ≤ max_spectra спектров."""
    S = int(model.cfg.get("max_spectra", 4))
    n = len(enc["pmz"])
    zs = []
    for a in range(0, n, S):
        sl = slice(a, min(a + S, n))
        it = enc["it"][sl]
        L = max(int((it > 0).sum(1).max()), 1)
        t = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=device)  # noqa: E731
        x = (t(enc["mz"][sl, :L], torch.float32), t(it[:, :L].astype(np.float32), torch.float32),
             t(enc["pmz"][sl], torch.float32), t(enc["adduct"][sl], torch.long), t(enc["instr"][sl], torch.long),
             t(enc["pol"][sl], torch.long), t(enc["ce"][sl], torch.float32))
        _, z = model(*x, torch.ones(1, sl.stop - sl.start, dtype=torch.bool, device=device))
        zs.append(z[0])
    z = torch.stack(zs).mean(0)
    return z / z.norm().clamp(min=1e-9)


@torch.no_grad()
def score(models: list[MSNet], test: pd.DataFrame, cands: dict[str, list[str]], device="cpu",
          bits_cache: Path | None = None) -> dict[str, dict[str, float]]:
    uniq = sorted({s for v in cands.values() for s in v if s})
    if bits_cache is not None and Path(bits_cache).exists():
        z = np.load(bits_cache, allow_pickle=True)
        assert list(z["smiles"]) == uniq, "кэш битов от другого набора кандидатов"
        bits, ok = np.unpackbits(z["bits"], axis=1)[:, :fpnet.N_BITS], z["ok"]
    else:
        bits, ok = taut_morgan_bits(uniq)                  # канонизация таутомеров — самое долгое (до ~0.5 с на пептид)
        if bits_cache is not None:
            np.savez(bits_cache, smiles=np.array(uniq, dtype=object), bits=np.packbits(bits, axis=1), ok=ok)
    pos = {s: i for i, s in enumerate(uniq)}
    out = {}
    groups = {str(m): g for m, g in test.groupby("molecule_id", sort=False)}
    for mid, smis in cands.items():
        g = groups.get(str(mid))
        smis = [s for s in dict.fromkeys(smis) if s and ok[pos[s]]]
        if g is None or not smis:
            continue
        enc = fpnet.encode_rows(g)
        b = torch.as_tensor(bits[[pos[s] for s in smis]], dtype=torch.float32, device=device)
        sc = np.zeros(len(smis))
        for m in models:
            sc += (m.embed_candidates(b) @ molecule_embedding(m, enc, device)).cpu().numpy() / len(models)
        out[str(mid)] = {s: float(v) for s, v in zip(smis, sc)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--bits-cache", default=None, help="npz с битами кандидатов (создаётся, если нет)")
    args = ap.parse_args()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()
    models = load_models(Path(args.models), dev)
    test = pd.read_parquet(args.test)
    cands = json.load(open(args.cands))
    res = score(models, test, cands, dev, Path(args.bits_cache) if args.bits_cache else None)
    json.dump(res, open(args.out, "w"))
    print(f"MSNET: моделей {len(models)}, молекул {len(res)} из {len(cands)}, "
          f"кандидатов {sum(len(v) for v in res.values())}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
