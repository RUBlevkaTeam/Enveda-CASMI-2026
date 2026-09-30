"""Пул кандидатов PubChem (~110 млн структур, artifacts/pubchem/ — строит scripts/build_pubchem.py).

Массивы в порядке массы открываются через mmap; SMILES — бинарный блоб в порядке CID с оффсетами.
Для кандидатов окна формула и фингерпринт Morgan считаются на лету (RDKit), ~0.3 мс на молекулу.
Дубликаты с пулом (train/COCONUT под текущей маской) снимаются по стандартному InChIKey14.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_BITS = 2048


@dataclass
class PubChemPool:
    mass: np.ndarray
    cid: np.ndarray
    pmid: np.ndarray
    ik14: np.ndarray          # S14
    smiles_cid: np.ndarray    # CID по возрастанию
    smiles_off: np.ndarray
    smiles_blob: np.ndarray   # uint8, mmap

    @classmethod
    def load(cls, d: Path) -> PubChemPool:
        ld = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")
        return cls(ld("mass"), ld("cid"), ld("pmid"), ld("ik14"), ld("smiles_cid"), ld("smiles_off"),
                   np.memmap(d / "smiles.bin", dtype=np.uint8, mode="r"))

    def window(self, target: float, ppm: float) -> np.ndarray:
        tol = target * ppm * 1e-6
        lo, hi = np.searchsorted(self.mass, [target - tol, target + tol])
        return np.arange(lo, hi)

    def smiles(self, idx: np.ndarray) -> list[str]:
        pos = np.searchsorted(self.smiles_cid, np.asarray(self.cid[idx]))
        out = []
        for p in pos:
            a, b = self.smiles_off[p], self.smiles_off[p + 1]
            out.append(bytes(self.smiles_blob[a:b]).decode())
        return out


def describe_molecules(smiles: list[str]) -> tuple[list[str | None], np.ndarray]:
    """Формулы (RDKit) и упакованные фингерпринты Morgan r=2 2048 бит; None/нули — не разобралось."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    formulas: list[str | None] = []
    fps = np.zeros((len(smiles), N_BITS // 64), np.uint64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            formulas.append(None)
            continue
        formulas.append(rdMolDescriptors.CalcMolFormula(m))
        fps[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="little").view(np.uint64)
    return formulas, fps


def window_candidates(pc: PubChemPool, target: float, ppm: float, exclude_ik14: set[bytes],
                      max_cands: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Кандидаты PubChem в окне без дубликатов пула → (таблица key/ik14/smiles/formula/mass/pmid, фингерпринты).
    При max_cands — самые цитируемые (PMID). Строки, которые RDKit не разобрал, отбрасываются."""
    cols = ["key", "ik14", "smiles", "formula", "mass", "pmid"]
    idx = pc.window(target, ppm)
    if len(idx):
        ik = np.asarray(pc.ik14[idx])
        idx = idx[np.fromiter((k not in exclude_ik14 for k in ik), bool, len(ik))]
    if len(idx) == 0:
        return pd.DataFrame(columns=cols), np.zeros((0, N_BITS // 64), np.uint64)
    if max_cands is not None and len(idx) > max_cands:
        pm = np.asarray(pc.pmid[idx])
        idx = idx[np.lexsort((idx, -pm))[:max_cands]]
    smiles = pc.smiles(idx)
    formulas, fps = describe_molecules(smiles)
    ik = np.asarray(pc.ik14[idx])
    ok = np.array([f is not None for f in formulas])
    df = pd.DataFrame({"key": ["PC:" + k.decode() for k in ik], "ik14": ik, "smiles": smiles, "formula": formulas,
                       "mass": np.asarray(pc.mass[idx], np.float64), "pmid": np.asarray(pc.pmid[idx], np.int64)})
    return df[ok].reset_index(drop=True), fps[ok]


@dataclass
class PubChemTier:
    """Уровень «только PubChem» (scripts/build_pubchem.py tier): структуры вне train/COCONUT/литературного слоя,
    в порядке массы; SMILES одним блобом в том же порядке — окно массы читается одним куском."""
    mass: np.ndarray
    cid: np.ndarray
    off: np.ndarray
    blob: np.ndarray

    @classmethod
    def load(cls, d: Path, cache: Path | None = None) -> PubChemTier:
        """Полная копия (tier_mass/cid/off.npy + tier_smiles.bin) или компактная для Kaggle (tier_mass32.npy,
        tier_len.npy + tier_smiles.bin, который Kaggle распаковывает из .gz сам, или tier_smiles.bin.gz —
        тогда блоб распаковывается один раз в cache: $CASMI_TIER_CACHE или /tmp/casmi_tier)."""
        d = Path(d)
        if (d / "tier_off.npy").exists():
            ld = lambda n: np.load(d / f"tier_{n}.npy", mmap_mode="r")  # noqa: E731
            return cls(ld("mass"), ld("cid"), ld("off"), np.memmap(d / "tier_smiles.bin", dtype=np.uint8, mode="r"))
        import gzip
        import os
        import shutil
        cache = Path(cache or os.environ.get("CASMI_TIER_CACHE", "/tmp/casmi_tier"))
        blob = cache / "tier_smiles.bin"
        ln = np.load(d / "tier_len.npy")
        off = np.concatenate([[0], np.cumsum(ln, dtype=np.int64)])
        if (d / "tier_smiles.bin").exists() and (d / "tier_smiles.bin").stat().st_size == off[-1]:
            blob = d / "tier_smiles.bin"   # Kaggle распаковывает .gz в датасете сам
        elif not blob.exists() or blob.stat().st_size != off[-1]:
            cache.mkdir(parents=True, exist_ok=True)
            with gzip.open(d / "tier_smiles.bin.gz", "rb") as src, open(blob, "wb") as dst:
                shutil.copyfileobj(src, dst, 64 << 20)
        return cls(np.load(d / "tier_mass32.npy").astype(np.float64), np.full(len(ln), -1, np.int32), off,
                   np.memmap(blob, dtype=np.uint8, mode="r"))

    def window(self, target: float, ppm: float) -> tuple[int, int]:
        tol = target * ppm * 1e-6
        lo, hi = np.searchsorted(self.mass, [target - tol, target + tol])
        return int(lo), int(hi)

    def smiles(self, lo: int, hi: int) -> list[str]:
        a = int(self.off[lo])
        raw = bytes(self.blob[a:int(self.off[hi])])
        o = np.asarray(self.off[lo:hi + 1]) - a
        return [raw[o[i]:o[i + 1]].decode() for i in range(hi - lo)]


def raw_fingerprints(smiles: list[str]) -> np.ndarray:
    """Morgan r=2 2048 бит без канонизации таутомера (для PubChem она не улучшает ранжирование FPNet —
    results/pc_mode_p.parquet), упакованные uint64 [n, 32]; нули — SMILES не разобран."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    fps = np.zeros((len(smiles), N_BITS // 64), np.uint64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="little").view(np.uint64)
    return fps


def tier_top(tier: PubChemTier, target: float, logits: np.ndarray, ppm: float = 6.0,
             k: int = 25) -> tuple[list[str], np.ndarray]:
    """k кандидатов уровня в окне ±ppm с наибольшим косинусом между битами и вероятностями FPNet."""
    lo, hi = tier.window(target, ppm)
    if hi <= lo:
        return [], np.zeros(0)
    smi = tier.smiles(lo, hi)
    fps = raw_fingerprints(smi)
    B = np.unpackbits(fps.view(np.uint8), axis=1, bitorder="little").astype(np.float32)
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    nb = B.sum(1)
    cos = np.where(nb > 0, (B @ p) / np.maximum(np.sqrt(nb) * np.linalg.norm(p), 1e-9), -np.inf)
    top = np.argsort(-cos, kind="stable")[:k]
    top = top[np.isfinite(cos[top])]
    return [smi[i] for i in top], cos[top]
