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
