"""SPRIOR — приор формы спектра (EXPERIMENTS §178): P(наблюдаемое | структура) для величин, которые есть у каждого спектра теста.

Наблюдаемые на спектр: `lsurv` — log10 доли интенсивности на пике прекурсора (±0.02 Да; +1e-4), `entropy` — энтропия распределения
интенсивностей, `lnpk` — log10 числа пиков. Для каждой тройки (аддукт, энергия, величина) — регрессор LightGBM по структуре,
обученный на Enveda-180 (та же кампания timsTOF, что и тест), и sd остатков на отложенных структурах. Правдоподобие кандидата —
сумма гауссовых логарифмов по спектрам молекулы. Модуль самодостаточен (numpy, rdkit, lightgbm): его текст вкладывается в ячейку
кернела, модели — текстовые файлы LightGBM.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ADDUCTS = ("[M+H]+", "[M-H]-")
OBS = ("lsurv", "entropy", "lnpk")
NBITS = 1024
VERSION = "1.0"


def ce_tag(ev) -> Optional[str]:
    """collision_energy_ev (список) → '20' | '40' | '60' | 'sum' (суммарный 20,40,60) | None."""
    if ev is None:
        return None
    v = sorted({int(round(abs(float(x)))) for x in np.atleast_1d(np.asarray(ev, dtype=float)) if np.isfinite(x)})
    if v == [20, 40, 60]:
        return "sum"
    if len(v) == 1 and v[0] in (20, 40, 60):
        return str(v[0])
    return None


def observables(mz, inten, precursor_mz) -> Optional[Dict[str, float]]:
    mz, it = np.asarray(mz, float), np.asarray(inten, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return None
    p = it / it.sum()
    return dict(lsurv=float(np.log10(p[np.abs(mz - float(precursor_mz)) <= 0.02].sum() + 1e-4)), entropy=float(-(p * np.log(p + 1e-12)).sum()),
                lnpk=float(np.log10(len(mz))))


def features(smiles: str) -> Optional[np.ndarray]:
    """Счётный отпечаток Morgan (радиус 2, 1024, без хиральности, счётчики ≤ 255) + 8 дескрипторов. Стереохимия не учитывается."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    v = np.minimum(g.GetCountFingerprintAsNumPy(m), 255).astype(np.float32)
    d = [Descriptors.MolWt(m), rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcFractionCSP3(m),
         rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumRotatableBonds(m), Descriptors.TPSA(m)]
    return np.concatenate([v, np.asarray(d, np.float32)])


class Model:
    """Набор регрессоров {(аддукт, энергия, величина): (booster, sd)} из папки с meta.json и файлами *.txt."""

    def __init__(self, folder):
        import lightgbm as lgb
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text())
        assert self.meta["version"] == VERSION and self.meta["nbits"] == NBITS
        self.m = {}
        for key, rec in self.meta["models"].items():
            ad, ce, ob = key.split("|")
            self.m[(ad, ce, ob)] = (lgb.Booster(model_file=str(folder / rec["file"])), float(rec["sd"]))

    def molecule_spectra(self, rows) -> List[tuple]:
        """Строки спектров молекулы (dict: adduct, collision_energy_ev, precursor_mz, ms2_mzs, ms2_normalized_intensities) →
        [(аддукт, энергия, {величина: значение})] для тех спектров, под которые есть модели."""
        out = []
        for r in rows:
            ce = ce_tag(r.get("collision_energy_ev"))
            if r.get("adduct") not in ADDUCTS or ce is None:
                continue
            o = observables(r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"])
            if o is not None and (r["adduct"], ce, OBS[0]) in self.m:
                out.append((r["adduct"], ce, o))
        return out

    def loglik(self, spectra: Sequence[tuple], feats: np.ndarray, obs: Sequence[str] = OBS) -> np.ndarray:
        """Сумма гауссовых логарифмов правдоподобия по спектрам для кандидатов (строки `feats`); спектры одного (аддукт, энергия)
        усредняются, чтобы повтор спектра не удваивал вес. Кандидату без спектров под модели — 0."""
        ll = np.zeros(len(feats), np.float64)
        groups: Dict[tuple, List[dict]] = {}
        for ad, ce, o in spectra:
            groups.setdefault((ad, ce), []).append(o)
        for (ad, ce), os_ in groups.items():
            for ob in obs:
                if (ad, ce, ob) not in self.m:
                    continue
                bst, sd = self.m[(ad, ce, ob)]
                y = float(np.mean([o[ob] for o in os_]))
                mu = bst.predict(feats)
                ll += -((y - mu) ** 2) / (2 * sd * sd)
        return ll


def reorder(cands: Sequence[str], ll: np.ndarray, lam: float = 0.5, gamma: float = 1.5, keep1: bool = True) -> List[int]:
    """Новый порядок индексов: score = −gamma · ln(место) + lam · ll (форма APRIOR); при keep1 первое место не трогается."""
    n = len(cands)
    s = -gamma * np.log(np.arange(1, n + 1)) + lam * np.asarray(ll, float)
    if keep1 and n:
        rest = sorted(range(1, n), key=lambda i: (-s[i], i))
        return [0] + rest
    return sorted(range(n), key=lambda i: (-s[i], i))
