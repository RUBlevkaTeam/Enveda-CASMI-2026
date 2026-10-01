"""Генерация кандидатов для молекул, которых нет в базах (~55% скрытого теста по пробам порядка).

Новые NP почти всегда — производные известных: затравка из пула (train ∪ COCONUT ∪ PubChem-lit) + одна группа
(метил, OH, метокси, ацил, сахар…) в одну из позиций. Шаги:
1. Библиотека групп с точками присоединения и частотами (обратный разрез COCONUT; scripts/gen.py lib):
   «[*]OC» на ароматическом C и т.п.; Δ массы = масса группы с H − 2·H.
2. Затравки: структуры пула с массой M − Δ (±10 ppm) по всем группам; скор — доля битов затравки, предсказанных
   FPNet (затравка — часть ответа); берутся лучшие n_seeds.
3. Продукты: затравка + подходящая по массе группа во все позиции атомов нужного типа с водородом; дедуп
   по InChIKey14; признаки g_* (FPNet cos/ll по Morgan продукта, скор затравки, частота группы).
Режим g (валидация): ответа нет нигде — ответ исключается из пула затравок.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi import fpnet

H = 1.00782503207
SEED_PPM = 10.0
GEN_VERSION = "g1"


def piece_delta(piece: str) -> float:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    return CalcExactMolWt(Chem.MolFromSmiles(piece.replace("[*]", "[H]"))) - 2 * H


def load_library(path, n_pieces: int = 60) -> pd.DataFrame:
    """Библиотека (piece, site, n) → топ-n_pieces пар с Δ массы и лог-частотой."""
    lib = pd.read_parquet(path).sort_values("n", ascending=False).head(n_pieces).reset_index(drop=True)
    lib["delta"] = [piece_delta(p) for p in lib.piece]
    lib["logf"] = np.log(lib.n / lib.n.sum())
    return lib


def library_from_smiles(smiles: list[str], max_piece: int = 16) -> pd.DataFrame:
    """Обратный разрез по нециклическим одинарным связям → частоты (группа «[*]…» без стерео, тип атома затравки)."""
    from collections import Counter
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    cnt: Counter = Counter()
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for b in m.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            fm = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
            idxs = Chem.GetMolFrags(fm)
            if len(idxs) != 2:
                continue
            small = min(idxs, key=len)
            n_heavy = sum(1 for i in small if fm.GetAtomWithIdx(i).GetAtomicNum() > 0)
            if n_heavy > max_piece or 2 * n_heavy > m.GetNumHeavyAtoms():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            seed_atom = a1 if a1.GetIdx() not in small else a2
            piece = Chem.MolFragmentToSmiles(fm, atomsToUse=list(small), canonical=True, isomericSmiles=False)
            cnt[(piece.replace("[0*]", "[*]").replace("*", "[*]").replace("[[*]]", "[*]"),
                 seed_atom.GetSymbol() + ("ar" if seed_atom.GetIsAromatic() else ""))] += 1
    return pd.DataFrame([(p, s, n) for (p, s), n in cnt.items()], columns=["piece", "site", "n"])


def attach(seed_smiles: str, pieces: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
    """{SMILES продукта без стерео: (piece, site)} — группа во все позиции атомов типа site с водородом."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    s = Chem.MolFromSmiles(seed_smiles)
    out: dict[str, tuple[str, str]] = {}
    if s is None:
        return out
    n0 = s.GetNumAtoms()
    for piece, site in pieces:
        p = Chem.MolFromSmiles(piece)
        if p is None:
            continue
        el, ar = site.removesuffix("ar"), site.endswith("ar")
        for a in s.GetAtoms():
            if a.GetSymbol() != el or a.GetIsAromatic() != ar or a.GetTotalNumHs() < 1:
                continue
            comb = Chem.RWMol(Chem.CombineMols(s, p))
            dummy = next(x.GetIdx() for x in comb.GetAtoms() if x.GetIdx() >= n0 and x.GetAtomicNum() == 0)
            att = comb.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
            comb.AddBond(a.GetIdx(), att, Chem.BondType.SINGLE)
            sa = comb.GetAtomWithIdx(a.GetIdx())
            if sa.GetNumExplicitHs() > 0:
                sa.SetNumExplicitHs(sa.GetNumExplicitHs() - 1)
            comb.RemoveAtom(dummy)
            try:
                m = comb.GetMol()
                Chem.SanitizeMol(m)
                out.setdefault(Chem.MolToSmiles(m, isomericSmiles=False), (piece, site))
            except Exception:  # noqa: BLE001 — невалентные сочетания пропускаются
                continue
    return out


@dataclass
class SeedPool:
    """Пул затравок: ключи метрики по массе, упакованные биты (morgan2048_taut), SMILES, стандартный InChIKey14."""
    mass: np.ndarray
    rows: np.ndarray        # строка fps для каждой позиции (по массе)
    keys: np.ndarray
    fps: np.ndarray
    smiles: pd.Series       # ключ метрики → SMILES
    ik14: pd.Series         # ключ метрики → InChIKey14

    @classmethod
    def build(cls, keys: pd.DataFrame, fps: np.ndarray, smiles: pd.Series, ik14: pd.Series) -> SeedPool:
        """keys: metric_key, mass (порядок строк fps)."""
        order = np.argsort(keys["mass"].to_numpy(), kind="stable")
        return cls(keys["mass"].to_numpy()[order], order, keys["metric_key"].to_numpy()[order], fps,
                   smiles[~smiles.index.duplicated()], ik14[~ik14.index.duplicated()])

    def select(self, target: float, lib: pd.DataFrame, logits: np.ndarray, n_seeds: int = 50,
               exclude_keys: set | None = None, exclude_ik: set | None = None) -> list[tuple[str, list, float]]:
        """→ [(SMILES затравки, [(piece, site), …] с подходящей Δ, скор вложенности)] — n_seeds лучших."""
        cand: dict[int, list] = {}
        for piece, site, d in zip(lib.piece, lib.site, lib.delta):
            t = target - d
            lo, hi = np.searchsorted(self.mass, [t * (1 - SEED_PPM * 1e-6), t * (1 + SEED_PPM * 1e-6)])
            for j in range(lo, hi):
                cand.setdefault(j, []).append((piece, site))
        if not cand:
            return []
        pos = np.array(sorted(cand))
        keys = self.keys[pos]
        ok = np.ones(len(pos), bool)
        if exclude_keys:
            ok &= ~pd.Series(keys).isin(exclude_keys).to_numpy()
        if exclude_ik:
            ok &= ~pd.Series(self.ik14.reindex(keys).to_numpy()).isin(exclude_ik).to_numpy()
        pos, keys = pos[ok], keys[ok]
        if len(pos) == 0:
            return []
        B = fpnet.unpack_bits(np.asarray(self.fps[self.rows[pos]])).astype(np.float64)
        p = 1 / (1 + np.exp(-logits.astype(np.float64)))
        nb = B.sum(1)
        sc = np.where(nb > 0, (B @ p) / np.maximum(nb, 1), -1.0)
        out = []
        for t in np.argsort(-sc, kind="stable")[:n_seeds]:
            smi = self.smiles.get(keys[t])
            if smi is not None:
                out.append((smi, cand[pos[t]], float(sc[t])))
        return out


def products(mol: str, seeds: list, logits: np.ndarray, logf: dict, top: int = 200) -> pd.DataFrame:
    """Продукты всех затравок: признаки g_* по Morgan продукта (без канонизации таутомера — как для PubChem),
    дедуп по InChIKey14, top лучших по g_cos."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    prods: dict[str, tuple] = {}
    for smi, pcs, sc in seeds:
        for ps, v in attach(smi, pcs).items():
            if ps not in prods or prods[ps][1] < sc:
                prods[ps] = (v, sc)
    cols = ["molecule_id", "cand_smiles", "ik14", "g_cos", "g_ll", "g_seed", "g_logf"]
    if not prods:
        return pd.DataFrame(columns=cols)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fpnet.N_BITS)
    smis, ms = [], []
    for x in prods:
        m = Chem.MolFromSmiles(x)
        if m is not None:
            smis.append(x)
            ms.append(m)
    B = np.array([gen.GetFingerprintAsNumPy(m) for m in ms], np.float64)
    lg = logits.astype(np.float64)
    p = 1 / (1 + np.exp(-lg))
    nb = B.sum(1)
    df = pd.DataFrame({
        "molecule_id": mol, "cand_smiles": smis, "ik14": [Chem.MolToInchiKey(m)[:14] for m in ms],
        "g_cos": (B @ p) / np.maximum(np.sqrt(nb) * np.linalg.norm(p), 1e-9),
        "g_ll": B @ lg - np.logaddexp(0, lg).sum(),
        "g_seed": [prods[x][1] for x in smis], "g_logf": [logf.get(prods[x][0], -20.0) for x in smis]})
    return df.sort_values("g_cos", ascending=False).drop_duplicates("ik14").head(top).reset_index(drop=True)


GEN_FEATURES = ["g_cos", "g_ll", "g_seed", "g_logf", "frag_w", "frag_int", "frag_npk", "frag_w_z", "frag_w_gap",
                "g_cos_z", "g_ll_z", "g_seed_z", "g_cos_rank", "g_seed_rank"]


def relative_features(d: pd.DataFrame, qcol: str = "molecule_id") -> pd.DataFrame:
    g = d.groupby(qcol)
    for c in ("g_cos", "g_ll", "g_seed"):
        d[f"{c}_z"] = (d[c] - g[c].transform("mean")) / (g[c].transform("std") + 1e-6)
        d[f"{c}_rank"] = g[c].rank(ascending=False)
    return d


# ---------------- инференс: генерация для запросов и слияние с пулом ----------------

MERGE_FEATURES = ["is_gen", "pscore", "gscore", "cos_max", "fp_cos", "g_cos", "q_ptop", "q_gtop", "q_libmax",
                  "q_fptop", "q_gcos_top", "p_gap", "g_gap", "p_rank", "g_rank"]
_W: dict = {}


def seed_pool_from_files(keys, fps, structures, coconut, lit) -> SeedPool:
    """Пул затравок из файлов артефактов (fp keys/morgan2048_taut, структуры train, COCONUT, PubChem-lit)."""
    k = pd.read_parquet(keys)
    st = pd.read_parquet(structures, columns=["metric_key", "normalized_smiles", "inchikey14"])
    co = pd.read_parquet(coconut, columns=["metric_key", "smiles", "inchikey14"])
    li = pd.read_parquet(lit, columns=["metric_key", "smiles", "inchikey14"])
    sm = pd.concat([co.set_index("metric_key").smiles,
                    st.drop_duplicates("metric_key").set_index("metric_key").normalized_smiles,
                    li.set_index("metric_key").smiles])
    ik = pd.concat([co.set_index("metric_key").inchikey14,
                    st.drop_duplicates("metric_key").set_index("metric_key").inchikey14,
                    li.set_index("metric_key").inchikey14])
    return SeedPool.build(k, np.load(fps, mmap_mode="r"), sm, ik)


def _init_worker(paths: dict, lib_path, n_pieces: int, n_seeds: int):
    lib = load_library(lib_path, n_pieces)
    _W.update(pool=seed_pool_from_files(**paths), lib=lib, logf=dict(zip(zip(lib.piece, lib.site), lib.logf)),
              n_seeds=n_seeds)


def _gen_one(item):
    from casmi import fragments
    mol, target, logits, peaks = item
    seeds = _W["pool"].select(target, _W["lib"], logits, _W["n_seeds"])
    d = products(mol, seeds, logits, _W["logf"])
    if len(d):
        fr = fragments.frag_features(d, {mol: peaks}, np.ones(len(d), bool), "molecule_id")
        d = pd.concat([d, fr[fragments.FRAG_FEATURES + ["frag_w_z", "frag_w_gap"]]], axis=1)
    return d


def generate_queries(items: list, paths: dict, lib_path, n_pieces: int, n_seeds: int, n_jobs: int = 1) -> pd.DataFrame:
    """items: [(molecule_id, нейтральная масса, логиты FPNet, пики запроса)] → продукты с признаками GEN_FEATURES."""
    import multiprocessing as mp
    if n_jobs > 1:
        with mp.get_context("spawn").Pool(n_jobs, initializer=_init_worker,
                                          initargs=(paths, lib_path, n_pieces, n_seeds)) as p:
            parts = p.map(_gen_one, items, chunksize=2)
    else:
        _init_worker(paths, lib_path, n_pieces, n_seeds)
        parts = [_gen_one(it) for it in items]
    parts = [x for x in parts if len(x)]
    if not parts:
        return pd.DataFrame(columns=["molecule_id", "cand_smiles", "ik14"] + GEN_FEATURES)
    return relative_features(pd.concat(parts, ignore_index=True))


def top(d: pd.DataFrame, col: str, k: int = 25) -> pd.DataFrame:
    return d.sort_values(["molecule_id", col], ascending=[True, False]).groupby("molecule_id").head(k)


def merge_frame(pool_top: pd.DataFrame, gen_top: pd.DataFrame, scen: str = "test") -> pd.DataFrame:
    """Топ-25 пула (pscore, cos_max, fp_cos) + топ-25 генерации (gscore, g_cos) → признаки слияния.
    Метки (если есть): в сценариях a/c сгенерированная копия ответа снимается дедупом (label = 0)."""
    pt = pool_top.reindex(columns=["molecule_id", "cand_key", "cand_smiles", "pscore", "cos_max", "fp_cos", "label"])
    gt = gen_top.reindex(columns=["molecule_id", "cand_smiles", "ik14", "gscore", "g_cos", "label"])
    pt["is_gen"], gt["is_gen"] = 0, 1
    if scen in ("a", "c"):
        gt["label"] = 0
    d = pd.concat([pt, gt], ignore_index=True)
    g = d.groupby("molecule_id")
    d["q_ptop"], d["q_gtop"] = g.pscore.transform("max"), g.gscore.transform("max")
    d["q_libmax"], d["q_fptop"] = g.cos_max.transform("max"), g.fp_cos.transform("max")
    d["q_gcos_top"] = g.g_cos.transform("max")
    d["p_gap"], d["g_gap"] = d.pscore - d.q_ptop, d.gscore - d.q_gtop
    d["p_rank"], d["g_rank"] = g.pscore.rank(ascending=False), g.gscore.rank(ascending=False)
    d["scen"] = scen
    d["qid"] = d.molecule_id.astype(str) + "|" + scen
    return d


def final_lists(d: pd.DataFrame, score_col: str = "mscore", k: int = 25) -> dict[str, list[str]]:
    """Итоговые списки: по убыванию скора слияния, без дублей по InChIKey14 (сгенерированная копия кандидата пула)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    d = d.sort_values(["molecule_id", score_col], ascending=[True, False])
    out = {}
    for mol, g in d.groupby("molecule_id", sort=False):
        seen, lst = set(), []
        for smi, ik in zip(g.cand_smiles, g.ik14):
            if not isinstance(ik, str):
                m = Chem.MolFromSmiles(smi)
                ik = Chem.MolToInchiKey(m)[:14] if m is not None else smi
            if ik in seen:
                continue
            seen.add(ik)
            lst.append(smi)
            if len(lst) == k:
                break
        out[mol] = lst
    return out
