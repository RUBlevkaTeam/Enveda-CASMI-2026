"""Аналоги (группа B): открытый поиск запроса по всей библиотеке + структурное сходство кандидата с соседями.

Идея: даже если правильной структуры нет в библиотеке, её спектр похож на спектры структурных
аналогов (гомологи, гликозиды/агликоны, изомеры положения). Для каждого запроса находим top-K
спектральных соседей по всей библиотеке (без окна по массе), и кандидат получает признаки
«насколько он структурно похож (Tanimoto по Morgan) на соседей с высоким сходством спектров»,
плюс совпадение разности масс кандидат−сосед с известной модификацией.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.library import SpectraStore

MAX_BIN = 500_000
TOP_ROWS = 300       # спектров-соседей на спектр запроса (до группировки по структурам)
TOP_STRUCTS = 10     # структур-соседей на запрос
MOD_TOL_DA = 0.005
# Разности масс «модификаций» (Да): 0 — изомер; дальше ± гомологи, окисление, гидратация, ацилирование,
# гликозилирование, пренилирование и т.п.
MODS = np.array([
    0.0, 14.01565, 15.99491, 18.01056, 2.01565, 27.99491, 43.98983, 42.01057, 30.01056, 28.03130,
    162.05282, 146.05791, 132.04226, 176.03209, 324.10565, 308.11073, 294.09508,
    68.06260, 86.00039, 146.03678, 152.01096, 79.95682, 15.01090, 44.02621, 58.00548, 72.02113,
])


@dataclass
class SpectralIndex:
    """Инвертированный индекс: для бина m/z — строки библиотеки с пиком в нём и веса (CSC)."""
    col_ptr: np.ndarray   # int64 [MAX_BIN + 1]
    rows: np.ndarray      # int32
    weights: np.ndarray   # float32
    n_rows: int

    @classmethod
    def build(cls, store: SpectraStore) -> SpectralIndex:
        bins = np.asarray(store.bins)
        n_rows = len(store.offsets) - 1
        keep = bins < MAX_BIN
        row_of = np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(store.offsets))[keep]
        b = bins[keep]
        order = np.argsort(b, kind="stable")
        col_ptr = np.concatenate([[0], np.cumsum(np.bincount(b, minlength=MAX_BIN))]).astype(np.int64)
        return cls(col_ptr, row_of[order], np.asarray(store.weights)[keep][order].astype(np.float32), n_rows)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for n in ("col_ptr", "rows", "weights"):
            np.save(d / f"{n}.npy", getattr(self, n))
        (d / "n_rows.txt").write_text(str(self.n_rows))

    @classmethod
    def load(cls, d: Path) -> SpectralIndex:
        a = [np.load(d / f"{n}.npy", mmap_mode="r") for n in ("col_ptr", "rows", "weights")]
        return cls(*a, int((d / "n_rows.txt").read_text()))

    def search(self, qb: np.ndarray, qw: np.ndarray, allowed: np.ndarray | None, top: int = TOP_ROWS
               ) -> tuple[np.ndarray, np.ndarray]:
        """Косинус запроса со всеми строками библиотеки (обработанные спектры, L2) → top строк."""
        ok = qb < MAX_BIN
        qb, qw = qb[ok], qw[ok]
        st, en = self.col_ptr[qb], self.col_ptr[qb + 1]
        ln = en - st
        if ln.sum() == 0:
            return np.zeros(0, np.int64), np.zeros(0)
        pos = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(st, ln)
        scores = np.bincount(self.rows[pos], weights=self.weights[pos] * np.repeat(qw, ln), minlength=self.n_rows)
        if allowed is not None:
            scores[~allowed] = 0.0
        k = min(top, self.n_rows)
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[scores[idx] > 0]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores[idx]


_POP8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def _popcount(x: np.ndarray) -> np.ndarray:
    """Число единичных бит по последней оси (uint64). numpy < 2.0 не имеет bitwise_count — таблица по байтам."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).sum(-1, dtype=np.int64)
    b = np.ascontiguousarray(x).view(np.uint8)
    return _POP8[b].sum(-1, dtype=np.int64)


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: [n, W] uint64, b: [m, W] → [n, m] Tanimoto."""
    inter = _popcount(a[:, None, :] & b[None, :, :])
    ca = _popcount(a)[:, None]
    cb = _popcount(b)[None, :]
    union = ca + cb - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


@dataclass
class AnalogContext:
    index: SpectralIndex
    fps: np.ndarray            # [N, 32] uint64
    fp_mass: np.ndarray        # [N] масса структуры
    row_fp: np.ndarray         # [n_rows] индекс фингерпринта структуры строки библиотеки (-1 — нет)
    fp_index: pd.Index         # ключ метрики → индекс фингерпринта
    allowed: np.ndarray | None = None   # маска строк библиотеки для текущего режима
    pool_fp: np.ndarray | None = None   # индекс фингерпринта для каждого кандидата пула
    row_pos: np.ndarray | None = None   # строка библиотеки снята в положительной моде (фильтр полярности)
    allowed_pol: dict | None = None     # {+1: маска, -1: маска} = allowed ∧ полярность строки

    @classmethod
    def load(cls, art: Path, row_keys: np.ndarray, index: SpectralIndex) -> AnalogContext:
        return cls.from_files(art / "fp" / "morgan2048.npy", art / "fp" / "keys.parquet", row_keys, index)

    @classmethod
    def from_files(cls, fps_path: Path, keys_path: Path, row_keys: np.ndarray, index: SpectralIndex) -> AnalogContext:
        fps = np.load(fps_path, mmap_mode="r")
        keys = pd.read_parquet(keys_path)
        fp_index = pd.Index(keys["metric_key"].to_numpy())
        return cls(index, fps, keys["mass"].to_numpy(np.float64), fp_index.get_indexer(row_keys), fp_index)

    def with_polarity(self, row_pos: np.ndarray) -> AnalogContext:
        """Включить фильтр полярности: спектр запроса ищет соседей только среди строк своей полярности."""
        self.row_pos = np.asarray(row_pos, bool)
        return self

    def for_pool(self, pool_keys: np.ndarray, allowed: np.ndarray | None) -> AnalogContext:
        allowed_pol = None
        if self.row_pos is not None:
            base = np.ones(len(self.row_pos), bool) if allowed is None else np.asarray(allowed, bool)
            allowed_pol = {1: base & self.row_pos, -1: base & ~self.row_pos}
        return AnalogContext(self.index, self.fps, self.fp_mass, self.row_fp, self.fp_index,
                             allowed, self.fp_index.get_indexer(pool_keys), self.row_pos, allowed_pol)


B_FEATURES = ["an_s1", "an_s5", "an_tmax", "an_t1", "an_ws", "an_wmean", "an_mod", "an_mod_t",
              "an_ws_gap", "an_ws_rank", "an_tmax_gap"]


def analog_features(specs: list, cands: np.ndarray, ctx: AnalogContext,
                    spec_pol: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n = len(cands)
    out = {f: np.full(n, np.nan) for f in B_FEATURES}
    rows, scores = [], []
    for i, (qb, qw) in enumerate(specs):
        mask = ctx.allowed
        if ctx.allowed_pol is not None and spec_pol is not None and i < len(spec_pol):
            mask = ctx.allowed_pol[int(spec_pol[i])]
        r, s = ctx.index.search(qb, qw, mask)
        rows.append(r)
        scores.append(s)
    if not rows or sum(len(r) for r in rows) == 0:
        return out
    r = np.concatenate(rows)
    s = np.concatenate(scores)
    fpi = ctx.row_fp[r]
    ok = fpi >= 0
    if not ok.any():
        return out
    by = pd.Series(s[ok]).groupby(fpi[ok]).max().sort_values(ascending=False).head(TOP_STRUCTS)
    h_idx, h_s = by.index.to_numpy(), by.to_numpy()
    c_idx = ctx.pool_fp[cands]
    has_fp = c_idx >= 0
    T = np.zeros((n, len(h_idx)))
    if has_fp.any():
        T[has_fp] = tanimoto(np.asarray(ctx.fps[c_idx[has_fp]]), np.asarray(ctx.fps[h_idx]))
    ws = T * h_s[None, :]
    w2 = h_s ** 2
    dm = np.abs(ctx.fp_mass[c_idx][:, None] - ctx.fp_mass[h_idx][None, :])        # [n, K]
    is_mod = (np.abs(dm[..., None] - MODS[None, None, :]) <= MOD_TOL_DA).any(-1)
    mod_s = np.where(is_mod, h_s[None, :], 0.0)
    out["an_s1"][:] = h_s[0]
    out["an_s5"][:] = h_s[:5].mean()
    out["an_tmax"] = T.max(1)
    out["an_t1"] = T[:, 0]
    out["an_ws"] = ws.max(1)
    out["an_wmean"] = (T * w2[None, :]).sum(1) / w2.sum()
    out["an_mod"] = mod_s.max(1)
    best_mod = mod_s.argmax(1)
    out["an_mod_t"] = np.where(mod_s.max(1) > 0, T[np.arange(n), best_mod], 0.0)
    out["an_ws_gap"] = out["an_ws"] - out["an_ws"].max()
    out["an_ws_rank"] = pd.Series(out["an_ws"]).rank(ascending=False, method="min").to_numpy(copy=True)
    out["an_tmax_gap"] = out["an_tmax"] - out["an_tmax"].max()
    for f in B_FEATURES:
        if f not in ("an_s1", "an_s5"):  # признаки кандидата без фингерпринта не определены
            out[f][~has_fp] = np.nan
    return out
