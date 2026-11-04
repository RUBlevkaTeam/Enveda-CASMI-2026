"""X1: правило лидера «проверка фрагментов» — своя реализация (month-plan п. 8; волна 9 п. 1, кандидат c22).

Код свой, по описанию в docs/public-notebooks-2026-10-31.md §2.2 (идея: romantamrazov Spectral Parallax V17,
run 362625089, Apache 2.0; слияние busyaprime m1). Чужой код не копировался. Пороги V17 заморожены, проход один:
второй проход Parallax V29 стоил −0.008. Фрагменты берутся из примитивов MetFrag-lite src/casmi/e1/frag.py
(MIT-порт ahmed: mol_graph, fragment_masses, ion_deltas; сам порт не меняется). Сверху добавлены свои функции: наборы
глубины 1 и 2, несимметричный H-сдвиг, вес 0.6 для пиков, которые объясняются только фрагментами глубины 2, линейные
и sqrt-веса.

Правило для одной молекулы (decide):
- **гейт:** lib_max < 0.87 и ≥ 3 отобранных спектра. Спектр берётся, если в нём ≥ 5 пиков; в корзине
  (аддукт, round(CE/10)) берутся 2 лучших спектра, всего не больше 12;
- **претенденты:** места 2–6 финала (final[1:min(6, n)]) с формулой лидера;
- **фрагменты:** frag_new ≥ 0.27; маржа ≥ 0.095 в DEFAULT (0.005 Да, H −2..+3, глубина 2 с весом 0.6, линейная
  интенсивность) и ≥ 0.028 в BASELINE (0.01 Да / 15 ppm, H ±2, sqrt); ≥ 70% чанков по 2 спектра голосуют маржой > 0.025;
- **поддержка:** ранг E1, E2 или PubChem ≤ 5 либо голос ICE/GL ≥ +1. Голос по симулятору: +1, если скор претендента
  ≥ скора лидера; −1, если меньше скора лидера − 0.35. При голосе ≤ −1 — вето;
- **третьи ворота по конфигурации:**
  - C0 — без них, только фрагменты (контроль);
  - C1 — нейро (sanpier v1): z-маржа ≥ 0.23 SD по всем кандидатам списка, cos ≥ лидер + 0.003, fp ≥ лидер − 0.012.
    Если хотя бы у одного кандидата списка нет neural_ok, вся молекула получает 'unscored'. Здесь только интерфейс:
    скоры считаются в другом месте;
  - C2 — E1 не возражает: претендент в топ-5 E1 и s_E1(лидер) − s_E1(претендент) ≤ τ_E1. τ_E1 задаётся без меток;
- **выбор:** максимум margin + 0.05·nmargin + 0.01·supports (члена sim нет, D4), при равенстве — меньшая позиция.
  Победитель встаёт на 1-е место, старый лидер — на 2-е, остальные сохраняют порядок (apply_decision).

Решения, которых нет в описании, заморожены здесь (D-номера — как в карточке):
- D1 — маржа: медиана поспектральных разностей по отобранным спектрам; frag_new — медиана скоров претендента
  в DEFAULT;
- D2 — «2 лучших» в корзине: больше пиков ≥ 1% базового, при равенстве — больше суммарная интенсивность, затем индекс
  спектра. Если после корзин спектров больше 12, остаются 12 лучших по тому же ключу. Порядок отобранных спектров (и
  чанков) — исходный порядок строк;
- D3 — пики выше precursor_mz + 0.01 Да отбрасываются, сам прекурсор остаётся;
- D4 — члена sim нет;
- D5 — голоса считаются по сырым скорам ICE/GL из дампа (среднее энтропийное сходство);
- D6 — правило работает после rank2 (ячейка 38), на финальном порядке;
- D7 — чистка пиков как у запросов Engine 1 (prep_query): пики ≥ 0.2% максимума, не больше 128 по интенсивности,
  нормировка на максимум 1. «≥ 5 пиков» считается после чистки;
- D8 — допуск: DEFAULT — ровно 0.005 Да без ppm; BASELINE — 0.01 Да или 15 ppm (умолчания frag_features E1);
- D9 — H-сдвиг s: пик = фрагмент + ion_delta + s·H, s ∈ [h_lo, h_hi]; в DEFAULT s ∈ [−2, +3];
- D10 — голос чанка: медиана разностей DEFAULT в чанке (для 2 спектров — среднее) > 0.025. Последний чанк при нечётном
  числе спектров состоит из одного спектра;
- D11 — округление CE до корзины: floor(CE/10 + 0.5). CE — среднее по списку энергий; без CE — своя корзина (None);
- D12 — SD нейро-скоров считается с ddof = 0. При SD = 0 или нечисловом SD молекула получает 'unscored'.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

H_MASS = 1.00782503207          # = casmi.e1.chem.MASS['H'] (проверяется тестом)


# ------------------------------------------------------------------------------------------------ конфигурации ----
@dataclass(frozen=True)
class FragCfg:
    """Скоринг объяснения пиков фрагментами. w2 — вклад пика, объяснённого только фрагментами глубины 2; None — один
    набор глубины 2 целиком (как frag_features E1). weight: 'linear' | 'sqrt' (интенсивность нормирована на базовый)."""
    name: str
    tol_da: float
    tol_ppm: float
    h_lo: int
    h_hi: int
    w2: float | None
    weight: str


DEFAULT_CFG = FragCfg("default", tol_da=0.005, tol_ppm=0.0, h_lo=-2, h_hi=3, w2=0.6, weight="linear")
BASELINE_CFG = FragCfg("baseline", tol_da=0.01, tol_ppm=15.0, h_lo=-2, h_hi=2, w2=None, weight="sqrt")


@dataclass(frozen=True)
class RuleCfg:
    """Пороги правила (V17, заморожены) и третьи ворота: gate 'none' (C0), 'neural' (C1), 'e1' (C2)."""
    name: str
    gate: str = "none"
    lib_gate: float = 0.87
    min_spectra: int = 3
    min_peaks: int = 5
    per_bucket: int = 2
    max_spectra: int = 12
    contenders_upto: int = 6            # control[1:min(6, n)]
    frag_new_min: float = 0.27
    margin_new_min: float = 0.095
    margin_old_min: float = 0.028
    chunk_size: int = 2
    chunk_margin: float = 0.025
    chunk_share: float = 0.70
    support_rank: int = 5
    vote_drop: float = 0.35
    veto_vote: int = -1
    w_nmargin: float = 0.05
    w_supports: float = 0.01
    n_zmargin: float = 0.23             # C1
    n_cos_delta: float = 0.003
    n_fp_delta: float = 0.012
    e1_top: int = 5                     # C2
    support_channels: tuple = ("e1", "e2", "pubchem")
    simulators: tuple = ("ice", "gl")
    # чистка и отбор спектров (D2, D3, D7)
    peak_floor: float = 0.002
    peak_topk: int = 128
    prec_margin: float = 0.01
    sig_rel: float = 0.01


CONFIGS: dict[str, RuleCfg] = {
    "C0": RuleCfg("C0", gate="none"),
    "C1": RuleCfg("C1", gate="neural"),
    "C2": RuleCfg("C2", gate="e1"),
}


def cfg_dict(cfg) -> dict:
    """Конфигурация как JSON-словарь (для записи в файл решений)."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}


# ------------------------------------------------------------------------------------------------------ спектры ----
def ce_bucket(ce) -> int | None:
    """D11: floor(CE/10 + 0.5); CE — число или список энергий (среднее), без CE — None."""
    try:
        arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
    except (TypeError, ValueError):
        return None
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return None
    return int(math.floor(float(arr.mean()) / 10.0 + 0.5))


def clean_peaks(mz, it, prec=None, floor=0.002, topk=128, prec_margin=0.01):
    """D3 + D7: отбросить нечисловые и неположительные пики и пики выше prec + prec_margin; оставить пики ≥ floor·max,
    из них не больше topk самых интенсивных; отсортировать по m/z, интенсивность нормировать на максимум 1."""
    mz = np.asarray(mz, dtype=np.float64).ravel()
    it = np.asarray(it, dtype=np.float64).ravel()
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    if prec is not None and np.isfinite(prec):
        keep &= mz <= float(prec) + prec_margin
    mz, it = mz[keep], it[keep]
    if not len(it):
        return np.zeros(0), np.zeros(0)
    keep = it >= floor * it.max()
    mz, it = mz[keep], it[keep]
    if len(it) > topk:
        idx = np.sort(np.argsort(-it, kind="stable")[:topk])
        mz, it = mz[idx], it[idx]
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    return mz, it / it.max()


@dataclass
class SelSpec:
    idx: int                 # номер спектра во входном списке молекулы
    adduct: str
    bucket: tuple
    mz: np.ndarray
    it: np.ndarray
    n_sig: int               # пиков ≥ sig_rel базового
    tot: float               # сумма нормированных интенсивностей


def select_spectra(spectra: Sequence[Mapping], cfg: RuleCfg = CONFIGS["C0"]) -> list[SelSpec]:
    """Отбор спектров (D2): спектр годен при ≥ min_peaks пиках после чистки; в корзине (аддукт, CE-корзина) — не больше
    per_bucket лучших по (больше n_sig, больше tot, меньше индекс); всего не больше max_spectra лучших по тому же ключу.
    Итог — в исходном порядке спектров. spectra: словари mz, it, adduct, ce, prec."""
    good = []
    for i, s in enumerate(spectra):
        mz, it = clean_peaks(s.get("mz", ()), s.get("it", ()), s.get("prec"), cfg.peak_floor, cfg.peak_topk,
                             cfg.prec_margin)
        if len(mz) < cfg.min_peaks:
            continue
        ad = str(s.get("adduct") or "")
        good.append(SelSpec(i, ad, (ad, ce_bucket(s.get("ce"))), mz, it, int((it >= cfg.sig_rel).sum()),
                            float(it.sum())))
    qual = lambda x: (-x.n_sig, -x.tot, x.idx)                                     # noqa: E731
    by_bucket: dict = {}
    for x in good:
        by_bucket.setdefault(x.bucket, []).append(x)
    picked = [x for xs in by_bucket.values() for x in sorted(xs, key=qual)[:cfg.per_bucket]]
    if len(picked) > cfg.max_spectra:
        picked = sorted(picked, key=qual)[:cfg.max_spectra]
    return sorted(picked, key=lambda x: x.idx)


# ---------------------------------------------------------------------------------------------------- фрагменты ----
def fragment_sets(smiles: str, max_out: int = 200000):
    """(массы глубины ≤ 1, массы глубины ≤ 2) — отсортированные массы нейтральных фрагментов с родителем (примитивы
    casmi.e1.frag). Если SMILES не разбирается или в нём есть элемент вне таблицы масс, возвращается None."""
    from casmi.e1 import frag as e1frag
    g = e1frag.mol_graph(smiles)
    if g is None:
        return None
    w, bonds = g
    if len(bonds) == 0:
        one = np.array([float(w.sum())])
        return one, one.copy()
    d1 = np.asarray(e1frag.fragment_masses(w, bonds, 1, max_out), dtype=np.float64)
    d2 = np.asarray(e1frag.fragment_masses(w, bonds, 2, max_out), dtype=np.float64)
    return d1, d2


def ion_deltas(adduct: str) -> list[float]:
    """Сдвиги масс «нейтральный фрагмент → ион» для аддукта запроса (casmi.e1.frag.ion_deltas)."""
    from casmi.e1 import frag as e1frag
    return list(e1frag.ion_deltas(adduct))


class FragStore:
    """Кэш SMILES → (d1, d2) | None. fragmenter подменяется (тесты, ячейка Kaggle); put — готовые наборы (пул
    процессов)."""

    def __init__(self, fragmenter: Callable | None = None, deltas: Callable | None = None):
        self._f = fragmenter or fragment_sets
        self._deltas = deltas or ion_deltas
        self._c: dict = {}
        self._dc: dict = {}

    def get(self, smiles: str):
        if smiles not in self._c:
            try:
                self._c[smiles] = self._f(smiles)
            except Exception:
                self._c[smiles] = None
        return self._c[smiles]

    def put(self, smiles: str, value) -> None:
        self._c[smiles] = value

    def __contains__(self, smiles) -> bool:
        return smiles in self._c

    def deltas(self, adduct: str) -> list[float]:
        if adduct not in self._dc:
            self._dc[adduct] = self._deltas(adduct)
        return self._dc[adduct]


def explained(frag: np.ndarray, mz: np.ndarray, deltas: Sequence[float], h_lo: int, h_hi: int, tol_da: float,
              tol_ppm: float) -> np.ndarray:
    """Пик p объяснён, если найдётся масса фрагмента f, сдвиг иона d и целое s ∈ [h_lo, h_hi], такие что
    |p − (f + d + s·H)| ≤ max(tol_da, p·tol_ppm·1e-6). frag — отсортированный массив. → bool по пикам."""
    mz = np.asarray(mz, dtype=np.float64)
    ok = np.zeros(len(mz), dtype=bool)
    if len(frag) == 0 or len(mz) == 0:
        return ok
    tol = np.maximum(tol_da, mz * tol_ppm * 1e-6)
    last = len(frag) - 1
    for d in deltas:
        for s in range(h_lo, h_hi + 1):
            t = mz - d - s * H_MASS
            j = np.searchsorted(frag, t)
            hi = frag[np.minimum(j, last)]
            lo = frag[np.maximum(j - 1, 0)]
            ok |= (np.abs(hi - t) <= tol) | (np.abs(lo - t) <= tol)
    return ok


def spectrum_score(fs, mz: np.ndarray, it: np.ndarray, deltas: Sequence[float], cfg: FragCfg) -> float:
    """Доля веса пиков, объяснённых фрагментами: вес — it (linear) или sqrt(it); вклад пика 1, если он объясняется
    набором глубины 1, w2 — если только набором глубины 2 (при w2 None — 1 за набор глубины 2)."""
    d1, d2 = fs
    w = np.asarray(it, dtype=np.float64)
    if cfg.weight == "sqrt":
        w = np.sqrt(w)
    elif cfg.weight != "linear":
        raise ValueError(f"weight {cfg.weight!r}")
    tot = float(w.sum())
    if tot <= 0:
        return 0.0
    ok2 = explained(d2, mz, deltas, cfg.h_lo, cfg.h_hi, cfg.tol_da, cfg.tol_ppm)
    if cfg.w2 is None:
        credit = ok2.astype(np.float64)
    else:
        ok1 = explained(d1, mz, deltas, cfg.h_lo, cfg.h_hi, cfg.tol_da, cfg.tol_ppm)
        credit = np.where(ok1, 1.0, np.where(ok2, float(cfg.w2), 0.0))
    return float((credit * w).sum() / tot)


def cand_scores(fs, sel: Sequence[SelSpec], store: FragStore, cfgs=(DEFAULT_CFG, BASELINE_CFG)) -> list[np.ndarray]:
    """Скоры кандидата по отобранным спектрам: по массиву на каждую конфигурацию фрагментов."""
    return [np.array([spectrum_score(fs, s.mz, s.it, store.deltas(s.adduct), c) for s in sel]) for c in cfgs]


# ------------------------------------------------------------------------------------------------------ правило ----
@dataclass
class Cand:
    """Кандидат финального списка. ranks — ранги (1 — лучший) в каналах поддержки (e1, e2, pubchem; None — нет
    в канале); sims — сырые скоры симуляторов (ice, gl); e1 — скор ранкера E1 (C2); neural — {'ok', 'cos', 'fp',
    'combined'} (C1)."""
    smiles: str
    formula: str | None = None
    ranks: dict = field(default_factory=dict)
    sims: dict = field(default_factory=dict)
    e1: float | None = None
    neural: dict | None = None


@dataclass
class MolInput:
    mid: str
    final: list            # [Cand] в финальном порядке (после rank2), лучший первым
    lib_max: float | None
    spectra: list          # словари mz, it, adduct, ce, prec


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def sim_vote(cand: Cand, leader: Cand, cfg: RuleCfg) -> tuple[int, int]:
    """(голос, число симуляторов за претендента): по каждому симулятору со скорами у обоих +1, если претендент ≥ лидера,
    −1, если претендент < лидер − vote_drop, иначе 0 (D5: сырые скоры)."""
    vote = plus = 0
    for s in cfg.simulators:
        c, l = _num(cand.sims.get(s)), _num(leader.sims.get(s))
        if c is None or l is None:
            continue
        if c >= l:
            vote += 1
            plus += 1
        elif c < l - cfg.vote_drop:
            vote -= 1
    return vote, plus


def tau_from_gaps(gaps: Sequence[float]) -> float | None:
    """τ_E1 без меток: медиана отрывов E1 #1 − #2 (конечных) по молекулам с открытым гейтом; пусто — None."""
    g = [float(x) for x in gaps if _num(x) is not None]
    return float(np.median(g)) if g else None


def e1_gap(scores: Sequence[float]) -> float | None:
    """Отрыв E1 #1 − #2 по скорам списка Engine 1 (порядок не важен); меньше двух скоров — None."""
    s = sorted((x for x in (_num(v) for v in scores) if x is not None), reverse=True)
    return s[0] - s[1] if len(s) >= 2 else None


def gate_state(mol: MolInput, cfg: RuleCfg) -> tuple[bool, str | None, list]:
    """(гейт открыт, причина закрытия, отобранные спектры)."""
    sel = select_spectra(mol.spectra, cfg)
    if len(mol.final) < 2:
        return False, "short_list", sel
    lm = _num(mol.lib_max)
    if lm is None:
        return False, "lib_missing", sel
    if not lm < cfg.lib_gate:
        return False, "lib", sel
    if len(sel) < cfg.min_spectra:
        return False, "spectra", sel
    return True, None, sel


def decide(mol: MolInput, cfg: RuleCfg, store: FragStore, tau_e1: float | None = None) -> dict:
    """Решение по молекуле. status: gate_closed (reason lib / spectra / short_list / lib_missing), no_contender,
    unscored (reason neural / neural_sd / leader_frag / e1_tau), not_fired, fired; winner — позиция претендента
    в финале (0-based)."""
    out = dict(status=None, reason=None, winner=None, n_spectra=0, lib_max=_num(mol.lib_max), contenders=[])
    is_open, why, sel = gate_state(mol, cfg)
    out["n_spectra"] = len(sel)
    if not is_open:
        out.update(status="gate_closed", reason=why)
        return out
    fin = mol.final
    leader = fin[0]
    pos = [i for i in range(1, min(cfg.contenders_upto, len(fin)))
           if fin[i].formula is not None and fin[i].formula == leader.formula]
    if not pos:
        out["status"] = "no_contender"
        return out
    sd = None
    if cfg.gate == "neural":
        if any(not (c.neural and c.neural.get("ok")) for c in fin):
            out.update(status="unscored", reason="neural")
            return out
        comb = np.array([float(c.neural["combined"]) for c in fin])
        sd = float(comb.std()) if np.all(np.isfinite(comb)) else float("nan")
        if not (math.isfinite(sd) and sd > 0):
            out.update(status="unscored", reason="neural_sd")
            return out
    elif cfg.gate == "e1":
        if _num(tau_e1) is None:
            out.update(status="unscored", reason="e1_tau")
            return out
    elif cfg.gate != "none":
        raise ValueError(f"gate {cfg.gate!r}")
    fl = store.get(leader.smiles)
    if fl is None:
        out.update(status="unscored", reason="leader_frag")
        return out
    l_new, l_old = cand_scores(fl, sel, store)
    out["leader_scores"] = dict(new=float(np.median(l_new)), old=float(np.median(l_old)))
    best = None
    for i in pos:
        c = fin[i]
        a = dict(pos=i, ok=False, fail=[])
        out["contenders"].append(a)
        fc = store.get(c.smiles)
        if fc is None:
            a["fail"].append("frag")
            continue
        c_new, c_old = cand_scores(fc, sel, store)
        d_new, d_old = c_new - l_new, c_old - l_old
        chunks = [d_new[k:k + cfg.chunk_size] for k in range(0, len(d_new), cfg.chunk_size)]
        votes = [float(np.median(ch)) > cfg.chunk_margin for ch in chunks]
        vote, plus = sim_vote(c, leader, cfg)
        sup_ch = [ch for ch in cfg.support_channels
                  if c.ranks.get(ch) is not None and int(c.ranks[ch]) <= cfg.support_rank]
        a.update(frag_new=float(np.median(c_new)), margin_new=float(np.median(d_new)),
                 margin_old=float(np.median(d_old)), chunk_share=float(np.mean(votes)), vote=vote,
                 supports=len(sup_ch) + plus, support_channels=sup_ch)
        nm = 0.0
        if a["frag_new"] < cfg.frag_new_min:
            a["fail"].append("frag_new")
        if a["margin_new"] < cfg.margin_new_min:
            a["fail"].append("margin_new")
        if a["margin_old"] < cfg.margin_old_min:
            a["fail"].append("margin_old")
        if a["chunk_share"] < cfg.chunk_share:
            a["fail"].append("chunks")
        if vote <= cfg.veto_vote:
            a["fail"].append("veto")
        if not sup_ch and vote < 1:
            a["fail"].append("support")
        if cfg.gate == "neural":
            cn, ln = c.neural, leader.neural
            nm = (float(cn["combined"]) - float(ln["combined"])) / sd
            a.update(nmargin=nm)
            if nm < cfg.n_zmargin:
                a["fail"].append("n_zmargin")
            if float(cn["cos"]) < float(ln["cos"]) + cfg.n_cos_delta:
                a["fail"].append("n_cos")
            if float(cn["fp"]) < float(ln["fp"]) - cfg.n_fp_delta:
                a["fail"].append("n_fp")
        elif cfg.gate == "e1":
            r1 = c.ranks.get("e1")
            ce, le = _num(c.e1), _num(leader.e1)
            if r1 is None or int(r1) > cfg.e1_top:
                a["fail"].append("e1_top")
            elif le is not None and (ce is None or le - ce > float(tau_e1)):
                a["fail"].append("e1_gap")
            a.update(e1_gap=(le - ce) if (le is not None and ce is not None) else None)
        a["sel"] = a["margin_new"] + cfg.w_nmargin * nm + cfg.w_supports * a["supports"]
        a["ok"] = not a["fail"]
        if a["ok"] and (best is None or a["sel"] > best["sel"]):
            best = a
    if best is None:
        out["status"] = "not_fired"
    else:
        out.update(status="fired", winner=best["pos"])
    return out


def apply_decision(final: Sequence, winner: int | None) -> list:
    """Победитель — на 1-е место, старый лидер — на 2-е, остальные в прежнем порядке; winner None/0 — без изменений."""
    final = list(final)
    if not winner:
        return final
    if not 0 < winner < len(final):
        raise ValueError(f"winner {winner} вне списка длины {len(final)}")
    return [final[winner], final[0]] + [x for i, x in enumerate(final) if i not in (0, winner)]


def signal_frag(fs, sel: Sequence[SelSpec], store: FragStore) -> tuple[float, float] | None:
    """Сигнал фрагментов кандидата для доли «сигнал ставит ответ первым»: медианы DEFAULT и BASELINE по спектрам."""
    if fs is None or not sel:
        return None
    new, old = cand_scores(fs, sel, store)
    return float(np.median(new)), float(np.median(old))
