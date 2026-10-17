"""Трек A (класс 3): метрики, гейт, политики вставки, модель прироста, бутстреп и вердикт (docs/class3-plan.md).

Только numpy/pandas (без sklearn и RDKit): модуль встраивается в кернелы трека как есть.

Обозначения:
  s3      — доля класса 3 в скрытом тесте; классы 1–2 — остальное;
  RR      — 1/ранг при ранге ≤ 25, иначе 0 (MRR@25 метрики соревнования);
  вставка — сгенерированные кандидаты занимают в итоговом списке позиции r_1 < r_2 < … (если базовый список короче —
            встают в его конец), кандидаты базового списка с рангом ≥ позиции вставки сдвигаются на 1 вниз;
  гейт    — правило «молекула похожа на класс 3»: вставка только у прошедших гейт; TPR — доля класса 3 под гейтом,
            FPR — доля классов 1–2 под гейтом.
Модель прироста (перенос из исследования, levers/class3/work/gain_model.py):
  ΔLB = s3 · TPR · Σ_j p_j / r_j − (1 − s3) · FPR · L12(r),
где p_j — вероятность, что истинная класса 3 — j-й сгенерированный (p2 + p3 = tail · p1 поровну), L12 — средняя потеря RR
у загейченной молекулы классов 1–2 при сдвиге её истинной вставками (распределение ранга q).
tail по умолчанию 0.15: у авторов FRIGID top-1 → top-10 добавляет 0.13·p1 (MSG) … 0.23·p1 (NPLIB1) на все ранги 2–10;
исследование брало 0.4 (завышало выгоду gen1-3 против gen1@2). FPR гейта взвешивается к смеси классов 1–2 теста (neg_weights).
"""
from __future__ import annotations

import hashlib
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

K = 25
FPR_TARGETS = (0.05, 0.10, 0.15)
S3_GRID = (0.30, 0.42, 0.50)
# доля класса 1 среди классов 1–2 скрытого теста: оценки ~15% класса 1 и ~40% класса 2 (docs/class3-plan.md §1)
W1_DEFAULT = 0.27
PLACEMENTS = {"gen1@1": (1,), "gen1@2": (2,), "gen1-3@2,4,6": (2, 4, 6), "gen1-3@3,5,7": (3, 5, 7)}
# ориентиры распределения ранга истинной у классов 1–2 (§27 разложения ошибки): загейченные (низкая уверенность) и все
Q_GATED = {1: 0.45, 2: 0.15, 3: 0.08, 4: 0.04, 5: 0.03, 6: 0.02, 7: 0.02, 8: 0.01, 10: 0.02, 15: 0.02}
Q_ALL = {1: 0.70, 2: 0.10, 3: 0.04, 4: 0.02, 5: 0.015, 6: 0.01, 8: 0.01, 10: 0.01, 15: 0.01}
FPQ_EDGES = (0.0, 0.25, 0.5, 0.75)      # корзины качества FP (Tanimoto предсказанного ecfp4 к истинному), табл. 9 FRIGID
TAIL_DEFAULT = 0.15                     # p2 + p3 = tail · p1 (авторы FRIGID: top-1 → top-10 добавляет 0.13–0.23 · p1)
NOVELTY_DEFAULT = 1.5                   # дисконт запоминания декодером: clean — PubChem-подобные, реальный класс 3 — нет


# ------------------------------------------------------------------------------------------------ ранги и полнота
def rr(rank, k: int = K) -> np.ndarray:
    """RR по рангам (1-based; 0, NaN или > k — 0)."""
    r = np.asarray(rank, np.float64)
    out = np.zeros(r.shape, np.float64)
    ok = np.isfinite(r) & (r >= 1) & (r <= k)
    out[ok] = 1.0 / r[ok]
    return out


def first_rank(keys: Iterable, truth) -> int:
    """Ранг (1-based) первого ключа из truth среди уникальных непустых ключей в порядке keys; 0 — нет."""
    tset = {truth} if isinstance(truth, str) else set(truth)
    seen, r = set(), 0
    for k in keys:
        if k is None or (isinstance(k, float) and np.isnan(k)) or k in seen:
            continue
        seen.add(k)
        r += 1
        if k in tset:
            return r
    return 0


def dedup(keys: Iterable) -> list:
    """Уникальные непустые ключи в исходном порядке."""
    seen, out = set(), []
    for k in keys:
        if k is None or (isinstance(k, float) and np.isnan(k)) or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def recall_at(ranks, ks: Sequence[int] = (1, 5, 10, 25)) -> dict:
    r = np.asarray(ranks, np.float64)
    ok = np.isfinite(r) & (r >= 1)
    out = {f"r@{k}": float((ok & (r <= k)).mean()) if len(r) else float("nan") for k in ks}
    out["any"] = float(ok.mean()) if len(r) else float("nan")
    out["mrr"] = float(rr(r).mean()) if len(r) else float("nan")
    return out


# ------------------------------------------------------------------------------------------------ вставка
def insert_positions(n_base: int, ranks: Sequence[int]) -> list[int]:
    """Итоговые позиции вставленных: r_j, но не дальше конца списка (n_base + j)."""
    return [min(int(r), int(n_base) + j + 1) for j, r in enumerate(sorted(ranks))]


def shifted_rank(t: int, positions: Sequence[int]) -> int:
    """Ранг кандидата базового списка (t ≥ 1) после вставок на итоговые позиции positions."""
    kk = int(t)
    for r in sorted(positions):
        if r <= kk:
            kk += 1
    return kk


def rank_after_insert(t_base: int, g_truth: int, n_base: int, ranks: Sequence[int]) -> int:
    """Ранг истинной после вставки первых len(ranks) сгенерированных.

    t_base — ранг истинной в базовом списке (0 — нет), g_truth — её номер среди сгенерированных по их порядку (0 — нет);
    ключи сгенерированных и базового списка не пересекаются (дубли пула не вставляются). 0 — истинной нет.
    """
    pos = insert_positions(n_base, ranks)
    if g_truth and g_truth <= len(pos):
        return pos[g_truth - 1]
    if t_base:
        return shifted_rank(t_base, pos)
    return 0


def policy_ranks(t_base, g_truth, n_base, gate, ranks: Sequence[int], n_ins=None) -> np.ndarray:
    """Ранги истинной по группам после политики «вставка на ranks там, где gate»; n_ins — сколько сгенерированных есть
    у группы (вставляются первые min(n_ins, len(ranks)); None — сколько угодно)."""
    t_base = np.asarray(t_base, np.int64)
    g_truth = np.asarray(g_truth, np.int64)
    n_base = np.asarray(n_base, np.int64)
    gate = np.asarray(gate, bool)
    rs = sorted(ranks)
    n_ins = np.full(len(t_base), len(rs), np.int64) if n_ins is None else np.asarray(n_ins, np.int64)
    out = t_base.copy()
    for i in np.flatnonzero(gate):
        m = int(min(n_ins[i], len(rs)))
        if m > 0:
            out[i] = rank_after_insert(int(t_base[i]), int(g_truth[i]), int(n_base[i]), rs[:m])
    return out


def insert_keys(base: Sequence, gen: Sequence, ranks: Sequence[int], k: int = K) -> list:
    """Список ключей после вставки: первые len(ranks) сгенерированных, которых нет в базовом, — на позиции ranks
    (дубли базового — согласие, не вставляются); итог обрезан до k."""
    base = dedup(base)
    bset = set(base)
    g = [x for x in dedup(gen) if x not in bset][:len(ranks)]
    out = list(base)
    for j, r in enumerate(sorted(ranks)[:len(g)]):
        out.insert(min(r - 1, len(out)), g[j])
    return out[:k]


# ------------------------------------------------------------------------------------------------ модель прироста
def g3(p: Sequence[float], ranks: Sequence[int]) -> float:
    """Класс 3: истинная — j-й сгенерированный с вероятностью p[j], вставлен на ранг ranks[j]."""
    return float(sum(pj / r for pj, r in zip(p, sorted(ranks))))


def l12(q: dict, ranks: Sequence[int], k: int = K) -> float:
    """Классы 1–2: истинная на ранге t с вероятностью q[t]; каждая вставка на ранг ≤ (сдвинутый) t сдвигает её на 1.
    Потеря — q · (RR(t) − RR(t')), с отсечением по k."""
    loss = 0.0
    for t, qt in q.items():
        t = int(t)
        if t < 1:
            continue
        tt = shifted_rank(t, ranks)
        loss += qt * (float(rr([t], k)[0]) - float(rr([tt], k)[0]))
    return float(loss)


def q_from_ranks(ranks, k: int = K) -> dict:
    """Эмпирическое распределение ранга истинной (ранги 1..k; остальное — без потерь, в q не входит)."""
    r = np.asarray(ranks, np.int64)
    n = max(len(r), 1)
    vals, cnt = np.unique(r[(r >= 1) & (r <= k)], return_counts=True)
    return {int(v): float(c) / n for v, c in zip(vals, cnt)}


def gen_probs(p1: float, n: int, tail: float = TAIL_DEFAULT) -> list[float]:
    """p_1 = p1, p_2..p_n — доля tail от p1 поровну."""
    return [p1] + ([p1 * tail / (n - 1)] * (n - 1) if n > 1 else [])


def gain(s3: float, p1: float, tpr: float, fpr: float, ranks: Sequence[int], q: dict | None = None,
         tail: float = TAIL_DEFAULT) -> float:
    q = Q_GATED if q is None else q
    p = gen_probs(p1, len(ranks), tail)
    return s3 * tpr * g3(p, ranks) - (1 - s3) * fpr * l12(q, ranks)


def gain_mc(n: int = 20000, seed: int = 0, ranks: Sequence[int] = (2, 4, 6), p_base: float = 0.161,
            f_fp=(0.6, 1.3), f_form=(0.85, 0.95), f_dom=(0.4, 1.0), s3_choices=S3_GRID, s3_w=(0.3, 0.45, 0.25),
            tpr=(0.55, 0.85), fpr=(0.05, 0.20), q: dict | None = None, tail: float = TAIL_DEFAULT, p1=None,
            novelty: float = 1.0) -> dict:
    """Монте-Карло ΔLB: p1 = p_base × FP × формула × домен / novelty (или готовый массив/интервал p1), гейт TPR/FPR
    коррелирован (как levers/class3/work/gain_mc.py). Модель линейна по p1, TPR, FPR — считается векторно.
    ev_go — E[ΔLB · 1(ΔLB ≥ 0.01)]: ожидаемая польза эксперимента, если выпускаем только при +0.01 и оценка точна."""
    rng = np.random.default_rng(seed)
    q = Q_GATED if q is None else q
    s3 = rng.choice(np.asarray(s3_choices, np.float64), size=n, p=np.asarray(s3_w) / np.sum(s3_w))
    if p1 is None:
        p1 = p_base * rng.uniform(*f_fp, n) * rng.uniform(*f_form, n) * rng.uniform(*f_dom, n) / novelty
    elif np.ndim(p1) == 1 and len(p1) == 2:
        p1 = rng.uniform(p1[0], p1[1], n)
    else:
        p1 = np.broadcast_to(np.asarray(p1, np.float64), (n,))
    u = rng.uniform(0, 1, n)
    t = tpr[0] + (tpr[1] - tpr[0]) * u
    f = fpr[0] + (fpr[1] - fpr[0]) * np.clip(u + rng.normal(0, 0.15, n), 0, 1)
    c3 = g3(gen_probs(1.0, len(ranks), tail), ranks)
    g = s3 * t * p1 * c3 - (1 - s3) * f * l12(q, ranks)
    pq = np.percentile(g, [10, 50, 90])
    return dict(mean=float(g.mean()), p10=float(pq[0]), p50=float(pq[1]), p90=float(pq[2]),
                p_ge_001=float((g >= 0.01).mean()), p_lt_0=float((g < 0).mean()),
                ev_go=float((g * (g >= 0.01)).mean()),
                p1_p10_50_90=[float(x) for x in np.percentile(p1, [10, 50, 90])])


def delta_lb(d3: float, d12: float, s3: float) -> float:
    return float(s3 * d3 + (1 - s3) * d12)


def mix12(d1: np.ndarray, d2: np.ndarray, w1: float = W1_DEFAULT) -> float:
    """Средний Δ по классам 1–2 с долей класса 1 w1 (симуляция смешивает классы в своих долях)."""
    m1 = float(np.mean(d1)) if len(d1) else 0.0
    m2 = float(np.mean(d2)) if len(d2) else 0.0
    if not len(d1):
        return m2
    if not len(d2):
        return m1
    return w1 * m1 + (1 - w1) * m2


# ------------------------------------------------------------------------------------------------ ROC и гейт
def _avg_ranks(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    r = np.empty(len(x), np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return r


def auc(score, y) -> float:
    """ROC AUC (Манн — Уитни, ничьи — средние ранги); y — 1 для положительного класса (класс 3)."""
    s = np.asarray(score, np.float64)
    y = np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _avg_ranks(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(score, y, w=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fpr, tpr, порог): гейт — score ≥ порог; точки по убыванию порога, первая — пустой гейт.
    w — веса строк (None — поровну): TPR — доля веса положительных под гейтом, FPR — доля веса отрицательных."""
    s = np.asarray(score, np.float64)
    y = np.asarray(y, bool)
    w = np.ones(len(s)) if w is None else np.asarray(w, np.float64)
    s = np.where(np.isfinite(s), s, -np.inf)
    o = np.argsort(-s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    n1, n0 = float((w * y).sum()), float((w * ~y).sum())
    n1, n0 = (n1 if n1 > 0 else 1.0), (n0 if n0 > 0 else 1.0)
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(w * y)[last]
    fp = np.cumsum(w * ~y)[last]
    return np.r_[0.0, fp / n0], np.r_[0.0, tp / n1], np.r_[np.inf, s[last]]


def tpr_at_fpr(score, y, target: float, w=None) -> dict:
    """Наибольший TPR при FPR ≤ target и порог (гейт — score ≥ порог); w — веса строк (см. roc_curve)."""
    fpr, tpr, thr = roc_curve(score, y, w)
    ok = fpr <= target + 1e-12
    i = int(np.flatnonzero(ok)[np.argmax(tpr[ok])])
    return dict(tpr=float(tpr[i]), fpr=float(fpr[i]), thr=float(thr[i]))


def gate_report(score, y, targets: Sequence[float] = FPR_TARGETS, w=None) -> dict:
    out = {"auc": auc(score, y), "n_pos": int(np.sum(y)), "n_neg": int(np.sum(~np.asarray(y, bool)))}
    for t in targets:
        out[f"fpr{t:.2f}"] = tpr_at_fpr(score, y, t, w)
    return out


def neg_weights(cls, pop=None, w1: float = W1_DEFAULT) -> np.ndarray:
    """Веса строк для FPR, взвешенного к смеси классов 1–2 скрытого теста: внутри популяции (pop: twin, control, …)
    класс 1 весит w1, класс 2 — 1 − w1 (если есть только один — он весит всё); популяции — поровну. Класс 3 —
    1 / n3 (TPR без весов). Сумма весов отрицательных — 1."""
    cls = np.asarray(cls)
    pop = np.zeros(len(cls), np.int64) if pop is None else np.asarray(pop, object)
    w = np.zeros(len(cls), np.float64)
    neg = cls != 3
    pops = [p for p in pd.unique(pop[neg])]
    for p in pops:
        m = neg & (pop == p)
        m1, m2 = m & (cls == 1), m & (cls == 2)
        n1, n2 = int(m1.sum()), int(m2.sum())
        a1 = (w1 if n2 else 1.0) if n1 else 0.0
        if n1:
            w[m1] = a1 / n1 / len(pops)
        if n2:
            w[m2] = (1.0 - a1) / n2 / len(pops)
    n3 = int((~neg).sum())
    if n3:
        w[~neg] = 1.0 / n3
    return w


def fit_logistic(X, y, l2: float = 1.0, iters: int = 50, w=None) -> dict:
    """Логистическая регрессия (Ньютон, L2 на весах без свободного члена), признаки стандартизуются;
    NaN — среднее признака."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    mu = np.nanmean(X, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Xf = np.where(np.isfinite(X), X, mu)
    sd = Xf.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = np.c_[np.ones(len(Xf)), (Xf - mu) / sd]
    sw = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
    beta = np.zeros(Z.shape[1])
    R = np.eye(Z.shape[1]) * l2
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        g = Z.T @ (sw * (p - y)) + R @ beta
        H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return dict(mu=mu, sd=sd, beta=beta)


def predict_logistic(m: dict, X) -> np.ndarray:
    X = np.asarray(X, np.float64)
    Xf = np.where(np.isfinite(X), X, m["mu"])
    return np.c_[np.ones(len(Xf)), (Xf - m["mu"]) / m["sd"]] @ m["beta"]


def stable_fold(keys, n: int, salt: str = "c3") -> np.ndarray:
    """Фолд структуры: blake2b(salt + ":" + ключ) % n (как casmi.e1.rank.cv_fold_of, без зависимости от casmi.e1)."""
    return np.array([int.from_bytes(hashlib.blake2b(f"{salt}:{k}".encode(), digest_size=8).digest(), "little") % n
                     for k in keys], np.int64)


def cv_logistic(X, y, fold, l2: float = 1.0) -> np.ndarray:
    """OOF-скоры логистической регрессии по фолдам структур."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    fold = np.asarray(fold)
    out = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        out[te] = predict_logistic(fit_logistic(X[tr], y[tr], l2), X[te])
    return out


# ------------------------------------------------------------------------------------------------ бутстреп
def bootstrap_delta(d3, d12_1, d12_2, s3: float, w1: float = W1_DEFAULT, n: int = 1000, seed: int = 0) -> dict:
    """ΔLB(s3) = s3·mean(Δ3) + (1 − s3)·mix12(Δ1, Δ2): бутстреп по структурам внутри каждого класса."""
    rng = np.random.default_rng(seed)
    d3, d1, d2 = (np.asarray(x, np.float64) for x in (d3, d12_1, d12_2))
    point = delta_lb(float(d3.mean()) if len(d3) else 0.0, mix12(d1, d2, w1), s3)
    loss12 = (1 - s3) * mix12(d1, d2, w1)
    bs, bl = np.empty(n), np.empty(n)
    for b in range(n):
        m3 = d3[rng.integers(0, len(d3), len(d3))].mean() if len(d3) else 0.0
        b1 = d1[rng.integers(0, len(d1), len(d1))] if len(d1) else d1
        b2 = d2[rng.integers(0, len(d2), len(d2))] if len(d2) else d2
        m12 = mix12(b1, b2, w1)
        bs[b] = delta_lb(m3, m12, s3)
        bl[b] = (1 - s3) * m12
    q = np.percentile(bs, [2.5, 5, 50, 95, 97.5])
    return dict(s3=s3, point=point, lo95=float(q[0]), lo90=float(q[1]), med=float(q[2]), hi90=float(q[3]),
                hi95=float(q[4]), loss12=float(loss12), loss12_lo95=float(np.percentile(bl, 2.5)))


def selection_optimism(D3: np.ndarray, D12: np.ndarray, w12: np.ndarray, s3: float, n: int = 500,
                       seed: int = 0) -> dict:
    """Поправка на выбор лучшей политики на тех же данных (проклятие победителя).

    D3 — (политика × запросы класса 3) Δ, D12 — (политика × запросы классов 1–2) Δ, w12 — веса строк классов 1–2
    (neg_weights); NaN — строка вне оценки политики. ΔLB(p) = s3 · mean(D3[p]) + (1 − s3) · Σ w · D12[p] / Σ w.
    Бутстреп по строкам (класс 3 и классы 1–2 отдельно): лучшая политика p* выбирается на бутстреп-выборке и
    оценивается на исходной; оптимизм = mean(ΔLB_boot(p*) − ΔLB_orig(p*)) — оценка завышения максимума."""
    D3, D12 = np.asarray(D3, np.float64), np.asarray(D12, np.float64)
    w12 = np.asarray(w12, np.float64)

    def dlb(i3, i12):
        m3 = np.nan_to_num(np.nanmean(D3[:, i3], 1)) if len(i3) else np.zeros(len(D3))
        b = D12[:, i12]
        ww = np.where(np.isfinite(b), w12[i12][None, :], 0.0)
        s = ww.sum(1)
        m12 = np.where(s > 0, (np.nan_to_num(b) * ww).sum(1) / np.where(s > 0, s, 1.0), 0.0)
        return s3 * m3 + (1 - s3) * m12

    import warnings

    rng = np.random.default_rng(seed)
    n3, n12 = D3.shape[1], D12.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        orig = dlb(np.arange(n3), np.arange(n12))
        opt, picks = np.empty(n), np.empty(n, np.int64)
        for b in range(n):
            bb = dlb(rng.integers(0, n3, n3) if n3 else np.zeros(0, np.int64),
                     rng.integers(0, n12, n12) if n12 else np.zeros(0, np.int64))
            p = int(np.nanargmax(bb))
            picks[b] = p
            opt[b] = bb[p] - orig[p]
    best = int(np.nanargmax(orig))
    return dict(best=best, best_point=float(orig[best]), optimism=float(opt.mean()),
                best_corrected=float(orig[best] - opt.mean()), share_pick_best=float((picks == best).mean()),
                orig=orig.tolist())


# ------------------------------------------------------------------------------------------------ поправка на домен
def fpq_bin(tan) -> np.ndarray:
    """Номер корзины качества FP: [0, .25) → 0, [.25, .5) → 1, [.5, .75) → 2, [.75, 1] → 3."""
    return np.clip(np.digitize(np.asarray(tan, np.float64), FPQ_EDGES[1:]), 0, len(FPQ_EDGES) - 1)


def domain_adjust(hit, tan_eval, tan_domain, min_n: int = 5) -> dict:
    """p1 с поправкой на домен: Σ_b P(hit | b) · P_domain(b); корзина с < min_n запросов — общий P(hit)."""
    hit = np.asarray(hit, np.float64)
    be = fpq_bin(tan_eval)
    bd = fpq_bin(tan_domain)
    p_all = float(hit.mean()) if len(hit) else 0.0
    nb = len(FPQ_EDGES)
    p_b = np.array([hit[be == b].mean() if (be == b).sum() >= min_n else p_all for b in range(nb)])
    share_d = np.bincount(bd, minlength=nb) / max(len(bd), 1)
    share_e = np.bincount(be, minlength=nb) / max(len(be), 1)
    return dict(p1_eval=p_all, p1_adj=float((p_b * share_d).sum()), p_hit_by_bin=p_b.tolist(),
                share_eval=share_e.tolist(), share_domain=share_d.tolist(), n_eval=int(len(hit)), n_domain=int(len(bd)))


# ------------------------------------------------------------------------------------------------ вердикт
def verdict(d: dict) -> dict:
    """Критерии GO (docs/class3-plan.md §7); d — числа из A3 для заранее заявленной основной политики:
      dlb_042, dlb_030 — ΔLB при s3 0.42 / 0.30 (Δ3 с поправкой на домен и дисконтом новизны);
      loss12, loss12_lo95 — (1 − s3)·Δ12 при s3 0.42, точечная и нижняя граница 95% бутстрепа (худшая популяция);
      lo90_042 — нижняя граница 90% ДИ ΔLB(0.42); dlb_pess — пессимистичный домен (сосед ≤ 0.7) с тем же дисконтом;
      hours_t4 — прогноз времени FRIGID на скрытом тесте (генерация + оценка сэмплов; гейт с признаками FRIGID — все
      молекулы); assets_ok — хэши ассетов сверены, модель длины — наша."""
    c = {
        "1_gain": d["dlb_042"] >= 0.010 and d["dlb_030"] >= 0.005,
        "2_risk12": d["loss12"] >= -0.002 and d["loss12_lo95"] >= -0.003,
        "3_ci": d["lo90_042"] > 0,
        "4_pessimistic": d["dlb_pess"] >= 0.005,
        "5_time": d["hours_t4"] <= 2.5,
        "6_assets": bool(d["assets_ok"]),
    }
    go = all(c.values())
    border = (not go) and 0.006 <= d["dlb_042"] < 0.010 and c["2_risk12"] and c["5_time"] and c["6_assets"]
    return dict(go=go, border=border, decision="GO" if go else ("BORDER: один прогон A2-2" if border else "NO-GO"),
                criteria=c, inputs=d)


def summarize_by(df: pd.DataFrame, col: str, fn: Callable[[pd.DataFrame], dict]) -> dict:
    out = {"all": fn(df)}
    for v, x in df.groupby(col):
        out[f"{col}={v}"] = fn(x)
    return out
