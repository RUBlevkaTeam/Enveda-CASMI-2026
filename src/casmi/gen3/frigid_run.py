"""Этап A2 трека A: сэмплы FRIGID-base для запросов этапа P (docs/class3-plan.md §3, §5).

FRIGID (Bohde et al., ICML 2026, arXiv 2604.16648; код https://github.com/coleygroup/FRIGID — Apache-2.0, веса Zenodo
19685145 — CC BY-NC 4.0, хост соревнования FRIGID разрешил) — диффузионная языковая модель SAFE, обусловленная формулой
и множеством активных битов Morgan r2 4096. Вызов — `dlm.sampler.Sampler.unified_conditioned_generation(formula,
fingerprint, num_samples, softmax_temp, randomness, target_lengths)` (как generate_with_formula_filter в
src/dlm/utils/benchmark_utils.py; параметры по умолчанию — configs/spec2mol_benchmark_msg.yaml: temp 1.0, randomness 10.0).
Отличия от бенчмарка авторов:
  - условие FP — не MIST, а логиты нашей FPNet H (casmi.gen3.cond: блок ecfp4 через fp_bits, правило --cond-rule);
  - длина последовательности — не NGBoost авторов (не выложен), а наша модель: гребневая регрессия длины токенов SAFE
    по счётчикам элементов формулы на выборке структур пула (LengthModel), сэмплы N(среднее, σ);
  - бюджет — фиксированные B сэмплов на вызов (у авторов — партии по 16 до 10 уникальных совпадений формулы, ≤ 100);
  - порядки сэмплов (rank_frigid): tan — формула совпала, затем Tanimoto к условию (фактический порядок авторов:
    их matched_smiles уникальны по IK14, частота всегда 1), freq — частота ключа среди B сэмплов, затем Tanimoto (наш),
    fz — f·z логитов H по всем отобранным битам (сопоставимо с кандидатами пула).
Варианты условия (--variants): ours — наш FP + наши формулы top-1/top-2 списка (бюджет поровну), ours_truef — наш FP +
истинная формула, oracle — истинный ecfp4 + истинная формула (потолок). Запуск — отдельным процессом (зависимости FRIGID
в своей папке site, PYTHONPATH), возобновление по progress_<tag>.json, стоп по времени (--hours), запись частями.
Оценка сэмплов (стандартизация, ключ метрики, формула, FP) идёт в пуле процессов (--score-workers, spawn) параллельно
следующему вызову GPU; время вызова sec = генерация + оценка (sec_gen, sec_score) — по нему K1 и прогноз часов.
Подвыборки (--n-per-set) вложены: первые n в перестановке с затравкой (seed, набор); двойники (twin) идут в порядке своих
чистых пар (pair_gid) и делятся по GPU по pair_gid — те же структуры, что у clean.
Продукты: frigid_<tag>_p<NNN>.parquet (строка — уникальный ключ сэмпла: gid, variant, formula_used, smiles, key_v14,
pool_key, count, formula_ok, tan_cond, fz, is_truth, in_window), frigid_calls_<tag>.parquet (строка на вызов: секунды,
валидность, совпадение формулы), frigid_<tag>.json (сводка recall@k по порядкам, вариантам и наборам, с/вызов).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
import zlib
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.gen3 import cond
from casmi.gen3 import evalc3 as ev

LEN_ELEMS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
VARIANTS = ("ours", "ours_truef", "oracle")
ORDERS = ("tan", "freq", "fz")
_SC: dict = {}                                   # процесс оценки сэмплов: fp_bits (initializer)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ модель длины
class LengthModel:
    """Длина токенов SAFE (с BOS/EOS, как tokenizer.encode) ~ гребневая регрессия по счётчикам элементов + тяжёлым."""

    def __init__(self, coef=None, sd: float = 3.0, lo: int = 8, hi: int = 250):
        self.coef = None if coef is None else np.asarray(coef, np.float64)
        self.sd, self.lo, self.hi = float(sd), int(lo), int(hi)

    @staticmethod
    def features(formula: str) -> np.ndarray:
        c = cond.formula_counts(formula)
        v = [c.get(e, 0) for e in LEN_ELEMS]
        heavy = sum(n for e, n in c.items() if e != "H")
        return np.array([1.0] + v + [heavy], np.float64)

    def fit(self, formulas, lengths, l2: float = 1.0) -> "LengthModel":
        X = np.stack([self.features(f) for f in formulas])
        y = np.asarray(lengths, np.float64)
        R = np.eye(X.shape[1]) * l2
        R[0, 0] = 0.0
        self.coef = np.linalg.solve(X.T @ X + R, X.T @ y)
        self.sd = float(max(np.std(y - X @ self.coef), 1.0))
        return self

    def mean(self, formula: str) -> float:
        return float(self.features(formula) @ self.coef)

    def sample(self, formula: str, n: int, rng: np.random.Generator) -> list[int]:
        m = self.mean(formula)
        return [int(np.clip(round(x), self.lo, self.hi)) for x in rng.normal(m, self.sd, n)]

    def to_json(self) -> dict:
        return dict(coef=self.coef.tolist(), sd=self.sd, lo=self.lo, hi=self.hi, elems=LEN_ELEMS)

    @classmethod
    def from_json(cls, d: dict) -> "LengthModel":
        return cls(d["coef"], d["sd"], d["lo"], d["hi"])


def fit_length_model(smiles: list, token_len, n_max: int = 20000, seed: int = 0) -> tuple[LengthModel, dict]:
    """Наша модель длины на выборке структур (пул train ∪ COCONUT): token_len(smiles) → число токенов SAFE или None."""
    from casmi.e1 import chem

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(smiles))[:n_max]
    F, L = [], []
    for i in idx:
        s = smiles[i]
        n = token_len(s)
        p = chem.mol_props(s)
        if n is None or p is None:
            continue
        F.append(p[0])
        L.append(n)
    m = LengthModel().fit(F, L)
    pred = np.array([m.mean(f) for f in F])
    info = dict(n=len(L), mae=float(np.mean(np.abs(pred - np.asarray(L)))), sd=m.sd, mean_len=float(np.mean(L)))
    return m, info


# ------------------------------------------------------------------------------------------------ адаптер FRIGID
class FrigidSampler:
    """Обёртка над dlm.sampler.Sampler репозитория FRIGID (src в sys.path, токенайзер — из HF-кэша, HF_HUB_OFFLINE)."""

    def __init__(self, ckpt: str, device: str = "cuda", fp16: bool = False, temp: float = 1.0, randomness: float = 10.0):
        import torch
        from dlm.sampler import Sampler

        self.torch = torch
        self.s = Sampler(ckpt)
        self.device = device
        self.fp16 = fp16 and device.startswith("cuda")
        self.temp, self.randomness = temp, randomness
        import safe as sf

        self._conv = sf.SAFEConverter(ignore_stereo=True)

    def token_len(self, smiles: str):
        try:
            s = self._conv.encoder(smiles, allow_empty=True)
            return None if s is None else len(self.s.model.tokenizer.encode(s))
        except Exception:  # noqa: BLE001
            return None

    def generate(self, formula: str | None, fp_dense: np.ndarray | None, n: int, lengths: list[int] | None) -> list:
        import contextlib

        torch = self.torch
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.fp16 else contextlib.nullcontext()
        with ctx:
            return self.s.unified_conditioned_generation(formula=formula, fingerprint=fp_dense, num_samples=n,
                                                         softmax_temp=self.temp, randomness=self.randomness,
                                                         target_lengths=lengths, min_add_len=2)


# ------------------------------------------------------------------------------------------------ оценка сэмплов
def score_samples(samples: list, target_formula, cond_bits: list, z: np.ndarray | None, fp_bits: np.ndarray | None,
                  truth_keys: set, window_keys: set) -> pd.DataFrame:
    """Уникальные ключи сэмплов: частота, совпадение формулы, Tanimoto к условию, f·z по логитам H, истинная, в окне.
    target_formula — формула или список формул запроса (ours: обе формулы списка — сэмпл формулы B из вызова с
    формулой A тоже годен). Ключ — key_v14 стандартизованного SMILES (стереохимия уже снята, поэтому chem.score_key
    дал бы тот же ключ: одна канонизация таутомера на уникальный сэмпл вместо двух); pool_key = key_v14."""
    from casmi.e1 import chem
    from casmi.e1.sim import key_v14

    forms = {cond.hill(f) for f in ([target_formula] if isinstance(target_formula, str) else target_formula) if f}
    agg: dict = {}
    for s in samples:
        if not s:
            continue
        std = chem.standardize_smiles(str(s))
        if std is None:
            continue
        k = key_v14(std)
        if k is None:
            continue
        if k in agg:
            agg[k]["count"] += 1
            continue
        p = chem.mol_props(std)
        fp = chem.raw_fingerprint(std)
        bits = np.flatnonzero(fp[:cond.ECFP4_BITS]).tolist() if fp is not None else []
        fz = float(fp[fp_bits].astype(np.float32) @ z) if (fp is not None and z is not None and fp_bits is not None) else np.nan
        agg[k] = dict(smiles=std, key_v14=k, pool_key=k, count=1,
                      formula_ok=bool(p is not None and cond.hill(p[0]) in forms),
                      tan_cond=cond.tanimoto_sets(bits, cond_bits), fz=fz, is_truth=k in truth_keys,
                      in_window=bool(k in window_keys))
    return pd.DataFrame(list(agg.values()))


def _init_scorer(fp_bits):
    _SC["fp_bits"] = fp_bits


def _score_job(samples, formula, bits, z, truth, window) -> tuple[pd.DataFrame, float]:
    """Оценка в процессе пула: (таблица сэмплов, секунды)."""
    t0 = time.time()
    df = score_samples(samples, formula, bits, z, _SC.get("fp_bits"), truth, window)
    return df, time.time() - t0


def merge_calls(S: pd.DataFrame) -> pd.DataFrame:
    """Сэмплы запроса по всем вызовам варианта (ours — две формулы): один ключ — одна строка, частоты складываются,
    formula_ok / is_truth / in_window — «хотя бы в одном вызове» (без этого drop_duplicates брал первый вызов)."""
    if not len(S):
        return S
    agg = dict(smiles=("smiles", "first"), pool_key=("pool_key", "first"), count=("count", "sum"),
               formula_ok=("formula_ok", "max"), tan_cond=("tan_cond", "max"), fz=("fz", "max"),
               is_truth=("is_truth", "max"), in_window=("in_window", "max"))
    keys = [c for c in ("gid", "variant", "key_v14") if c in S]
    extra = {c: (c, "first") for c in ("set",) if c in S}
    return S.groupby(keys, as_index=False, sort=False).agg(**agg, **extra)


def rank_frigid(df: pd.DataFrame, by: str = "tan") -> pd.DataFrame:
    """Порядок сэмплов (формула совпала — всегда первыми): tan — Tanimoto к условию, затем частота (как авторы);
    freq — частота, затем Tanimoto; fz — f·z логитов H."""
    if not len(df):
        return df
    if by == "fz":
        return df.sort_values(["formula_ok", "fz"], ascending=[False, False], kind="mergesort")
    if by == "freq":
        return df.sort_values(["formula_ok", "count", "tan_cond"], ascending=[False, False, False], kind="mergesort")
    assert by == "tan", by
    return df.sort_values(["formula_ok", "tan_cond", "count"], ascending=[False, False, False], kind="mergesort")


# ------------------------------------------------------------------------------------------------ задания
def _aslist(x) -> list:
    """Колонка-список parquet (list, ndarray, None, NaN) → list."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return list(x)


def conditions(q: dict, z4: np.ndarray | None, rule: dict, variants, budget: int) -> list[tuple]:
    """[(вариант, формула, биты условия, число сэмплов)] для одного запроса."""
    out = []
    ours = cond.cond_bits(z4, thr=rule["thr"], topn=rule["topn"]) if z4 is not None else None
    forms = [f for f in _aslist(q.get("a_formulas"))[:2] if f]
    tb = [int(b) for b in _aslist(q.get("true_ecfp4"))]
    for v in variants:
        if v == "ours" and ours is not None and forms:
            per = [budget // len(forms)] * len(forms)
            per[0] += budget - sum(per)
            out += [(v, f, ours.tolist(), n) for f, n in zip(forms, per)]
        elif v == "ours_truef" and ours is not None and q.get("formula"):
            out.append((v, q["formula"], ours.tolist(), budget))
        elif v == "oracle" and q.get("formula") and tb:
            out.append((v, q["formula"], tb[:cond.FRIGID_MAX_BITS], budget))
    return out


def load_inputs(prep_globs) -> tuple[pd.DataFrame, dict, dict]:
    files = sorted({h for g in prep_globs for h in glob.glob(g, recursive=True)})
    qs = [f for f in files if os.path.basename(f).startswith("c3_queries_")]
    assert qs, f"нет c3_queries_*.parquet в {prep_globs}"
    Q = pd.concat([pd.read_parquet(f) for f in qs], ignore_index=True)
    Z = {}
    for f in files:
        if os.path.basename(f).startswith("c3_z_"):
            with np.load(f) as d:     # d["z"] распаковывает весь массив при каждом обращении: читать один раз
                z, gids = d["z"], d["gid"]   # (в цикле — копия на запрос, ~1300 × 26 МБ → SIGKILL в A2-0 v1)
            Z.update({int(g): z[i] for i, g in enumerate(gids)})
    win = defaultdict(set)
    for f in files:
        if os.path.basename(f).startswith("c3_window_"):
            w = pd.read_parquet(f)
            for g, k in zip(w["gid"], w["key"]):
                win[int(g)].add(str(k))
    return Q, Z, win


def _perm(n: int, seed: int, name: str) -> np.ndarray:
    return np.random.default_rng([seed, zlib.crc32(name.encode())]).permutation(n)


def part_mask(Q: pd.DataFrame, k: int, n: int) -> np.ndarray:
    """Запросы процесса k из n: gid % n == k; двойник — по gid своей чистой пары (одна структура — одна GPU)."""
    key = Q["gid"].to_numpy(np.int64)
    if "pair_gid" in Q:
        pg = pd.to_numeric(Q["pair_gid"], errors="coerce").to_numpy(np.float64)
        key = np.where(np.isfinite(pg) & (pg >= 0), pg, key).astype(np.int64)
    return key % n == k


def select_queries(Q: pd.DataFrame, sets, n_per_set: int, seed: int) -> pd.DataFrame:
    """Первые n_per_set запросов каждого набора в перестановке с затравкой (seed, набор): подвыборки вложены при росте
    n_per_set (K4 на первых 50 → полный проход с --resume). Двойники — в порядке перестановки их чистых пар."""
    clean = Q[Q["set"] == "clean"]
    crank = {int(g): i for i, g in enumerate(clean["gid"].to_numpy()[_perm(len(clean), seed, "clean")])}
    parts = []
    for s in sets:
        x = Q[Q["set"] == s]
        if s == "twin" and "pair_gid" in x:
            r = [crank.get(int(g), len(crank) + i) if pd.notna(g) else len(crank) + i
                 for i, g in enumerate(x["pair_gid"])]
            order = np.argsort(np.asarray(r), kind="stable")
        else:
            order = _perm(len(x), seed, s)
        if n_per_set:
            order = order[:n_per_set]
        parts.append(x.iloc[np.sort(order)])
    return pd.concat(parts).sort_values("gid").reset_index(drop=True) if parts else Q.iloc[:0]


def run(args, sampler=None) -> dict:
    T0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    Q, Z, WIN = load_inputs(args.prep)
    k, n = (int(x) for x in args.part.split("/"))
    Q = Q[part_mask(Q, k, n)]
    Q = select_queries(Q, args.sets, args.n_per_set, args.seed)
    variants = [v for v in args.variants]
    assert all(v in VARIANTS for v in variants), variants
    rule = cond.parse_rule(args.cond_rule)
    fp_bits = np.load(args.fp_bits) if args.fp_bits else None
    prog_path = out / f"progress_{tag}.json"
    prog = json.loads(prog_path.read_text()) if (args.resume and prog_path.exists()) else {"done": [], "part": 0}
    done = {tuple(x) for x in prog["done"]}
    pool = None
    if args.score_workers > 0:                   # до загрузки FRIGID (spawn: дети без CUDA и без весов)
        import concurrent.futures as cf
        import multiprocessing as mp

        pool = cf.ProcessPoolExecutor(args.score_workers, mp_context=mp.get_context("spawn"),
                                      initializer=_init_scorer, initargs=(fp_bits,))
    else:
        _init_scorer(fp_bits)
    if sampler is None:
        sampler = FrigidSampler(args.ckpt, args.device, args.fp16, args.temp, args.randomness)
    lm_path = out / "length_model.json"
    if lm_path.exists():
        d = json.loads(lm_path.read_text())
        lm = LengthModel.from_json(d["model"])
        lm_info = dict(d.get("info") or {}, loaded=str(lm_path))
    else:
        pool_smiles = pd.read_parquet(args.pool_meta, columns=["smiles"])["smiles"].astype(str).tolist() \
            if args.pool_meta else Q["smiles"].astype(str).tolist()
        lm, lm_info = fit_length_model(pool_smiles, sampler.token_len, args.len_fit_n, args.seed)
        lm_path.write_text(json.dumps(dict(model=lm.to_json(), info=lm_info), indent=1))
    log(f"запросов {len(Q)} ({Q['set'].value_counts().to_dict()}), вариантов {variants}, правило {args.cond_rule}, "
        f"модель длины {lm_info}, уже сделано {len(done)}, процессов оценки {args.score_workers}")
    rows, calls, part = [], [], int(prog["part"])
    budget_s = args.hours * 3600 if args.hours > 0 else float("inf")
    stopped = False
    pending: deque = deque()
    max_pending = max(1, 2 * args.score_workers)

    def flush():
        nonlocal rows, calls, part
        if rows:
            pd.concat(rows, ignore_index=True).to_parquet(out / f"frigid_{tag}_p{part:03d}.parquet", index=False)
            part += 1
            rows = []
        if calls:
            cp = out / f"frigid_calls_{tag}.parquet"
            old = pd.read_parquet(cp) if cp.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame(calls)], ignore_index=True).to_parquet(cp, index=False)
            calls = []
        prog_path.write_text(json.dumps({"done": sorted(done), "part": part}))

    def finish(meta, df, sec_score, err_score=""):
        if len(df):
            df.insert(0, "gid", meta["gid"])
            df.insert(1, "variant", meta["variant"])
            df.insert(2, "formula_used", meta["formula_used"])
            df["set"] = meta["set"]
            rows.append(df)
        rec = dict(meta, sec_score=sec_score, sec=meta["sec_gen"] + sec_score, n_unique=len(df),
                   n_formula_ok=int(df["formula_ok"].sum()) if len(df) else 0,
                   hit=bool(df["is_truth"].any()) if len(df) else False,
                   err=meta["err"] or err_score)
        calls.append(rec)
        done.add((meta["gid"], meta["variant"], meta["formula_used"]))

    def collect(block: bool, keep: int | None = None):
        """Готовые результаты оценки по порядку; block — дождаться всех; keep — ждать, пока в очереди > keep."""
        while pending and (block or pending[0][1].done() or (keep is not None and len(pending) > keep)):
            meta, fut = pending.popleft()
            try:
                df, sec_score = fut.result()
                finish(meta, df, sec_score)
            except Exception as e:  # noqa: BLE001 — ошибка оценки записывается в вызов
                finish(meta, pd.DataFrame(), 0.0, f"score {type(e).__name__}: {e}")

    n_q = 0
    for q in Q.to_dict("records"):
        if time.time() - T0 > budget_s:
            stopped = True
            break
        gid = int(q["gid"])
        z = Z.get(gid)
        z = None if z is None else np.asarray(z, np.float32)
        z4 = cond.ecfp4_logits(z, fp_bits) if (z is not None and fp_bits is not None) else None
        truth = {q["v14"], q["key"]}
        conds = conditions(q, z4, rule, variants, args.budget)
        forms_of = {v: [c[1] for c in conds if c[0] == v] for v in variants}
        for v, formula, bits, n in conds:
            if (gid, v, formula) in done:
                continue
            seed = (args.seed * 1_000_003 + gid * 7 + VARIANTS.index(v)) % (2 ** 31)
            random.seed(seed)
            np.random.seed(seed)
            try:
                import torch
                torch.manual_seed(seed)
            except ImportError:
                pass
            lengths = lm.sample(formula, n, np.random.default_rng(seed))
            t0 = time.time()
            err = ""
            try:
                samples = sampler.generate(formula, cond.dense(bits), n, lengths)
            except Exception as e:  # noqa: BLE001 — вызов с ошибкой записывается, запрос не теряется целиком
                samples, err = [], f"{type(e).__name__}: {e}"
            meta = dict(gid=gid, set=q["set"], variant=v, formula_used=formula, formula_true=q.get("formula"), n=n,
                        n_bits=len(bits), sec_gen=time.time() - t0, n_samples=len(samples), err=err)
            job = (list(samples), forms_of[v], bits, z, truth, WIN.get(gid, set()))
            if pool is None:
                df, sec_score = _score_job(*job)
                finish(meta, df, sec_score)
            else:
                pending.append((meta, pool.submit(_score_job, *job)))
                collect(False, keep=max_pending)
        n_q += 1
        if n_q % args.flush_every == 0:
            collect(False)
            flush()
            log(f"{n_q}/{len(Q)} запросов, {time.time() - T0:.0f} с")
    collect(True)
    if pool is not None:
        pool.shutdown()
    flush()
    summary = summarize(out, tag)
    summary.update(stopped_by_budget=stopped, wall_seconds=round(time.time() - T0, 1), length_model=lm_info,
                   cond_rule=args.cond_rule, variants=variants, budget=args.budget, fp16=args.fp16,
                   score_workers=args.score_workers)
    (out / f"frigid_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    return summary


def truth_ranks(S: pd.DataFrame, by: str) -> pd.DataFrame:
    """Ранг истинной среди уникальных сэмплов (gid, variant; вызовы объединены) в порядке by (0 — нет)."""
    ranks = []
    for (gid, v), x in merge_calls(S).groupby(["gid", "variant"]):
        x = rank_frigid(x, by)
        ranks.append(dict(gid=gid, variant=v, rank=ev.first_rank(x["key_v14"].tolist(),
                                                                  set(x.loc[x["is_truth"], "key_v14"]))))
    return pd.DataFrame(ranks, columns=["gid", "variant", "rank"])


def top1_keys(S: pd.DataFrame, by: str = "tan") -> dict:
    """{gid: ключ 1-го сэмпла} (вызовы объединены) — сверка fp16/fp32 в A2-0."""
    out = {}
    for (gid, _), x in merge_calls(S).groupby(["gid", "variant"]):
        x = rank_frigid(x, by)
        if len(x):
            out[int(gid)] = x["key_v14"].iloc[0]
    return out


def top1_rate(S: pd.DataFrame, C: pd.DataFrame, variant: str, sets=("clean",), orders=ORDERS) -> dict:
    """Доля запросов (с завершёнными вызовами варианта) с истинной на 1-м месте в каждом порядке — для K2/K4 кернелов."""
    c = C[(C["variant"] == variant) & C["set"].isin(sets)] if len(C) else C
    gids = sorted(set(c["gid"].astype(int))) if len(c) else []
    out = {"n": len(gids)}
    s = S[S["variant"] == variant] if len(S) else S
    for by in orders:
        R = truth_ranks(s, by).set_index("gid")["rank"] if len(s) else pd.Series(dtype=float)
        out[by] = float(np.mean([R.get(g, 0) == 1 for g in gids])) if gids else 0.0
    return out


def summarize(out: Path, tag: str) -> dict:
    parts = sorted(out.glob(f"frigid_{tag}_p*.parquet"))
    cp = out / f"frigid_calls_{tag}.parquet"
    C = pd.read_parquet(cp) if cp.exists() else pd.DataFrame()
    if not parts or not len(C):
        return dict(n_calls=int(len(C)))
    S = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    sec = {c: dict(mean=float(C[c].mean()), p90=float(C[c].quantile(0.9))) for c in ("sec", "sec_gen", "sec_score")
           if c in C}
    # с/запрос — сумма вызовов запроса (ours — два вызова по B/2): по ней прогноз часов на скрытом тесте
    per_q = C.groupby(["gid", "variant"])["sec"].sum().groupby("variant").mean().to_dict()
    res = dict(n_calls=int(len(C)), sec_per_call=sec.get("sec"), sec_parts=sec, sec_per_query=per_q,
               errors=dict(Counter(C.loc[C["err"] != "", "err"].str.split(":").str[0])),
               valid_unique_per_call=float(C["n_unique"].mean()), formula_ok_per_call=float(C["n_formula_ok"].mean()))
    groups = C[["gid", "set", "variant"]].drop_duplicates()
    for by in ORDERS:
        R = groups.merge(truth_ranks(S, by), on=["gid", "variant"], how="left").fillna({"rank": 0})
        for (s, v), x in R.groupby(["set", "variant"]):
            res[f"recall_{by}_{s}_{v}"] = ev.recall_at(x["rank"].to_numpy())
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", nargs="+", required=True, help="glob выходов этапа P (c3_queries_*, c3_z_*, c3_window_*)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="g0")
    ap.add_argument("--ckpt", default=None, help="frigid_base.ckpt (ассеты F0)")
    ap.add_argument("--fp-bits", default=None, help="fp_bits.npy пула (отображение логитов H на ecfp4)")
    ap.add_argument("--pool-meta", default=None, help="pool_meta.parquet (SMILES для модели длины)")
    ap.add_argument("--len-fit-n", type=int, default=20000)
    ap.add_argument("--sets", nargs="+", default=["clean", "twin", "control"])
    ap.add_argument("--n-per-set", type=int, default=0, help="запросов на набор (0 — все)")
    ap.add_argument("--part", default="0/1", help="K/N: только запросы с gid % N == K (двойник — по pair_gid; процесс на GPU)")
    ap.add_argument("--variants", nargs="+", default=["ours", "ours_truef", "oracle"])
    ap.add_argument("--cond-rule", default="thr=-1", help="правило условия: thr=<логит> | top=<N>")
    ap.add_argument("--budget", type=int, default=128, help="сэмплов на вариант запроса")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--randomness", type=float, default=10.0)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flush-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--score-workers", type=int, default=1,
                    help="процессов оценки сэмплов параллельно GPU (0 — в основном процессе, последовательно)")
    return ap


def main(argv=None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
