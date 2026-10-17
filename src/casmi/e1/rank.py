"""Ранкер E1-lite (WP7): LightGBM lambdarank на 94 признаках Engine.run по строкам симуляции casmi.e1.sim.

Подкоманды (`python -m casmi.e1.rank …` или scripts/train_e1_ranker.py):
  train — части rows_s*_p*.parquet и groups_s*.parquet (выходы кернелов-шардов casmi-e1sim-s<k>) → CV по структурам
          (фолд blake2b("cv:" + ключ) % --folds; группы одной структуры — в одном фолде) → OOF MRR@25 и recall@60 по
          классам и режимам запроса так, как список BASE строит яч. 20 E006 (порядок по скору, дубли ключа схлопываются,
          первые 60 уникальных) + однопризнаковые ориентиры (fz, lib_max, ap) → финальная модель на всех группах с
          положительным, сиды --seeds × --rounds → pickle. Гиперпараметры поверх DEFAULT_PARAMS: --num-leaves,
          --min-data-in-leaf, --learning-rate, --max-depth (и --params JSON; один ключ с разными значениями — ошибка);
          без них параметры и pickle — прежние;
  sweep — перебор гиперпараметров (кернел casmi-e1rank-sweep: prepare_kaggle_e1sim.py --ranker-sweep). Сетка
          num_leaves × min_data_in_leaf × (темп: сетка раундов), ≤ --max-configs; по умолчанию {31, 63, 127} × {50, 200}
          × {0.05: 500/1000/1500, 0.03: 1000/2000 (+3000 — у лучшего по фазе 1 (num_leaves, min_data_in_leaf),
          --extend-top)} = 12 конфигов, по оценке ≤ 9 ч вместе с худшим финалом. CV — фолды train (blake2b("cv:" + ключ)
          % --folds), один сид --cv-seed, как CV ранкера casmi-e1rank; раунды — контрольные точки одного обучения фолда
          (сумма predict(start_iteration, num_iteration) по отрезкам деревьев, ещё точки через --curve-step — только в
          отчёт). На точку: MRR@25 и recall@60 всего, по классам, по режимам и на выборке выбора (классы --select-cls,
          режимы --select-mode; по умолчанию классы 1+2 в режиме np — ближе к тесту). Выбор: лучший по выборке выбора;
          точки с отставанием ≤ --tie-tol (0.0005; --tie-se — ≤ max(tie-tol, парная SE), правило одной SE) — ничья, из
          них — самая простая (меньше num_leaves × раунды, затем больше min_data_in_leaf); если лучшая выше ориентира
          (--ref-oof: OOF текущего ранкера на тех же фолдах), ничьи ниже ориентира не берутся. CV выбранной точки смещён
          вверх выбором (отчёт, pickle и лог это помечают); оценка без смещения — heldout: для каждого фолда выбор тем же
          правилом по группам вне него, MRR выбранной точки — на нём (и разность с ориентиром так же). В отчёте ещё лучшая
          точка (best) с командой train для её переобучения. Финал — выбранный конфиг на --seeds (все группы с
          положительным) → pickle формата train (kind 'e1lite', features, boosters, …) + поле sweep; отчёт перебора
          (--report JSON + CSV) пишется после каждого конфига. Порядок: сначала конфиги самого быстрого темпа, потом
          остальные — по скору выбора своего (num_leaves, min_data_in_leaf) в первой фазе. Бюджет --budget-hours от
          --started: конфиг не начинается, если оценка его CV + резерв финала (худший из уже пройденных и его) не
          укладывается; обучение фолда обрывается после --hard-hours минус резерв (конфиг — aborted); сиды финала, не
          успевающие к --hard-hours, отбрасываются (не меньше одного бустера). Оценка времени — RATE_S_PER_ROUND_MROW,
          после первых фолдов — по замеру фолда целиком (Dataset + обучение + предсказание, как в логе casmi-e1rank);
  check — pickle читается так, как в яч. 18 E006 (RK['features'], lgb.Booster(model_str=…), rank_score).
train на нескольких батчах симуляции (train_multi, кернел casmi-e1rank3: prepare_kaggle_e1sim.py --ranker-only
--shard-prefixes casmi-e1sim casmi-e1sim2 --shards 6 6) — любой из флагов --batches / --params-from-sweep / --ref-oof /
--hard-hours; без них train прежний (тот же отчёт и pickle). --batches ИМЯ…: файл строк / групп — в батч, компонент пути
которого ИМЯ или ИМЯ-s<k> (папка выхода шарда); gid шарда (shard·10⁶ + номер запроса) в разных батчах совпадают, поэтому
gid батча b += b·10⁹ (у батча 0 — прежние: OOF прежних кернелов сопоставимы). Фолд CV — по ключу структуры, так что одна
структура из разных батчей всегда в одном фолде. --params-from-sweep — выбранная точка e1rank_sweep.json (гиперпараметры и
раунды; нет файла или выбора — DEFAULT_PARAMS и --rounds). Отчёт — ещё по классам с равным весом (cls_bal: смесь классов у
батчей разная), sel (классы 1+2, режим np — как выборка выбора sweep) и по батчам; --ref-oof ИМЯ=ПУТЬ — разность MRR с
OOF-ориентиром на общих группах батча 0 (парная SE). Срок --hard-hours: CV обрывается, если не оставляет времени на сид
финала, сиды финала, не успевающие к сроку, отбрасываются. Бустеры — fit_booster по сиду (ровно RankerBag.fit_one).
Pickle — формат ranker_v4b.pkl (casmi.e1.ranker.RankerBag.save): {features, params, rounds, boosters:
[model_to_string()]} + наши поля: kind='e1lite', lightgbm (версия, которой обучено — строки модели должна читать
LightGBM образа ноутбука; обучать в том же образе, кернел prepare_kaggle_e1sim.py --ranker), seeds, cv, data.
Параметры — DEFAULT_PARAMS RankerBag (lambdarank, lr 0.03, 63 листа, min_data_in_leaf 40, truncation 30), потоков —
по числу ядер. Группы без положительного (истинной нет среди кандидатов) в обучение не идут (градиента у них нет), в
оценке дают 0.

Ноутбук E006, путь E1-lite (минимальная правка; RK и rank_score яч. 18 не меняются — pickle того же формата):
  яч. 7  — код движка из нашего датасета (E1CODE = родитель папки casmi с e1/engine.py) вместо V4CODE, без проверки sha
           MANIFEST и без MAN (V3CODE/V3MOD — только если остаётся pc_runner);
  яч. 17 — sys.path.insert(0, E1CODE); from casmi.e1.build import build_spec_cache; без fe_v4 в sys.path;
  яч. 18 — from casmi.e1.speclib import Library; from casmi.e1.pool import Pool;
           from casmi.e1.engine import Engine, EngineCfg, FEATURES; from casmi.e1 import fpnet, chem;
           bank = fpnet.ModelBank([<ровно один **/S0/fpnet_S0.pt, assert>]);
           E = Engine(L, P, tfp, EngineCfg(generate=True), bank);
           без V1FE и self_test; RK = pickle.load(<ровно один **/ranker_e1lite.pkl>), assert RK['kind'] == 'e1lite';
  яч. 20 — C, X, info = E.run(spectra, target); score = rank_score(X, list(FEATURES));
  яч. 22 — del V, E, bank → del E, bank (иначе NameError внутри try ICE: молча теряется ICE и GLACIER);
  яч. 24 — run_manifest(families=[]) вместо MAN['families'].
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.e1.engine import COL, FEATURES

META = ["gid", "label", "pid", "ckey"]
BASELINES = ("fz", "lib_max", "ap")
# гиперпараметры поверх DEFAULT_PARAMS (флаг CLI = ключ LightGBM): тип значения
OVERRIDE_KEYS = {"num_leaves": int, "min_data_in_leaf": int, "learning_rate": float, "max_depth": int}
SWEPT = ("num_leaves", "min_data_in_leaf", "learning_rate")       # их перебирает sweep: в его --params нельзя

# sweep: сетка по умолчанию 3 × 2 × 2 = 12 конфигов (у темпа 0.03 — вдвое больше раундов: 1000, 2000 и 3000 — последняя
# точка только у лучшего по фазе 1 (num_leaves, min_data_in_leaf), «+3000»: так вся сетка по оценке укладывается в 9 ч)
SWEEP_LEAVES = (31, 63, 127)
SWEEP_MIN_DATA = (50, 200)
SWEEP_LR_ROUNDS = ("0.05:500,1000,1500", "0.03:1000,2000+3000")
SWEEP_EXTEND_TOP = 1                 # «+раунды» темпа фазы 2 — у стольких лучших по фазе 1 (num_leaves, min_data_in_leaf)
SWEEP_MAX_CONFIGS = 12
SWEEP_TIE_TOL = 0.0005               # ничья при выборе: отставание от лучшей точки ≤ этого (≈ четверть парной SE)
# Оценка времени (Kaggle CPU, 4 ядра, LightGBM 4.6.0): в кернеле casmi-e1rank фолд — 1.15 млн строк × 500 раундов при
# 63 листьях за 130 с (с построением Dataset и предсказанием) → 0.226 с на раунд и млн строк обучения; финал 1.53 млн
# строк — 0.31 с/раунд (линейная оценка 0.35 — с запасом). Листья — множитель 0.75 + 0.25·nl/63 (локальный замер,
# 1.16 млн строк, 4 потока: 31 → 0.87×, 127 → 1.18×; min_data_in_leaf 50 / 200 — без разницы).
RATE_S_PER_ROUND_MROW = 0.226
EVAL_S, FOLD_OVERHEAD_S, FINAL_OVERHEAD_S = 8.0, 10.0, 120.0     # оценка OOF в точке; Dataset фолда; финал без раундов


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cv_fold_of(keys, n: int) -> np.ndarray:
    """Фолд CV структуры: blake2b("cv:" + ключ) % n — независим от фолдов H (crc32(ключ) % 4) и шардов симуляции."""
    from casmi.e1.sim import stable_hash

    return np.array([stable_hash(f"cv:{k}") % n for k in keys], np.int64)


def expand(patterns) -> list[str]:
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        out += hits if hits else ([p] if os.path.exists(p) else [])
    return sorted(set(out))


def load(rows_paths, groups_paths):
    """→ (X float32 (n, 94), y int8, gid int64, ckey object, G — строка на группу, отсортировано по gid)."""
    assert rows_paths and groups_paths, "нет частей строк или групп"
    parts = [pd.read_parquet(p) for p in rows_paths]
    df = pd.concat(parts, ignore_index=True)
    del parts
    miss = [f for f in FEATURES if f not in df.columns]
    assert not miss, f"в строках нет признаков {miss}"
    o = np.argsort(df["gid"].to_numpy(), kind="stable")
    X = df[list(FEATURES)].to_numpy(np.float32)[o]
    y = df["label"].to_numpy(np.int8)[o]
    gid = df["gid"].to_numpy(np.int64)[o]
    ckey = df["ckey"].astype(str).to_numpy(object)[o]
    del df
    G = pd.concat([pd.read_parquet(p) for p in groups_paths], ignore_index=True)
    G = G[G["done"].astype(bool)].drop_duplicates("gid").sort_values("gid").reset_index(drop=True)
    have = np.unique(gid)
    assert set(have) <= set(G["gid"]), "строки без записи группы"
    G = G[G["gid"].isin(have)].reset_index(drop=True)
    return X, y, gid, ckey, G


def group_metrics(score, y, gid, ckey, k: int = 25, topn: int = 60) -> pd.DataFrame:
    """По группам: rr (MRR@k) и rec (истинная в первых topn) списка яч. 20 E006: порядок по скору (устойчивый),
    повтор ключа пропускается."""
    df = pd.DataFrame({"g": gid, "s": np.asarray(score, np.float64), "y": y, "k": ckey, "i": np.arange(len(gid))})
    df = df.sort_values(["g", "s", "i"], ascending=[True, False, True], kind="mergesort")
    df = df.drop_duplicates(["g", "k"], keep="first")
    df["r"] = df.groupby("g").cumcount() + 1
    first = df[df["y"] > 0].groupby("g")["r"].min()
    out = pd.DataFrame({"gid": np.unique(gid)}).set_index("gid")
    out["rank"] = first.reindex(out.index)
    out["rr"] = np.where(out["rank"] <= k, 1.0 / out["rank"], 0.0)
    out["rec"] = (out["rank"] <= topn).astype(float)
    return out.fillna({"rr": 0.0, "rec": 0.0})


def summarize(M: pd.DataFrame, G: pd.DataFrame) -> dict:
    m = G.set_index("gid")[["cls", "mode", "n_pos"]].join(M[["rr", "rec"]])
    out = {"all": dict(n=int(len(m)), mrr=float(m["rr"].mean()), rec60=float(m["rec"].mean()),
                       truth_in=float((m["n_pos"] > 0).mean()))}
    for col in ("cls", "mode"):
        for v, x in m.groupby(col):
            out[f"{col}={v}"] = dict(n=int(len(x)), mrr=float(x["rr"].mean()), rec60=float(x["rec"].mean()),
                                     truth_in=float((x["n_pos"] > 0).mean()))
    return out


def row_weights(G: pd.DataFrame, gid: np.ndarray, spec: str | None):
    if not spec:
        return None
    w = {int(a): float(b) for a, b in (x.split(":") for x in spec.split(","))}
    gw = G.set_index("gid")["cls"].map(lambda c: w.get(int(c), 1.0))
    return gw.reindex(gid).to_numpy(np.float64)


def make_params(threads: int = 0, params_json: str | None = None, **overrides) -> dict:
    """DEFAULT_PARAMS RankerBag → num_threads (0 — по числу ядер) → --params (JSON) → явные гиперпараметры OVERRIDE_KEYS
    (None — не задан). Ключ и в JSON, и явно, с разными значениями — ValueError. Без JSON и явных — ровно прежние
    параметры (DEFAULT_PARAMS + num_threads)."""
    from casmi.e1.ranker import DEFAULT_PARAMS

    p = dict(DEFAULT_PARAMS)
    p["num_threads"] = threads or (os.cpu_count() or 1)
    js = json.loads(params_json) if params_json else {}
    p.update(js)
    for k, v in overrides.items():
        if k not in OVERRIDE_KEYS:
            raise ValueError(f"неизвестный гиперпараметр {k!r} (допустимы {sorted(OVERRIDE_KEYS)})")
        if v is None:
            continue
        v = OVERRIDE_KEYS[k](v)
        if k in js and js[k] != v:
            raise ValueError(f"{k}: в --params {js[k]!r}, явно {v!r}")
        p[k] = v
    return p


def params_for(args) -> dict:
    return make_params(args.threads, args.params, **{k: getattr(args, k, None) for k in OVERRIDE_KEYS})


def train(args) -> dict:
    import lightgbm as lgb

    from casmi.e1.ranker import RankerBag

    T0 = time.time()
    X, y, gid, ckey, G = load(expand(args.rows), expand(args.groups))
    pos = pd.Series(y).groupby(gid).sum()
    has_pos = pos.reindex(gid).to_numpy() > 0
    log(f"строк {len(y):,}, групп {len(G):,} (с истинной {int((pos > 0).sum()):,}), классы "
        f"{G['cls'].value_counts().to_dict()}, режимы {G['mode'].value_counts().to_dict()}")
    params = params_for(args)
    w = row_weights(G, gid, args.cls_weight)
    report = dict(n_rows=int(len(y)), n_groups=int(len(G)), n_groups_pos=int((pos > 0).sum()), params=params,
                  rounds=args.rounds, seeds=list(args.seeds), cv_seeds=list(args.cv_seeds), folds=args.folds,
                  cls_weight=args.cls_weight, lightgbm=lgb.__version__)
    report["baselines"] = {b: summarize(group_metrics(X[:, COL[b]], y, gid, ckey), G) for b in BASELINES}
    if args.folds > 1:
        gfold = pd.Series(cv_fold_of(G["key"].astype(str), args.folds), index=G["gid"].to_numpy())
        rfold = gfold.reindex(gid).to_numpy()
        oof = np.zeros(len(y))
        for f in range(args.folds):
            tr = (rfold != f) & has_pos
            te = rfold == f
            rb = RankerBag(FEATURES, params, args.cv_rounds or args.rounds)
            rb.fit(X[tr], y[tr], gid[tr], None if w is None else w[tr], seeds=tuple(args.cv_seeds))
            oof[te] = rb.predict(X[te])
            log(f"CV фолд {f}: обучение {int(tr.sum()):,} строк, оценка {int(te.sum()):,}")
        M = group_metrics(oof, y, gid, ckey)
        report["cv"] = summarize(M, G)
        if args.oof:
            pd.DataFrame({"gid": gid, "ckey": ckey, "label": y, "oof": oof}).to_parquet(args.oof, index=False)
        log("CV:", json.dumps(report["cv"]["all"]), "| fz:", json.dumps(report["baselines"]["fz"]["all"]))
    rb = RankerBag(FEATURES, params, args.rounds)
    rb.fit(X[has_pos], y[has_pos], gid[has_pos], None if w is None else w[has_pos], seeds=tuple(args.seeds))
    report["gain_top"] = gain_top(rb.boosters)
    report["seconds"] = round(time.time() - T0, 1)
    out = Path(args.out)
    write_ranker(out, params, args.rounds, rb.boosters, args.seeds, report.get("cv"), report["n_rows"],
                 report["n_groups"], expand(args.rows))
    Path(str(out) + ".json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    log(f"ранкер: {out} ({len(rb.boosters)} бустеров × {args.rounds} раундов), {report['seconds']} с")
    return report


def gain_top(boosters, k: int = 25) -> dict:
    imp = np.mean([b.feature_importance("gain") for b in boosters], 0)
    return {FEATURES[i]: float(imp[i]) for i in np.argsort(-imp)[:k]}


def write_ranker(out, params: dict, rounds: int, boosters, seeds, cv, n_rows: int, n_groups: int, rows_paths,
                 extra: dict | None = None) -> dict:
    """Pickle ранкера E1-lite (формат ranker_v4b.pkl + наши поля; его читает --e1-own E006). extra — доп. поля в конце."""
    import lightgbm as lgb

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = dict(features=list(FEATURES), params=params, rounds=rounds,
             boosters=[b.model_to_string() for b in boosters], kind="e1lite", lightgbm=lgb.__version__,
             seeds=list(seeds), cv=cv,
             data=dict(n_rows=n_rows, n_groups=n_groups, rows=list(rows_paths)[:3], n_parts=len(rows_paths)))
    d.update(extra or {})
    with open(out, "wb") as f:
        pickle.dump(d, f, protocol=4)
    return d


def notebook_rank_score(RK: dict, X: np.ndarray, names) -> np.ndarray:
    """Как rank_score яч. 18 E006: столбцы по именам признаков ранкера, среднее предсказаний бустеров."""
    import lightgbm as lgb

    feats = list(RK["features"])
    boosters = [lgb.Booster(model_str=s) for s in RK["boosters"]]
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in feats if f not in pos]
    assert not miss, f"ranker features not produced (would be zero-filled): {miss}"
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in feats]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in boosters], axis=0)


def check(args) -> dict:
    with open(args.ranker, "rb") as f:
        RK = pickle.load(f)
    assert list(RK["features"]) == list(FEATURES), "признаки ранкера ≠ engine.FEATURES"
    s = notebook_rank_score(RK, np.zeros((3, len(FEATURES)), np.float32), list(FEATURES))
    assert s.shape == (3,) and np.isfinite(s).all()
    info = dict(n_boosters=len(RK["boosters"]), rounds=RK.get("rounds"), lightgbm=RK.get("lightgbm"), kind=RK.get("kind"))
    log("check:", json.dumps(info))
    return info


# ------------------------------------------------------------------------------------------------------------ sweep
@dataclass(frozen=True)
class Config:
    """Конфиг перебора: гиперпараметры дерева, темп, сетка раундов (по возрастанию) и extra — ещё точки сетки (больше
    rounds), которые конфиг получает, только если его (num_leaves, min_data_in_leaf) среди лучших по фазе 1."""
    num_leaves: int
    min_data_in_leaf: int
    learning_rate: float
    rounds: tuple
    extra: tuple = ()

    @property
    def name(self) -> str:
        return f"nl{self.num_leaves}_md{self.min_data_in_leaf}_lr{self.learning_rate:g}"

    def overrides(self) -> dict:
        return dict(num_leaves=self.num_leaves, min_data_in_leaf=self.min_data_in_leaf, learning_rate=self.learning_rate)

    def extended(self) -> "Config":
        """Тот же конфиг (то же имя) с точками extra в сетке раундов."""
        return Config(self.num_leaves, self.min_data_in_leaf, self.learning_rate,
                      tuple(sorted(set(self.rounds) | set(self.extra))))


class Overtime(RuntimeError):
    """Обучение не уложилось в срок (sweep)."""


def parse_lr_rounds(items) -> list[tuple[float, tuple[int, ...], tuple[int, ...]]]:
    """['0.05:500,1000,1500', '0.03:1000,2000+3000', …] → [(0.05, (500, 1000, 1500), ()), (0.03, (1000, 2000), (3000,)),
    …]: после '+' — точки только для лучших по фазе 1 (Config.extra), больше всех основных."""
    out = []
    for it in items:
        lr, sep, rs = str(it).partition(":")
        rs, _, ext = rs.partition("+")
        try:
            lr_f = float(lr)
            rounds = tuple(sorted({int(r) for r in rs.split(",") if r.strip()}))
            extra = tuple(sorted({int(r) for r in ext.split(",") if r.strip()}))
        except ValueError as e:
            raise ValueError(f"--lr-rounds {it!r}: ожидается 'темп:r1,r2,…[+e1,…]'") from e
        if not sep or not rounds or rounds[0] <= 0 or not lr_f > 0:
            raise ValueError(f"--lr-rounds {it!r}: ожидается 'темп:r1,r2,…[+e1,…]' (темп и раунды > 0)")
        if extra and extra[0] <= rounds[-1]:
            raise ValueError(f"--lr-rounds {it!r}: точки после '+' — больше основных")
        out.append((lr_f, rounds, extra))
    if len({lr for lr, _, _ in out}) != len(out):
        raise ValueError(f"--lr-rounds: темп повторяется: {list(items)}")
    return out


def build_grid(leaves, min_data, lr_rounds, max_configs: int = SWEEP_MAX_CONFIGS) -> list[Config]:
    """Сетка темп × num_leaves × min_data_in_leaf (порядок — как в аргументах, повторы убираются). Точки '+' — только у
    темпов фазы 2 (о лучших по фазе 1 известно лишь после неё)."""
    leaves, min_data = [int(v) for v in dict.fromkeys(leaves)], [int(v) for v in dict.fromkeys(min_data)]
    if not leaves or not min_data or min(leaves) < 2 or min(min_data) < 1:
        raise ValueError(f"сетка: num_leaves ≥ 2, min_data_in_leaf ≥ 1 ({leaves}, {min_data})")
    arms = parse_lr_rounds(lr_rounds)
    fast = max(lr for lr, _, _ in arms)
    if any(ext for lr, _, ext in arms if lr == fast):
        raise ValueError(f"--lr-rounds: '+' у самого быстрого темпа {fast:g} (фаза 1) невозможен — выбор по фазе 1")
    grid = [Config(nl, md, lr, rs, ext) for lr, rs, ext in arms for nl in leaves for md in min_data]
    if not grid or len(grid) > max_configs:
        raise ValueError(f"конфигов {len(grid)}: нужно от 1 до --max-configs {max_configs}")
    return grid


def checkpoints(cfg: Config, curve_step: int = 0) -> list[int]:
    """Точки оценки конфига: его сетка раундов + через curve_step до максимума сетки (только отчёт)."""
    pts = set(cfg.rounds)
    if curve_step > 0:
        pts |= set(range(curve_step, max(cfg.rounds) + 1, curve_step))
    return sorted(pts)


def leaves_factor(num_leaves: int) -> float:
    return 0.75 + 0.25 * num_leaves / 63


def est_cv_seconds(cfg: Config, fold_mrows: float, rate: float, folds: int, curve_step: int = 0) -> float:
    fold = max(cfg.rounds) * rate * fold_mrows * leaves_factor(cfg.num_leaves) + FOLD_OVERHEAD_S
    return folds * fold + len(checkpoints(cfg, curve_step)) * EVAL_S


def est_final_seconds(cfg: Config, rounds: int, final_mrows: float, rate: float, n_seeds: int) -> float:
    return n_seeds * rounds * rate * final_mrows * leaves_factor(cfg.num_leaves) + FINAL_OVERHEAD_S


def complexity(num_leaves: int, min_data_in_leaf: int, rounds: int) -> tuple:
    """Меньше — проще: листьев всего (num_leaves × раунды), затем больший min_data_in_leaf, затем меньше листьев."""
    return (num_leaves * rounds, -min_data_in_leaf, num_leaves)


def split_phases(grid: list[Config]) -> tuple[list[Config], list[Config]]:
    """Фаза 1 — конфиги самого быстрого (наибольшего) темпа в порядке сетки, фаза 2 — остальные."""
    fast = max(c.learning_rate for c in grid)
    return [c for c in grid if c.learning_rate == fast], [c for c in grid if c.learning_rate != fast]


def phase2_order(phase2: list[Config], phase1_score: dict) -> list[Config]:
    """Фаза 2 — по убыванию скора выбора конфига фазы 1 с теми же (num_leaves, min_data_in_leaf) (нет скора — в конце),
    затем по сложности: при нехватке бюджета отпадают наименее обещающие."""
    def key(c):
        s = phase1_score.get((c.num_leaves, c.min_data_in_leaf))
        return (s is None, -(s or 0.0), complexity(c.num_leaves, c.min_data_in_leaf, max(c.rounds)), -c.learning_rate)
    return sorted(phase2, key=key)


def extend_phase2(phase2: list[Config], phase1_score: dict, top: int = SWEEP_EXTEND_TOP) -> tuple[list[Config], list[str]]:
    """Точки '+' (Config.extra) — конфигам фазы 2 с top лучшими по фазе 1 (num_leaves, min_data_in_leaf) (равный скор —
    меньшие num_leaves, min_data_in_leaf); без скоров фазы 1 — никому. → (фаза 2, имена расширенных)."""
    best = set(sorted(phase1_score, key=lambda k: (-phase1_score[k], k))[:max(0, top)])
    out = [c.extended() if c.extra and (c.num_leaves, c.min_data_in_leaf) in best else c for c in phase2]
    return out, [o.name for c, o in zip(phase2, out) if o is not c]


def sweep_plan(grid: list[Config], fold_mrows: float, final_mrows: float, rate: float = RATE_S_PER_ROUND_MROW,
               folds: int = 4, curve_step: int = 0, n_seeds: int = 4, budget_h: float | None = None,
               start_h: float = 0.0, extend_top: int = SWEEP_EXTEND_TOP) -> dict:
    """Оценка времени всей сетки: CV конфигов в порядке фаз, худший финал (n_seeds 0 — без финала). Фаза 2 до
    результатов фазы 1 — худший случай: точки '+' у extend_top самых дорогих (num_leaves, min_data_in_leaf), они первыми
    (на Kaggle расширенный — лучший по фазе 1 — и идёт первым), остальные по сложности. С budget_h — то же правило
    пропуска, что в sweep: конфиг начинается, если старт + его CV + резерв финала (худший из уже пройденных и его) ≤
    бюджета; пропущенный время не тратит (fits, итог в n_fit)."""
    p1, p2 = split_phases(grid)
    cost = {(c.num_leaves, c.min_data_in_leaf): leaves_factor(c.num_leaves) for c in p2}     # «скор» — цена раунда
    p2x, ext = extend_phase2(p2, cost, extend_top)
    order2 = [c for c in p2x if c.name in ext] + phase2_order([c for c in p2x if c.name not in ext], {})
    rows, cum, run_t, ran = [], 0.0, start_h * 3600, []
    for c in p1 + order2:
        cv = est_cv_seconds(c, fold_mrows, rate, folds, curve_step)
        fin = est_final_seconds(c, max(c.rounds), final_mrows, rate, n_seeds) if n_seeds else 0.0
        cum += cv
        row = dict(config=c.name, max_rounds=max(c.rounds), cv_min=round(cv / 60, 1), cum_h=round(cum / 3600, 2),
                   final_min=round(fin / 60, 1))
        if budget_h is not None:
            reserve = max([fin] + [r["_fin"] for r in ran])
            row["fits"] = bool(run_t + cv + reserve <= budget_h * 3600)
            if row["fits"]:
                run_t += cv
                ran.append(dict(row, _fin=fin))
        rows.append(row)
    fin_h = max(r["final_min"] for r in rows) / 60
    out = dict(configs=rows, cv_h=round(cum / 3600, 2), final_max_h=round(fin_h, 2), total_h=round(cum / 3600 + fin_h, 2),
               fold_mrows=round(fold_mrows, 4), final_mrows=round(final_mrows, 4), rate=rate, extended_worst=ext)
    if budget_h is not None:
        fin_ran = max([r["_fin"] for r in ran], default=0.0)
        out.update(budget_h=budget_h, n_fit=len(ran), fit_total_h=round((run_t + fin_ran) / 3600, 2))
    return out


def fit_booster(X, y, g, params: dict, rounds: int, seed: int, w=None, deadline: float | None = None):
    """Ровно RankerBag.fit_one (lambdarank; seed / bagging_seed / feature_fraction_seed = seed; Dataset с группами) +
    обрыв по сроку: после итерации, на которой time.time() > deadline, — Overtime."""
    import lightgbm as lgb

    from casmi.e1.ranker import group_sizes

    assert params.get("objective") == "lambdarank", params.get("objective")
    p = dict(params)
    p["seed"] = seed
    p["bagging_seed"] = seed
    p["feature_fraction_seed"] = seed
    ds = lgb.Dataset(X, label=y, group=group_sizes(g), weight=w, feature_name=list(FEATURES), free_raw_data=False)
    cbs = []
    if deadline is not None:
        def _deadline(env):
            if time.time() > deadline:
                raise Overtime(f"итерация {env.iteration + 1} из {rounds}: срок вышел")
        cbs.append(_deadline)
    return lgb.train(p, ds, num_boost_round=rounds, callbacks=cbs)


def predict_checkpoints(booster, X, points, threads: int = 1) -> dict[int, np.ndarray]:
    """Скор после r деревьев для каждой точки r: суммы predict по отрезкам деревьев [a, b) (каждое дерево — один раз;
    у lambdarank скор аддитивен). Деревьев меньше r (LightGBM остановился раньше) — скор после всех."""
    n_it = booster.current_iteration()
    cum = np.zeros(len(X))
    out, prev = {}, 0
    for r in sorted(int(p) for p in points):
        hi = min(r, n_it)
        if hi > prev:                    # num_iteration ≤ 0 у LightGBM — «все деревья»: пустой отрезок не запрашивать
            cum = cum + booster.predict(X, start_iteration=prev, num_iteration=hi - prev, num_threads=threads)
            prev = hi
        out[r] = cum
    return out


def point_metrics(score, y, gid, ckey, G: pd.DataFrame, sel_gids) -> tuple[dict, np.ndarray]:
    """summarize + 'sel' (выборка выбора) и RR её групп в порядке sel_gids."""
    M = group_metrics(score, y, gid, ckey)
    s = summarize(M, G)
    m = M.loc[sel_gids]
    s["sel"] = dict(n=int(len(m)), mrr=float(m["rr"].mean()), rec60=float(m["rec"].mean()))
    return s, m["rr"].to_numpy(np.float64)


def paired_se(d) -> float:
    d = np.asarray(d, np.float64)
    return float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0


def select(cands: list[dict], tie_tol: float = SWEEP_TIE_TOL, tie_se: bool = False,
           floor: float | None = None) -> tuple[dict, list[dict]]:
    """cands — точки сетки: dict(config, num_leaves, min_data_in_leaf, rounds, sel_mrr, rr — RR групп выборки выбора в
    общем порядке). Лучшая — max sel_mrr (при равенстве — проще). Ничья — отставание gap ≤ tie_tol (tie_se: ≤ max(tie_tol,
    SE), SE — парная стандартная ошибка средней разности RR с лучшей по группам: правило одной SE, широкое — почти вся
    сетка у потолка метрики); floor — sel_mrr ориентира (текущий ранкер на тех же группах): если лучшая выше него, ничьи
    ниже него не берутся (упрощение не уводит ниже текущего). Из ничьих — самая простая (complexity), при равной сложности
    — с большим sel_mrr. → (выбранная, разбор всех точек)."""
    assert cands, "нет точек для выбора"
    cx = lambda c: complexity(c["num_leaves"], c["min_data_in_leaf"], c["rounds"])
    best = max(cands, key=lambda c: (c["sel_mrr"], tuple(-v for v in cx(c))))
    rb = np.asarray(best["rr"], np.float64)
    use_floor = floor is not None and best["sel_mrr"] > floor
    info = []
    for c in cands:
        se = paired_se(np.asarray(c["rr"], np.float64) - rb)
        gap = float(best["sel_mrr"] - c["sel_mrr"])
        below = bool(use_floor and c["sel_mrr"] < floor)
        info.append(dict(config=c["config"], rounds=int(c["rounds"]), sel_mrr=float(c["sel_mrr"]), gap=gap, se=se,
                         below_floor=below,
                         tie=bool(gap <= (max(tie_tol, se) if tie_se else tie_tol) + 1e-12 and not below)))
    chosen = min((c for c, i in zip(cands, info) if i["tie"]), key=lambda c: (cx(c), -c["sel_mrr"], c["config"]))
    for c, i in zip(cands, info):
        i["best"], i["chosen"] = c is best, c is chosen
    return chosen, info


def select_heldout(cands: list[dict], sel_fold, tie_tol: float = SWEEP_TIE_TOL, tie_se: bool = False,
                   ref_rr=None) -> list[dict]:
    """Оценка выбора без смещения от выбора: для каждого фолда f групп выборки выбора (sel_fold — фолд CV каждой группы в
    порядке rr) — select по группам вне f (пол — ориентир ref_rr на тех же группах), выбранная точка оценивается на
    группах f. → [dict(fold, index — номер выбранной точки в cands, config, rounds, n — групп f, mrr — её MRR на f,
    ref_mrr)] по фолдам. Фолд, вне которого групп нет, выбирает по всем (оценка для него смещена — mrr там None)."""
    sel_fold = np.asarray(sel_fold)
    out = []
    for f in np.unique(sel_fold):
        m = sel_fold != f
        if not m.any():
            m = np.ones_like(m)
        sub = [dict(c, rr=np.asarray(c["rr"], np.float64)[m], sel_mrr=float(np.mean(np.asarray(c["rr"])[m])),
                    _i=i) for i, c in enumerate(cands)]
        floor = None if ref_rr is None else float(np.mean(np.asarray(ref_rr)[m]))
        ch, _ = select(sub, tie_tol, tie_se, floor)
        te = sel_fold == f
        clean = not m[te].any()
        rr_te = np.asarray(cands[ch["_i"]]["rr"], np.float64)[te]
        out.append(dict(fold=int(f), index=int(ch["_i"]), config=ch["config"], rounds=int(ch["rounds"]), n=int(te.sum()),
                        mrr=float(rr_te.mean()) if clean else None,
                        ref_mrr=None if ref_rr is None else float(np.asarray(ref_rr)[te].mean())))
    return out


def _flat(cfg: Config, r: int, s: dict, in_grid: bool, cv_seconds: float) -> dict:
    row = dict(config=cfg.name, num_leaves=cfg.num_leaves, min_data_in_leaf=cfg.min_data_in_leaf,
               learning_rate=cfg.learning_rate, rounds=int(r), in_grid=bool(in_grid), sel_n=s["sel"]["n"],
               sel_mrr=round(s["sel"]["mrr"], 5), sel_rec60=round(s["sel"]["rec60"], 5))
    for k in ["all"] + sorted(k for k in s if k not in ("all", "sel")):
        row[f"{k}_mrr"] = round(s[k]["mrr"], 5)
        row[f"{k}_rec60"] = round(s[k]["rec60"], 5)
    row["cv_min"] = round(cv_seconds / 60, 1)
    row["chosen"] = row["best"] = False
    return row


def format_table(table: list[dict], grid_only: bool = True) -> str:
    if not table:
        return "(пусто)"
    df = pd.DataFrame(table)
    if grid_only:
        df = df[df["in_grid"]]
    cols = [c for c in df.columns if c in ("config", "rounds", "sel_mrr", "sel_rec60", "all_mrr", "all_rec60", "cv_min",
                                           "best", "chosen") or (c.endswith("_mrr") and c.startswith(("cls=", "mode=")))]
    return df[cols].to_string(index=False)


def sweep(args) -> dict:
    import lightgbm as lgb

    T0 = args.started or time.time()
    budget_end, hard_end = T0 + args.budget_hours * 3600, T0 + args.hard_hours * 3600
    if args.hard_hours < args.budget_hours:
        raise ValueError(f"--hard-hours {args.hard_hours} < --budget-hours {args.budget_hours}")
    if args.folds < 2:
        raise ValueError("sweep: нужен CV (--folds ≥ 2)")
    js = json.loads(args.params) if args.params else {}
    bad = sorted(set(js) & set(SWEPT))
    if bad:
        raise ValueError(f"--params задаёт перебираемые ключи {bad}: их задаёт сетка")
    grid = build_grid(args.leaves, args.min_data, args.lr_rounds, args.max_configs)
    threads = args.threads or (os.cpu_count() or 1)
    rows_paths = expand(args.rows)
    X, y, gid, ckey, G = load(rows_paths, expand(args.groups))
    kcode = pd.factorize(ckey)[0]        # ключ → код: та же дедупликация в group_metrics, но без сравнения строк
    pos = pd.Series(y).groupby(gid).sum()
    has_pos = pos.reindex(gid).to_numpy() > 0
    gfold = pd.Series(cv_fold_of(G["key"].astype(str), args.folds), index=G["gid"].to_numpy())
    rfold = gfold.reindex(gid).to_numpy()
    selm = G["cls"].isin(args.select_cls) & G["mode"].astype(str).isin(args.select_mode)
    sel_gids = G.loc[selm, "gid"].to_numpy()
    if not len(sel_gids):
        raise ValueError(f"нет групп выборки выбора: классы {args.select_cls}, режимы {args.select_mode}")
    sel_fold = gfold.loc[sel_gids].to_numpy()
    fold_mrows = float(np.mean([((rfold != f) & has_pos).sum() for f in range(args.folds)])) / 1e6
    final_mrows = float(has_pos.sum()) / 1e6
    n_seeds = 0 if args.no_final else len(args.seeds)
    plan = sweep_plan(grid, fold_mrows, final_mrows, args.rate, args.folds, args.curve_step, n_seeds,
                      budget_h=args.budget_hours, start_h=(time.time() - T0) / 3600, extend_top=args.extend_top)
    log(f"строк {len(y):,}, групп {len(G):,} (с истинной {int((pos > 0).sum()):,}), выборка выбора {len(sel_gids):,} "
        f"(классы {args.select_cls}, режимы {args.select_mode}); конфигов {len(grid)}; оценка: CV {plan['cv_h']} ч + "
        f"финал ≤ {plan['final_max_h']} ч = {plan['total_h']} ч при бюджете {args.budget_hours} ч "
        f"(жёсткий {args.hard_hours} ч, с начала {(time.time() - T0) / 3600:.2f} ч) — по оценке укладываются "
        f"{plan['n_fit']} из {len(grid)} ({plan['fit_total_h']} ч)")
    log("план (фаза 2 — худший случай: '+' у самых дорогих, остальные по сложности):\n"
        + pd.DataFrame(plan["configs"]).to_string(index=False))
    report_path = Path(args.report or f"{args.out}.sweep.json")
    rule = (f"max sel_mrr; ничья при gap ≤ {'max(tie_tol, парная SE)' if args.tie_se else 'tie_tol'}"
            + " и не ниже ориентира, если лучшая выше него → проще (num_leaves × раунды, затем больше min_data_in_leaf)")
    report = dict(n_rows=int(len(y)), n_groups=int(len(G)), n_groups_pos=int((pos > 0).sum()),
                  select=dict(cls=list(args.select_cls), mode=list(args.select_mode), n=int(len(sel_gids)),
                              tie_tol=args.tie_tol, tie_se=bool(args.tie_se), rule=rule),
                  folds=args.folds, cv_seed=args.cv_seed, threads=threads, lightgbm=lgb.__version__,
                  base_params=make_params(threads, args.params), budget_hours=args.budget_hours,
                  hard_hours=args.hard_hours, plan=plan, grid=[c.name for c in grid], lr_rounds=list(args.lr_rounds),
                  extend_top=args.extend_top, order=[], configs={}, table=[])
    report["baselines"] = {b: summarize(group_metrics(X[:, COL[b]], y, gid, kcode), G) for b in BASELINES}

    def save_report():
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        pd.DataFrame(report["table"]).to_csv(report_path.with_suffix(".csv"), index=False)

    # ориентир — OOF текущего ранкера на тех же фолдах: читается до обучения (плохой файл — сразу), пол выбора
    ref_rr = None
    if args.ref_oof:
        Rf = pd.read_parquet(args.ref_oof, columns=["gid", "ckey", "label", "oof"])
        Mr = group_metrics(Rf["oof"].to_numpy(), Rf["label"].to_numpy(), Rf["gid"].to_numpy(),
                           Rf["ckey"].astype(str).to_numpy(object))
        del Rf
        if set(Mr.index) != set(G["gid"]):
            report["ref"] = dict(path=str(args.ref_oof), error=f"группы OOF ({len(Mr)}) ≠ группы строк ({len(G)})")
        else:
            sr = summarize(Mr, G)
            m = Mr.loc[sel_gids]
            sr["sel"] = dict(n=int(len(m)), mrr=float(m["rr"].mean()), rec60=float(m["rec"].mean()))
            ref_rr = m["rr"].to_numpy(np.float64)
            report["ref"] = dict(path=str(args.ref_oof), cv=sr)
        log("ориентир — OOF текущего ранкера:", json.dumps((report["ref"].get("cv") or {}).get("sel") or report["ref"],
                                                          ensure_ascii=False))
    save_report()

    measured: list[float] = []           # замер: с на раунд × млн строк обучения ÷ множитель листьев (фолд целиком)
    rate_now = lambda: max(measured) if measured else args.rate
    done: list[Config] = []
    oofs, rrs = {}, {}                   # (конфиг, раунды сетки) → OOF-скоры; RR выборки выбора

    def run(cfg: Config):
        reserve = max((est_final_seconds(c, max(c.rounds), final_mrows, rate_now(), n_seeds) for c in done + [cfg]),
                      default=0.0) if n_seeds else 0.0
        est = est_cv_seconds(cfg, fold_mrows, rate_now(), args.folds, args.curve_step)
        rec = report["configs"][cfg.name] = dict(params=cfg.overrides(), rounds_grid=list(cfg.rounds),
                                                 est_min=round(est / 60, 1), final_reserve_min=round(reserve / 60, 1),
                                                 start_h=round((time.time() - T0) / 3600, 2))
        report["order"].append(cfg.name)
        if time.time() + est + reserve > budget_end:
            rec["status"] = "skipped_budget"
            log(f"{cfg.name}: пропуск — оценка {est / 60:.0f} мин + резерв финала {reserve / 60:.0f} мин не укладывается "
                f"в бюджет (осталось {(budget_end - time.time()) / 60:.0f} мин)")
            save_report()
            return
        params = make_params(threads, args.params, **cfg.overrides())
        pts = checkpoints(cfg, args.curve_step)
        oof = {r: np.zeros(len(y)) for r in pts}
        folds_info, t0 = [], time.time()
        try:
            for f in range(args.folds):
                tr, te = (rfold != f) & has_pos, rfold == f
                t1 = time.time()
                b = fit_booster(X[tr], y[tr], gid[tr], params, pts[-1], args.cv_seed, deadline=hard_end - reserve)
                t_fit, n_it = time.time() - t1, b.current_iteration()
                for r, s in predict_checkpoints(b, X[te], pts, threads).items():
                    oof[r][te] = s
                t_fold = time.time() - t1        # как 130 с лога casmi-e1rank: Dataset + обучение + предсказание
                measured.append(t_fold / (max(1, n_it) * max(tr.sum() / 1e6, 1e-6) * leaves_factor(cfg.num_leaves)))
                folds_info.append(dict(fold=f, n_train=int(tr.sum()), n_eval=int(te.sum()), trees=int(n_it),
                                       fit_s=round(t_fit, 1), fold_s=round(t_fold, 1)))
                log(f"{cfg.name} фолд {f}: {n_it} деревьев, обучение {t_fit:.0f} с + предсказание {t_fold - t_fit:.0f} с "
                    f"({int(tr.sum()):,} строк), темп {measured[-1]:.3f} с/(раунд·млн)")
                del b
        except Overtime as e:
            rec.update(status="aborted_budget", error=str(e), folds=folds_info)
            log(f"{cfg.name}: оборван по сроку ({e})")
            save_report()
            return
        cv_s = time.time() - t0
        rec.update(status="ok", folds=folds_info, cv_min=round(cv_s / 60, 1), points={})
        for r in pts:
            s, rr = point_metrics(oof[r], y, gid, kcode, G, sel_gids)
            rec["points"][str(r)] = s
            report["table"].append(_flat(cfg, r, s, r in cfg.rounds, cv_s))
            if r in cfg.rounds:
                oofs[(cfg.name, r)], rrs[(cfg.name, r)] = oof[r], rr
        rec["best_rounds"] = max(cfg.rounds, key=lambda r: (rec["points"][str(r)]["sel"]["mrr"], -r))
        done.append(cfg)
        log(f"{cfg.name}: " + " | ".join(f"r{r} sel {rec['points'][str(r)]['sel']['mrr']:.4f} all "
                                          f"{rec['points'][str(r)]['all']['mrr']:.4f}" for r in pts)
            + f" | {cv_s / 60:.1f} мин")
        save_report()

    p1, p2 = split_phases(grid)
    for c in p1:
        run(c)
    score1 = {(c.num_leaves, c.min_data_in_leaf): max(report["configs"][c.name]["points"][str(r)]["sel"]["mrr"]
                                                      for r in c.rounds) for c in p1 if c in done}
    p2, ext = extend_phase2(p2, score1, args.extend_top)
    report["extended"] = ext
    if ext:
        log(f"фаза 2: точки '+' (до {max(r for c in p2 for r in c.rounds)} раундов) — у {ext}, лучших по фазе 1")
    for c in phase2_order(p2, score1):
        run(c)

    cands = [dict(config=c.name, cfg=c, num_leaves=c.num_leaves, min_data_in_leaf=c.min_data_in_leaf, rounds=r,
                  sel_mrr=report["configs"][c.name]["points"][str(r)]["sel"]["mrr"], rr=rrs[(c.name, r)])
             for c in done for r in c.rounds]
    if not cands:
        report["status"] = "no_configs"
        save_report()
        raise SystemExit("sweep: ни один конфиг не уложился в бюджет")
    floor = None if ref_rr is None else float(ref_rr.mean())
    chosen, info = select(cands, args.tie_tol, args.tie_se, floor)
    best = max(cands, key=lambda c: (c["sel_mrr"], tuple(-v for v in complexity(c["num_leaves"], c["min_data_in_leaf"],
                                                                                 c["rounds"]))))
    cfg, R = chosen["cfg"], int(chosen["rounds"])
    cv_ch = report["configs"][cfg.name]["points"][str(R)]
    n_pts = len(cands)
    report["selection"] = info

    def point(c) -> dict:
        p = report["configs"][c["config"]]["points"][str(int(c["rounds"]))]
        o = c["cfg"].overrides()
        return dict(config=c["config"], params=o, rounds=int(c["rounds"]), sel=p["sel"], all=p["all"],
                    retrain=(f"train --num-leaves {o['num_leaves']} --min-data-in-leaf {o['min_data_in_leaf']} "
                             f"--learning-rate {o['learning_rate']:g} --rounds {int(c['rounds'])}"))

    report["chosen"] = dict(point(chosen), selection_biased=True,
                            note=f"CV выбранной точки смещён вверх выбором из {n_pts} точек на тех же OOF; "
                                 "несмещённая оценка — heldout")
    report["best"] = point(best)
    for row in report["table"]:
        row["chosen"] = bool(row["config"] == cfg.name and row["rounds"] == R and row["in_grid"])
        row["best"] = bool(row["config"] == best["config"] and row["rounds"] == best["rounds"] and row["in_grid"])

    # оценка без смещения выбора: выбор по группам выборки выбора вне фолда f, OOF выбранной точки — на строках фолда f
    ho = select_heldout(cands, sel_fold, args.tie_tol, args.tie_se, ref_rr)
    by_fold = {h["fold"]: cands[h["index"]] for h in ho}
    hold = np.zeros(len(y))
    for f in range(args.folds):
        c = by_fold.get(f, chosen)
        te = rfold == f
        hold[te] = oofs[(c["config"], int(c["rounds"]))][te]
    hs, hrr = point_metrics(hold, y, gid, kcode, G, sel_gids)
    report["heldout"] = dict(rule="для каждого фолда f: выбор тем же правилом по группам выборки выбора вне f, MRR "
                                  "выбранной точки — на группах f (OOF); cv — все группы по этим выборам",
                             per_fold=ho, cv=hs, optimism_sel=float(cv_ch["sel"]["mrr"] - hs["sel"]["mrr"]))
    if ref_rr is not None:
        d, dh = rrs[(cfg.name, R)] - ref_rr, hrr - ref_rr
        report["ref"].update(chosen_minus_ref_sel=float(d.mean()), se=paired_se(d),
                             heldout_minus_ref_sel=float(dh.mean()), heldout_se=paired_se(dh),
                             chosen_below_ref=bool(cv_ch["sel"]["mrr"] < floor),
                             best_below_ref=bool(best["sel_mrr"] < floor), floor_applied=bool(best["sel_mrr"] > floor))
        report["heldout"]["minus_ref_sel"], report["heldout"]["se"] = float(dh.mean()), paired_se(dh)
    ref = report.get("ref") or {}
    if args.oof:
        pd.DataFrame({"gid": gid, "ckey": ckey, "label": y, "oof": oofs[(cfg.name, R)]}).to_parquet(args.oof, index=False)
    oofs.clear()
    log("перебор (точки сетки):\n" + format_table(report["table"]))
    log(f"лучшая: {best['config']} × {best['rounds']} раундов, sel {best['sel_mrr']:.4f}; "
        f"выбор ({rule}, tie_tol {args.tie_tol}): {cfg.name} × {R} раундов, sel {cv_ch['sel']['mrr']:.4f}, all "
        f"{cv_ch['all']['mrr']:.4f} — CV выбранной точки смещён выбором из {n_pts} точек")
    log(f"без смещения выбора (выбор вне фолда, оценка на фолде): sel {hs['sel']['mrr']:.4f}, all {hs['all']['mrr']:.4f} "
        f"(оптимизм sel {report['heldout']['optimism_sel']:+.4f}); выборы по фолдам: "
        + ", ".join(f"{h['fold']}: {h['config']}×{h['rounds']}" for h in ho))
    if ref_rr is not None:
        log(f"против текущего ранкера (sel {floor:.4f}): выбранный {ref['chosen_minus_ref_sel']:+.4f} ± {ref['se']:.4f} "
            f"(смещён выбором), без смещения {ref['heldout_minus_ref_sel']:+.4f} ± {ref['heldout_se']:.4f}")
        if ref["chosen_below_ref"]:
            log("ВНИМАНИЕ: выбранная точка ниже текущего ранкера на выборке выбора"
                + (" — ни одна точка сетки его не превзошла" if ref["best_below_ref"] else ""))
    save_report()
    if args.no_final:
        report["seconds"] = round(time.time() - T0, 1)
        save_report()
        return report

    params = make_params(threads, args.params, **cfg.overrides())
    Xp, yp, gp = X[has_pos], y[has_pos], gid[has_pos]
    del X
    boosters, seeds_done = [], []
    for i, s in enumerate(args.seeds):
        per_seed = est_final_seconds(cfg, R, final_mrows, rate_now(), 1) - FINAL_OVERHEAD_S
        if boosters and time.time() + per_seed > hard_end:
            report["final_truncated"] = dict(seeds_done=list(seeds_done), skipped=list(args.seeds[i:]))
            log(f"финал: сиды {list(args.seeds[i:])} не успевают к {args.hard_hours} ч — бустеров {len(boosters)}")
            break
        t1 = time.time()
        boosters.append(fit_booster(Xp, yp, gp, params, R, s))
        seeds_done.append(s)
        log(f"финал: сид {s} — {time.time() - t1:.0f} с")
    cv_out = dict(cv_ch)
    cv_note = report["chosen"]["note"]
    rep = dict(n_rows=report["n_rows"], n_groups=report["n_groups"], n_groups_pos=report["n_groups_pos"], params=params,
               rounds=R, seeds=seeds_done, cv_seeds=[args.cv_seed], folds=args.folds, cls_weight=None,
               lightgbm=lgb.__version__, baselines=report["baselines"], cv=cv_out, cv_selection_biased=True,
               cv_note=cv_note, cv_heldout=hs, gain_top=gain_top(boosters))
    sweep_info = dict(chosen=cfg.name, rounds=R, select=report["select"], sel=cv_ch["sel"], report=report_path.name,
                      cv_selection_biased=True, cv_note=cv_note,
                      heldout=dict(sel=hs["sel"], all=hs["all"], minus_ref_sel=report["heldout"].get("minus_ref_sel"),
                                   se=report["heldout"].get("se"),
                                   per_fold=[{k: h[k] for k in ("fold", "config", "rounds")} for h in ho]),
                      best=report["best"], extended=ext, ref_sel=(ref.get("cv") or {}).get("sel"),
                      chosen_minus_ref_sel=ref.get("chosen_minus_ref_sel"), chosen_below_ref=ref.get("chosen_below_ref"),
                      statuses={k: v.get("status") for k, v in report["configs"].items()},
                      final_truncated=report.get("final_truncated"))
    out = Path(args.out)
    write_ranker(out, params, R, boosters, seeds_done, cv_out, report["n_rows"], report["n_groups"], rows_paths,
                 extra=dict(sweep=sweep_info))
    report["seconds"] = round(time.time() - T0, 1)
    rep.update(sweep=sweep_info, seconds=report["seconds"])
    Path(str(out) + ".json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    report["final"] = dict(path=out.name, seeds=seeds_done, rounds=R, seconds=report["seconds"])
    save_report()
    log(f"ранкер: {out} ({len(boosters)} бустеров × {R} раундов, {cfg.name}), {report['seconds']} с; CV в pickle — "
        f"выбранной точки (смещён выбором), без смещения — sweep.heldout: sel {hs['sel']['mrr']:.4f}")
    return report


# --------------------------------------------------------------------- train на нескольких батчах симуляции (rank3)
BATCH_GID_STRIDE = 10 ** 9      # gid батча b: b·10⁹ + gid шарда (sim: shard·10⁶ + номер запроса) — у батча 0 gid прежние
SEL_CLS, SEL_MODE = (1, 2), ("np",)    # «sel» отчёта train_multi — выборка выбора sweep по умолчанию (сравнимо с ним)
HP_FLAGS = {"num_leaves": "--num-leaves", "min_data_in_leaf": "--min-data-in-leaf", "learning_rate": "--learning-rate",
            "max_depth": "--max-depth"}


def multi_mode(args) -> bool:
    """train идёт путём train_multi, если задан хоть один из флагов --batches / --params-from-sweep / --ref-oof /
    --hard-hours; без них — прежний train (тот же отчёт и pickle)."""
    return bool(getattr(args, "batches", None) or getattr(args, "params_from_sweep", None)
                or getattr(args, "ref_oof", None) or getattr(args, "hard_hours", 0))


def batch_of(path, names) -> int:
    """Номер батча файла строк / групп: компонент пути равен имени батча или '<имя>-s<цифры>' (папка выхода кернела-шарда
    на Kaggle: /kaggle/input[/…]/<prefix>-s<k>/…). Ни одного или больше одного батча — ValueError."""
    parts = Path(path).parts
    hits = sorted({i for i, n in enumerate(names) for p in parts if p == n or re.fullmatch(re.escape(n) + r"-s\d+", p)})
    if len(hits) != 1:
        raise ValueError(f"{path}: батч не определён однозначно (совпали {[names[i] for i in hits]}; батчи {list(names)})")
    return hits[0]


def load_batches(rows_paths, groups_paths, names):
    """load по батчам (файл — в батч по batch_of) → gid += номер батча · BATCH_GID_STRIDE (gid шардов разных батчей
    совпадают: shard·10⁶ + номер запроса). → (X, y, gid, ckey, G + batch, gid_raw; info по батчам). Батч без строк или
    групп, gid шарда вне [0, BATCH_GID_STRIDE) — ValueError."""
    names = [str(n) for n in names]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"--batches: имена непустые и без повторов: {names}")
    by = [([], []) for _ in names]
    for p in rows_paths:
        by[batch_of(p, names)][0].append(p)
    for p in groups_paths:
        by[batch_of(p, names)][1].append(p)
    empty = [n for n, (r, g) in zip(names, by) if not r or not g]
    if empty:
        raise ValueError(f"батчи без строк или групп: {empty}")
    Xs, ys, gs, ks, Gs, info = [], [], [], [], [], []
    for b, (n, (rp, gp)) in enumerate(zip(names, by)):
        X, y, g, k, G = load(rp, gp)
        if len(G) and (int(G["gid"].min()) < 0 or int(G["gid"].max()) >= BATCH_GID_STRIDE):
            raise ValueError(f"батч {n}: gid вне [0, {BATCH_GID_STRIDE})")
        off = b * BATCH_GID_STRIDE
        G = G.assign(gid_raw=G["gid"].to_numpy(np.int64), batch=n)
        G["gid"] = G["gid_raw"] + off
        pos = pd.Series(y).groupby(g).sum()
        info.append(dict(name=n, offset=off, n_rows_files=len(rp), n_groups_files=len(gp), n_rows=int(len(y)),
                         n_groups=int(len(G)), n_groups_pos=int((pos > 0).sum()),
                         cls={int(c): int(v) for c, v in G["cls"].value_counts().sort_index().items()},
                         mode={str(c): int(v) for c, v in G["mode"].value_counts().sort_index().items()}))
        Xs.append(X)
        ys.append(y)
        gs.append(g + off)
        ks.append(k)
        Gs.append(G)
        del X
    X = np.concatenate(Xs) if len(Xs) > 1 else Xs[0]
    del Xs
    y, gid, ckey = np.concatenate(ys), np.concatenate(gs), np.concatenate(ks)
    G = pd.concat(Gs, ignore_index=True)
    assert G["gid"].is_unique and (len(gid) < 2 or bool((np.diff(gid) >= 0).all())), "gid батчей пересекаются"
    return X, y, gid, ckey, G, info


def class_balanced(m: pd.DataFrame) -> dict:
    """MRR и recall@60 со всеми классами с равным весом (среднее по классам средних по группам): не зависит от смеси
    классов батча (--class-mix у батчей разный)."""
    per = m.groupby("cls")[["rr", "rec"]].mean()
    return dict(n=int(len(m)), classes=[int(c) for c in per.index], mrr=float(per["rr"].mean()) if len(per) else None,
                rec60=float(per["rec"].mean()) if len(per) else None)


def summarize_multi(M: pd.DataFrame, G: pd.DataFrame) -> dict:
    """summarize + cls_bal (классы с равным весом) + sel (классы SEL_CLS в режимах SEL_MODE, как выборка выбора sweep) +
    batch=<имя> (по батчу: всего, сбалансированно по классам, по классам)."""
    s = summarize(M, G)
    cols = ["cls", "mode", "n_pos"] + (["batch"] if "batch" in G.columns else [])
    m = G.set_index("gid")[cols].join(M[["rr", "rec"]])
    s["cls_bal"] = class_balanced(m)
    x = m[m["cls"].isin(SEL_CLS) & m["mode"].astype(str).isin(SEL_MODE)]
    s["sel"] = dict(n=int(len(x)), mrr=float(x["rr"].mean()) if len(x) else None,
                    rec60=float(x["rec"].mean()) if len(x) else None, cls=list(SEL_CLS), mode=list(SEL_MODE))
    if "batch" in m.columns:
        for b, x in m.groupby("batch", sort=False):
            e = dict(n=int(len(x)), mrr=float(x["rr"].mean()), rec60=float(x["rec"].mean()),
                     truth_in=float((x["n_pos"] > 0).mean()), cls_bal_mrr=class_balanced(x)["mrr"])
            e.update({f"cls={int(c)}_mrr": float(v) for c, v in x.groupby("cls")["rr"].mean().items()})
            s[f"batch={b}"] = e
    return s


def sweep_hparams(pattern) -> dict:
    """Выбранная точка отчёта перебора (e1rank_sweep.json, поле chosen: params — num_leaves, min_data_in_leaf,
    learning_rate; rounds) + ключи base_params перебора, отличные от DEFAULT_PARAMS (его --params; без num_threads).
    Файла нет или выбора в нём нет (перебор не дошёл до выбора) — source 'defaults' и причина; файлов несколько —
    ValueError."""
    from casmi.e1.ranker import DEFAULT_PARAMS

    hits = expand([pattern])
    if not hits:
        return dict(source="defaults", reason=f"нет отчёта перебора {pattern}")
    if len(hits) > 1:
        raise ValueError(f"--params-from-sweep: отчётов несколько: {hits}")
    R = json.loads(Path(hits[0]).read_text())
    ch = R.get("chosen") or {}
    if not ch.get("params") or not ch.get("rounds"):
        return dict(source="defaults", path=hits[0], status=R.get("status"),
                    reason="в отчёте перебора нет выбранной точки (не дошёл до выбора)")
    bad = sorted(set(ch["params"]) - set(OVERRIDE_KEYS))
    if bad:
        raise ValueError(f"--params-from-sweep: неизвестные гиперпараметры выбора {bad}")
    extra = {k: v for k, v in (R.get("base_params") or {}).items()
             if k != "num_threads" and k not in ch["params"] and (k not in DEFAULT_PARAMS or DEFAULT_PARAMS[k] != v)}
    return dict(source="sweep", path=hits[0], config=ch.get("config"),
                overrides={k: OVERRIDE_KEYS[k](v) for k, v in ch["params"].items()}, rounds=int(ch["rounds"]),
                params_extra=extra, sel=ch.get("sel"), all=ch.get("all"),
                heldout_sel=((R.get("heldout") or {}).get("cv") or {}).get("sel"))


def multi_params(args) -> tuple[dict, int, dict]:
    """→ (params, rounds, hp): без --params-from-sweep или без выбора в отчёте — params_for(args) и --rounds; с выбором —
    его гиперпараметры и раунды поверх DEFAULT_PARAMS (+ base_params перебора, + --params). Явный флаг гиперпараметра,
    который задаёт и выбор, или --params с другим значением ключа выбора — ValueError."""
    hp = sweep_hparams(args.params_from_sweep) if args.params_from_sweep else dict(source="args")
    if hp["source"] != "sweep":
        return params_for(args), int(args.rounds), hp
    clash = [HP_FLAGS[k] for k in hp["overrides"] if getattr(args, k, None) is not None]
    if clash:
        raise ValueError(f"--params-from-sweep задаёт {clash}: явные флаги вместе с ним — конфликт")
    js = json.loads(args.params) if args.params else {}
    clash = sorted(k for k in js if (k in hp["overrides"] and js[k] != hp["overrides"][k])
                   or (k in hp["params_extra"] and js[k] != hp["params_extra"][k]))
    if clash:
        raise ValueError(f"--params и выбор перебора расходятся в {clash}")
    merged = {**hp["params_extra"], **js}
    explicit = {k: getattr(args, k, None) for k in OVERRIDE_KEYS}
    params = make_params(args.threads, json.dumps(merged) if merged else None, **{**explicit, **hp["overrides"]})
    return params, hp["rounds"], hp


def ref_compare(pattern: str, M: pd.DataFrame, G: pd.DataFrame, y, gid, ckey) -> dict:
    """OOF-ориентир (parquet gid, ckey, label, oof — e1rank_oof.parquet / e1rank_sweep_oof.parquet) против нашего OOF на
    общих группах (gid ориентира — сырые gid шардов, т.е. группы батча 0). Группа общая, только если у неё те же строки:
    число, сумма меток и хэш ключей кандидатов совпадают (иначе это чужие gid — ошибка, без разностей). → разность MRR
    (наш − ориентир) с парной SE: всего, sel, по классам, сбалансированно по классам."""
    hits = expand([pattern])
    if len(hits) != 1:
        return dict(path=pattern, error=f"файлов ориентира {len(hits)} (нужен один)")
    Rf = pd.read_parquet(hits[0], columns=["gid", "ckey", "label", "oof"])
    rk = Rf["ckey"].astype(str).to_numpy(object)

    def sig(g, k, lab):
        h = (pd.util.hash_array(np.asarray(k, dtype=object)) % np.uint64(2 ** 31 - 1)).astype(np.int64)
        return pd.DataFrame({"g": np.asarray(g, np.int64), "h": h, "y": np.asarray(lab, np.int64),
                             "n": np.ones(len(h), np.int64)}).groupby("g")[["h", "y", "n"]].sum()

    ours, theirs = sig(gid, ckey, y), sig(Rf["gid"].to_numpy(), rk, Rf["label"].to_numpy())
    common = ours.index.intersection(theirs.index)
    out = dict(path=hits[0], n_ref_groups=int(len(theirs)), n_common=int(len(common)))
    if not len(common):
        return dict(out, error="общих групп нет")
    bad = int((ours.loc[common] != theirs.loc[common]).any(axis=1).sum())
    if bad:
        return dict(out, error=f"{bad} из {len(common)} общих gid — с другими строками (не те группы)")
    Mr = group_metrics(Rf["oof"].to_numpy(), Rf["label"].to_numpy(), Rf["gid"].to_numpy(), rk)
    del Rf
    m = G.set_index("gid").loc[common, ["cls", "mode"]]
    m["rr"], m["rr_ref"] = M.loc[common, "rr"].to_numpy(), Mr.loc[common, "rr"].to_numpy()
    m["d"] = m["rr"] - m["rr_ref"]

    def blk(x) -> dict:
        if not len(x):
            return dict(n=0)
        return dict(n=int(len(x)), mrr=float(x["rr"].mean()), ref_mrr=float(x["rr_ref"].mean()),
                    diff=float(x["d"].mean()), se=paired_se(x["d"].to_numpy()))

    by_cls = {int(c): blk(x) for c, x in m.groupby("cls")}
    out.update(all=blk(m), sel=blk(m[m["cls"].isin(SEL_CLS) & m["mode"].astype(str).isin(SEL_MODE)]),
               by_cls=by_cls, cls_bal=dict(mrr=float(np.mean([v["mrr"] for v in by_cls.values()])),
                                           ref_mrr=float(np.mean([v["ref_mrr"] for v in by_cls.values()])),
                                           diff=float(np.mean([v["diff"] for v in by_cls.values()]))))
    return out


def train_multi(args) -> dict:
    """train на нескольких батчах симуляции (--batches; gid батча b += b·BATCH_GID_STRIDE) и/или с гиперпараметрами из
    перебора (--params-from-sweep), с OOF-ориентирами (--ref-oof ИМЯ=ПУТЬ) и сроком (--hard-hours от --started): CV-фолд
    обрывается, если не оставляет времени на один сид финала (CV — aborted, финал идёт), сиды финала, не успевающие к
    сроку, отбрасываются (не меньше одного бустера). Обучение — fit_booster по сиду (ровно RankerBag.fit_one; без срока и
    с одним батчем бустеры и CV — как у train). Отчёт: summarize_multi (по классам, сбалансированно по классам, sel, по
    батчам) у CV и ориентиров-признаков; pickle — формат train (kind 'e1lite') + поля batches, hp."""
    import lightgbm as lgb

    T0 = args.started or time.time()
    hard_end = T0 + args.hard_hours * 3600 if args.hard_hours and args.hard_hours > 0 else None
    params, rounds, hp = multi_params(args)
    cv_rounds = args.cv_rounds or rounds
    rows_paths, groups_paths = expand(args.rows), expand(args.groups)
    if args.batches:
        X, y, gid, ckey, G, binfo = load_batches(rows_paths, groups_paths, args.batches)
    else:
        X, y, gid, ckey, G = load(rows_paths, groups_paths)
        binfo = None
    pos = pd.Series(y).groupby(gid).sum()
    has_pos = pos.reindex(gid).to_numpy() > 0
    log(f"строк {len(y):,}, групп {len(G):,} (с истинной {int((pos > 0).sum()):,}), классы "
        f"{G['cls'].value_counts().to_dict()}, режимы {G['mode'].value_counts().to_dict()}"
        + (f", батчи {[(b['name'], b['n_groups']) for b in binfo]}" if binfo else ""))
    log(f"гиперпараметры ({hp['source']}" + (f" {hp.get('config')}" if hp["source"] == "sweep" else "")
        + (f"; {hp['reason']}" if hp.get("reason") else "") + f"): num_leaves {params['num_leaves']}, min_data_in_leaf "
        f"{params['min_data_in_leaf']}, learning_rate {params['learning_rate']}, раундов {rounds} (CV {cv_rounds})")
    w = row_weights(G, gid, args.cls_weight)
    lf = leaves_factor(int(params["num_leaves"]))
    final_mrows = float(has_pos.sum()) / 1e6
    measured, fin_s = [], []

    def per_seed_est() -> float:
        if fin_s:
            return max(fin_s)
        return rounds * (max(measured) if measured else args.rate) * final_mrows * lf + FINAL_OVERHEAD_S

    report = dict(n_rows=int(len(y)), n_groups=int(len(G)), n_groups_pos=int((pos > 0).sum()), batches=binfo, hp=hp,
                  params=params, rounds=rounds, cv_rounds=cv_rounds, seeds_requested=list(args.seeds),
                  cv_seeds=list(args.cv_seeds), folds=args.folds, cls_weight=args.cls_weight, lightgbm=lgb.__version__,
                  hard_hours=args.hard_hours or None)
    report["baselines"] = {b: summarize_multi(group_metrics(X[:, COL[b]], y, gid, ckey), G) for b in BASELINES}
    if args.folds > 1:
        gfold = pd.Series(cv_fold_of(G["key"].astype(str), args.folds), index=G["gid"].to_numpy())
        rfold = gfold.reindex(gid).to_numpy()
        oof, folds_info = np.zeros(len(y)), []
        try:
            for f in range(args.folds):
                tr, te = (rfold != f) & has_pos, rfold == f
                t1 = time.time()
                dl = None if hard_end is None else hard_end - per_seed_est()
                Xt, yt, gt, wt = X[tr], y[tr], gid[tr], None if w is None else w[tr]
                bs = [fit_booster(Xt, yt, gt, params, cv_rounds, s, wt, deadline=dl) for s in args.cv_seeds]
                del Xt
                oof[te] = np.mean([b.predict(X[te], num_threads=int(params["num_threads"])) for b in bs], axis=0)
                t_fold = time.time() - t1
                measured.append(t_fold / (len(bs) * cv_rounds * max(tr.sum() / 1e6, 1e-6) * lf))
                folds_info.append(dict(fold=f, n_train=int(tr.sum()), n_eval=int(te.sum()), seconds=round(t_fold, 1)))
                log(f"CV фолд {f}: обучение {int(tr.sum()):,} строк, оценка {int(te.sum()):,}, {t_fold:.0f} с "
                    f"({measured[-1]:.3f} с/(раунд·млн))")
        except Overtime as e:
            report["cv_aborted"] = dict(error=str(e), folds_done=len(folds_info))
            log(f"CV оборван по сроку ({e}): фолдов {len(folds_info)} из {args.folds}; финал — без CV")
        report["cv_folds"] = folds_info
        if "cv_aborted" not in report:
            M = group_metrics(oof, y, gid, ckey)
            report["cv"] = summarize_multi(M, G)
            if args.oof:
                pd.DataFrame({"gid": gid, "ckey": ckey, "label": y, "oof": oof}).to_parquet(args.oof, index=False)
            report["ref"] = {}
            for spec in args.ref_oof or []:
                name, _, path = spec.partition("=")
                report["ref"][name] = ref_compare(path, M, G, y, gid, ckey)
            cv = report["cv"]
            log("CV:", json.dumps(cv["all"]), "| по классам поровну:", json.dumps(cv["cls_bal"]), "| sel:",
                json.dumps(cv["sel"]), "| fz:", json.dumps(report["baselines"]["fz"]["all"]))
            log("CV по классам:", json.dumps({k: round(v["mrr"], 4) for k, v in cv.items() if k.startswith("cls=")}),
                "| по батчам:", json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                                for kk, vv in v.items()} for k, v in cv.items()
                                            if k.startswith("batch=")}, ensure_ascii=False))
            for name, r in report["ref"].items():
                log(f"ориентир {name}:", json.dumps(r.get("error") or {k: r[k] for k in ("n_common", "all", "sel",
                                                                                           "cls_bal")},
                                                    ensure_ascii=False))
    Xp, yp, gp = X[has_pos], y[has_pos], gid[has_pos]
    wp = None if w is None else w[has_pos]
    del X
    boosters, seeds_done = [], []
    for i, s in enumerate(args.seeds):
        if boosters and hard_end is not None and time.time() + per_seed_est() > hard_end:
            report["final_truncated"] = dict(seeds_done=list(seeds_done), skipped=list(args.seeds[i:]))
            log(f"финал: сиды {list(args.seeds[i:])} не успевают к сроку {args.hard_hours} ч — бустеров {len(boosters)}")
            break
        t1 = time.time()
        boosters.append(fit_booster(Xp, yp, gp, params, rounds, s, wp))
        seeds_done.append(s)
        fin_s.append(time.time() - t1)
        log(f"финал: сид {s} — {fin_s[-1]:.0f} с")
    report["seeds"] = seeds_done
    report["gain_top"] = gain_top(boosters)
    report["seconds"] = round(time.time() - T0, 1)
    out = Path(args.out)
    write_ranker(out, params, rounds, boosters, seeds_done, report.get("cv"), report["n_rows"], report["n_groups"],
                 rows_paths, extra=dict(batches=[b["name"] for b in binfo] if binfo else None,
                                        hp={k: v for k, v in hp.items() if k in ("source", "config", "rounds", "reason",
                                                                                 "overrides", "params_extra")},
                                        cv_aborted=report.get("cv_aborted"), final_truncated=report.get("final_truncated")))
    Path(str(out) + ".json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    log(f"ранкер: {out} ({len(boosters)} бустеров × {rounds} раундов), {report['seconds']} с")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--rows", nargs="+", required=True, help="части rows_s*_p*.parquet (glob, ** допустим)")
    t.add_argument("--groups", nargs="+", required=True, help="groups_s*.parquet (glob)")
    t.add_argument("--out", required=True, help="pickle ранкера (рядом <out>.json — отчёт)")
    t.add_argument("--rounds", type=int, default=500)
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    t.add_argument("--folds", type=int, default=4, help="CV по структурам (1 — без CV)")
    t.add_argument("--cv-seeds", type=int, nargs="+", default=[0])
    t.add_argument("--cv-rounds", type=int, default=0, help="раундов в CV (0 — как --rounds)")
    t.add_argument("--cls-weight", default=None, help="веса строк по классу, напр. 1:1,2:1,3:1.5")
    t.add_argument("--params", default=None, help="JSON поверх DEFAULT_PARAMS")
    t.add_argument("--num-leaves", type=int, default=None, help="поверх DEFAULT_PARAMS (по умолчанию 63)")
    t.add_argument("--min-data-in-leaf", type=int, default=None, help="поверх DEFAULT_PARAMS (по умолчанию 40)")
    t.add_argument("--learning-rate", type=float, default=None, help="поверх DEFAULT_PARAMS (по умолчанию 0.03)")
    t.add_argument("--max-depth", type=int, default=None, help="поверх DEFAULT_PARAMS (по умолчанию -1 — без предела)")
    t.add_argument("--threads", type=int, default=0)
    t.add_argument("--oof", default=None, help="parquet OOF-скоров CV")
    # train_multi (multi_mode): любой из флагов ниже — путь train_multi; без них train прежний
    t.add_argument("--batches", nargs="+", default=None,
                   help="батчи симуляции: файл строк / групп — в батч, компонент пути которого — ИМЯ или ИМЯ-s<k> "
                        "(папка шарда <prefix>-s<k>); gid батча b += b·10⁹; отчёт ещё и по батчам")
    t.add_argument("--params-from-sweep", default=None,
                   help="e1rank_sweep.json (glob) кернела перебора: выбранная точка (num_leaves, min_data_in_leaf, "
                        "learning_rate, раунды) вместо DEFAULT_PARAMS и --rounds; нет файла или выбора — прежние")
    t.add_argument("--ref-oof", nargs="+", default=None,
                   help="ИМЯ=ПУТЬ (glob) OOF-ориентира (gid, ckey, label, oof) — разность MRR на общих группах батча 0")
    t.add_argument("--hard-hours", type=float, default=0.0,
                   help="срок от --started (0 — нет): обрыв CV, отброс сидов финала (≥ 1 бустер)")
    t.add_argument("--started", type=float, default=0.0, help="старт процесса-обёртки (epoch, с); 0 — сейчас")
    t.add_argument("--rate", type=float, default=RATE_S_PER_ROUND_MROW, help="с на раунд × млн строк до первого замера")
    w = sub.add_parser("sweep", help="перебор гиперпараметров по CV → финальный ранкер выбранного конфига")
    w.add_argument("--rows", nargs="+", required=True, help="части rows_s*_p*.parquet (glob, ** допустим)")
    w.add_argument("--groups", nargs="+", required=True, help="groups_s*.parquet (glob)")
    w.add_argument("--out", required=True, help="pickle финального ранкера (рядом <out>.json — отчёт как у train)")
    w.add_argument("--report", default=None, help="JSON перебора (по умолчанию <out>.sweep.json; рядом .csv — таблица)")
    w.add_argument("--leaves", type=int, nargs="+", default=list(SWEEP_LEAVES), help="num_leaves")
    w.add_argument("--min-data", type=int, nargs="+", default=list(SWEEP_MIN_DATA), help="min_data_in_leaf")
    w.add_argument("--lr-rounds", nargs="+", default=list(SWEEP_LR_ROUNDS),
                   help="темп:r1,r2,…[+e1,…] — сетка раундов темпа; точки после '+' (темп фазы 2) — только у "
                        "--extend-top лучших по фазе 1 (num_leaves, min_data_in_leaf)")
    w.add_argument("--extend-top", type=int, default=SWEEP_EXTEND_TOP,
                   help="скольким лучшим по фазе 1 (num_leaves, min_data_in_leaf) — точки '+' (0 — никому)")
    w.add_argument("--max-configs", type=int, default=SWEEP_MAX_CONFIGS)
    w.add_argument("--curve-step", type=int, default=500, help="ещё точки кривой через столько раундов (отчёт; 0 — нет)")
    w.add_argument("--folds", type=int, default=4, help="CV по структурам — те же фолды, что у train")
    w.add_argument("--cv-seed", type=int, default=0)
    w.add_argument("--select-cls", type=int, nargs="+", default=[1, 2], help="классы выборки выбора")
    w.add_argument("--select-mode", nargs="+", default=["np"], help="режимы выборки выбора")
    w.add_argument("--tie-tol", type=float, default=SWEEP_TIE_TOL, help="ничья: отставание от лучшей ≤ tie-tol → проще")
    w.add_argument("--tie-se", action="store_true",
                   help="ничья шире: отставание ≤ max(tie-tol, парная SE) (правило одной SE; у потолка метрики — почти "
                        "вся сетка, выбор уходит к самой простой точке)")
    w.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3], help="сиды финала")
    w.add_argument("--no-final", action="store_true", help="только перебор, без финального ранкера")
    w.add_argument("--params", default=None, help="JSON поверх DEFAULT_PARAMS для всех конфигов (без ключей сетки)")
    w.add_argument("--threads", type=int, default=0)
    w.add_argument("--oof", default=None, help="parquet OOF выбранной точки")
    w.add_argument("--ref-oof", default=None, help="OOF текущего ранкера (e1rank_oof.parquet) — строка-ориентир")
    w.add_argument("--budget-hours", type=float, default=8.25, help="бюджет планирования от --started")
    w.add_argument("--hard-hours", type=float, default=8.75, help="жёсткий срок: обрыв фолдов, отброс сидов финала")
    w.add_argument("--started", type=float, default=0.0, help="старт процесса-обёртки (epoch, с); 0 — сейчас")
    w.add_argument("--rate", type=float, default=RATE_S_PER_ROUND_MROW, help="с на раунд × млн строк до первого замера")
    c = sub.add_parser("check")
    c.add_argument("ranker")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "train":
        (train_multi if multi_mode(args) else train)(args)
    elif args.cmd == "sweep":
        sweep(args)
    else:
        check(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
