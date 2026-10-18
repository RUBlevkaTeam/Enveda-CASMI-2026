"""Офлайн-оценка вариантов финального слияния E006 на псевдотесте / бенчмарке (дамп кернела
`prepare_kaggle_e006.py --pseudo | --bench`).

Повторяет финальный проход E006 (rerank_row оверлея E005–E007): слияние двух списков по ключу метрики
(1/(KRR + r) + ALPHA/(KRR + r)), перестановка групп одной формулы по GLACIER (ICE-член выключен), запасной ICEBERG,
если GLACIER нет; дозаполнение хвоста (safe_extend). Ключи, формулы и ключи метрики SMILES — из дампа, модули
перестановки gl_fuse / ice_fuse — их исходники из дампа (те же, что работают на Kaggle). Сначала сверка: контроль
и вариант кернела должны совпасть с сабмитами прогона побайтно; дальше — сетка вариантов, MRR@25 официальной метрикой
по всем молекулам и по стратам (--strata КОЛОНКА; по умолчанию у псевдотеста — вкладчики MassBank).
Шаг 0 комбинатора изомеров (docs/isomer-combiner-plan.md §8): covered-only — перестановка групп формулы двигает только
членов со скором симулятора (_rerank_covered — исходник ячейки GL-COVERED из дампа, у старых дампов —
prepare_kaggle_e006.GL_COVERED_CELL), fill — пустая строка без Engine 2 получает OURS[:25]; отдельная таблица —
относительно варианта кернела.

Вся цепочка (docs/benchmark/research-replay.md, контракт K4 docs/benchmark-plan.md): Replay.final(theta) =
перестановка списка PubChem по ICE / GLACIER (ячейка ICEBERG, ветка PubChem: из pc_raw дампа при ICE_LAM / GL_LAM θ) →
гейт PubChem (ячейка 28: слоты, продвижение по S / популярности / rel) → опорный список (ячейки 30 + 33: fuse2 +
GLACIER, безопасный хвост) → финальная перестановка (ячейка 38: β OURS по веткам — GLACIER / без GLACIER (= OURS_NOGL)
/ пробелы, окно, covered, запасной ICE) → rank2 (ячейка E2RANK2) → предохранитель FILL. theta — словарь констант
(Replay.theta0() — константы дампа; этап A — ранговые, этап B — гейт PubChem), Replay.rr — RR@25 по молекулам,
Replay.verify — побайтная сверка theta0 со всем, что есть в дампе (список PubChem, prefusion, опорный список,
submission.csv, lists.final из pseudo_dump_final.json, ячейка rank2 как есть в песочнице), Replay.mask_check —
офлайн-контроль масок бенчмарка по ключу метрики (bench_mask.json, --mask).
Константа θ = константа ноутбука: gl_lam_final / ice_lam_fallback — GL_LAM / ICE_LAM целиком (и перестановка списка
PubChem; у старых дампов без pc_raw — только ячейки 30 / 38, supports['pc_reorder'] False). LIB_TAU при ICE_PC решает и
вход ICE (кандидаты PubChem молекул с lib_max < LIB_TAU), а скоров по другую сторону порога в дампе нет: θ с LIB_TAU вне
Replay.lib_tau_exact() — ValueError (supports['lib_tau'] False — LIB_TAU не подбирается).

  python scripts/pseudo_eval.py --dump pseudo_dump.json --answers answers.csv [--final-dump pseudo_dump_final.json]
      [--rank2 rank2] [--strata source_split] [--mask bench_mask.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.metric import reciprocal_ranks

SCRIPTS = Path(__file__).resolve().parent
# θ: этап A — ранговые константы финального слияния (переносятся на продакшн), этап B — гейт PubChem (сырые f·z пары
# моделей канала: переносятся, только если канал тот же); дополнительные — вне контракта K4
STAGE_A = ("alpha", "krr", "gl_lam_final", "ice_lam_fallback", "beta_gap", "beta_ice", "beta_gl", "window",
           "rank2_mode", "gl_without_ice", "covered")
STAGE_B = ("lib_tau", "rel_th", "rel_promo", "s_tau", "pop_tau", "slots")
EXTRA = ("ice_lam_gl", "cell19_ice", "fill")
# rank2: off — без хеджа; rank2 — ячейка E2RANK2 как есть (топ-1 Engine 2 вторым, дедупликация по score_key); rank3 —
# третьим; rank2_ident — вторым, сравнение и дедупликация по тождеству метрики; swap — первым (MODE 'swap' ячейки)
RANK2_MODES = ("off", "rank2", "rank3", "rank2_ident", "swap")
SLOTS_E006 = ((2, 4, 6, 8, 10), (4, 8, 12, 16, 20))       # SLOTS_AGG, SLOTS_GENTLE (ячейка настройки v3.6)
SLOT_SCHEDULES = {"e006": SLOTS_E006, "gentle": (SLOTS_E006[1], SLOTS_E006[1]), "aggressive": (SLOTS_E006[0],) * 2,
                  "dense": ((2, 3, 4, 5, 6), (2, 4, 6, 8, 10)), "sparse": ((4, 8, 12, 16, 20), (8, 16, 24)),
                  "none": ((), ())}


def _builder():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import prepare_kaggle_e006
    return prepare_kaggle_e006


def covered_rerank(src: str | None = None):
    """_rerank_covered из ячейки, которую встраивает prepare_kaggle_e006 (--gl-covered-only): тот же код, что
    на Kaggle. src — исходник ячейки из дампа (sources.gl_covered_cell); None — текущий сборщик."""
    g = {"print": lambda *a, **k: None}
    exec(compile(src or _builder().GL_COVERED_CELL, "gl_covered_cell", "exec"), g)
    return g["_rerank_covered"]


def load_module(name: str, src: str):
    """Модуль из исходника дампа — в памяти (без временных файлов), под своим именем в sys.modules."""
    mod = types.ModuleType(name)
    mod.__file__ = f"<dump:{name}>"
    sys.modules[name] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def merge_slots(base, base_keys, pc, pc_keys, slots, n=25):
    """merge ячейки 28 (v3.6): кандидаты PubChem вне ключей базы — в слоты slots, остальное — база по порядку."""
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def clean_answers(answers: pd.DataFrame, log=print) -> pd.DataFrame:
    """Без маркушевых структур (R-группы — не молекулы; официальная метрика их не разберёт)."""
    bad = answers.smiles.astype(str).str.contains(r"\*|\|", regex=True)
    if bad.any():
        log(f"исключены ответы с R-группами: {answers.molecule_id[bad].tolist()}")
    return answers[~bad].reset_index(drop=True)


def read_answers(path, log=print) -> pd.DataFrame:
    """answers.csv псевдотеста / bench_answers.csv (K1): molecule_id и cls — строки ('2b', а не число), weight —
    вес молекулы (нет колонки или пусто — 1); без маркушевых структур."""
    a = clean_answers(pd.read_csv(path, dtype={"molecule_id": str, "cls": str}), log=log)
    a["weight"] = pd.to_numeric(a["weight"], errors="coerce").fillna(1.0) if "weight" in a else 1.0
    return a


def wmean(rr, w) -> float:
    """Взвешенный MRR (вес 0 — молекула не в счёт, как страта enveda бенчмарка)."""
    w = np.asarray(w, dtype=float)
    return float((np.asarray(rr) * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


class Replay:
    def __init__(self, dump: dict, final_dump: dict | None = None, *, rank2_mode: str | None = None):
        self.d = dump
        self.L = dump["lists"]
        self.S = dump["smiles"]
        self.c = dump["consts"]
        self.meta = dump.get("meta") or {}
        if self.meta.get("keys_mode") == "offline" and not self.meta.get("keys_filled"):
            raise ValueError("ключи SMILES дампа не дозаполнены (keys_mode offline): "
                             "python scripts/pseudo_keys.py --dump <дамп>")
        src = dump.get("sources") or {}    # модули перестановки: на уровне модуля — только стандартная библиотека
        self.gl_fuse = load_module("gl_fuse", src["gl_fuse"])
        self.ms = {}
        self.ice_fuse = load_module("ice_fuse", src["ice_fuse"])
        self.covered = covered_rerank(src.get("gl_covered_cell"))
        # SMILES → ключ (score_key), формула (_form2), тождество метрики (json — один раз), ключ метрики
        self._key = {s: v.get("key") for s, v in self.S.items()}
        self._form = {s: v.get("formula") for s, v in self.S.items()}
        self._id = {s: (json.dumps(v["ident"]) if v.get("ident") else None) for s, v in self.S.items()}
        self._mk = {s: (v["ident"][0] if v.get("ident") else None) for s, v in self.S.items()}
        self.final_lists = ((final_dump or {}).get("lists") or {}).get("final")
        # rank2 упал в кернеле (обёртка --robust вернула submission.csv до rank2): в сабмите — список до rank2
        self.rank2_applied = (final_dump or {}).get("rank2_applied")
        self.mids = list(self.L["submission_reference.csv"])
        self.ice_fallback = self.c.get("ICE_FALLBACK") is not False      # None (нет в FACTORIAL_REPORT) — как E006
        self.ice_pc = self.c.get("ICE_PC") is not False                  # нет в старых дампах — E006: ICE_PC = True
        self.rank2_mode0 = rank2_mode or self._rank2_mode_of_dump()
        if self.rank2_mode0 not in RANK2_MODES:
            raise ValueError(f"rank2: {self.rank2_mode0!r} не из {RANK2_MODES}")
        pce1 = self.c.get("PC_E1") or {}
        pcl = self.L.get("pubchem") or {}
        promo_known = (self.c.get("PC_REL_PROMO") is not None or pce1.get("rel_promo") is not None
                       or not any(pcl.values()))
        raw, raw_fz = dump.get("pc_raw"), dump.get("pc_raw_fz")
        # f·z 1-го места для rel гейта: pc_meta.fz_top, иначе (как ячейка: p['pc_fz'][0] = исходный fz0) — pc_raw_fz[0]
        fz_known = all((dump.get("pc_meta") or {}).get(m, {}).get("fz_top") is not None or (raw_fz or {}).get(m)
                       for m, v in pcl.items() if v and m in (dump.get("pc_meta") or {}))
        pc_reorder = bool(isinstance(raw, dict) and isinstance(raw_fz, dict)
                          and all(m in raw and m in raw_fz for m, v in pcl.items() if v))
        self.supports = dict(
            gate=bool(promo_known and fz_known and "lib_max" in dump and "pc_meta" in dump
                      and all(k in self.L for k in ("base_tail", "pubchem"))),
            gate_base_keys="base_keys" in dump,           # без них ключи базы гейта — ключи SMILES дампа (≈ ключи пула)
            pc_reorder=pc_reorder,                        # перестановка списка PubChem при λ θ (pc_raw / pc_raw_fz)
            reference=all(k in self.L for k in ("fusion_overflow", "base_tail", "pubchem", "engine")),
            final=self.final_lists is not None)
        self.supports["lib_tau"] = not self.ice_pc or not any(self._pc_raw(m) for m in self.mids)
        self._memo: dict = {}
        self._acc: dict = {}
        self.answer_key_col: str | None = None              # колонка готовых ключей ответов (metric_key), None — RDKit
        self.answer_key_spot = 3                            # ответов вне таблицы дампа: ключ колонки сверяется с RDKit
        self._spot_done = 0

    @classmethod
    def from_path(cls, dump_path, final_path=None, **kw) -> "Replay":
        """Из файлов: дамп и итог после rank2 (по умолчанию — <имя дампа>_final.json рядом: pseudo_dump_final.json
        кернела, bench_dump_final.json склейки pseudo_keys; иначе pseudo_dump_final.json той же папки, если есть)."""
        p = Path(dump_path)
        cand = [Path(final_path)] if final_path else [p.with_name(p.stem + "_final.json"),
                                                      p.with_name("pseudo_dump_final.json")]
        fpath = next((c for c in cand if c.is_file()), None)
        if final_path and fpath is None:
            raise FileNotFoundError(final_path)
        return cls(json.load(open(p)), json.load(open(fpath)) if fpath else None, **kw)

    def _rank2_mode_of_dump(self) -> str:
        if self.rank2_applied is False:                    # ячейка rank2 упала: сабмит — список до rank2
            return "off"
        if "RANK2_MODE" in self.c:                         # новый дамп: None — сборка без --e2rank2
            return self.c["RANK2_MODE"] or "off"
        cell = (self.d.get("sources") or {}).get("e2rank2_cell")
        m = re.search(r"^\s*MODE = '(\w+)'", cell or "", re.M)
        return m.group(1) if m else "off"                  # старый дамп: неизвестно — без хеджа (--rank2 в CLI)

    def _pc_raw(self, mid) -> list:
        """Список PubChem раннера до перестановки ICE / GL (pc_raw; без него — список дампа)."""
        src = self.d["pc_raw"] if self.supports["pc_reorder"] else self.L.get("pubchem") or {}
        return list(src.get(mid) or [])

    # ---- таблицы SMILES -------------------------------------------------------------------------------------------
    def ident(self, s):
        return self._id.get(s)

    def key(self, s):
        return self._key.get(s) or s

    def form(self, s):
        return self._form.get(s) or s

    def fuse(self, lists_weights, limit, krr=None):
        """metric_fusion E006 на любом числе списков: один голос на ключ метрики в каждом списке."""
        krr = self.c["KRR"] if krr is None else krr
        scores, reps = {}, {}
        for cands, w in lists_weights:
            seen = set()
            for c in cands:
                k = self.ident(c)
                if k is None or k in seen:
                    continue
                seen.add(k)
                scores[k] = scores.get(k, 0.0) + w / (krr + len(seen))
                reps.setdefault(k, c)
        order = sorted(scores, key=lambda k: -scores[k])[:limit]
        return [reps[k] for k in order], [scores[k] for k in order]

    def safe_extend(self, original, extra, limit=25):
        out, seen = [], set()
        for s in list(original) + list(extra):
            s = str(s).strip(); k = self.ident(s)
            if k is not None and k not in seen:
                seen.add(k); out.append(s)
                if len(out) == limit:
                    break
        return out

    def finite(self, scores, cands):
        """_finite_coverage оверлея: скор по SMILES, при None — по ключу."""
        n = 0
        for s in cands:
            v = scores.get(s)
            if v is None:
                v = scores.get(self.key(s))
            try:
                n += v is not None and math.isfinite(float(v))
            except (TypeError, ValueError):
                pass
        return n

    def covered_multi(self, cands, keys, scores, forms, sims, lams, tag="replay"):
        """covered-only с несколькими скорами (ICE + GLACIER [+ MSNet]): в группе формулы покрыт член со скором хотя бы
        одного симулятора; группа переставляется, если какой-то скор покрывает >= 2 членов; слитый скор — как
        gl_fuse.rerank_multi (z по группе, непокрытым z = 0, сетка tie_eps при >= 2 действующих скорах), но покрытые
        переставляются только между своими слотами. Один скор — ровно _rerank_covered ячейки; полное покрытие —
        ровно rerank_multi."""
        use = [(s, float(l)) for s, l in zip(sims, lams) if s]
        if len(use) == 1:
            return self.covered(cands, keys, scores, forms, use[0][0], use[0][1], tag=tag)
        n = len(cands)
        order = list(range(n))
        if n == 0 or not use:
            return order
        z = self.gl_fuse._z

        def val(sim, i):
            v = sim.get(cands[i])
            if v is None:
                v = sim.get(keys[i])
            try:
                return float(v) if v is not None and math.isfinite(float(v)) else None
            except (TypeError, ValueError):
                return None

        groups = {}
        for i in range(n):
            groups.setdefault(forms[i], []).append(i)
        for idx in groups.values():
            if len(idx) < 2:
                continue
            cols = [([val(s, i) for i in idx], lam) for s, lam in use]
            cnt = [sum(x is not None for x in v) for v, _ in cols]
            if max(cnt) < 2:
                continue
            cov = [k for k in range(len(idx)) if any(v[k] is not None for v, _ in cols)]
            fused = z([scores[i] for i in idx])
            n_act = 0
            for (v, lam), c in zip(cols, cnt):
                if c >= 2:
                    fused = [a + lam * b for a, b in zip(fused, z(v))]
                    n_act += 1
            if n_act >= 2:
                fused = [round(x / 1e-9) for x in fused]
            for k, src in zip(cov, sorted(cov, key=lambda k: (-fused[k], k))):
                order[idx[k]] = idx[src]
        return order

    # ---- ячейка 38: финальная перестановка (rerank_row оверлея E005–E007) -----------------------------------------
    def row(self, mid, *, window=40, ice_fallback=True, alpha=None, gl_lam=None, ice_lam_final=0.0,
            ours_beta=0.0, ours_scope="none", ms_lam=0.0, ms_scope="none", covered=None, fill_ours=False,
            krr=None, ice_lam=None, beta_gl=None, beta_ice=None, beta_gap=None, gl_without_ice=False,
            first=None, original=None):
        """Финальный список молекулы. ours_scope: 'none' | 'gap' (только без GLACIER и конечных ICE) | 'all' — прежний
        интерфейс; β по веткам (перекрывают его): beta_gl — молекулы с GLACIER (OURS_ALL_BETA), beta_ice — без GLACIER
        (OURS_ALL_BETA или OURS_NOGL_BETA: голос до запасного ICE), beta_gap — пробелы (OURS_GAP_BETA: без GLACIER и без
        конечных ICE среди кандидатов окна, заменяет слияние beta_ice), как ячейка с патчами OURS-GAP / OURS-ALL.
        ms_scope (скоры MSNet, вес ms_lam в перестановке групп одной формулы): 'none' | 'glacier' (слагаемым к GLACIER)
        | 'gap' (единственным пересчётом у молекул без GLACIER и ICE) | 'all' (везде).
        Шаг 0: covered — None | 'gl' (covered-only только у GLACIER) | 'final' (и у запасного ICE, как
        --gl-covered-only final; контроль ice_fallback=False — тоже covered, как ячейка оверлея); ice_lam_final > 0 —
        ICE слагаемым к GLACIER (с covered — covered_multi); fill_ours — молекула без Engine 2 и без настоящих
        кандидатов (только 'CCO') получает OURS[:25] (только вариант, как ноутбук). gl_without_ice — ветка GLACIER и без
        ICE (в ноутбуке нужны оба: `if ice and gl`). first / original — список до слияния и опорный список (по
        умолчанию из дампа); krr / ice_lam — KRR и ICE_LAM запасного ICE (по умолчанию из дампа)."""
        alpha = self.c["ALPHA"] if alpha is None else alpha
        gl_lam = self.c["GL_LAM"] if gl_lam is None else gl_lam
        ice_lam = self.c["ICE_LAM"] if ice_lam is None else ice_lam
        krr = self.c["KRR"] if krr is None else krr
        if beta_gl is None and beta_ice is None and beta_gap is None:   # прежний интерфейс ours_beta + ours_scope
            b = ours_beta if ours_beta and ours_beta > 0 else 0.0
            beta_gl = beta_ice = b if ours_scope == "all" else 0.0
            beta_gap = b if ours_scope == "gap" else 0.0
        beta_gl, beta_ice, beta_gap = beta_gl or 0.0, beta_ice or 0.0, beta_gap or 0.0
        original = list(self.L["submission_reference.csv"][mid] if original is None else original)
        first = [s for s in (self.L["prefusion"].get(mid, []) if first is None else first) if s and s != "CCO"]
        eng = self.L["engine"].get(mid) or []
        ours = self.L["ours"].get(mid) or []
        if not eng:
            if fill_ours and ice_fallback and ours and not [s for s in original if s.strip() and s.strip() != "CCO"]:
                return self.safe_extend(list(ours)[:25], []) or original
            return original
        ice = self.d["ice"].get(mid, {}) or {}
        gl = self.d["gl"].get(mid, {}) or {}
        base = [(first, 1.0), (eng, alpha)]
        cands, scores = self.fuse(base, window, krr)
        b_all = beta_gl if gl else beta_ice
        if ice_fallback and b_all > 0 and ours:          # OURS-ALL / OURS-NOGL: третий голос до перестановки
            cands, scores = self.fuse(base + [(ours, b_all)], window, krr)
        keys = [self.key(s) for s in cands]; forms = [self.form(s) for s in cands]
        ms = self.ms.get(mid, {}) if ms_lam > 0 else {}
        if gl and (ice or gl_without_ice):
            extra = [ms] if ms and ms_scope in ("glacier", "all") else []
            sims = [ice if ice_lam_final else {}, gl] + extra
            lams = [ice_lam_final or self.c["ICE_LAM"], gl_lam] + [ms_lam] * len(extra)
            if covered:
                o = self.covered_multi(cands, keys, scores, forms, sims, lams)
            else:
                o = self.gl_fuse.rerank_multi(cands, keys, scores, forms, sims, lams, top_n=len(cands))
            cands = [cands[i] for i in o]
        elif ice_fallback and not gl and beta_gap > 0 and ours and not self.finite(ice, cands):
            cands, scores = self.fuse(base + [(ours, beta_gap)], window, krr)   # OURS-GAP
            if ms and ms_scope in ("gap", "all") and not self.finite(ice, cands):
                keys = [self.key(s) for s in cands]; forms = [self.form(s) for s in cands]
                o = self.gl_fuse.rerank_multi(cands, keys, scores, forms, [ms], [ms_lam], top_n=len(cands))
                cands = [cands[i] for i in o]
        elif ms and not gl and ms_scope in ("gap", "all") and not self.finite(ice, cands):
            o = self.gl_fuse.rerank_multi(cands, keys, scores, forms, [ms], [ms_lam], top_n=len(cands))
            cands = [cands[i] for i in o]
        elif ice_fallback and ice and not gl:
            if covered == "final":
                o = self.covered(cands, keys, scores, forms, ice, ice_lam, tag="replay_ice")
            else:
                o = self.ice_fuse.rerank(cands, keys, scores, forms, ice, lam=ice_lam, top_n=len(cands))
            cands = [cands[i] for i in o]
        return self.safe_extend(cands[:25], cands[25:] + original) if cands else original

    def run(self, **kw):
        return {m: self.row(m, **kw) for m in self.L["submission_reference.csv"]}

    def branches(self) -> dict:
        """Ветка финальной перестановки при θ0 (страты подбора): no_engine | glacier | ice | gap | unrescored."""
        out, th0 = {}, self.theta0()
        for m in self.mids:
            if not self.L["engine"].get(m):
                out[m] = "no_engine"
                continue
            ice, gl = self.d["ice"].get(m) or {}, self.d["gl"].get(m) or {}
            first = [s for s in self.L["prefusion"].get(m, []) if s and s != "CCO"]
            cands, _ = self.fuse([(first, 1.0), (self.L["engine"][m], th0["alpha"])], th0["window"], th0["krr"])
            out[m] = ("glacier" if ice and gl else "unrescored" if gl else "ice" if self.finite(ice, cands)
                      else "gap")
        return out

    # ---- θ ----------------------------------------------------------------------------------------------------------
    def theta0(self) -> dict:
        """Константы прогона (consts дампа; нет константы или None — значение сборки E006 по умолчанию; 0, пустые слоты
        и False — значения прогона)."""
        c, pce1 = self.c, self.c.get("PC_E1") or {}

        def cv(name, default, alt=None):
            v = c.get(name)
            v = pce1.get(alt) if v is None and alt else v
            return default if v is None else v

        b_all = float(c.get("OURS_ALL_BETA") or 0.0)
        return dict(
            alpha=float(c["ALPHA"]), krr=float(c["KRR"]), gl_lam_final=float(c["GL_LAM"]),
            ice_lam_fallback=float(c["ICE_LAM"]), beta_gap=float(c.get("OURS_GAP_BETA") or 0.0),
            beta_ice=float(b_all or c.get("OURS_NOGL_BETA") or 0.0), beta_gl=b_all, window=int(cv("WINDOW", 40)),
            rank2_mode=self.rank2_mode0, gl_without_ice=False, covered=c.get("GL_COVERED_ONLY") or None,
            lib_tau=float(c["LIB_TAU"]), rel_th=float(cv("REL_TH", 600.0, "rel_th")),
            rel_promo=float(cv("PC_REL_PROMO", 250.0, "rel_promo")),
            s_tau=float(cv("S_TAU", 6.0)), pop_tau=float(cv("POP_TAU", 5.0)),
            slots=[list(cv("SLOTS_AGG", SLOTS_E006[0])), list(cv("SLOTS_GENTLE", SLOTS_E006[1]))],
            ice_lam_gl=0.0, cell19_ice=bool(c.get("CELL19_ICE")), fill=bool(c.get("FILL_EMPTY_OURS")))

    def lib_tau_exact(self) -> tuple[float, float]:
        """(lo, hi): LIB_TAU в (lo, hi] переигрывается точно. При ICE_PC порог решает и вход ICE / GLACIER (кандидаты
        PubChem молекул с lib_max < LIB_TAU скорятся и переставляют список канала), а скоров по другую сторону порога в
        дампе нет — молекула со списком PubChem не должна менять сторону; внутри интервала гейт не меняется вовсе.
        Без ICE_PC — (−∞, ∞)."""
        if not self.ice_pc:
            return -math.inf, math.inf
        t0 = float(self.c["LIB_TAU"])
        v = [float(self.d.get("lib_max", {}).get(m) or 0.0) for m in self.mids if self._pc_raw(m)]
        return max((x for x in v if x < t0), default=-math.inf), min((x for x in v if x >= t0), default=math.inf)

    def _theta(self, theta: dict | None) -> dict:
        th = self.theta0()
        if theta:
            bad = sorted(set(theta) - set(th))
            if bad:
                raise KeyError(f"неизвестные ключи θ: {bad}; есть {sorted(th)}")
            th.update(theta)
        if th["rank2_mode"] not in RANK2_MODES:
            raise ValueError(f"rank2_mode {th['rank2_mode']!r} не из {RANK2_MODES}")
        if isinstance(th["slots"], str):
            th["slots"] = SLOT_SCHEDULES[th["slots"]]
        th["slots"] = tuple(tuple(int(p) for p in s) for s in th["slots"])
        th["covered"] = None if th["covered"] in (None, False, "", "off", "none") else th["covered"]
        if th["covered"] not in (None, "gl", "final"):
            raise ValueError(f"covered {th['covered']!r} не из None / 'gl' / 'final'")
        if float(th["lib_tau"]) != float(self.c["LIB_TAU"]):
            lo, hi = self.lib_tau_exact()
            if not lo < float(th["lib_tau"]) <= hi:
                t0, t = float(self.c["LIB_TAU"]), float(th["lib_tau"])
                n = sum(1 for m in self.mids if self._pc_raw(m)
                        and min(t0, t) <= float(self.d["lib_max"].get(m) or 0.0) < max(t0, t))
                raise ValueError(f"LIB_TAU {t} не переигрывается: у {n} молекул со списком PubChem lib_max между "
                                 f"θ0 {t0} и θ — их вход ICE / GLACIER (ICE_PC) в дампе по другую сторону порога; "
                                 f"точно — LIB_TAU в ({lo}, {hi}], где гейт не меняется (supports['lib_tau'] False)")
        return th

    def _gate_params(self, th):
        """Константы списка до слияния: пороги гейта и (с pc_raw) λ перестановки списка PubChem."""
        lam = (float(th["ice_lam_fallback"]), float(th["gl_lam_final"])) if self.supports["pc_reorder"] else ()
        return tuple(th[k] for k in STAGE_B) + lam

    @staticmethod
    def _ref_params(th):
        c19 = bool(th["cell19_ice"])            # ICE в ячейке 30 (CELL19_ICE): тогда и ICE_LAM
        return th["alpha"], th["krr"], th["gl_lam_final"], c19, float(th["ice_lam_fallback"]) if c19 else None

    # ---- ячейка ICEBERG (m7: 24), ветка PubChem: перестановка списка канала по ICE / GLACIER -------------------------
    def pc_row(self, mid, *, ice_lam, gl_lam, lib_tau) -> list:
        """Список PubChem молекулы, как его видят гейт и безопасный хвост: список раннера (pc_raw — pc_lists.json),
        группы одной формулы в топ-25 переставлены по z(f·z) + ICE_LAM z(ICE) (ice_fuse.rerank), при GLACIER — по
        gl_fuse.rerank_multi с [ICE_LAM, GL_LAM]; только у молекул с lib_max < LIB_TAU (ICE_PC: pc_form) и скорами ICE;
        сбой перестановки — порядок раннера (gl_rerank — порядок ICE), как в ячейке. Без pc_raw — список дампа
        (переставлен при λ θ0)."""
        if not self.supports["pc_reorder"]:
            return list(self.L["pubchem"].get(mid) or [])
        pc = self._pc_raw(mid)
        ice = self.d["ice"].get(mid) or {}
        lm = self.d["lib_max"].get(mid)
        if not (pc and ice and self.ice_pc and lm is not None and float(lm) < lib_tau):
            return pc
        keys, forms = [self._key.get(s) for s in pc], [self.form(s) for s in pc]
        fz = list(self.d["pc_raw_fz"].get(mid) or [])
        try:
            o = self.ice_fuse.rerank(pc, keys, fz, forms, ice, lam=ice_lam, top_n=25)
            gl = self.d["gl"].get(mid) or {}
            if gl:
                try:
                    o = self.gl_fuse.rerank_multi(pc, keys, fz, forms, [ice, gl], [ice_lam, gl_lam], top_n=25)
                except Exception:
                    pass
        except Exception:
            return pc
        return [pc[i] for i in o]

    def pc_lists(self, theta: dict | None = None) -> dict:
        """{mid: список PubChem} при λ и LIB_TAU θ."""
        th = self._theta(theta)
        kw = dict(ice_lam=float(th["ice_lam_fallback"]), gl_lam=float(th["gl_lam_final"]), lib_tau=float(th["lib_tau"]))
        return self._memo_get(("pc", *kw.values()), lambda: {m: self.pc_row(m, **kw) for m in self.mids})

    # ---- ячейка 28: гейт PubChem ----------------------------------------------------------------------------------
    def gate_row(self, mid, *, lib_tau, rel_th, rel_promo, s_tau, pop_tau, slots, pc=None) -> tuple[list, str]:
        """(список до слияния двух движков, исход гейта): база = BASE (base_tail[:25] и его ключи пула), PubChem — pc
        (по умолчанию список дампа — после перестановки ICE / GL при λ θ0), пороги — аргументы."""
        smis = list(self.L["base_tail"].get(mid) or [])[:25]
        bk = (self.d.get("base_keys") or {}).get(mid)
        keys = list(bk)[:25] if bk is not None else [self._key.get(s) for s in smis]
        lib_max = float(self.d["lib_max"].get(mid, 0.0) or 0.0)
        pc = list(self.L["pubchem"].get(mid) or []) if pc is None else list(pc)
        meta = self.d["pc_meta"].get(mid)
        if meta is None or not pc:
            final, why = smis, "no_pc"
        elif lib_max >= lib_tau:
            final, why = smis, "untouched"
        else:
            bp = meta.get("best_pool_fz")
            bp = float(bp) if bp is not None else float("nan")
            top = meta.get("fz_top")
            if top is None:                   # ячейка: p['pc_fz'][0] — f·z исходного 1-го места (fz0 перестановки)
                top = ((self.d.get("pc_raw_fz") or {}).get(mid) or [float("nan")])[0]
            rel = (float(top) - bp) if math.isfinite(bp) else 1e9
            agg, gentle = slots
            sl = agg if rel > rel_th else gentle
            why = "aggressive" if rel > rel_th else "gentle"
            pk = [self._key.get(s) for s in pc]
            S, pop = meta.get("S"), float(meta.get("top_pop") or 0.0)
            usual = merge_slots(smis, keys, pc, pk, sl)
            if (S is not None and float(S) > s_tau and pop >= pop_tau) or rel > rel_promo:
                final, why = ([pc[0]] + [x for x in usual if x != pc[0]])[:25], why + "+promoted"
            else:
                final = usual
        return list((final or ["CCO"])[:25]), why

    def gate_lists(self, theta: dict | None = None) -> tuple[dict, dict]:
        """({mid: список до слияния}, счётчики как 'merge stats' ячейки 28) при порогах θ и списках PubChem при λ θ
        (пересчёт гейта всегда)."""
        th = self._theta(theta)
        kw = {k: th[k] for k in STAGE_B}
        pcs = self.pc_lists(th)
        out, st = {}, dict(untouched=0, gentle=0, aggressive=0, no_pc=0, promoted=0)
        for m in self.mids:
            out[m], why = self.gate_row(m, pc=pcs[m], **kw)
            for w in why.split("+"):
                st[w] += 1
        return out, st

    # ---- ячейки 30 + 33: fuse2 + GLACIER, безопасный хвост ------------------------------------------------------------
    def reference_row(self, mid, pre, *, alpha, krr, gl_lam, cell19_ice=False, ice_lam=None,
                      pc=None) -> tuple[list, list | None]:
        """(опорный список submission_reference, хвост слияния 26–40 или None без Engine 2) из списка до слияния pre;
        pc — список PubChem хвоста (по умолчанию из дампа), ice_lam — ICE_LAM ячейки 30 (по умолчанию из дампа)."""
        ice_lam = self.c["ICE_LAM"] if ice_lam is None else ice_lam
        vs = [x for x in pre if x and x != "CCO"]
        eng = list(self.L["engine"].get(mid) or [])
        ovf = None
        if eng:
            ek = (self.d.get("eng_keys") or {}).get(mid)
            ek = list(ek) if ek is not None else [self._key.get(s) for s in eng]
            sc, rep = {}, {}
            for r, s in enumerate(vs, 1):
                k = self._key.get(s) or s
                sc[k] = sc.get(k, 0.0) + 1.0 / (krr + r); rep.setdefault(k, s)
            for r, (s, k) in enumerate(zip(eng, ek), 1):
                if not k:
                    continue
                sc[k] = sc.get(k, 0.0) + alpha / (krr + r); rep.setdefault(k, s)
            order = sorted(sc, key=lambda k: -sc[k])[:40]
            fsm, fk, fsc = [rep[k] for k in order], order, [sc[k] for k in order]
            ice = self.d["ice"].get(mid, {}) or {}
            if ice:
                forms = [self.form(x) for x in fsm]
                o = self.ice_fuse.rerank(fsm, fk, fsc, forms, ice if cell19_ice else {}, lam=ice_lam, top_n=len(fsm))
                g = self.d["gl"].get(mid, {}) or {}
                if g:
                    o = self.gl_fuse.rerank_multi(fsm, fk, fsc, forms, [ice if cell19_ice else {}, g],
                                                  [ice_lam, gl_lam], top_n=len(fsm))
                fsm = [fsm[i] for i in o]
            ovf = list(fsm[25:])
            vs = fsm[:25]
        clean = self.safe_extend(vs[:25] or ["CCO"], [])
        pc = list(self.L["pubchem"].get(mid) or []) if pc is None else list(pc)
        extras = (ovf or []) + list(self.L["base_tail"].get(mid) or []) + eng + pc
        return self.safe_extend(clean, extras), ovf

    def reference_lists(self, pre: dict, theta: dict | None = None) -> tuple[dict, dict]:
        th = self._theta(theta)
        alpha, krr, gl_lam, c19, ice_lam = self._ref_params(th)
        pcs = self.pc_lists(th)
        ref, ovf = {}, {}
        for m in self.mids:
            ref[m], o = self.reference_row(m, pre.get(m) or ["CCO"], alpha=alpha, krr=krr, gl_lam=gl_lam,
                                           cell19_ice=c19, ice_lam=ice_lam, pc=pcs[m])
            if o is not None:
                ovf[m] = o
        return ref, ovf

    # ---- вся цепочка ----------------------------------------------------------------------------------------------
    def _memo_get(self, key, fn):
        if key not in self._memo:
            if len(self._memo) > 8:
                self._memo.clear()
            self._memo[key] = fn()
        return self._memo[key]

    def pre_rank2(self, theta: dict | None = None, *, recompute: bool = False) -> dict:
        """Сабмит до rank2 при θ: гейт → опорный список → финальная перестановка. Списки до слияния и опорный — из
        дампа, пока их константы равны θ0 (recompute=True — пересчёт всегда)."""
        th, th0 = self._theta(theta), self._theta(None)
        gp, rp = self._gate_params(th), self._ref_params(th)
        if gp == self._gate_params(th0) and not recompute:
            pre, pre_dump = self.L["prefusion"], True
        else:
            if not self.supports["gate"]:
                raise ValueError("гейт PubChem этого дампа не повторяется (нет PC_REL_PROMO / pc_meta / base_tail)")
            pre, pre_dump = self._memo_get(("gate", gp), lambda: self.gate_lists(th)[0]), False
        if pre_dump and rp == self._ref_params(th0) and not recompute:
            ref = self.L["submission_reference.csv"]
        else:
            if not self.supports["reference"]:
                raise ValueError("опорный список этого дампа не повторяется (нет fusion_overflow / base_tail / pubchem)")
            ref = self._memo_get(("ref", gp, rp, recompute), lambda: self.reference_lists(pre, th)[0])
        kw = self.row_kw(th)
        return {m: self.row(m, first=pre.get(m) or [], original=ref[m], **kw) for m in self.mids}

    def row_kw(self, theta: dict | None = None) -> dict:
        """Аргументы row (финальная перестановка ячейки 38) при θ: окно, KRR / ALPHA, λ, β по веткам, covered, fill."""
        th = self._theta(theta)
        return dict(window=int(th["window"]), ice_fallback=self.ice_fallback, alpha=th["alpha"], krr=th["krr"],
                    gl_lam=th["gl_lam_final"], ice_lam=th["ice_lam_fallback"], ice_lam_final=th["ice_lam_gl"],
                    beta_gl=th["beta_gl"], beta_ice=th["beta_ice"], beta_gap=th["beta_gap"],
                    gl_without_ice=bool(th["gl_without_ice"]), covered=th["covered"], fill_ours=bool(th["fill"]))

    # ---- ячейка E2RANK2 и предохранитель FILL -------------------------------------------------------------------------
    def _keyp(self, s):
        if not isinstance(s, str) or not s or s == "CCO":
            return None
        return self._key.get(s) or None

    def _identp(self, s):
        if not isinstance(s, str) or not s or s == "CCO":
            return None
        return self._id.get(s)

    def rank2(self, lst, eng, mode="rank2") -> tuple[list, str]:
        """Хедж E2RANK2 (antriksharya): топ-1 Engine 2, если его ключ ≠ ключу 1-го места, вставляется вторым (rank3 —
        третьим, swap — первым), дубли по ключу убираются, список режется до 25. → (список, исход как счётчики ячейки)."""
        if mode == "off":
            return list(lst), "off"
        kp = self._identp if mode == "rank2_ident" else self._keyp
        toks = [t for t in lst if t]
        r1 = toks[0] if toks else "CCO"
        x = [s for s in (eng or []) if s and s != "CCO"]
        if not x:
            return list(lst), "x1_missing"
        kx = kp(x[0])
        if kx is None:
            return list(lst), "x1_invalid"
        if kx == kp(r1):
            return list(lst), "same_as_r1"
        pos = 2 if mode in ("rank2", "rank2_ident") else 3 if mode == "rank3" else 1
        new = toks[:pos - 1] + [x[0]] + toks[pos - 1:]
        seen, out = set(), []
        for t in new:
            k = kp(t) or t
            if k not in seen:
                seen.add(k); out.append(t)
        return out[:25], "guess"

    def fill_guard(self, lists: dict) -> tuple[dict, int]:
        """Ячейка FILL-EMPTY-OURS (последняя): строка без настоящих кандидатов → OURS[:25] (safe_extend)."""
        out, n = {}, 0
        for m, v in lists.items():
            ours = self.L["ours"].get(m)
            if ours and not [t for t in v if t.strip() and t.strip() != "CCO"]:
                f = self.safe_extend(list(ours)[:25], [])
                if f:
                    v, n = f, n + 1
            out[m] = v
        return out, n

    def post(self, lists: dict, mode: str = "rank2", fill: bool = False) -> tuple[dict, dict]:
        """rank2 + предохранитель FILL после него (как в ноутбуке) → (итоговые списки, счётчики)."""
        st = dict(rows=0, x1_missing=0, x1_invalid=0, same_as_r1=0, guess=0)
        out = {}
        for m, v in lists.items():
            out[m], why = self.rank2(v, self.L["engine"].get(m) or [], mode)
            st["rows"] += 1
            if why != "off":
                st[why] += 1
        if fill:
            out, st["fill_ours_rows"] = self.fill_guard(out)
        return out, st

    def final(self, theta: dict | None = None) -> dict:
        """Итоговый сабмит при θ (вся цепочка, после rank2 и FILL): {mid: [SMILES]}."""
        th = self._theta(theta)
        return self.post(self.pre_rank2(th), th["rank2_mode"], bool(th["fill"]))[0]

    def rank2_cell(self, lists: dict, src: str | None = None, workdir: str | None = None) -> tuple[dict, dict]:
        """Ячейка rank2 как есть (исходник из дампа, у старых — E2RANK2_CELL сборщика) на списках lists в песочнице:
        временная папка с submission.csv / sample_submission.csv, ENG из дампа, chem.score_key = ключ дампа (RDKit
        нужен ячейке для MolFromSmiles), IS_RERUN = False (обёртка --robust не глотает ошибку). → (списки, счётчики
        probe_applied)."""
        src = src or (self.d.get("sources") or {}).get("e2rank2_cell") or _builder().E2RANK2_CELL
        mids, miss = list(lists), []

        def score_key(s):
            if s not in self._key:
                miss.append(s)
            return self._key.get(s)

        with tempfile.TemporaryDirectory(dir=workdir) as wd:
            pd.DataFrame({"molecule_id": mids, "smiles": [";".join(lists[m]) for m in mids]}).to_csv(
                os.path.join(wd, "submission.csv"), index=False)
            pd.DataFrame({"molecule_id": mids, "smiles": "CCO"}).to_csv(os.path.join(wd, "sample_submission.csv"),
                                                                        index=False)
            g = dict(pd=pd, os=os, json=json, COMP=wd, IS_RERUN=False, print=lambda *a, **k: None,
                     ENG={m: {"smiles": list(self.L["engine"].get(m) or [])} for m in mids},
                     chem=types.SimpleNamespace(score_key=score_key))
            cwd = os.getcwd()
            os.chdir(wd)
            try:
                exec(compile(src, "e2rank2_cell", "exec"), g)
            finally:
                os.chdir(cwd)
            out = pd.read_csv(os.path.join(wd, "submission.csv"), dtype=str, keep_default_na=False)
            st = json.load(open(os.path.join(wd, "probe_applied.txt")))
        assert not miss, f"ячейке rank2 нужны SMILES вне дампа: {miss[:3]}"
        return {str(m): str(s).split(";") for m, s in zip(out.molecule_id, out.smiles)}, st

    # ---- метрика --------------------------------------------------------------------------------------------------
    def accept(self, answers: pd.DataFrame) -> list:
        """Множества допустимых ключей метрики ответов (ключ ответа — e006_key = официальная канонизация, кэш KEY_CACHE;
        с answer_key_col — готовый ключ из этой колонки у ответа из одного SMILES: без RDKit, ~1 с на крупный NP).
        Готовый ключ сверяется: с ключом метрики дампа (SMILES ответа среди кандидатов — даром), с KEY_CACHE и у первых
        answer_key_spot прочих — с e006_key (RDKit); расхождение — ValueError (устаревший или запасной ключ колонки)."""
        out = []
        col = answers[self.answer_key_col] if self.answer_key_col else pd.Series([None] * len(answers))
        for mid, sm, ak in zip(answers.molecule_id, answers.smiles.astype(str), col):
            if sm not in self._acc:
                alts = [x for x in sm.split(",") if x]
                if isinstance(ak, str) and ak and len(alts) == 1:
                    a = alts[0]
                    want = self._mk.get(a) or KEY_CACHE.get(a)
                    if want is None and self._spot_done < self.answer_key_spot:
                        self._spot_done += 1
                        want = e006_key(a)                   # None — SMILES не разбирается: ключ колонки как есть
                    if want is not None and want != ak:
                        raise ValueError(f"{mid}: {self.answer_key_col} {ak} ≠ ключу метрики SMILES ответа {want} "
                                         f"(официальная канонизация v14)")
                    KEY_CACHE.setdefault(a, ak)
                acc = set()
                for a in alts:
                    if a not in KEY_CACHE:
                        KEY_CACHE[a] = e006_key(a)
                    if KEY_CACHE[a]:
                        acc.add(KEY_CACHE[a])
                if not acc:
                    raise ValueError(f"не разбирается SMILES ответа для {mid}: {sm!r}")
                self._acc[sm] = acc
            out.append(self._acc[sm])
        return out

    def rr(self, final: dict, answers: pd.DataFrame) -> np.ndarray:
        """RR@25 по молекулам answers (в их порядке): ключ метрики кандидата — ident дампа (= официальная
        канонизация), вне дампа — KEY_CACHE / e006_key. Молекула дампа без списка в final — ValueError (неполный
        итог); молекула вне дампа — 0, как в официальной метрике (CLI сверяет, что все ответы есть в дампе)."""
        mids = set(self.mids)
        lost = [m for m in answers.molecule_id if m in mids and m not in final]
        if lost:
            raise ValueError(f"в итоге нет молекул дампа: {len(lost)}, напр. {lost[:3]}")
        out = np.zeros(len(answers))
        for i, (mid, acc) in enumerate(zip(answers.molecule_id, self.accept(answers))):
            guesses = [g for g in (str(x).strip() for x in final.get(mid, [])) if g]
            if len(guesses) > 25:
                raise ValueError(f"{mid}: {len(guesses)} догадок > 25")
            for r, g in enumerate(guesses, 1):
                if g in self._mk:
                    k = self._mk[g]
                else:
                    if g not in KEY_CACHE:
                        KEY_CACHE[g] = e006_key(g)
                    k = KEY_CACHE[g]
                if k in acc:
                    out[i] = 1.0 / r
                    break
        return out

    # ---- маски бенчмарка -------------------------------------------------------------------------------------------
    def mask_check(self, mask: dict, *, final: dict | None = None, log=print) -> dict:
        """Офлайн-контроль масок бенчмарка (bench_mask.json, K1) по ключу метрики кандидата (ident[0] дампа =
        официальная канонизация): ячейка контроля кернела сверяет у каждого движка его собственный ключ, таутомерные и
        стерео-варианты записей масок она не видит. Утечка — кандидат с ключом из маски в списке-источнике: Engine 2
        (engine) — c2b ∪ c3; Engine 1 (base_tail, кроме сгенерированных — base_gen дампа: ключи BASE с pid < 0, по
        base_tail_keys) — c2b ∪ c3 ∪ v2 (v2 — только пул v2); OURS и PubChem (pubchem, pc_raw) — только c3 (c2b и v2
        там законны: литслой и PubChem остаются, v2 — вне пула v2). Без base_gen совпадение в base_tail не отличить от
        генерации — unverified. Производные списки (prefusion, хвост, сабмиты, итог — final или lists.final, иначе
        Replay.final()) собраны из источников — reached: сколько кандидатов масок дошло до них (c2b / v2 — кроме законно
        пришедших из списков той же молекулы, где они разрешены). → dict(ok, leaks, unverified, reached, examples)."""
        c2b, c3, v2 = (set(mask.get(k) or ()) for k in ("c2b", "c3", "v2"))
        gen_all, tail_keys = self.d.get("base_gen"), self.d.get("base_tail_keys") or {}
        fin = final if final is not None else self.final_lists if self.final_lists is not None else self.final()
        src = {"engine": (self.L.get("engine") or {}, c2b | c3),
               "base_tail": (self.L.get("base_tail") or {}, c2b | c3 | v2),
               "ours": (self.L.get("ours") or {}, c3), "pubchem": (self.L.get("pubchem") or {}, c3)}
        if isinstance(self.d.get("pc_raw"), dict):
            src["pc_raw"] = (self.d["pc_raw"], c3)
        der = {n: self.L.get(n) or {} for n in ("prefusion", "fusion_overflow", "submission_reference.csv",
                                                 "submission.csv", "submission_e004_control.csv")}
        der["final"] = fin
        leaks, unver, reached, ex = Counter(), Counter(), Counter(), {}
        for m in self.mids:
            gen = set((gen_all or {}).get(m) or ()) if gen_all is not None else None
            e1key = dict(zip(self.L.get("base_tail", {}).get(m) or (), tail_keys.get(m) or ()))   # SMILES → ключ BASE

            def keys_of(names):
                return {self._mk.get(s) for n in names if n in src for s in src[n][0].get(m) or ()}

            ok_c2b, ok_v2 = keys_of(("pubchem", "ours", "pc_raw")), keys_of(("engine", "pubchem", "ours", "pc_raw"))

            def is_gen(s):
                return gen is not None and bool({e1key.get(s), self._key.get(s), self._mk.get(s)} & gen)

            for name, (lists, keys) in src.items():
                for s in lists.get(m) or ():
                    k = self._mk.get(s)
                    if k is None or k not in keys or (name == "base_tail" and is_gen(s)):
                        continue
                    bucket = unver if name == "base_tail" and gen is None else leaks
                    bucket[name] += 1
                    ex.setdefault(name, (m, s, k))
            for name, lists in der.items():
                for s in lists.get(m) or ():
                    k = self._mk.get(s)
                    if k is not None and not is_gen(s) and (k in c3 or (k in c2b and k not in ok_c2b)
                                                            or (k in v2 and k not in ok_v2)):
                        reached[name] += 1
        rep = dict(ok=not leaks and not unver, leaks=dict(leaks), unverified=dict(unver), reached=dict(reached),
                   examples={n: list(v) for n, v in ex.items()}, n_c2b=len(c2b), n_c3=len(c3), n_v2=len(v2),
                   base_gen=gen_all is not None)
        log(f"маски бенчмарка (ключ метрики; c2b {len(c2b)}, c3 {len(c3)}, v2 {len(v2)} ключей): утечки "
            f"{rep['leaks'] or 0}" + (f", без base_gen не отличить от генерации Engine 1: {rep['unverified']}"
                                      if unver else "")
            + f"; дошло до производных списков {rep['reached'] or 0}" + (f"; примеры {rep['examples']}" if ex else ""))
        return rep

    # ---- сверка ---------------------------------------------------------------------------------------------------
    def verify(self, *, cell_check: bool = True, workdir: str | None = None, log=print) -> dict:
        """θ0 воспроизводит всё, что есть в дампе, побайтно (AssertionError иначе): контроль E004, submission.csv
        (до rank2), перестановка ICE / GL списка PubChem (pc_raw → pubchem), гейт PubChem → prefusion, ячейки 30 + 33 →
        fusion_overflow и submission_reference, вся цепочка с пересчётом, rank2 + FILL → lists.final
        (pseudo_dump_final.json), порт rank2 ≡ ячейке rank2 в песочнице. Части, которых в дампе нет, пропускаются (в
        отчёте — skipped); ветки финальной перестановки при θ0 — branches, точный интервал LIB_TAU — lib_tau_exact."""
        rep, L, th0 = {"skipped": []}, self.L, self.theta0()
        cov = self.c.get("GL_COVERED_ONLY")

        def same(got, want, what):
            bad = [m for m in self.mids if got.get(m) != want.get(m)]
            assert not bad, f"{what} не воспроизведён: {len(bad)} молекул, напр. {bad[:3]}"
            rep[what] = len(self.mids)

        same(self.run(ice_fallback=False, covered=cov), L["submission_e004_control.csv"], "submission_e004_control.csv")
        pre = self.pre_rank2(th0)
        same(pre, L["submission.csv"], "submission.csv")
        if self.supports["pc_reorder"]:
            same(self.pc_lists(th0), {m: list(L["pubchem"].get(m) or []) for m in self.mids}, "pubchem")
        else:
            rep["skipped"].append("pubchem")
        if self.supports["gate"]:
            g, rep["merge_stats"] = self.gate_lists(th0)
            same(g, L["prefusion"], "prefusion")
        else:
            rep["skipped"].append("prefusion")
        if self.supports["reference"]:
            ref, ovf = self.reference_lists(L["prefusion"], th0)
            same(ref, L["submission_reference.csv"], "submission_reference.csv")
            bad = [m for m in ovf if ovf[m] != L["fusion_overflow"].get(m)] + sorted(set(L["fusion_overflow"]) - set(ovf))
            assert not bad, f"fusion_overflow не воспроизведён: {len(bad)} молекул, напр. {bad[:3]}"
            rep["fusion_overflow"] = len(ovf)
        else:
            rep["skipped"].append("submission_reference.csv")
        if self.supports["gate"] and self.supports["reference"]:
            same(self.pre_rank2(th0, recompute=True), L["submission.csv"], "submission.csv (вся цепочка)")
        fin, rep["rank2_stats"] = self.post(pre, th0["rank2_mode"], th0["fill"])
        if self.final_lists is not None:
            same(fin, self.final_lists, "lists.final")
        else:
            rep["skipped"].append("lists.final")
        cell = (self.d.get("sources") or {}).get("e2rank2_cell") or _builder().E2RANK2_CELL
        cell_mode = re.search(r"^\s*MODE = '(\w+)'", cell, re.M).group(1)
        if cell_check and th0["rank2_mode"] == cell_mode:
            got, st = self.rank2_cell(pre, cell, workdir=workdir)
            port, pst = self.post(pre, cell_mode)
            same(port, got, "rank2 (ячейка в песочнице)")
            assert {k: pst[k] for k in st} == st, (pst, st)
        else:
            rep["skipped"].append("rank2 (ячейка в песочнице)")
        rep["covered_identity"] = check_covered_identity(self)
        rep["branches"] = dict(sorted(Counter(self.branches().values()).items()))
        rep["lib_tau_exact"] = self.lib_tau_exact()
        log(f"сверка θ0: {', '.join(f'{k} {v}' for k, v in rep.items() if k not in ('skipped',))}"
            + (f"; пропущено: {', '.join(rep['skipped'])}" if rep["skipped"] else ""))
        if self.meta.get("bench") and self.final_lists is None:
            log("ВНИМАНИЕ. дамп бенчмарка без итога после rank2 (<дамп>_final.json / --final-dump): отправленный "
                "список не сверен")
        return rep


def check_covered_identity(R: Replay) -> tuple[int, int]:
    """Тождество _rerank_covered при полном покрытии на реальных окнах дампа: окно слияния молекулы, сужённое до
    кандидатов со скором GLACIER (ICE), переставляется ровно как gl_fuse.rerank_multi(..., [{}, gl]) (ice_fuse.rerank).
    → (окон, сдвинутых позиций)."""
    n_win = n_moved = 0
    for mid in R.L["submission_reference.csv"]:
        first = [s for s in R.L["prefusion"].get(mid, []) if s and s != "CCO"]
        eng = R.L["engine"].get(mid, [])
        if not eng:
            continue
        cands, scores = R.fuse([(first, 1.0), (eng, R.c["ALPHA"])], 40)
        for sim, ref in ((R.d["gl"].get(mid) or {}, "gl"), (R.d["ice"].get(mid) or {}, "ice")):
            idx = [i for i, s in enumerate(cands) if R.finite(sim, [s])]
            if len(idx) < 2:
                continue
            c = [cands[i] for i in idx]
            k, sc, f = [R.key(s) for s in c], [scores[i] for i in idx], [R.form(s) for s in c]
            if ref == "gl":
                want = R.gl_fuse.rerank_multi(c, k, sc, f, [{}, sim], [R.c["ICE_LAM"], R.c["GL_LAM"]], top_n=len(c))
                got = R.covered(c, k, sc, f, sim, R.c["GL_LAM"], tag="identity")
            else:
                want = R.ice_fuse.rerank(c, k, sc, f, sim, lam=R.c["ICE_LAM"], top_n=len(c))
                got = R.covered(c, k, sc, f, sim, R.c["ICE_LAM"], tag="identity")
            assert got == want, f"covered-only при полном покрытии ≠ {ref} rerank: {mid}"
            n_win += 1
            n_moved += sum(a != b for a, b in enumerate(got))
    return n_win, n_moved


def e006_key(smiles: str):
    """Ключ метрики так, как его считает E006 (официальная метрика v14): стереохимия снимается до канонизации таутомера."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]


KEY_CACHE: dict = {}


def score(preds: dict, answers: pd.DataFrame) -> pd.Series:
    ans = dict(zip(answers.molecule_id, answers.smiles))
    rr = reciprocal_ranks({m: preds[m] for m in ans}, ans, key_cache=KEY_CACHE)
    return pd.Series(rr).reindex(answers.molecule_id).fillna(0.0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--final-dump", default=None,
                    help="итог после rank2 и FILL; по умолчанию — <имя дампа>_final.json рядом с --dump, если есть")
    ap.add_argument("--rank2", default=None, choices=RANK2_MODES,
                    help="режим rank2 прогона, если дамп его не записал (старые дампы: off по умолчанию)")
    ap.add_argument("--strata", default=None,
                    help="колонка answers для страт (по умолчанию contributor: EAWAG / MLU / прочие, если есть)")
    ap.add_argument("--no-cell-check", action="store_true", help="не сверять порт rank2 с ячейкой в песочнице")
    ap.add_argument("--answer-key-col", default=None,
                    help="колонка answers с готовым ключом метрики (metric_key) вместо канонизации ответов RDKit")
    ap.add_argument("--mask", default=None,
                    help="bench_mask.json: офлайн-контроль масок по ключу метрики (утечка — выход с ошибкой)")
    ap.add_argument("--ms-scores", default=None, help="скоры MSNet {молекула: {SMILES: скор}} (casmi.msnet_infer)")
    args = ap.parse_args(argv)
    answers = read_answers(args.answers)
    R = Replay.from_path(args.dump, args.final_dump, rank2_mode=args.rank2)
    dump = R.d
    miss = sorted(set(answers.molecule_id) - set(R.mids))
    if miss:                                              # шард не склеен / не тот дамп: молча было бы RR 0
        raise SystemExit(f"молекул ответов нет в дампе: {len(miss)} из {len(answers)}, напр. {miss[:3]}")
    # ключи метрики: кандидаты — из дампа (функция E006), ответы — той же функцией (быстро и согласованно)
    KEY_CACHE.update({s: v["ident"][0] for s, v in dump["smiles"].items() if v.get("ident")})
    R.answer_key_col = args.answer_key_col
    R.accept(answers)                                     # ключи ответов → KEY_CACHE (колонка или e006_key)
    if args.ms_scores:
        R.ms = json.load(open(args.ms_scores))

    # сверка: θ0 воспроизводит контроль E004, submission.csv (β по веткам, окно, covered, fill — из consts), гейт,
    # опорный список и итог после rank2 побайтно (Replay.verify)
    R.verify(cell_check=not args.no_cell_check)
    th0 = R.theta0()
    cov, fill, mode = th0["covered"], th0["fill"], th0["rank2_mode"]
    print("сверка: контроль и вариант кернела воспроизведены побайтно"
          + (f" (шаг 0 в дампе: covered-only {cov}, fill {fill})" if cov or fill else ""))
    if args.mask:
        mrep = R.mask_check(json.load(open(args.mask)))
        if not mrep["ok"]:
            raise SystemExit(f"маски бенчмарка: кандидаты с ключом метрики из маски — утечки {mrep['leaks']}"
                             + (f", не отличить от генерации Engine 1 (нет base_gen в дампе) {mrep['unverified']}"
                                if mrep["unverified"] else ""))

    if args.strata:
        strata, levels = answers[args.strata].astype(str), sorted(answers[args.strata].astype(str).unique())
    elif "contributor" in answers:
        strata = answers.contributor.where(answers.contributor.isin(["EAWAG", "MLU"]), "other")
        levels = ["EAWAG", "MLU", "other"]
    else:
        strata, levels = pd.Series(["all"] * len(answers)), []
    w = answers["weight"].to_numpy(dtype=float)
    weighted = not np.allclose(w, 1.0)
    cls_levels = sorted(answers["cls"].dropna().unique()) if "cls" in answers else []
    t = time.time()
    fin0 = R.final()
    t_fin = time.time() - t
    rr_pre, rr_post = R.rr(R.L["submission.csv"], answers), R.rr(fin0, answers)
    d = rr_post - rr_pre
    print(f"θ0 (rank2 {mode}): MRR до rank2 {rr_pre.mean():.4f}, после {rr_post.mean():.4f} (лучше {(d > 1e-9).sum()}, "
          f"хуже {(d < -1e-9).sum()}); Replay.final {t_fin:.3f} с на {len(R.mids)} молекул"
          + (f"; взвешенный (weight) до {wmean(rr_pre, w):.4f}, после {wmean(rr_post, w):.4f}" if weighted else ""))
    if cls_levels:                                        # бенчмарк: классы известности ответа (K1)
        cl = answers["cls"].astype(str).to_numpy()
        print(pd.DataFrame([dict(cls=c, n=int((cl == c).sum()), weight=float(w[cl == c].sum()),
                                 mrr_pre=rr_pre[cl == c].mean(), mrr_post=rr_post[cl == c].mean())
                            for c in cls_levels]).round(4).to_string(index=False))
    # θ-варианты всей цепочки (после rank2 и FILL) относительно θ0 — знаки известных эффектов LB (ворота подбора)
    tv = {f"rank2 {m}": dict(rank2_mode=m) for m in RANK2_MODES if m != mode}
    tv.update({"OURS везде β 1.0": dict(beta_gl=1.0, beta_ice=1.0), "OURS везде β 0.39": dict(beta_gl=0.39, beta_ice=0.39),
               "OURS без GLACIER β 1.0 (NOGL)": dict(beta_ice=1.0), "без OURS в пробелах": dict(beta_gap=0.0),
               "окно 80": dict(window=80), "GLACIER и без ICE": dict(gl_without_ice=True),
               "без covered-only": dict(covered=None), "ICE+GL в финале": dict(ice_lam_gl=1.0)})
    rows = []
    for name, th in tv.items():
        rr = R.rr(R.final(th), answers)
        d = rr - rr_post
        rows.append(dict(variant=name, mrr=rr.mean(), delta=rr.mean() - rr_post.mean(), better=int((d > 1e-9).sum()),
                         worse=int((d < -1e-9).sum()), **({"wmrr": wmean(rr, w)} if weighted else {}),
                         **{f"mrr_{s}": rr[strata.values == s].mean() for s in levels},
                         **{f"mrr_cls{c}": rr[answers["cls"].astype(str).values == c].mean() for c in cls_levels}))
    print(f"θ-варианты (вся цепочка, после rank2) относительно θ0 (MRR {rr_post.mean():.4f}):")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    variants = {"E006 (ours0)": dict(), "E004 (без запасного ICE)": dict(ice_fallback=False),
                "окно 80": dict(window=80)}
    for b in (0.5, 1.0, 2.0):
        variants[f"A4P в пробелах β {b}"] = dict(ours_beta=b, ours_scope="gap")
    for b in (0.2, 0.39, 1.0):
        variants[f"A4P везде β {b}"] = dict(ours_beta=b, ours_scope="all")
    for a in (0.3, 1.0):
        variants[f"ALPHA {a}"] = dict(alpha=a)
    for g in (0.5, 2.0):
        variants[f"GL λ {g}"] = dict(gl_lam=g)
    variants["ICE+GL в финале"] = dict(ice_lam_final=1.0)
    variants["covered-only: GLACIER"] = dict(covered="gl")
    variants["covered-only: GLACIER + запасной ICE"] = dict(covered="final")
    variants["fill-empty OURS"] = dict(fill_ours=True)
    variants["covered-only + fill"] = dict(covered="final", fill_ours=True)
    if R.ms:
        for lam in (0.5, 1.0, 2.0):
            variants[f"MSNet к GLACIER λ {lam}"] = dict(ms_lam=lam, ms_scope="glacier")
        for lam in (0.5, 1.0, 2.0):
            variants[f"MSNet везде λ {lam}"] = dict(ms_lam=lam, ms_scope="all")
        variants["MSNet в пробелах λ 1"] = dict(ms_lam=1.0, ms_scope="gap")
        variants["c3 + MSNet к GLACIER λ 1"] = dict(ours_beta=1.0, ours_scope="gap", ms_lam=1.0, ms_scope="glacier")
    rows, base_rr = [], None
    for name, kw in variants.items():
        lists = R.run(**kw)
        rr = score(lists, answers)
        if base_rr is None:
            base_rr = rr
        d = rr - base_rr
        row = dict(variant=name, mrr=rr.mean(), top1=(rr == 1).mean(), in25=(rr > 0).mean(),
                   better=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()))
        if mode != "off":
            row["mrr_rank2"] = R.rr(R.post(lists, mode, fill)[0], answers).mean()
        rows.append(dict(row, **{f"mrr_{s}": rr[strata.values == s].mean() for s in levels}))
    print(f"псевдотест: {len(answers)} молекул; страты "
          + (", ".join(f"{s} {int((strata == s).sum())}" for s in levels) or "нет"))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    gap = sum(1 for m in answers.molecule_id
              if not dump["gl"].get(m) and not R.finite(dump["ice"].get(m, {}) or {}, R.L["submission_reference.csv"][m]))
    print(f"молекул без GLACIER и конечных ICE: {gap}")
    # шаг 0 относительно варианта кернела (θ0 без флагов шага 0): Δ, лучше/хуже, сколько списков / топ-1 сменилось
    kern0 = {k: v for k, v in R.row_kw(th0).items() if k not in ("covered", "fill_ours")}
    k_lists = R.run(**kern0)
    k_rr = score(k_lists, answers)
    rows = []
    l0 = {"covered-only (final)": dict(covered="final"), "covered-only (только GLACIER)": dict(covered="gl"),
          "fill-empty OURS": dict(fill_ours=True),
          "L0 = covered-only (final) + fill": dict(covered="final", fill_ours=True)}
    for name, kw in l0.items():
        lists = R.run(**kern0, **kw)
        rr = score(lists, answers)
        d = rr - k_rr
        rows.append(dict(variant=name, mrr=rr.mean(), delta=rr.mean() - k_rr.mean(), better=int((d > 1e-9).sum()),
                         worse=int((d < -1e-9).sum()), changed=sum(lists[m] != k_lists[m] for m in lists),
                         changed_top1=sum(lists[m][:1] != k_lists[m][:1] for m in lists),
                         who=", ".join(f"{m} {x:+.3f}" for m, x in zip(answers.molecule_id, d) if abs(x) > 1e-9)))
    beta = {k: kern0[k] for k in ("beta_gl", "beta_ice", "beta_gap") if kern0[k]}
    print(f"шаг 0 относительно варианта кернела (окно {kern0['window']}, β {beta or 0}; MRR {k_rr.mean():.4f}):")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for src in ("prefusion", "engine", "pubchem", "ours"):
        ans = dict(zip(answers.molecule_id, answers.smiles))
        rr = reciprocal_ranks({m: R.L[src].get(m, []) or ["C"] for m in ans}, ans, max_rank=100, key_cache=KEY_CACHE)
        print(f"источник {src}: ответ в списке у {np.mean([v > 0 for v in rr.values()]):.3f}, MRR {np.mean(list(rr.values())):.4f}")


if __name__ == "__main__":
    main()
