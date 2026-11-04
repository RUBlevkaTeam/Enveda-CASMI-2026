"""Аудит сабмита (план месяца, неделя 1, п. 3): X7 / G4 / X6, размеченные fix / brk и D1-L1. Только счётчики.

  X7  в одной строке два токена с одним ключом метрики (дубль занимает слот из 25);
  G4  заглушка 'CCO' в обработанной строке: только 'CCO' / 'CCO' первым, дальше настоящие / 'CCO' внутри списка.
      Строки коммита вне processed_ids (заглушки 'CCO' переключателя smoke, 388 из 400) — не G4, они считаются отдельно;
  X6  один ключ на 1-м месте у нескольких molecule_id (у разных молекул ответы почти всегда разные). Строки с 'CCO'
      на 1-м месте в группы X6 не входят (это G4), их группа показана отдельно (groups_incl_cco).
Ключ — официальный (casmi.metric.metric_ik14: снять стерео → TautomerEnumerator.Canonicalize → InChIKey[:14]),
RDKit строго 2026.03.3. score_key (casmi.e1.chem, MIT-порт ahmed, без снятия стерео) — только диагностика и порт rank2.

С --answers (размеченные наборы) — fix / brk кандидатов-исправлений против поданного списка:
  x7_dedup      дубли по ключу метрики убраны (первое вхождение остаётся), без дозаполнения;
  g4_drop_cco   'CCO' убраны из строк, где есть настоящие кандидаты; g4_fill_ours — строка только из 'CCO' → OURS[:25]
                (дедупликация по ключу метрики, как FILL-EMPTY-OURS сборщика; OURS — из --dump);
  x6_*          в группе X6 1-е место остаётся у одной молекулы, у остальных своп 1↔2: lib_max (max lib_max дампа),
                first_id (контроль), oracle (верхняя граница, не правило);
  rank2         свой порт ячейки E2RANK2 (prepare_kaggle_e006.E2RANK2_CELL, MODE 'rank2'): сравнение и дедуп по
                score_key (как в c19 / c21) против rank2_ident — по ключу метрики. Вход --pre (список до rank2) и
                списки Engine 2 дампа. С --rank2-applied сабмит — выход rank2 из --pre: порт обязан совпасть с ним
                построчно, иначе выход с ошибкой; без флага — симуляция (сборка без rank2);
  d1l1          (--d1l1) своя переигровка rerank_row финального слияния c19 / c21 (окно 40, covered-only GL, запасной
                ICE, OURS-GAP, safe_extend): 'shipped' — поиск скора симулятора по SMILES, при промахе по score_key
                (как _gc_sim / _finite_coverage; словари ICE / GL ключуются только SMILES, поэтому запасной поиск не
                срабатывает), 'ident' — при промахе первый конечный скор того же ключа метрики. С --d1l1-ref 'shipped'
                обязан побайтно совпасть со списком ядра до rank2 (submission_e006.csv), иначе выход с ошибкой.
Исходники gl_fuse / ice_fuse из дампов не исполняются (pseudo_eval.Replay здесь не используется): вся арифметика своя.

Отчёт — JSON: счётчики, ранги, sha256 входов и molecule_id в виде sha256(id)[:10]; SMILES в отчёт не попадают никогда.

  python -I scripts/audit_submission.py run SUB.csv --processed experiment_verification.json --tag c19v2_smoke \\
      [--kernel-out DIR] [--pre submission_e006.csv --rank2-applied] [--d1l1 --d1l1-ref submission_e006.csv] \\
      [--answers answers.csv] [--dump pseudo_dump.json] [--keycache keycache.parquet] [--score-key] [--jobs 8] \\
      [--out report.json]
  python -I scripts/audit_submission.py verdict rep1.json rep2.json ... [--out verdict.json]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

RDKIT_EXPECTED = "2026.03.3"
MAX_RANK = 25
STUB = "CCO"
WINDOW = 40
X6_MIN_FRAC = 0.02              # план месяца: X6 срабатывает на >= 2% молекул
MIN_NET = 3                     # план месяца: fix - brk >= 3 на размеченных наборах
DEFAULT_CONSTS = dict(ALPHA=0.6, KRR=3.0, GL_LAM=1.0, ICE_LAM=1.0, OURS_GAP_BETA=1.0, WINDOW=WINDOW)  # c19 / c21


# ---------------------------------------------------------------------------------------------------- ключи ----
def hid(mid) -> str:
    """molecule_id в отчёте: sha256(id)[:10]."""
    return hashlib.sha256(str(mid).encode()).hexdigest()[:10]


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metric_key(s):
    """Официальный ключ метрики или None (пустой / неразбираемый токен)."""
    if not isinstance(s, str) or not s.strip():
        return None
    from casmi.metric import metric_ik14
    return metric_ik14(s.strip()) or None


def score_key(s):
    """score_key E006 (casmi.e1.chem: таутомер без снятия стерео → InChIKey[:14]) или None."""
    if not isinstance(s, str) or not s.strip():
        return None
    from casmi.e1.chem import score_key as sk
    return sk(s.strip()) or None


def _keys_worker(item):
    s, want_score = item
    return s, metric_key(s), (score_key(s) if want_score else None)


def has_stereo(s: str) -> bool:
    return any(c in s for c in "@/\\")


class Keys:
    """Кэш SMILES → ключ метрики / score_key / формула. Предзагрузка из дампа (ident[0], key, formula) и keycache
    (artifacts/pseudo/keycache.parquet), недостающее — считается (пулом spawn при jobs > 1)."""

    def __init__(self, metric=metric_key, score=score_key, jobs=1):
        self.mk, self.sk, self.fm = {}, {}, {}
        self._metric, self._score, self.jobs = metric, score, max(1, int(jobs))

    def preload_dump(self, dump):
        for s, v in (dump.get("smiles") or {}).items():
            v = v or {}
            i = v.get("ident")
            if i and i[0]:
                self.mk.setdefault(s, i[0])
            if v.get("key"):
                self.sk.setdefault(s, v["key"])
            if v.get("formula"):
                self.fm.setdefault(s, v["formula"])

    def preload_keycache(self, path):
        import pandas as pd
        kc = pd.read_parquet(path)
        for s, k, i in zip(kc["smiles"], kc["key"], kc["ident"]):
            if isinstance(i, str) and i.startswith("["):
                i = json.loads(i)
                if i and i[0]:
                    self.mk.setdefault(s, i[0])
            if isinstance(k, str) and k:
                self.sk.setdefault(s, k)

    def warm(self, smiles, score=False):
        """Посчитать недостающие ключи разом (пул при jobs > 1)."""
        todo = sorted({s for s in smiles if isinstance(s, str) and s.strip()
                       and (s not in self.mk or (score and s not in self.sk))}, key=len, reverse=True)
        if not todo:
            return 0
        if self.jobs > 1 and len(todo) > 50 and self._metric is metric_key:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(self.jobs) as pool:
                got = pool.imap_unordered(_keys_worker, [(s, score) for s in todo], chunksize=4)
                for s, m, k in got:
                    self.mk.setdefault(s, m)
                    if score:
                        self.sk.setdefault(s, k)
        else:
            for s in todo:
                self.metric(s)
                if score:
                    self.score(s)
        return len(todo)

    def metric(self, s):
        if not isinstance(s, str) or not s.strip():
            return None
        if s not in self.mk:
            self.mk[s] = self._metric(s)
        return self.mk[s]

    def score(self, s):
        if not isinstance(s, str) or not s.strip():
            return None
        if s not in self.sk:
            self.sk[s] = self._score(s)
        return self.sk[s]

    def formula(self, s):
        """Метка группы (как _form2 ноутбука): формула дампа, иначе CalcMolFormula, при ошибке — сам SMILES."""
        if s not in self.fm:
            try:
                from rdkit import Chem
                from rdkit.Chem.rdMolDescriptors import CalcMolFormula
                self.fm[s] = CalcMolFormula(Chem.MolFromSmiles(s))
            except Exception:
                self.fm[s] = s
        return self.fm[s]


# ---------------------------------------------------------------------------------------------------- входы ----
def read_submission(path):
    """[(molecule_id, smiles)] как в файле (пустое поле — '')."""
    with open(path, newline="") as f:
        return [(r["molecule_id"], r["smiles"] or "") for r in csv.DictReader(f)]


def toks_of(s: str):
    return [t.strip() for t in str(s).split(";")]


def real_toks(s):
    return [t for t in toks_of(s) if t]


def read_answers(path, keys: Keys, key_col=None):
    """molecule_id → множество допустимых ключей (',' разделяет варианты ответа; неразбираемый — пустое множество, в
    знаменателе MRR остаётся). key_col — готовая колонка ключей вместо пересчёта."""
    out, check = {}, Counter()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            alts = [a for a in (r.get("smiles") or "").split(",") if a]
            acc = {k for k in (keys.metric(a) for a in alts) if k}
            if key_col:
                given = {k for k in (r.get(key_col) or "").split(",") if k}
                check["key_col_differs"] += int(given != acc)
                acc = given
            elif "metric_key" in r:
                check["metric_key_col_differs"] += int({k for k in r["metric_key"].split(",") if k} != acc)
            out[r["molecule_id"]] = acc          # неразбираемый ответ — пустое множество: rr 0, как у метрики
            check["unparsable"] += int(not acc)
    return out, dict(check)


def list_of(x):
    """Список SMILES из записи дампа: список или {'smiles': [...]}."""
    if isinstance(x, dict):
        x = x.get("smiles")
    return list(x or [])


def load_kernel_out(d):
    """Дамп в формате pseudo_dump из выхода коммита c-линии: e004_candidate_inputs.json (prefusion, engine2),
    submission_reference.csv, ours_lists.json, ice_work/ice_out.json, gl_work/gl_out.json (последние три — если есть)."""
    j = lambda *p: os.path.join(d, *p)
    e = json.load(open(j("e004_candidate_inputs.json")))
    ver = json.load(open(j("experiment_verification.json")))
    done = set(ver.get("processed_ids") or [])
    ref = {m: toks_of(s) for m, s in read_submission(j("submission_reference.csv")) if m in done}
    dump = dict(lists=dict(prefusion=e.get("prefusion") or {}, engine=e.get("engine2") or {},
                           **{"submission_reference.csv": ref}),
                consts=dict(DEFAULT_CONSTS), smiles={}, ice={}, gl={})
    if os.path.exists(j("ours_lists.json")):
        dump["lists"]["ours"] = json.load(open(j("ours_lists.json")))
    for name, rel in (("ice", ("ice_work", "ice_out.json")), ("gl", ("gl_work", "gl_out.json"))):
        if os.path.exists(j(*rel)):
            dump[name] = json.load(open(j(*rel)))
    dump["_has_sim"] = os.path.exists(j("ice_work", "ice_out.json")) and os.path.exists(j("gl_work", "gl_out.json"))
    return dump


# ----------------------------------------------------------------------------------------------- X7 / G4 / X6 ----
def dup_pairs(keys):
    """Пары (ранг первого вхождения, ранг дубля) ключей метрики; None не сравнивается."""
    seen, out = {}, []
    for i, k in enumerate(keys, 1):
        if k is None:
            continue
        if k in seen:
            out.append((seen[k], i))
        else:
            seen[k] = i
    return out


def g4_kind(toks):
    """'only' — только 'CCO'; 'rank1' — 'CCO' первым, дальше настоящие; 'inside' — 'CCO' ниже 1-го места; None."""
    t = [x for x in toks if x]
    if STUB not in t:
        return None
    if all(x == STUB for x in t):
        return "only"
    return "rank1" if t[0] == STUB else "inside"


def audit_rows(rows, key, processed=None):
    """Формат + X7 / G4 / X6 по строкам [(molecule_id, smiles)]. processed — множество обработанных id (коммит smoke):
    прочие строки — заглушки, в аудит не входят. key — SMILES → ключ метрики или None. Только счётчики и хеши id."""
    fmt = Counter(rows=len(rows))
    ids = [m for m, _ in rows]
    fmt["molecule_id_dup"] = len(ids) - len(set(ids))
    active = []
    for m, s in rows:
        if processed is not None and m not in processed:
            fmt["placeholder_rows"] += 1
            fmt["placeholder_eq_CCO"] += int(s.strip() == STUB)
            continue
        active.append((m, s))
    if processed is not None:
        fmt["processed_ids"] = len(processed)
        fmt["processed_missing"] = len(set(processed) - set(ids))
    fmt["active_rows"] = len(active)
    x7_rows, x7_pairs, x7_dup_ranks = [], 0, Counter()
    g4 = Counter()
    g4_ids = []
    top1 = defaultdict(list)
    cco_top1 = []
    for m, s in active:
        toks = toks_of(s)
        fmt["empty_rows"] += int(not s.strip())
        fmt["empty_tokens"] += sum(not t for t in toks)
        fmt["len_gt25"] += int(len(toks) > MAX_RANK)
        fmt["len_lt25"] += int(len(toks) < MAX_RANK)
        keys = [key(t) if t else None for t in toks]
        fmt["invalid_tokens"] += sum(k is None and bool(t) for k, t in zip(keys, toks))
        fmt["invalid_rank1"] += int(not toks or keys[0] is None)
        pairs = dup_pairs(keys)
        if pairs:
            x7_rows.append(hid(m))
            x7_pairs += len(pairs)
            x7_dup_ranks.update(min(b, 26) for _, b in pairs)
        kind = g4_kind(toks)
        if kind:
            g4[kind] += 1
            g4_ids.append(hid(m))
        if toks and toks[0] == STUB:
            cco_top1.append(m)
        elif keys and keys[0] is not None:
            top1[keys[0]].append(m)
    groups = sorted((sorted(v) for v in top1.values() if len(v) > 1), key=lambda v: (-len(v), v))
    n_x6 = sum(map(len, groups))
    act = len(active)
    return dict(
        format=dict(fmt),
        X7=dict(rows=len(x7_rows), dup_pairs=x7_pairs, dup_rank_hist={str(k): v for k, v in sorted(x7_dup_ranks.items())},
                ids=sorted(x7_rows), fires=bool(x7_rows)),
        G4=dict(rows=sum(g4.values()), only_cco=g4["only"], cco_rank1_then_real=g4["rank1"], cco_inside=g4["inside"],
                ids=sorted(g4_ids), fires=bool(g4)),
        X6=dict(groups=len(groups), molecules=n_x6, frac=round(n_x6 / act, 4) if act else None,
                group_sizes=[len(v) for v in groups], groups_ids=[[hid(m) for m in v] for v in groups],
                cco_rank1_rows=len(cco_top1), groups_incl_cco=len(groups) + int(len(cco_top1) > 1),
                fires=bool(act) and n_x6 / act >= X6_MIN_FRAC),
        _groups=groups,
    )


def scorekey_diag(rows, keys: Keys, processed=None):
    """Где score_key (без снятия стерео) расходится с ключом метрики: токены и строки (диагностика X7 / rank2)."""
    c = Counter()
    for m, s in rows:
        if processed is not None and m not in processed:
            continue
        diff = 0
        for t in real_toks(s):
            if t == STUB:
                continue
            c["tokens"] += 1
            c["stereo_tokens"] += int(has_stereo(t))
            a, b = keys.metric(t), keys.score(t)
            diff += int(a != b)
        c["tokens_differ"] += diff
        c["rows_differ"] += int(diff > 0)
    return dict(c)


# --------------------------------------------------------------------------------------------- размеченные ----
def rr(toks, acc, key, max_rank=MAX_RANK):
    """1 / ранг первого совпадения ключа метрики с ответом (пустые токены пропускаются, как в метрике)."""
    toks = [t for t in toks if t]
    for i, t in enumerate(toks[:max_rank], 1):
        k = key(t)
        if k is not None and k in acc:
            return 1.0 / i
    return 0.0


def fixbrk(pairs):
    """pairs: [(rr_было, rr_стало)] → fix / brk / net / топ-1 и сумма Δrr."""
    c = Counter()
    d = 0.0
    for a, b in pairs:
        c["n"] += 1
        c["fix"] += int(b > a)
        c["brk"] += int(b < a)
        c["top1_fix"] += int(b == 1.0 and a < 1.0)
        c["top1_brk"] += int(a == 1.0 and b < 1.0)
        d += b - a
    return dict(n=c["n"], fix=c["fix"], brk=c["brk"], net=c["fix"] - c["brk"], top1_fix=c["top1_fix"],
                top1_brk=c["top1_brk"], d_sum_rr=round(d, 5))


def dedup_metric(toks, key):
    """Первое вхождение каждого ключа метрики; токены без ключа — на месте."""
    seen, out = set(), []
    for t in toks:
        k = key(t)
        if k is not None and k in seen:
            continue
        if k is not None:
            seen.add(k)
        out.append(t)
    return out


def safe_extend(orig, extra, key, limit=MAX_RANK):
    """Как safe_extend финального прохода ноутбука: дедуп по ключу метрики, без ключа — выкинуть, не больше limit."""
    out, seen = [], set()
    for s in list(orig) + list(extra):
        s = str(s).strip()
        k = key(s)
        if k is not None and k not in seen:
            seen.add(k)
            out.append(s)
            if len(out) == limit:
                break
    return out


def x6_swaps(groups, sub, rule, acc, key, lib_max=None):
    """Правило X6: 1-е место остаётся у одной молекулы группы, у остальных своп 1↔2. Пары rr (было, стало)."""
    pairs = []
    for v in groups:
        if rule == "lib_max":
            keep = max(v, key=lambda m: (float((lib_max or {}).get(m) or 0.0), m))
        elif rule == "first_id":
            keep = min(v)
        elif rule == "oracle":
            keep = next((m for m in v if rr(sub[m], acc.get(m, ()), key) == 1.0), min(v))
        else:
            raise ValueError(rule)
        for m in v:
            t = [x for x in sub[m] if x]
            if m == keep or len(t) < 2 or m not in acc:
                continue
            pairs.append((rr(t, acc[m], key), rr([t[1], t[0]] + t[2:], acc[m], key)))
    return pairs


def labeled(rows, acc, key, groups, dump=None):
    """fix / brk кандидатов-исправлений X7 / G4 / X6 против поданного списка."""
    sub = {m: toks_of(s) for m, s in rows}
    base = {m: rr(t, acc[m], key) for m, t in sub.items() if m in acc}
    n = len(base)
    out = dict(n=n, rows_without_answer=sum(m not in acc for m in sub),
               MRR=round(sum(base.values()) / n, 5) if n else None)
    out["x7_dedup"] = fixbrk([(base[m], rr(dedup_metric(real_toks(";".join(t)), key), acc[m], key))
                              for m, t in sub.items() if m in acc and dup_pairs([key(x) for x in t if x])])
    drop, fill = [], []
    ours = ((dump or {}).get("lists") or {}).get("ours") or {}
    g4 = Counter()
    for m, t in sub.items():
        kind = g4_kind(t)
        if not kind or m not in acc:
            continue
        if kind == "only":
            o = list_of(ours.get(m))
            g4["only_with_ours"] += int(bool(o))
            if o:
                fill.append((base[m], rr(safe_extend(o[:MAX_RANK], [], key), acc[m], key)))
        else:
            drop.append((base[m], rr([x for x in t if x and x != STUB], acc[m], key)))
    out["g4_drop_cco"] = fixbrk(drop)
    out["g4_fill_ours"] = dict(fixbrk(fill), ours_available=bool(ours), only_rows_with_ours=g4["only_with_ours"])
    lib = (dump or {}).get("lib_max")
    for rule in ("lib_max", "first_id", "oracle"):
        if rule == "lib_max" and not lib:
            continue
        out["x6_" + rule] = fixbrk(x6_swaps(groups, sub, rule, acc, key, lib))
    return out


# ------------------------------------------------------------------------------------------------- rank2 ----
def rank2_row(s, eng, keyp):
    """Порт E2RANK2 (MODE 'rank2'): если топ-1 Engine 2 по ключу keyp не совпадает с 1-м местом — он вставляется
    вторым, дедуп по keyp (без ключа — по строке), обрезка до 25. → (smiles, статус)."""
    toks = [t for t in str(s).split(";") if t]
    r1 = toks[0] if toks else STUB
    lst = [x for x in (eng or []) if x and x != STUB]
    if not lst:
        return str(s), "x1_missing"
    kx = keyp(lst[0])
    if kx is None:
        return str(s), "x1_invalid"
    if kx == keyp(r1):
        return str(s), "same_as_r1"
    seen, out = set(), []
    for t in toks[:1] + [lst[0]] + toks[1:]:
        k = keyp(t) or t
        if k not in seen:
            seen.add(k)
            out.append(t)
    return ";".join(out[:MAX_RANK]), "guess"


def _keyp(fn):
    return lambda s: None if (not isinstance(s, str) or not s or s == STUB) else fn(s)


def rank2_audit(rows, pre_rows, engine, keys: Keys, acc=None, applied=False):
    """Порт rank2 на --pre: score_key (как в c19 / c21) против ключа метрики. applied — сабмит есть выход rank2 из pre:
    порт обязан совпасть построчно. X7, созданные rank2: в сабмите есть дубль, в pre — нет."""
    sub = dict(rows)
    pre = dict(pre_rows)
    if set(sub) != set(pre):
        raise SystemExit("rank2: molecule_id сабмита и --pre различаются")
    st_sk, st_mk = Counter(), Counter()
    eq = x7_by_rank2 = x7_sk = x7_mk = 0
    pairs = []
    sk, mk = _keyp(keys.score), _keyp(keys.metric)
    for m, p in pre_rows:
        e = list_of(engine.get(m))
        o_sk, a = rank2_row(p, e, sk)
        o_mk, b = rank2_row(p, e, mk)
        st_sk[a] += 1
        st_mk[b] += 1
        eq += int(o_sk == sub[m])
        km = [keys.metric(t) for t in real_toks(sub[m])]
        kp = [keys.metric(t) for t in real_toks(p)]
        x7_by_rank2 += int(bool(dup_pairs(km)) and not dup_pairs(kp))
        x7_sk += int(bool(dup_pairs([keys.metric(t) for t in real_toks(o_sk)])))
        x7_mk += int(bool(dup_pairs([keys.metric(t) for t in real_toks(o_mk)])))
        if acc is not None and m in acc:
            pairs.append((rr(real_toks(o_sk), acc[m], keys.metric), rr(real_toks(o_mk), acc[m], keys.metric)))
    out = dict(mode="applied" if applied else "simulated", rows=len(pre_rows), port_eq_submission=eq,
               status_score_key=dict(st_sk), status_metric_key=dict(st_mk),
               x7_rows_created_by_rank2=x7_by_rank2 if applied else None,
               x7_rows_rank2_score_key=x7_sk, x7_rows_rank2_metric_key=x7_mk)
    if applied and eq != len(pre_rows):
        raise SystemExit(f"rank2: порт не совпал с сабмитом ({eq}/{len(pre_rows)}) — переигровка не годится")
    if acc is not None:
        n = len(pairs) or 1
        out["rank2_ident_vs_rank2"] = fixbrk(pairs)
        out["MRR_rank2"] = round(sum(a for a, _ in pairs) / n, 5)
        out["MRR_rank2_ident"] = round(sum(b for _, b in pairs) / n, 5)
        out["MRR_pre"] = round(sum(rr(real_toks(pre[m]), acc[m], keys.metric) for m in pre if m in acc) / n, 5)
    return out


# -------------------------------------------------------------------------------------------------- D1-L1 ----
def fval(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def zz(xs):
    """z-нормировка как _gc_z ячейки covered-only (= casmi.glr.fuse._z)."""
    out = [0.0] * len(xs)
    ok = [(i, float(x)) for i, x in enumerate(xs) if isinstance(x, (int, float)) and math.isfinite(x)]
    if len(ok) < 2:
        return out
    mu = sum([x for _, x in ok]) / len(ok)
    sd = math.sqrt(sum([(x - mu) ** 2 for _, x in ok]) / (len(ok) - 1))
    if sd > 0:
        for i, x in ok:
            out[i] = (x - mu) / sd
    return out


def rrf_fusion(lists, ident, krr, limit=WINDOW):
    """Слияние по ключу метрики (metric_fusion / ours_metric_fusion3): один голос на ключ, w / (KRR + ранг)."""
    sc, rep = {}, {}
    for cands, w in lists:
        seen = set()
        for c in cands:
            k = ident(c)
            if k is None or k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + w / (krr + len(seen))
            rep.setdefault(k, c)
    order = sorted(sc, key=lambda k: -sc[k])[:limit]
    return [rep[k] for k in order], [sc[k] for k in order]


class SimLookup:
    """Скор симулятора кандидата в словаре молекулы {SMILES: скор}. 'shipped' — по SMILES, при None — по score_key
    (alt_keys ноутбука); 'ident' — при промахе первый конечный скор того же ключа метрики в порядке словаря."""

    def __init__(self, sim, keys: Keys, mode, stats=None):
        self.sim, self.keys, self.mode, self.stats = sim if isinstance(sim, dict) else {}, keys, mode, stats
        self._by_id = None

    def __call__(self, s):
        got = self.sim.get(s)
        if got is None:
            alt = self.keys.score(s) or s
            got = self.sim.get(alt)
            if got is not None and self.stats is not None:
                self.stats["alt_key_hits"] += 1
        v = fval(got)
        if v is None and self.mode == "ident":
            if self._by_id is None:
                self._by_id = {}
                for t, x in self.sim.items():
                    if fval(x) is not None:
                        self._by_id.setdefault(self.keys.metric(t), fval(x))
            v = self._by_id.get(self.keys.metric(s))
        return v


def covered_order(cands, base, look, labels, lam):
    """Перестановка covered-only (_rerank_covered): в группе одной метки двигаются только члены со скором (>= 2)."""
    order = list(range(len(cands)))
    if not cands or not look.sim:
        return order
    by = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    for mem in by.values():
        if len(mem) < 2:
            continue
        sv = [look(cands[i]) for i in mem]
        hit = [k for k, v in enumerate(sv) if v is not None]
        if len(hit) < 2:
            continue
        zb, zs = zz([base[i] for i in mem]), zz(sv)
        mix = [zb[k] + lam * zs[k] for k in range(len(mem))]
        for ks, kn in zip(hit, sorted(hit, key=lambda k: (-mix[k], k))):
            order[mem[ks]] = mem[kn]
    return order


def d1l1_row(m, dump, keys: Keys, mode, stats):
    """Свой rerank_row c19 / c21 (ice_fallback, окно 40, covered-only) для молекулы m → (список, ветка)."""
    L, C = dump["lists"], {**DEFAULT_CONSTS, **(dump.get("consts") or {})}
    ident = keys.metric
    original = L["submission_reference.csv"][m]
    original = original.split(";") if isinstance(original, str) else list(original)
    eng = list_of(L["engine"].get(m))
    if m not in L["prefusion"] or not eng:
        return original, "no_engine"
    first = [s for s in L["prefusion"][m] if s and s != STUB]
    window = int(C.get("WINDOW") or WINDOW)
    cands, scores = rrf_fusion([(first, 1.0), (eng, C["ALPHA"])], ident, C["KRR"], window)
    ice = (dump.get("ice") or {}).get(m) or {}
    gl = (dump.get("gl") or {}).get(m) or {}
    gl = gl if isinstance(gl, dict) and any(v is not None for v in gl.values()) else {}
    ours = list_of((L.get("ours") or {}).get(m))
    lk_ice, lk_gl = SimLookup(ice, keys, mode, stats), SimLookup(gl, keys, mode, stats)
    if ice and gl:
        o = covered_order(cands, scores, lk_gl, [keys.formula(c) for c in cands], C["GL_LAM"])
        cands, branch = [cands[i] for i in o], "glacier"
    elif not gl and C.get("OURS_GAP_BETA") and ours and not sum(lk_ice(s) is not None for s in cands):
        cands, scores = rrf_fusion([(first, 1.0), (eng, C["ALPHA"]), (ours, C["OURS_GAP_BETA"])], ident, C["KRR"],
                                   window)
        branch = "ours_gap"
    elif ice and not gl:
        o = covered_order(cands, scores, lk_ice, [keys.formula(c) for c in cands], C["ICE_LAM"])
        cands, branch = [cands[i] for i in o], "ice_fallback"
    else:
        branch = "unrescored"
    return (safe_extend(cands[:MAX_RANK], cands[MAX_RANK:] + original, ident) if cands else original), branch


def spelling_miss(dump, keys: Keys):
    """Окно слияния (до перестановки): члены без скора под своим SMILES, у которых скор есть под другим написанием
    того же ключа метрики; попадания запасного поиска по score_key; строки 'GL есть, ICE пуст'."""
    L, C = dump["lists"], {**DEFAULT_CONSTS, **(dump.get("consts") or {})}
    c = Counter()
    for m in L["submission_reference.csv"]:
        eng = list_of(L["engine"].get(m))
        if m not in L["prefusion"] or not eng:
            continue
        first = [s for s in L["prefusion"][m] if s and s != STUB]
        cands, _ = rrf_fusion([(first, 1.0), (eng, C["ALPHA"])], keys.metric, C["KRR"], int(C.get("WINDOW") or WINDOW))
        for name in ("gl", "ice"):
            sim = (dump.get(name) or {}).get(m) or {}
            if not isinstance(sim, dict) or not sim:
                c[name + "_rows_empty"] += 1
                continue
            c[name + "_rows"] += 1
            by_id = {keys.metric(t) for t, v in sim.items() if fval(v) is not None}
            miss = 0
            for s in cands:
                c[name + "_window_members"] += 1
                got = sim.get(s)
                if fval(got) is not None:
                    c[name + "_scored_by_smiles"] += 1
                elif got is None and fval(sim.get(keys.score(s) or s)) is not None:
                    c[name + "_alt_key_hits"] += 1
                elif keys.metric(s) in by_id:
                    c[name + "_spelling_miss"] += 1
                    miss = 1
                else:
                    c[name + "_unscored"] += 1
            c[name + "_rows_with_spelling_miss"] += miss
        g = (dump.get("gl") or {}).get(m) or {}
        c["gl_nonempty_ice_empty"] += int(isinstance(g, dict) and any(v is not None for v in g.values())
                                          and not (dump.get("ice") or {}).get(m))
    return dict(c)


def d1l1_audit(dump, keys: Keys, ref=None, acc=None, unverified=False):
    """Переигровка 'shipped' против 'ident'. ref — {id: smiles} списка ядра до rank2: 'shipped' обязан совпасть
    построчно (иначе SystemExit), без ref — только с unverified (сборка ядра без covered-only)."""
    mids = list(dump["lists"]["submission_reference.csv"])
    st = Counter()
    branches = {"shipped": Counter(), "ident": Counter()}
    eq = changed = top1 = 0
    pairs = []
    for m in mids:
        a, ba = d1l1_row(m, dump, keys, "shipped", st)
        b, bb = d1l1_row(m, dump, keys, "ident", Counter())
        branches["shipped"][ba] += 1
        branches["ident"][bb] += 1
        if ref is not None:
            eq += int(";".join(a) == ref.get(m))
        changed += int(a != b)
        top1 += int(a[:1] != b[:1])
        if acc is not None and m in acc:
            pairs.append((rr(a, acc[m], keys.metric), rr(b, acc[m], keys.metric)))
    if ref is not None and eq != len(mids):
        raise SystemExit(f"d1l1: переигровка 'shipped' не совпала со списком ядра ({eq}/{len(mids)})")
    if ref is None and not unverified:
        raise SystemExit("d1l1: нужен --d1l1-ref (список ядра до rank2) или явный --d1l1-unverified")
    out = dict(rows=len(mids), verified=ref is not None, replay_eq_kernel=eq if ref is not None else None,
               branches={k: dict(v) for k, v in branches.items()}, alt_key_hits_shipped=st["alt_key_hits"],
               lists_changed=changed, top1_changed=top1, window=spelling_miss(dump, keys))
    if acc is not None:
        n = len(pairs) or 1
        out["ident_vs_shipped"] = fixbrk(pairs)
        out["MRR_shipped"] = round(sum(a for a, _ in pairs) / n, 5)
        out["MRR_ident"] = round(sum(b for _, b in pairs) / n, 5)
    return out


# ---------------------------------------------------------------------------------------------------- run ----
def _strip_private(rep):
    return {k: v for k, v in rep.items() if not k.startswith("_")}


def run(a):
    import rdkit
    if rdkit.__version__ != RDKIT_EXPECTED:
        raise SystemExit(f"нужен RDKit {RDKIT_EXPECTED} (ключи метрики), а стоит {rdkit.__version__}")
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    keys = Keys(jobs=a.jobs)
    for p in a.keycache or []:
        keys.preload_keycache(p)
    dump = None
    if a.dump:
        dump = json.load(open(a.dump))
        keys.preload_dump(dump)
    elif a.kernel_out:
        dump = load_kernel_out(a.kernel_out)
    rows = read_submission(a.submission)
    processed = set(json.load(open(a.processed))["processed_ids"]) if a.processed else None
    inputs = dict(submission=dict(name=os.path.basename(a.submission), sha256=file_sha(a.submission)))
    if a.processed:
        inputs["processed"] = dict(name=os.path.basename(a.processed), sha256=file_sha(a.processed))
    for name in ("pre", "answers", "dump", "d1l1_ref"):
        p = getattr(a, name)
        if p:
            inputs[name] = dict(name=os.path.basename(p), sha256=file_sha(p))
    if a.kernel_out:
        inputs["kernel_out"] = sorted(f for f in os.listdir(a.kernel_out) if f.endswith((".json", ".csv")))
    pre_rows = read_submission(a.pre) if a.pre else None

    want = {t for _, s in rows for t in real_toks(s)}
    if pre_rows:
        want |= {t for _, s in pre_rows for t in real_toks(s)}
    if dump:
        L = dump["lists"]
        for sec in ("engine", "prefusion", "ours", "submission_reference.csv"):
            for v in (L.get(sec) or {}).values():
                want |= set(list_of(v) if not isinstance(v, str) else v.split(";"))
        if a.d1l1:
            for sec in ("ice", "gl"):
                for v in (dump.get(sec) or {}).values():
                    if isinstance(v, dict):
                        want |= set(v)
    computed = keys.warm(want, score=bool(a.score_key or a.pre or a.d1l1))
    if a.answers and not a.answer_key_col:
        with open(a.answers, newline="") as f:
            computed += keys.warm({x for r in csv.DictReader(f) for x in (r.get("smiles") or "").split(",") if x})

    rep = audit_rows(rows, keys.metric, processed)
    groups = rep.pop("_groups")
    out = dict(tool="scripts/audit_submission.py", schema=1, tag=a.tag, rdkit=rdkit.__version__,
               ids="sha256(molecule_id)[:10]", inputs=inputs, keys_computed=computed, **rep)
    if a.score_key:
        out["score_key_vs_metric_key"] = scorekey_diag(rows, keys, processed)
    acc = None
    if a.answers:
        acc, chk = read_answers(a.answers, keys, a.answer_key_col)
        lab = labeled([(m, s) for m, s in rows if processed is None or m in processed], acc, keys.metric, groups, dump)
        out["labeled"] = dict(lab, answers=len(acc), answer_checks=chk)
    if pre_rows is not None:
        if not dump:
            raise SystemExit("--pre требует --dump или --kernel-out (списки Engine 2)")
        out["rank2"] = rank2_audit(rows, pre_rows, dump["lists"]["engine"], keys, acc, applied=a.rank2_applied)
    if a.d1l1:
        if not dump or (a.kernel_out and not dump.get("_has_sim")):
            raise SystemExit("--d1l1 требует дамп со списками и словарями ICE / GL")
        ref = None
        if a.d1l1_ref:
            mids = set(dump["lists"]["submission_reference.csv"])
            ref = {m: s for m, s in read_submission(a.d1l1_ref) if m in mids}
        out["d1l1"] = d1l1_audit(dump, keys, ref, acc, unverified=a.d1l1_unverified)
    out["fires"] = dict(X7=out["X7"]["fires"], G4=out["G4"]["fires"], X6=out["X6"]["fires"])
    if "d1l1" in out:
        w = out["d1l1"]["window"]
        out["fires"]["D1L1"] = bool(w.get("gl_spelling_miss", 0) + w.get("ice_spelling_miss", 0))
    out = _strip_private(out)
    text = json.dumps(out, indent=1, ensure_ascii=False, sort_keys=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


# ------------------------------------------------------------------------------------------------ verdict ----
CANDIDATES = {   # триггер → [(раздел отчёта, ключ fix / brk, годится ли как исправление)]
    "X7": [("labeled", "x7_dedup", True), ("rank2", "rank2_ident_vs_rank2", True)],
    "G4": [("labeled", "g4_fill_ours", True), ("labeled", "g4_drop_cco", True)],
    "X6": [("labeled", "x6_lib_max", True), ("labeled", "x6_first_id", True), ("labeled", "x6_oracle", False)],
    "D1L1": [("d1l1", "ident_vs_shipped", True)],
}


def verdict(reports):
    """Правило плана месяца: строим, если триггер срабатывает (X7 / G4 — хотя бы на 1 молекуле, X6 — на >= 2%) и у
    исправления на размеченных наборах (сумма) fix - brk >= 3; дополнительно показано fix >= 2·brk и топ-1 net."""
    out = dict(sets=[r.get("tag") for r in reports], rule=f"fires and sum(fix - brk) >= {MIN_NET} over labeled sets")
    for trig, cands in CANDIDATES.items():
        fires = [r["tag"] for r in reports if (r.get("fires") or {}).get(trig)]
        res = {}
        for sec, name, real in cands:
            per = {r["tag"]: r[sec][name] for r in reports if isinstance(r.get(sec), dict) and name in r[sec]
                   and "labeled" in r}
            if not per:
                continue
            tot = Counter()
            for v in per.values():
                for k in ("fix", "brk", "top1_fix", "top1_brk"):
                    tot[k] += v.get(k, 0)
            res[name] = dict(per_set={k: f"{v['fix']}/{v['brk']}" for k, v in per.items()}, fix=tot["fix"],
                             brk=tot["brk"], net=tot["fix"] - tot["brk"], top1_net=tot["top1_fix"] - tot["top1_brk"],
                             fix_ge_2brk=tot["fix"] >= 2 * tot["brk"], buildable=real)
        best = max((v for v in res.values() if v["buildable"]), key=lambda v: v["net"], default=None)
        build = bool(fires) and best is not None and best["net"] >= MIN_NET and best["fix_ge_2brk"]
        out[trig] = dict(fires_in=fires, candidates=res, best_net=best["net"] if best else None,
                         decision="build" if build else "no build")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="аудит одного сабмита")
    r.add_argument("submission")
    r.add_argument("--tag", required=True)
    r.add_argument("--processed", help="experiment_verification.json коммита: аудит только processed_ids")
    r.add_argument("--answers", help="CSV molecule_id, smiles (',' — варианты ответа)")
    r.add_argument("--answer-key-col", help="готовая колонка ключей ответа вместо пересчёта из smiles")
    r.add_argument("--dump", help="pseudo_dump.json (списки, ICE / GL, lib_max, ключи)")
    r.add_argument("--kernel-out", help="папка выхода коммита c-линии вместо --dump (e004_candidate_inputs.json, ...)")
    r.add_argument("--keycache", nargs="*", help="keycache.parquet (SMILES → key / ident)")
    r.add_argument("--pre", help="сабмит до rank2 (submission_e006.csv) — порт rank2")
    r.add_argument("--rank2-applied", action="store_true", help="сабмит — выход rank2 из --pre (сверка порта)")
    r.add_argument("--d1l1", action="store_true", help="переигровка финального слияния: shipped против ident")
    r.add_argument("--d1l1-ref", help="список ядра до rank2 для сверки переигровки 'shipped'")
    r.add_argument("--d1l1-unverified", action="store_true", help="переигровка без сверки (ядро без covered-only)")
    r.add_argument("--score-key", action="store_true", help="диагностика score_key против ключа метрики")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--out")
    v = sp.add_parser("verdict", help="сводка отчётов по правилу плана месяца")
    v.add_argument("reports", nargs="+")
    v.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a)
    else:
        res = verdict([json.load(open(p)) for p in a.reports])
        text = json.dumps(res, indent=1, ensure_ascii=False)
        if a.out:
            with open(a.out, "w") as f:
                f.write(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
