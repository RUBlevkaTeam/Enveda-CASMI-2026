"""cell_eval — оценщик ячейки изомеров «после всех правил» (Работа #5, docs/isomer-signal-plan.md §3.2, §3.6;
карточка EXPERIMENTS.md §46). Автономный: только numpy + pandas, без модулей репозитория — встраивается в кернел
копированием файла (или `from cell_eval import ...` из смонтированного датасета кода).

Контракт ввода — «строки» (DataFrame / parquet / csv), одна строка = один кандидат базового порядка одного запроса:
    qid      — запрос (на дампе = molecule_id; на окнах bc1 — молекула окна);
    pos      — 1-based позиция в БАЗОВОМ порядке (финальный submission / порядок M2); в запросе позиции различны;
    formula  — формула кандидата (группа ячейки = одна формула среди первых K);
    is_ans   — 1/True у кандидатов с ключом метрики ответа (может быть несколько строк; считается первое вхождение);
    cluster  — (опц.) кластер бутстрепа, по умолчанию molecule_id, иначе qid;
    <signal> — (опц.) колонки скоров, «больше = лучше», NaN = нет скора (не покрыт): gl, ice, a4p (= −позиция A4P), new…;
    lib_max  — (опц.) скаляр запроса, повторённый в строках (гейт g4).
Каждый запрос должен быть в строках хотя бы одной строкой (MRR считается по запросам строк; запрос без ответа в
списке → RR 0); `n_extra_zero` в evaluate() добавляет запросы без строк (RR 0 в базе и в ячейке).

Ячейка (§3.2/§3.6): для каждой группы одной формулы среди первых K (≥2 членов), если гейт группы истинен,
покрытые new члены C (|C| ≥ 2) переставляются по своим же слотам по ключу
    mode 'mix':     z_C(−pos) + w·z_C(new)          (w = 1.5 фиксирован карточкой; z — по членам C, ddof = 0)
    mode 'replace': z_C(new)                         (контроль «вернуть порядок X», J3)
ключ округляется до 1e-9 (np.round(·, 9)), сортировка по убыванию — стабильная (при равенстве — базовый порядок).
Непокрытые new члены, другие формулы и позиции > K не трогаются; вне гейта порядок побайтно равен базе.
z при нулевом разбросе = 0 (new ≡ const → ключ = z(−pos) → порядок базы).

Гейты (на членах группы в первых K, по GL-колонке gl_col; §3.6):
    all   — всегда;
    lib   — lib_max < lib_tau (без GL; ворота N0 (г) «lib_gate 0.9»);
    g1    — «GL молчит»: хотя бы один член группы без скора GL (вкл. группы совсем без GL) [?: трактовка «или члены
            не покрыты» плана; строгая — g1s];
    g1s   — строгая: в группе < 2 членов со скором GL (GL не может упорядочить группу);
    g2    — «слабый отрыв GL»: ≥ 2 покрытых GL и отрыв топ-1 − топ-2 < tau; g2_metric 'z' (z GL по покрытым членам,
            как в плане; в паре z = ±1 ⇒ отрыв ≡ 2, пары в g2 не попадают при tau ≤ 2) или 'raw' (разность скоров);
    g12 / g12s — g1 ∪ g2 / g1s ∪ g2;
    g4 / g4s — g12 / g12s ∧ lib_max < lib_tau (0.9 = LIB_TAU); lib_max NaN → ложь;
    g3    — топ-1 по GL среди покрытых ≠ топ-1 по g3_col среди покрытых им (оба определены).

Выход evaluate(): MRR@K базы и ячейки, Δ с кластерным бутстрепом (n_boot = 1000, перцентильный 95% ДИ), fix / brk
(топ-1: ответ стал / перестал быть первым), точность смен, active (запросы с хотя бы одной гейтованной группой
|C| ≥ 2) / changed (порядок изменён) / changed_top1, iso-MRR ответа внутри его группы (позиция среди членов группы
в первых K) в активных группах: база, ячейка, Δ + ДИ; outside_identical — проверка побайтного равенства вне гейта.
compare() — парная разность Δ двух ячеек на тех же запросах (P2d: Δ(new) − Δ(контроль)).

CLI:
    python -I cell_eval.py ROWS --new COL [--w 1.5] [--gate all] [--mode mix] [--tau 0.5] [--g2-metric z]
        [--gl-col gl] [--k 25] [--n-boot 1000] [--strata COL] [--out res.json]
    python -I cell_eval.py ROWS --specs specs.json [--out res.json]
specs.json: {"base": "B0", "configs": [{"name", "new", "w", "gate", "mode", "tau", "g2_metric", "base": "B0" | имя
    предыдущей конфигурации (цепочка: её порядок — база этой)}...], "compare": [["new_name", "ctrl_name"], ...]}
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

W_DEFAULT = 1.5
ROUND_DEC = 9
K_DEFAULT = 25
LIB_TAU = 0.9
GATES = ("all", "lib", "g1", "g1s", "g2", "g12", "g12s", "g3", "g4", "g4s")
MODES = ("mix", "replace")


# ---------------------------------------------------------------- ячейка

def zblk(x) -> np.ndarray:
    """z по членам блока (ddof = 0); нулевой / нечисловой разброс → нули."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    sd = float(x.std())
    if not (sd > 0.0) or not math.isfinite(sd):
        return np.zeros_like(x)
    return (x - float(x.mean())) / sd


def _gl_gap(g: np.ndarray, metric: str) -> float:
    g = g[np.isfinite(g)]
    if g.size < 2:
        return float("nan")
    v = zblk(g) if metric == "z" else g
    s = np.sort(v)[::-1]
    return float(s[0] - s[1])


def group_gate(gate: str, gl: np.ndarray | None, lib_max: float, *, tau: float, g2_metric: str = "z",
               lib_tau: float = LIB_TAU, g3: np.ndarray | None = None) -> bool:
    """Гейт одной группы (значения GL членов группы в порядке позиций)."""
    if gate == "all":
        return True
    if gate == "lib":                     # только lib_max < lib_tau (ворота N0 (г): «lib_gate 0.9»)
        return lib_max is not None and math.isfinite(float(lib_max)) and float(lib_max) < lib_tau
    if gl is None:
        raise ValueError(f"гейт {gate!r} требует колонку GL")
    gl = np.asarray(gl, dtype=float)
    ncov = int(np.isfinite(gl).sum())
    g1 = ncov < gl.size
    g1s = ncov < 2
    if gate in ("g1", "g1s"):
        return g1 if gate == "g1" else g1s
    gap = _gl_gap(gl, g2_metric)
    g2 = ncov >= 2 and math.isfinite(gap) and gap < tau
    if gate == "g2":
        return bool(g2)
    if gate in ("g12", "g12s"):
        return bool((g1 if gate == "g12" else g1s) or g2)
    if gate in ("g4", "g4s"):
        lib_ok = lib_max is not None and math.isfinite(float(lib_max)) and float(lib_max) < lib_tau
        return bool(((g1 if gate == "g4" else g1s) or g2) and lib_ok)
    if gate == "g3":
        if g3 is None:
            raise ValueError("гейт g3 требует g3_col")
        g3 = np.asarray(g3, dtype=float)
        if ncov < 1 or not np.isfinite(g3).any():
            return False
        a = int(np.nanargmax(np.where(np.isfinite(gl), gl, -np.inf)))
        b = int(np.nanargmax(np.where(np.isfinite(g3), g3, -np.inf)))
        return a != b
    raise ValueError(f"неизвестный гейт {gate!r}; есть {GATES}")


def cell_query(pos: np.ndarray, formula: np.ndarray, new: np.ndarray, *, w: float = W_DEFAULT, k: int = K_DEFAULT,
               mode: str = "mix", gate: str = "all", gl: np.ndarray | None = None, lib_max: float = float("nan"),
               tau: float = 0.5, g2_metric: str = "z", lib_tau: float = LIB_TAU, g3: np.ndarray | None = None
               ) -> tuple[np.ndarray, dict]:
    """Одна строка запроса. Массивы — по строкам запроса в ЛЮБОМ порядке; pos — базовые позиции (различны).
    Возврат: новые позиции (тот же порядок строк) и статистика {groups, gated, active, changed}."""
    pos = np.asarray(pos, dtype=np.int64)
    if len(np.unique(pos)) != len(pos):
        raise ValueError("позиции запроса не различны")
    new = np.asarray(new, dtype=float)
    formula = np.asarray(formula, dtype=object)
    out = pos.copy()
    st = dict(groups=0, gated=0, active=0, changed=0, active_rows=[])
    top = np.flatnonzero(pos <= k)
    top = top[np.argsort(pos[top], kind="stable")]
    if top.size < 2:
        return out, st
    forms = formula[top]
    seen: dict = {}
    for i, f in zip(top, forms):
        seen.setdefault(f, []).append(i)
    for f, mem in seen.items():
        if len(mem) < 2 or f is None or (isinstance(f, float) and math.isnan(f)):
            continue
        mem = np.asarray(mem, dtype=np.int64)                       # строки группы в порядке позиций
        st["groups"] += 1
        if not group_gate(gate, None if gl is None else np.asarray(gl, float)[mem], lib_max, tau=tau,
                          g2_metric=g2_metric, lib_tau=lib_tau, g3=None if g3 is None else np.asarray(g3, float)[mem]):
            continue
        st["gated"] += 1
        C = mem[np.isfinite(new[mem])]
        if C.size < 2:
            continue
        st["active"] += 1
        st["active_rows"].extend(int(c) for c in C)
        if mode == "mix":
            key = zblk(-pos[C].astype(float)) + float(w) * zblk(new[C])
        elif mode == "replace":
            key = zblk(new[C])
        else:
            raise ValueError(f"mode {mode!r}")
        key = np.round(key, ROUND_DEC) + 0.0                       # +0.0: −0.0 → 0.0
        order = np.argsort(-key, kind="stable")
        slots = np.sort(pos[C])
        newpos = np.empty_like(slots)
        newpos[order] = slots                                       # член C[order[j]] получает j-й слот
        if not np.array_equal(newpos, pos[C]):
            st["changed"] += 1
        out[C] = newpos
    return out, st


def apply_cell(rows: pd.DataFrame, new_col: str, *, w: float = W_DEFAULT, k: int = K_DEFAULT, mode: str = "mix",
               gate: str = "all", gl_col: str = "gl", tau: float = 0.5, g2_metric: str = "z", lib_col: str = "lib_max",
               lib_tau: float = LIB_TAU, g3_col: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ячейка по всем запросам. Возврат: (строки с новым pos, таблица запросов: active / changed / groups / gated,
    active_ans — ответ в активной группе)."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}")
    if gate not in GATES:
        raise ValueError(f"gate {gate!r}")
    need_gl = gate not in ("all", "lib")
    if need_gl and gl_col not in rows.columns:
        raise ValueError(f"гейт {gate} требует колонку {gl_col!r}")
    df = rows.reset_index(drop=True)
    newv = df[new_col].to_numpy(dtype=float) if new_col in df.columns else None
    if newv is None:
        raise KeyError(f"нет колонки сигнала {new_col!r}")
    posv = df["pos"].to_numpy(dtype=np.int64)
    formv = df["formula"].to_numpy(dtype=object)
    glv = df[gl_col].to_numpy(dtype=float) if (gl_col in df.columns) else None
    g3v = df[g3_col].to_numpy(dtype=float) if g3_col else None
    libv = df[lib_col].to_numpy(dtype=float) if lib_col in df.columns else None
    ansv = df["is_ans"].to_numpy(dtype=bool) if "is_ans" in df.columns else np.zeros(len(df), bool)
    outpos = posv.copy()
    qrec = []
    for q, ix in df.groupby("qid", sort=False).indices.items():
        ix = np.asarray(ix)
        lm = float(libv[ix[0]]) if libv is not None else float("nan")
        p2, st = cell_query(posv[ix], formv[ix], newv[ix], w=w, k=k, mode=mode, gate=gate,
                            gl=None if glv is None else glv[ix], lib_max=lm, tau=tau, g2_metric=g2_metric,
                            lib_tau=lib_tau, g3=None if g3v is None else g3v[ix])
        outpos[ix] = p2
        act_rows = set(st.pop("active_rows"))
        st["active_ans"] = bool(any(ansv[ix][j] for j in act_rows))
        qrec.append(dict(qid=q, **st))
    out = df.copy()
    out["pos"] = outpos
    return out, pd.DataFrame(qrec)


# ---------------------------------------------------------------- метрика

def rr_table(rows: pd.DataFrame, k: int = K_DEFAULT) -> pd.DataFrame:
    """По запросам: rr (1/позиция первого ответа в первых k, иначе 0), top1 ответ?, позиция, iso-позиция ответа
    среди членов его формулы в первых k (1-based; NaN — ответа нет в первых k)."""
    recs = []
    for q, g in rows.groupby("qid", sort=False):
        g = g.sort_values("pos", kind="stable")
        g = g[g["pos"] <= k]
        a = g[g["is_ans"].astype(bool)] if "is_ans" in g.columns else g.iloc[:0]
        if len(a):
            p = int(a["pos"].iloc[0])
            f = a["formula"].iloc[0]
            grp = g[g["formula"] == f]
            ip = int((grp["pos"] < p).sum()) + 1
            ng = len(grp)
        else:
            p, ip, ng = None, None, 0
        recs.append(dict(qid=q, rr=(1.0 / p) if p else 0.0, ans_pos=p, iso_pos=ip, n_grp=ng))
    return pd.DataFrame(recs).set_index("qid")


def _orders(df: pd.DataFrame) -> dict:
    """{qid: кортеж индексов строк в порядке позиций} — для сравнения порядков (индексы base и cell общие)."""
    s = df.sort_values(["qid", "pos"], kind="stable")
    idx = s.index.to_numpy()
    return {q: tuple(idx[ix]) for q, ix in s.groupby("qid", sort=False).indices.items()}


def cluster_boot(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Кластерный бутстреп среднего по строкам (ресэмплинг кластеров с возвращением). Перцентильный 95% ДИ."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return dict(mean=None, lo=None, hi=None, se=None, n=0, n_clusters=0)
    cl = pd.Series(values).groupby(pd.Series(clusters).astype(str).to_numpy())
    sums, cnts = cl.sum().to_numpy(), cl.count().to_numpy(dtype=float)
    nc = len(sums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, size=(n_boot, nc))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return dict(mean=float(values.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                se=float(bs.std(ddof=1)) if n_boot > 1 else None, n=int(values.size), n_clusters=int(nc))


def _clusters(rows: pd.DataFrame, qids) -> np.ndarray:
    col = "cluster" if "cluster" in rows.columns else ("molecule_id" if "molecule_id" in rows.columns else "qid")
    if col == "qid":
        return np.asarray([str(x) for x in qids], dtype=object)
    m = rows.drop_duplicates("qid").set_index("qid")[col]
    return m.reindex(list(qids)).astype(str).to_numpy()


def evaluate(base: pd.DataFrame, cell: pd.DataFrame, qstat: pd.DataFrame | None = None, *, k: int = K_DEFAULT,
             n_boot: int = 1000, seed: int = 0, n_extra_zero: int = 0, strata: str | None = None,
             extra_rr=None) -> dict:
    """Ячейка против базы: Δ MRR@k (бутстреп по кластерам), fix / brk, active / changed / changed_top1, iso.
    extra_rr — RR запросов без строк (вне окна: в базе и в ячейке одинаковы, Δ = 0; входят в знаменатель MRR);
    n_extra_zero — то же с RR = 0."""
    if extra_rr is not None and len(extra_rr):
        n_extra_zero = 0
        xr = np.asarray(extra_rr, dtype=float)
    else:
        xr = np.zeros(int(n_extra_zero))
    base, cell = base.reset_index(drop=True), cell.reset_index(drop=True)   # cell — строки base в том же порядке
    if len(base) != len(cell) or not np.array_equal(base["qid"].to_numpy(), cell["qid"].to_numpy()):
        raise ValueError("cell не соответствует base построчно")
    rb, rc = rr_table(base, k), rr_table(cell, k)
    q = rb.index.to_list()
    rc = rc.reindex(q)
    d = (rc["rr"] - rb["rr"]).to_numpy(float)
    cl = _clusters(base, q)
    if len(xr):
        d = np.concatenate([d, np.zeros(len(xr))])
        cl = np.concatenate([cl, np.array([f"__extra{i}" for i in range(len(xr))], dtype=object)])
    n = len(d)
    mrr_b = float((rb["rr"].sum() + xr.sum()) / n)
    mrr_c = float((rc["rr"].sum() + xr.sum()) / n)
    fix = int(((rb["ans_pos"] != 1) & (rc["ans_pos"] == 1)).sum())
    brk = int(((rb["ans_pos"] == 1) & (rc["ans_pos"] != 1)).sum())
    # порядок: изменён ли список запроса
    bo, co = _orders(base), _orders(cell)
    changed_q = {qq for qq in q if bo[qq] != co[qq]}
    ch_top1 = {qq for qq in q if bo[qq][:1] != co[qq][:1]}
    res = dict(n_q=n, mrr_base=mrr_b, mrr_cell=mrr_c, delta=cluster_boot(d, cl, n_boot, seed),
               fix=fix, brk=brk, precision=(fix / (fix + brk)) if fix + brk else None,
               changed=len(changed_q), changed_top1=len(ch_top1))
    if qstat is not None and len(qstat):
        qs = qstat.set_index("qid").reindex(q)
        act = qs["active"].fillna(0).to_numpy() > 0
        res.update(active=int(act.sum()), groups=int(qs["groups"].sum()), gated_groups=int(qs["gated"].sum()),
                   active_groups=int(qs["active"].sum()))
        inactive = [qq for qq, a in zip(q, act) if not a]
        res["outside_identical"] = bool(all(bo[qq] == co[qq] for qq in inactive))
        # iso-MRR ответа внутри его группы — только запросы, где группа ответа активна
        aa = qs["active_ans"].fillna(False).to_numpy(bool)
        ok = aa & rb["iso_pos"].notna().to_numpy() & (rb["n_grp"].to_numpy() >= 2)
        if ok.any():
            ib = 1.0 / rb["iso_pos"].to_numpy(float)[ok]
            ic = 1.0 / rc["iso_pos"].to_numpy(float)[ok]
            res["iso_active"] = dict(n=int(ok.sum()), iso_base=float(ib.mean()), iso_cell=float(ic.mean()),
                                     delta=cluster_boot(ic - ib, cl[: len(q)][ok], n_boot, seed))
        else:
            res["iso_active"] = dict(n=0)
    if strata and strata in base.columns:
        sm = base.drop_duplicates("qid").set_index("qid")[strata].reindex(q).astype(str).to_numpy()
        res["strata"] = {s: dict(n=int((sm == s).sum()), delta=float(d[: len(q)][sm == s].mean()),
                                 fix=int(((rb["ans_pos"] != 1) & (rc["ans_pos"] == 1)).to_numpy()[sm == s].sum()),
                                 brk=int(((rb["ans_pos"] == 1) & (rc["ans_pos"] != 1)).to_numpy()[sm == s].sum()))
                         for s in sorted(set(sm))}
    res["_d"] = pd.Series(d[: len(q)], index=q)
    return res


def compare(res_a: dict, res_b: dict, rows: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Парная Δ(a) − Δ(b) на общих запросах (P2d: a = ячейка с new, b = контроль)."""
    da, db = res_a["_d"], res_b["_d"]
    q = [x for x in da.index if x in db.index]
    v = (da.reindex(q) - db.reindex(q)).to_numpy(float)
    return cluster_boot(v, _clusters(rows, q), n_boot, seed)


def run_specs(rows: pd.DataFrame, specs: dict, *, k: int = K_DEFAULT, n_boot: int = 1000, seed: int = 0,
              strata: str | None = None, n_extra_zero: int = 0, gl_col: str = "gl") -> dict:
    """Серия конфигураций (с цепочками баз) + сравнения P2d. Возврат — сериализуемый словарь."""
    bases = {specs.get("base", "B0"): rows}
    res, out = {}, {}
    for c in specs["configs"]:
        b = bases[c.get("base", specs.get("base", "B0"))]
        cell, qs = apply_cell(b, c["new"], w=c.get("w", W_DEFAULT), k=k, mode=c.get("mode", "mix"),
                              gate=c.get("gate", "all"), gl_col=c.get("gl_col", gl_col), tau=c.get("tau", 0.5),
                              g2_metric=c.get("g2_metric", "z"), lib_tau=c.get("lib_tau", LIB_TAU),
                              g3_col=c.get("g3_col"))
        r = evaluate(b, cell, qs, k=k, n_boot=n_boot, seed=seed, strata=strata, n_extra_zero=n_extra_zero)
        bases[c["name"]] = cell
        res[c["name"]] = r
        out[c["name"]] = dict(spec=c, **{kk: v for kk, v in r.items() if not kk.startswith("_")})
    cmp = {}
    for a, b in specs.get("compare", []):
        cmp[f"{a} - {b}"] = compare(res[a], res[b], rows, n_boot, seed)
    return dict(configs=out, compare=cmp)


def rows_from_window(win: pd.DataFrame, orders: dict | None = None, signals: dict | None = None,
                     mol: pd.DataFrame | None = None, q_col: str = "_q", form_col: str = "_form",
                     label_col: str = "label", id_col: str = "_row") -> tuple[pd.DataFrame, np.ndarray]:
    """Режим кернела (окна bc1 / G0): строки контракта из окна валидации.
    win     — окно в порядке окна (A4R), как читает scripts/glft_eval.load_inputs: _q (= molecule_id), _row, _form,
              label (>0 — ответ), molecule_id;
    orders  — {str(_q): o} из ltr.m2_gl_orders(cache, smi, glw) (o[место] = индекс строки внутри окна запроса;
              нет ключа — порядок окна): база M2 = окно A4R + GL covered-only;
    signals — {имя: массив длины len(win)} по строкам win (NaN = нет скора): gl = ltr.m2_gl_window(win, smi, glv),
              new = скор нового сигнала, a4r = win['_s'] (контроль «A4R в блоке»);
    mol     — таблица молекул сплита (molecule_id, rr0, lib_max): lib_max идёт в строки (гейт g4), молекулы mol без
              окна → extra_rr (их rr0, Δ = 0).
    Возврат: (строки, extra_rr) → apply_cell / evaluate(..., extra_rr=extra_rr)."""
    win = win.reset_index(drop=True)
    qv = win[q_col].astype(str).to_numpy()
    pos = np.zeros(len(win), dtype=np.int64)
    for q, ix in pd.Series(np.arange(len(win))).groupby(qv, sort=False).indices.items():
        ix = np.sort(np.asarray(ix))
        o = (orders or {}).get(str(q))
        place = np.arange(1, len(ix) + 1)
        if o is not None:
            o = np.asarray(o, dtype=np.int64)
            if sorted(o.tolist()) != list(range(len(ix))):
                raise ValueError(f"{q}: порядок M2 не перестановка окна")
            place = np.empty(len(ix), dtype=np.int64)
            place[o] = np.arange(1, len(ix) + 1)
        pos[ix] = place
    out = pd.DataFrame({"qid": qv, "molecule_id": win["molecule_id"].astype(str).to_numpy() if "molecule_id" in
                        win.columns else qv, "pos": pos, "formula": win[form_col].to_numpy(dtype=object),
                        "is_ans": win[label_col].to_numpy() > 0, "row_id": win[id_col].to_numpy()})
    out["cluster"] = out["molecule_id"]
    for name, v in (signals or {}).items():
        v = np.asarray(v, dtype=float)
        if len(v) != len(win):
            raise ValueError(f"сигнал {name}: длина {len(v)} ≠ окну {len(win)}")
        out[name] = v
    extra = np.zeros(0)
    if mol is not None:
        m = mol.assign(molecule_id=mol["molecule_id"].astype(str)).set_index("molecule_id")
        if "lib_max" in m.columns:
            out["lib_max"] = m["lib_max"].reindex(out["molecule_id"]).to_numpy(dtype=float)
        miss = m.index.difference(pd.Index(out["molecule_id"].unique()))
        extra = m.loc[miss, "rr0"].to_numpy(dtype=float) if "rr0" in m.columns else np.zeros(len(miss))
    return out, extra


def read_rows(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    for c in ("qid", "pos", "formula", "is_ans"):
        if c not in df.columns:
            raise ValueError(f"в строках нет колонки {c!r}")
    df["qid"] = df["qid"].astype(str)
    df["is_ans"] = df["is_ans"].astype(bool)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows")
    ap.add_argument("--new")
    ap.add_argument("--w", type=float, default=W_DEFAULT)
    ap.add_argument("--gate", default="all", choices=GATES)
    ap.add_argument("--mode", default="mix", choices=MODES)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--g2-metric", default="z", choices=("z", "raw"))
    ap.add_argument("--gl-col", default="gl")
    ap.add_argument("--g3-col", default=None)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strata", default=None)
    ap.add_argument("--specs", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = read_rows(a.rows)
    if a.specs:
        res = run_specs(rows, json.load(open(a.specs)), k=a.k, n_boot=a.n_boot, seed=a.seed, strata=a.strata,
                        gl_col=a.gl_col)
    else:
        if not a.new:
            ap.error("--new или --specs")
        cell, qs = apply_cell(rows, a.new, w=a.w, k=a.k, mode=a.mode, gate=a.gate, gl_col=a.gl_col, tau=a.tau,
                              g2_metric=a.g2_metric, g3_col=a.g3_col)
        r = evaluate(rows, cell, qs, k=a.k, n_boot=a.n_boot, seed=a.seed, strata=a.strata)
        res = {kk: v for kk, v in r.items() if not kk.startswith("_")}
    s = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    if a.out:
        open(a.out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main(sys.argv[1:])
