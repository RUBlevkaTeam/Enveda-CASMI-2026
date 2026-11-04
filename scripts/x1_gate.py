"""X1 — офлайн-гейт правила лидера «проверка фрагментов» (casmi.fragleader) на дампе c-линии с псевдотестом.

Два шага; решения считаются до меток:
  decide — без ответов. Вход: дамп кернела --pseudo (pseudo_dump.json + pseudo_dump_final.json, то есть финал после
           rank2 и FILL) и спектры псевдотеста (pseudo_test.parquet датасета kratosyan/casmi-pseudo). Выход: файл
           решений (финальные списки, ключи метрики, решения конфигураций C0/C1/C2, контроль K, сигналы кандидатов,
           τ_E1, sha входов и кода, контракт: источник ключей, носитель кандидатов, пороги GO, откат, проверки без
           меток) и его sha256. Этот sha записывается в карточку до шага score.
  score  — с ответами (artifacts/pseudo/answers.csv). По каждой конфигурации:
           - F — срабатывания; fix — претендент = ответ; brk — лидер = ответ; neutral; net = fix − brk;
           - смены 1-го места;
           - MRR@25 до и после и ΔMRR (как метрика соревнования: ключ метрики, первые 25), с бутстрепом по молекулам;
           - доля молекул, где сигнал ставит ответ первым среди финальных 25 (EXPERIMENTS §53; порог — --share-min на
             шаге decide, то есть до меток);
           - verdict — счёт по ключу победителя, справочно. GO (§60) — поле amendment: F ≥ 3, fix ≥ 2·brk, fix − brk ≥ 3
             по рангам ответа и Σd ≥ 0 точно (total_exact). GO даёт только C2 (поле go); проход одной C0 — NO-GO.
           Отчёт сверх этого, на вердикт не влияет:
           - per_mol — строка на каждую молекулу с ответом: хэш id, кластер, источник, старый и новый ранг ответа, RR,
             d_i, событие (leader_fix, leader_break, intermediate, no_effect). Вне гейта и без срабатывания d_i = 0;
           - paired — сумма d_i по событиям: выигрыш fix, потеря brk, потери и выигрыши промежуточных рангов, точная
             сумма; SE = sd(d)/√N; 90% бутстреп с ресэмплингом кластеров по ключу метрики ответа, веса — в поле weights;
           - by_source — то же по источникам (--source-col, по умолчанию source_split, затем contributor);
           - aa — A/A: при выключенном правиле списки и RR совпадают; contract — перестановка вне гейта, неверный
             победитель; official — база и списки конфигураций через _official_metric.score против MRR харнесса;
           - control — контроль K той же формы: те же гейт и окно претендентов, скор — только позиция. Сравнение на тех
             же срабатываниях и с F случайными молекулами области (K — 4-я, последняя конфигурация сигнала, GO не даёт);
           - amendment — вердикт GO §60: поправка §59 записана до меток и действует.
  verify-replay — по желанию: переигровка цепочки pseudo_eval.Replay с побайтной сверкой. Встроенные в дамп gl_fuse /
           ice_fuse НЕ исполняются: вместо них подставляются src/casmi/glr/fuse.py и src/casmi/icr/fuse.py, вместо ячеек
           covered-only и rank2 — текст текущего сборщика. Нужно byte-equal.

Ключи SMILES: ident[0] (ключ метрики) из таблицы smiles дампа, затем key (score_key), затем сама строка SMILES. Дамп с keys_mode
'offline' без дозаполнения (scripts/pseudo_keys.py) шаг decide не принимает: ранги каналов теряют ключи. Ответы: колонка metric_key (сверка RDKit на --spot строках),
иначе RDKit.

  python scripts/x1_gate.py decide --dump R1N/pseudo_dump.json --spectra pseudo_test.parquet --configs C0,C2 \\
      --jobs 24 --out /dev/shm/x1/decisions.json [--final-dump R1N/pseudo_dump_final.json] [--neural neural_r1.json]
      [--tau-e1 X] [--share-min 0.X] [--frag-cache /dev/shm/x1/frag.npz] [--signal-scope all|formula|rule]
  python scripts/x1_gate.py score --decisions /dev/shm/x1/decisions.json --answers artifacts/pseudo/answers.csv \\
      --expect-sha <sha256 из карточки> [--json report.json] [--source-col auto|none|КОЛОНКА] [--no-official]
  python scripts/x1_gate.py verify-replay --dump R1N/pseudo_dump.json [--final-dump ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
from casmi import fragleader as fl  # noqa: E402

CHANNELS = {"e1": "base_tail", "e2": "engine", "pubchem": "pubchem"}   # канал поддержки → список дампа
SIGNALS = ("frag_default", "frag_baseline", "e1", "ice", "gl", "neural")
GO_F, GO_RATIO, GO_NET = 3, 2, 3                                       # month-plan п. 8
GO_CONFIG = "C2"                                                       # §60: живая конфигурация одна
TOP = 25
CONTROL = "K"                  # контроль той же формы: считается конфигурацией, как C0 (§58: «3 из ≤ 4»)
MAX_CONFIGS = 4                # month-plan §53: не больше 4 конфигураций на сигнал
THIRD_GATE = dict(none=(), e1=("e1_top", "e1_gap"), neural=("n_zmargin", "n_cos", "n_fp"))   # причины отказа fl.decide
EVENTS = ("leader_fix", "leader_break", "intermediate", "no_effect")
SOURCE_COLS = ("source_split", "contributor")                          # bench / псевдотест
WEIGHTS = dict(cluster_key="ключ метрики ответа; ответы с общим ключом — один кластер (компонента связности)",
               resample="кластеры целиком, с возвращением",
               row="вес 1 у строки molecule_id, как у среднего официальной метрики; колонка weight не применяется",
               cluster="вес 1/n_c у строки: каждая структура считается один раз")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _num(v):
    return fl._num(v)


# ----------------------------------------------------------------------------------------------------- входы ----
def final_lists(dump: dict, final_dump: dict | None) -> tuple[dict, str]:
    """Финальные списки после rank2 и FILL (pseudo_dump_final.json). Без итогового дампа — submission.csv дампа: это
    список до rank2, и шаг decide об этом предупреждает."""
    fin = ((final_dump or {}).get("lists") or {}).get("final")
    if fin is not None:
        return {str(m): list(v) for m, v in fin.items()}, "final"
    return {str(m): list(v) for m, v in dump["lists"]["submission.csv"].items()}, "submission.csv (до rank2)"


class Ids:
    """Идентификаторы SMILES по таблице smiles дампа: ('m', ключ метрики), ('k', score_key), ('s', строка)."""

    def __init__(self, table: dict):
        self.t = table

    def __call__(self, s: str) -> tuple:
        v = self.t.get(s) or {}
        out = []
        if v.get("ident"):
            out.append(("m", v["ident"][0]))
        if v.get("key"):
            out.append(("k", v["key"]))
        out.append(("s", s))
        return tuple(out)

    def mkey(self, s: str):
        v = self.t.get(s) or {}
        return v["ident"][0] if v.get("ident") else None

    def formula(self, s: str):
        f = (self.t.get(s) or {}).get("formula")
        return f if f and f != s else None          # _form2 при ошибке возвращает сам SMILES


def first_index(seq, ids: Ids) -> dict:
    """id → первая позиция (0-based) в списке SMILES."""
    out = {}
    for i, s in enumerate(seq or ()):
        for k in ids(s):
            out.setdefault(k, i)
    return out


def id_values(d: dict, ids: Ids) -> dict:
    """{SMILES: значение} → {id: значение} (первое конечное значение на id)."""
    out = {}
    for s, v in (d or {}).items():
        if _num(v) is None:
            continue
        for k in ids(s):
            out.setdefault(k, float(v))
    return out


def lookup(m: dict, keys: tuple):
    for k in keys:
        if k in m:
            return m[k]
    return None


def spectra_by_mol(df: pd.DataFrame) -> dict:
    """test.parquet-подобная таблица → {molecule_id: [спектр]} (mz, it, adduct, ce = collision_energy_ev, prec)."""
    out: dict = {}
    for r in df.itertuples(index=False):
        out.setdefault(str(r.molecule_id), []).append(dict(
            mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
            adduct=str(r.adduct), ce=getattr(r, "collision_energy_ev", None), prec=_num(r.precursor_mz)))
    return out


def build_inputs(dump: dict, final: dict, spectra: dict, neural: dict | None = None) -> tuple[dict, dict]:
    """→ ({mid: MolInput}, {mid: dict(mkeys, e1_scores)}). Ранги каналов поддержки: e1 — хвост BASE (порядок Engine 1
    до ICE), e2 — Engine 2, pubchem — список PubChem-канала; скоры E1 — base_e1 дампа (снимок PSEUDO-E1)."""
    ids = Ids(dump.get("smiles") or {})
    L = dump["lists"]
    e1d = dump.get("base_e1") or {}
    mols, extra = {}, {}
    for mid, fin in final.items():
        fin = [s for s in fin if s][:TOP]
        ranks = {ch: first_index((L.get(name) or {}).get(mid), ids) for ch, name in CHANNELS.items()}
        e1s = {}
        if mid in e1d:
            bt = (L.get("base_tail") or {}).get(mid) or []
            sc = e1d[mid].get("scores") or []
            if len(sc) != len(bt):
                raise ValueError(f"{mid}: base_e1.scores ({len(sc)}) не выровнены с base_tail ({len(bt)})")
            e1s = id_values(dict(zip(bt, sc)), ids)
        sims = {k: id_values((dump.get(k) or {}).get(mid) or {}, ids) for k in ("ice", "gl")}
        nn = {}
        for s, v in ((neural or {}).get(mid) or {}).items():
            for k in ids(s):
                nn.setdefault(k, v)
        cands = []
        for s in fin:
            k = ids(s)
            r = {ch: (lookup(m, k) + 1 if lookup(m, k) is not None else None) for ch, m in ranks.items()}
            cands.append(fl.Cand(smiles=s, formula=ids.formula(s), ranks=r,
                                 sims={n: lookup(m, k) for n, m in sims.items()},
                                 e1=lookup(e1s, k), neural=lookup(nn, k)))
        mols[mid] = fl.MolInput(mid=mid, final=cands, lib_max=(dump.get("lib_max") or {}).get(mid),
                                spectra=spectra.get(mid, []))
        extra[mid] = dict(mkeys=[ids.mkey(s) for s in fin],
                          e1_scores=[float(x) for x in (e1d.get(mid) or {}).get("scores") or []])
    return mols, extra


# -------------------------------------------------------------------------------------------------- фрагменты ----
def _frag_job(smiles: str):
    t = time.time()
    try:
        r = fl.fragment_sets(smiles)
    except Exception:
        r = None
    return smiles, r, time.time() - t


def heavy_atoms(smiles: str) -> int:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    return m.GetNumAtoms() if m is not None else 0


def fragment_all(smiles: list, store: fl.FragStore, jobs: int = 1, max_atoms: int = 0, log=print) -> dict:
    """Наборы фрагментов для SMILES не из кэша: пул процессов spawn, длинные SMILES первыми. max_atoms > 0 — у
    молекул крупнее наборов нет (None). → статистика."""
    todo = sorted({s for s in smiles if s not in store}, key=lambda s: (-len(s), s))
    st = dict(n=len(todo), skipped_big=0, failed=0, seconds=0.0, max_s=0.0)
    if max_atoms > 0:
        big = {s for s in todo if heavy_atoms(s) > max_atoms}
        for s in big:
            store.put(s, None)
        st["skipped_big"] = len(big)
        todo = [s for s in todo if s not in big]
    t0 = time.time()
    if store._f is not fl.fragment_sets:               # свой фрагментер хранилища (тесты) — в этом процессе
        for s in todo:
            st["failed"] += store.get(s) is None
    elif jobs <= 1 or len(todo) < 2:
        for s, r, dt in map(_frag_job, todo):
            store.put(s, r)
            st["failed"] += r is None
            st["max_s"] = max(st["max_s"], dt)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as ex:
            for k, (s, r, dt) in enumerate(ex.map(_frag_job, todo, chunksize=1), 1):
                store.put(s, r)
                st["failed"] += r is None
                st["max_s"] = max(st["max_s"], dt)
                if k % 200 == 0:
                    log(f"  фрагменты: {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    st["seconds"] = round(time.time() - t0, 1)
    return st


def save_frag_cache(path, store: fl.FragStore) -> None:
    """Кэш наборов фрагментов — npz без pickle: SMILES, смещения и массы d1 / d2, флаг разбора."""
    items = sorted(store._c.items())
    smi = np.array([s for s, _ in items], dtype=str)
    ok = np.array([v is not None for _, v in items], dtype=bool)
    parts = {}
    for j in (0, 1):
        arrs = [np.asarray(v[j], np.float64) if v is not None else np.zeros(0) for _, v in items]
        parts[f"d{j + 1}"] = np.concatenate(arrs) if arrs else np.zeros(0)
        parts[f"o{j + 1}"] = np.cumsum([0] + [len(a) for a in arrs]).astype(np.int64)
    np.savez(path, smiles=smi, ok=ok, **parts)


def load_frag_cache(path, store: fl.FragStore) -> int:
    z = np.load(path, allow_pickle=False)
    for i, s in enumerate(z["smiles"].tolist()):
        if not z["ok"][i]:
            store.put(s, None)
            continue
        d1 = z["d1"][z["o1"][i]:z["o1"][i + 1]]
        d2 = z["d2"][z["o2"][i]:z["o2"][i + 1]]
        store.put(s, (d1.copy(), d2.copy()))
    return len(z["smiles"])


# ----------------------------------------------------------------------------------------------------- decide ----
def contenders(mol: fl.MolInput, cfg: fl.RuleCfg) -> list[int]:
    fin = mol.final
    return [i for i in range(1, min(cfg.contenders_upto, len(fin)))
            if fin[i].formula is not None and fin[i].formula == fin[0].formula]


def control_decisions(mols: dict, gates: dict, base: fl.RuleCfg) -> dict:
    """Контроль K той же формы (EXPERIMENTS §46 P2d): те же гейт и окно претендентов, тот же ход (претендент на 1-е
    место, лидер на 2-е), но скор — только позиция в финале, то есть выбирается ближайший претендент с формулой лидера.
    Новой информации, порогов и параметров нет, меток не нужно. Статус fired — молекула в области действия правила."""
    out = {}
    for mid, m in mols.items():
        pos = contenders(m, base) if gates[mid][0] else []
        out[mid] = dict(status="fired" if pos else "gate_closed" if not gates[mid][0] else "no_contender",
                        winner=pos[0] if pos else None)
    return out


def control_for(dec: dict, cfg: fl.RuleCfg) -> dict:
    """K конфигурации с третьим гейтом: ближайший претендент, прошедший этот гейт; фрагментные пороги не смотрим. Иначе
    выигрыш C2 над K мог бы идти от «E1 не возражает», а не от фрагментов. Претендент без фрагментов выбыл: fl.decide
    не дошёл до его гейта, и правило взять его не может. Молекулы, которые правило не оценило, вне области K."""
    out = {}
    for mid, v in dec.items():
        if v["status"] not in ("fired", "not_fired"):
            out[mid] = dict(status=v["status"], winner=None)
            continue
        pos = [a["pos"] for a in v["contenders"]
               if "frag" not in a["fail"] and not set(a["fail"]) & set(THIRD_GATE[cfg.gate])]
        out[mid] = dict(status="fired" if pos else "third_gate_closed", winner=pos[0] if pos else None)
    return out


def run_decide(mols: dict, extra: dict, configs: list, store: fl.FragStore, tau_e1: float | None = None,
               signal_scope: str = "all", jobs: int = 1, max_atoms: int = 0, log=print) -> dict:
    """Решения всех конфигураций без меток + сигналы кандидатов. τ_E1 (если нужен C2 и не задан) — медиана отрывов
    E1 #1 − #2 по молекулам с открытым гейтом."""
    base = fl.CONFIGS["C0"]
    gates = {mid: fl.gate_state(m, base) for mid, m in mols.items()}
    tau_info = None
    if "C2" in configs:
        if tau_e1 is None:
            gaps = [fl.e1_gap(extra[mid]["e1_scores"]) for mid, (o, _, _) in gates.items() if o]
            tau_e1 = fl.tau_from_gaps(gaps)
            tau_info = dict(source="median E1 #1-#2 gap over gate-open molecules",
                            n=sum(g is not None for g in gaps), tau=tau_e1)
        else:
            tau_info = dict(source="--tau-e1", n=None, tau=tau_e1)
    need = []
    for mid, m in mols.items():
        o, _, sel = gates[mid]
        if o:
            need += [m.final[0].smiles] + [m.final[i].smiles for i in contenders(m, base)]
        if sel and signal_scope == "all":
            need += [c.smiles for c in m.final]
        elif sel and signal_scope == "formula" and m.final:
            need += [c.smiles for c in m.final if c.formula is not None and c.formula == m.final[0].formula]
    fst = fragment_all(need, store, jobs=jobs, max_atoms=max_atoms, log=log)
    log(f"фрагменты: {fst}", flush=True)
    dec = {c: {} for c in configs}
    for c in configs:
        cfg = fl.CONFIGS[c]
        for mid, m in mols.items():
            dec[c][mid] = fl.decide(m, cfg, store, tau_e1=tau_e1 if cfg.gate == "e1" else None)
    out_mols = {}
    for mid, m in mols.items():
        o, why, sel = gates[mid]
        sig = {k: [None] * len(m.final) for k in SIGNALS}
        for i, c in enumerate(m.final):
            fs = store.get(c.smiles) if c.smiles in store else None
            fr = fl.signal_frag(fs, sel, store)
            if fr is not None:
                sig["frag_default"][i], sig["frag_baseline"][i] = fr
            sig["e1"][i] = _num(c.e1)
            sig["ice"][i] = _num(c.sims.get("ice"))
            sig["gl"][i] = _num(c.sims.get("gl"))
            if c.neural and c.neural.get("ok"):
                sig["neural"][i] = _num(c.neural.get("combined"))
        out_mols[mid] = dict(final=[c.smiles for c in m.final], mkeys=extra[mid]["mkeys"],
                             gate=dict(open=o, reason=why, n_spectra=len(sel), lib_max=_num(m.lib_max)),
                             signals=sig)
    return dict(mols=out_mols, decisions=dec, control=control_decisions(mols, gates, base),
                control_by_config={c: control_for(dec[c], fl.CONFIGS[c]) for c in configs
                                   if fl.CONFIGS[c].gate != "none"},
                tau_e1=tau_info, frag_stats=fst)


def control_name(res: dict, c: str) -> str | None:
    """Имя контроля конфигурации c в control_sets: свой K у конфигурации с третьим гейтом, иначе общий."""
    if c in (res.get("control_by_config") or {}):
        return f"{CONTROL}:{c}"
    return CONTROL if res.get("control") is not None else None


def control_sets(res: dict) -> dict:
    out = {} if res.get("control") is None else {CONTROL: res["control"]}
    out.update({f"{CONTROL}:{c}": k for c, k in (res.get("control_by_config") or {}).items()})
    return out


def contract_check(res: dict) -> dict:
    """Проверки файла решений без меток. Для каждой конфигурации и K: при выключенном правиле список не меняется; вне
    гейта и без срабатывания перестановки нет; победитель — в окне претендентов и прошёл правило; ход двигает только
    места 1..победитель. Срабатывания правила лежат внутри области K. Счётчики нарушений в errors, ok — их нет."""
    err = dict(off_list=0, keys_misaligned=0, moved_closed_gate=0, moved_not_fired=0, bad_winner=0, not_passed=0,
               outside_region=0)
    limit = fl.CONFIGS["C0"].contenders_upto
    regions = {c: {m for m, v in k.items() if v.get("status") == "fired"} for c, k in control_sets(res).items()}
    region = regions.get(CONTROL, set())
    sets = dict(res.get("decisions") or {})
    sets.update(control_sets(res))
    fired = {}
    for c, dec in sets.items():
        fired[c] = 0
        for mid, mol in res["mols"].items():
            fin = mol["final"]
            err["off_list"] += fl.apply_decision(fin, None) != fin
            err["keys_misaligned"] += len(mol["mkeys"]) != len(fin)
            v = dec.get(mid) or {}
            w = v.get("winner")
            if v.get("status") != "fired":
                err["moved_not_fired"] += w is not None
                continue
            fired[c] += 1
            err["moved_closed_gate"] += not mol["gate"]["open"]
            if not (isinstance(w, int) and 0 < w < min(limit, len(fin))):
                err["bad_winner"] += 1
                continue
            new = fl.apply_decision(fin, w)
            err["bad_winner"] += (new[0] != fin[w] or new[1] != fin[0] or new[w + 1:] != fin[w + 1:]
                                  or sorted(new) != sorted(fin))
            if c not in regions:
                err["not_passed"] += not any(a.get("pos") == w and a.get("ok") for a in v.get("contenders") or ())
                own = control_name(res, c)
                err["outside_region"] += own is not None and mid not in regions[own]
    return dict(ok=not any(err.values()), errors=err, fired=fired, region=len(region),
                regions={c: len(v) for c, v in regions.items()}, n_mols=len(res["mols"]),
                gate_open=sum(1 for m in res["mols"].values() if m["gate"]["open"]))


def contract_meta(dump_meta: dict, res: dict) -> dict:
    """Что фиксируется до меток сверх остальной meta (база, входы и пороги правила там уже есть, sha — в карточке)."""
    import rdkit
    mk = [k for m in res["mols"].values() for k in m["mkeys"]]
    lens = [len(m["final"]) for m in res["mols"].values()]
    return dict(
        metric_key=dict(source="ident[0] таблицы smiles дампа; недостающие — RDKit на шаге score", n=len(mk),
                        n_missing=sum(k is None for k in mk), keys_mode=dump_meta.get("keys_mode"),
                        keys_filled=dump_meta.get("keys_filled"), rdkit=rdkit.__version__),
        support=dict(top=TOP, n_lists=len(lens), n_short=sum(n < TOP for n in lens), n_empty=sum(n == 0 for n in lens),
                     contenders_upto=fl.CONFIGS["C0"].contenders_upto),
        go=dict(F=GO_F, ratio=GO_RATIO, net=GO_NET, sum_d_min=0, by_rank=True, config=GO_CONFIG),
        fallback="gate_closed, no_contender, unscored, not_fired — база без изменений",
        configs=dict(rule=sorted(fl.CONFIGS), control=CONTROL, n=len(fl.CONFIGS) + 1, limit=MAX_CONFIGS),
        checks=contract_check(res))


def summary_decide(res: dict) -> list[str]:
    lines = []
    n = len(res["mols"])
    g = sum(v["gate"]["open"] for v in res["mols"].values())
    lines.append(f"молекул {n}, гейт открыт {g} (g = {g / max(n, 1):.3f})")
    for c, d in res["decisions"].items():
        cnt = {}
        for v in d.values():
            k = v["status"] + (f":{v['reason']}" if v.get("reason") else "")
            cnt[k] = cnt.get(k, 0) + 1
        F = cnt.get("fired", 0)
        lines.append(f"{c}: F = {F} (f = {F / max(n, 1):.3f}) | "
                     + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    if res.get("tau_e1"):
        lines.append(f"τ_E1 = {res['tau_e1']}")
    chk = contract_check(res)
    lines.append(f"контроль {CONTROL}: область {chk['region']} молекул | проверки без меток: "
                 + ("ok" if chk["ok"] else f"НАРУШЕНЫ {chk['errors']}"))
    return lines


# ------------------------------------------------------------------------------------------------------ score ----
def clean_answers(a: pd.DataFrame) -> pd.DataFrame:
    """Без маркушевых структур (R-группы), как pseudo_eval.clean_answers."""
    bad = a.smiles.astype(str).str.contains(r"\*|\|", regex=True)
    return a[~bad].reset_index(drop=True)


def _canon(s: str):
    from casmi import _official_metric as official
    official.install_dependencies()
    return official.canonicalize_smiles_to_ik14(s)


def truth_keys(answers: pd.DataFrame, spot: int = 3) -> dict:
    """{mid: множество ключей метрики ответа}. Колонка metric_key — с RDKit-сверкой первых spot строк; иначе RDKit по
    всем допустимым SMILES ответа (через запятую)."""
    a = clean_answers(answers)
    out = {}
    use_col = "metric_key" in a.columns and a["metric_key"].notna().all()
    for i, r in enumerate(a.itertuples(index=False)):
        if use_col:
            out[str(r.molecule_id)] = {str(r.metric_key)}
            if i < spot:
                got = {_canon(x) for x in str(r.smiles).split(",") if x}
                if str(r.metric_key) not in got:
                    raise ValueError(f"metric_key {r.molecule_id} не совпал с RDKit")
        else:
            out[str(r.molecule_id)] = {k for k in (_canon(x) for x in str(r.smiles).split(",") if x) if k}
    return out


def _keys(mol: dict) -> list:
    """Ключи метрики финального списка: из файла решений, недостающие — RDKit."""
    return [k if k is not None else _canon(s) for s, k in zip(mol["final"], mol["mkeys"])]


def rr_of(keys: list, truth: set) -> float:
    """1/ранг первого кандидата с ключом ответа среди первых 25 (как reciprocal_ranks метрики), иначе 0."""
    for rank, k in enumerate(keys[:TOP], 1):
        if k is not None and k in truth:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(d: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def hid(x) -> str:
    """Идентификатор в таблицах отчёта: sha256[:10], как audit_submission.hid."""
    return hashlib.sha256(str(x).encode()).hexdigest()[:10]


def rank_of(keys: list, truth: set) -> int | None:
    """Ранг (с 1) первого кандидата с ключом ответа среди первых 25, иначе None."""
    for rank, k in enumerate(keys[:TOP], 1):
        if k is not None and k in truth:
            return rank
    return None


def event_of(old: int | None, new: int | None) -> str:
    """Событие по рангам ответа; None — ответа нет в первых 25."""
    if old == new:
        return "no_effect"
    if new == 1:
        return "leader_fix"
    return "leader_break" if old == 1 else "intermediate"


def metric_clusters(truth: dict) -> dict:
    """{mid: метка кластера}. Ответы с общим ключом метрики — один кластер; у ответа может быть несколько допустимых
    ключей, поэтому кластер — компонента связности. Молекула без ключа — свой кластер."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for mid, ks in truth.items():
        for k in ks:
            parent[find(("k", k))] = find(("m", mid))
    return {mid: str(find(("m", mid))[1]) for mid in truth}


def cluster_boot(d, clusters, n_boot: int = 2000, seed: int = 0, level: float = 0.90) -> dict:
    """Бутстреп с ресэмплингом кластеров целиком, две системы весов (WEIGHTS). row — сумма d выборки / число её строк
    (как glft.evaluate.boot_mean); cluster — среднее средних по кластерам. Каждая строка в своём кластере — то же, что
    bootstrap_ci."""
    d = np.asarray(d, np.float64)
    if not len(d):
        return dict(n_clusters=0, level=level, row=dict(mean=None, lo=None, hi=None),
                    cluster=dict(mean=None, lo=None, hi=None))
    codes = pd.factorize(np.asarray(clusters, dtype=object))[0]
    s, n = np.bincount(codes, d), np.bincount(codes).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    q = [(1 - level) / 2, (1 + level) / 2]
    lo, hi = np.quantile(s[idx].sum(1) / n[idx].sum(1), q)
    m = s / n
    clo, chi = np.quantile(m[idx].mean(1), q)
    return dict(n_clusters=len(s), level=level, row=dict(mean=float(d.mean()), lo=float(lo), hi=float(hi)),
                cluster=dict(mean=float(m.mean()), lo=float(clo), hi=float(chi)))


def paired_rows(res: dict, truth: dict, keys: dict, dec: dict, mids: list, clusters: dict, sources: dict) -> list:
    """Строка на каждую молекулу с ответом, включая молекулы вне гейта (d = 0) и отсутствующие в решениях. Id — хэши."""
    rows = []
    for mid in mids:
        mol = res["mols"].get(mid)
        ks = keys.get(mid, [])
        v = dec.get(mid) or {}
        w = v.get("winner") if v.get("status") == "fired" else None
        old, new = rank_of(ks, truth[mid]), rank_of(fl.apply_decision(ks, w), truth[mid])
        rr_old, rr_new = 1.0 / old if old else 0.0, 1.0 / new if new else 0.0
        rows.append(dict(id=hid(mid), cluster=hid(clusters[mid]), source=sources.get(mid),
                         gate_open=bool(mol and mol["gate"]["open"]),
                         status=v.get("status") or ("missing" if mol is None else "off"),
                         pos=w + 1 if w else None, old_rank=old, new_rank=new, rr_old=rr_old, rr_new=rr_new,
                         d=rr_new - rr_old, event=event_of(old, new)))
    return rows


def _rr_exact(rank: int | None) -> Fraction:
    return Fraction(1, rank) if rank else Fraction(0)


def paired_summary(rows: list, n_boot: int = 2000, seed: int = 0) -> dict:
    """Полная парная разность по строкам paired_rows: события, суммы RR, SE, бутстреп. total_exact — дробь: ранги
    целые, а сравнение суммы с нулём не должно зависеть от округления."""
    d = np.array([r["d"] for r in rows], dtype=np.float64)
    part = lambda e, f: float(sum(r["d"] for r in rows if r["event"] == e and f(r["d"])))        # noqa: E731
    total = sum((_rr_exact(r["new_rank"]) - _rr_exact(r["old_rank"]) for r in rows), Fraction(0))
    n = len(rows)
    return dict(n=n, fired=sum(r["status"] == "fired" for r in rows), n_nonzero=int((d != 0).sum()),
                events={e: sum(r["event"] == e for r in rows) for e in EVENTS},
                fired_no_effect=sum(r["status"] == "fired" and r["event"] == "no_effect" for r in rows),
                rr=dict(fix_gain=part("leader_fix", lambda x: True), brk_loss=part("leader_break", lambda x: True),
                        int_gain=part("intermediate", lambda x: x > 0), int_loss=part("intermediate", lambda x: x < 0),
                        total=float(total)),
                total_exact=str(total), mean=float(d.mean()) if n else None,
                sd=float(d.std(ddof=1)) if n > 1 else None,
                se_iid=float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
                mrr_old=float(np.mean([r["rr_old"] for r in rows])) if n else None,
                mrr_new=float(np.mean([r["rr_new"] for r in rows])) if n else None,
                boot=cluster_boot(d, [r["cluster"] for r in rows], n_boot, seed))


def by_source(rows: list, n_boot: int = 2000, seed: int = 0) -> dict | None:
    """paired_summary по источникам; колонки источника нет — None."""
    groups: dict = {}
    for r in rows:
        if r["source"] is not None:
            groups.setdefault(r["source"], []).append(r)
    return {s: paired_summary(g, n_boot, seed) for s, g in sorted(groups.items())} or None


def aa_rule_off(res: dict, truth: dict, keys: dict, mids: list, clusters: dict, sources: dict) -> tuple[dict, list]:
    """A/A: то же применение решений, что у конфигураций, с выключенным правилом. Построчно должны совпасть список и RR
    (rank_of против rr_of, это разные пути), а не только среднее. → (отчёт, строки)."""
    rows = paired_rows(res, truth, keys, {}, mids, clusters, sources)
    list_diff = sum(fl.apply_decision(keys.get(m, []), None) != keys.get(m, []) for m in mids)
    rr_diff = sum(r["rr_new"] != r["rr_old"] or r["rr_old"] != rr_of(keys.get(m, []), truth[m])
                  for m, r in zip(mids, rows))
    return dict(ok=not list_diff and not rr_diff, n=len(mids), list_diff=list_diff, rr_diff=rr_diff,
                mrr_off=float(np.mean([r["rr_new"] for r in rows])) if rows else None), rows


def base_ranks(rows: list) -> dict:
    """Где стоит ответ в базе: 1, 2–6 (окно претендентов), 7–25, нет в первых 25."""
    rk = [r["old_rank"] for r in rows]
    return {"1": sum(x == 1 for x in rk), "2-6": sum(x is not None and 2 <= x <= 6 for x in rk),
            "7-25": sum(x is not None and x > 6 for x in rk), "absent": sum(x is None for x in rk)}


def control_compare(rule: list, ctrl: list) -> dict:
    """Правило против K, те же молекулы в том же порядке. same_fired: на срабатываниях правила выбор претендента.
    region: выбор молекул; F случайных молекул области K дали бы в сумме F·среднее (SD выборки без возвращения)."""
    pairs = [(r, k) for r, k in zip(rule, ctrl) if r["status"] == "fired"]
    reg = [k["d"] for k in ctrl if k["status"] == "fired"]
    F, R = len(pairs), len(reg)
    sum_rule = float(sum(r["d"] for r, _ in pairs))
    mean = float(np.mean(reg)) if R else None
    sd = float(np.std(reg, ddof=1) * math.sqrt(F * (1 - F / R))) if R > 1 and F <= R else None
    return dict(F=F, same_winner=sum(r["pos"] == k["pos"] for r, k in pairs), sum_rule=sum_rule,
                sum_control=float(sum(k["d"] for _, k in pairs)), region_n=R, region_mean=mean,
                expect_F=F * mean if R else None, expect_F_sd=sd,
                rule_minus_expect=sum_rule - F * mean if R else None)


def amended_verdict(F: int, paired: dict, gate: str) -> dict:
    """GO §60: fix и brk по рангам ответа плюс Σd ≥ 0 на наборе (поправка §59, записана до меток). Только условие И
    к порогам verdict(); сам verdict() не меняется."""
    ev = paired["events"]
    v = verdict(F, ev["leader_fix"], ev["leader_break"], gate)
    total_ok = Fraction(paired["total_exact"]) >= 0
    if v.startswith("проходит") and not total_ok:
        v = "NO-GO (Σd < 0)"
    return dict(verdict=v, total_ge_0=total_ok, recorded=True)


def truth_sources(answers: pd.DataFrame, col: str = "auto") -> tuple:
    """(колонка, {mid: источник}) для разбивки: auto — первая из SOURCE_COLS, none — без разбивки."""
    a = clean_answers(answers)
    if col == "auto":
        col = next((c for c in SOURCE_COLS if c in a.columns), "none")
    if col == "none":
        return None, {}
    if col not in a.columns:
        raise ValueError(f"колонки источника {col!r} нет в ответах: {list(a.columns)}")
    return col, {str(m): "NA" if pd.isna(v) else str(v) for m, v in zip(a.molecule_id, a[col])}


def answer_weights(answers: pd.DataFrame) -> dict:
    """Колонка weight (pseudo_eval.read_answers) здесь не применяется: метрика невзвешенная. → сколько весов ≠ 1."""
    a = clean_answers(answers)
    if "weight" not in a.columns:
        return dict(col=False, n_ne_1=0)
    w = pd.to_numeric(a["weight"], errors="coerce").fillna(1.0)
    return dict(col=True, n_ne_1=int((w != 1.0).sum()))


def official_check(res: dict, answers: pd.DataFrame, rep: dict) -> dict:
    """Официальная метрика на тех же SMILES: база (выключенное правило) и списки конфигураций против MRR харнесса. Ловит
    неверные ключи файла решений и расхождение rr_of с метрикой. Только после открытия меток."""
    from casmi import _official_metric as official
    a = clean_answers(answers)
    sol = a[["molecule_id", "smiles"]].astype({"molecule_id": str})
    ids = set(sol.molecule_id)

    def run(dec: dict) -> float:
        rows = []
        for mid, m in res["mols"].items():
            v = dec.get(mid) or {}
            if mid in ids and m["final"]:
                w = v.get("winner") if v.get("status") == "fired" else None
                rows.append((mid, ";".join(fl.apply_decision(m["final"], w))))
        return official.score(sol, pd.DataFrame(rows, columns=["molecule_id", "smiles"]), "molecule_id", max_rank=TOP)

    try:
        out = dict(base=dict(official=run({}), harness=rep["aa"]["mrr_off"]))
        for c, r in rep["configs"].items():
            out[c] = dict(official=run(res["decisions"][c]), harness=r["mrr_after"])
    except Exception as e:                  # метрика отвергла файл: отчёт важнее, текст ошибки содержит id и SMILES
        return dict(ok=False, error=type(e).__name__, scores=None)
    return dict(ok=all(abs(v["official"] - v["harness"]) < 1e-12 for v in out.values()), scores=out)


def provenance_check(res: dict) -> dict:
    """Шаг score: тот ли это код и та ли база, что записаны на шаге decide."""
    meta = res.get("meta") or {}
    code = {p.name: sha256_file(p) for p in (Path(fl.__file__), Path(__file__))}
    return dict(code_same=meta.get("code_sha256") == code, final_source=meta.get("final_source"),
                final_ok=meta.get("final_source") == "final", contract_recorded="contract" in meta)


def score_ready(res: dict, expect_sha: str | None) -> dict:
    """До чтения ответов: метки открываются один раз, поэтому не тот код, не та база или нарушенный контракт — отказ, а
    не предупреждение после отчёта. → provenance_check."""
    prov, chk = provenance_check(res), contract_check(res)
    if not (expect_sha and prov["code_same"] and prov["final_ok"] and prov["contract_recorded"] and chk["ok"]):
        raise SystemExit(f"ответы не открываю: --expect-sha {bool(expect_sha)}, provenance {prov}, "
                         f"проверки {chk['errors']}")
    return prov


def verdict(F: int, fix: int, brk: int, gate: str) -> str:
    if F < GO_F:
        v = f"NO-GO (непроверяемо: F < {GO_F})"
    elif fix >= GO_RATIO * brk and fix - brk >= GO_NET:
        v = "проходит на этом наборе"
    else:
        v = "NO-GO"
    if gate == "none" and v.startswith("проходит"):
        v += " (C0 — контроль: одна C0 не даёт GO)"
    return v


def signal_shares(res: dict, truth: dict, keys: dict, share_min=None) -> dict:
    """Доля молекул, где сигнал ставит ответ первым среди финальных 25 (ничьи — по позиции), против доли, где ответ уже
    1-й в финале, на тех же молекулах. Популяции: gate_open и all (все молекулы с ответом в топ-25 и сигналом у
    ответа)."""
    out = {}
    for pop in ("gate_open", "all"):
        out[pop] = {}
        for sname in SIGNALS:
            n = top = base = 0
            for mid, mol in res["mols"].items():
                if mid not in truth or (pop == "gate_open" and not mol["gate"]["open"]):
                    continue
                ks = keys[mid][:TOP]
                vals = mol["signals"][sname][:TOP]
                hit = [i for i, k in enumerate(ks) if k in truth[mid]]
                if not hit or vals[hit[0]] is None:
                    continue
                t = hit[0]
                scored = [(-v, i) for i, v in enumerate(vals) if v is not None]
                n += 1
                top += min(scored)[1] == t
                base += t == 0
            row = dict(n=n, share=top / n if n else None, final_share=base / n if n else None,
                       beats_final=(top >= base) if n else None)          # сигнал не хуже финального порядка
            if share_min is not None and n:
                row["pass"] = row["share"] >= share_min
            out[pop][sname] = row
    return out


def run_score(res: dict, truth: dict, share_min=None, sources: dict | None = None) -> dict:
    keys = {mid: _keys(m) for mid, m in res["mols"].items()}
    mids = sorted(truth)
    N = len(mids)
    g = sum(1 for m in res["mols"].values() if m["gate"]["open"])
    rep = dict(N=N, n_mols=len(res["mols"]), gate_open=g, configs={}, shares=signal_shares(res, truth, keys, share_min))
    sources = sources or {}
    clusters = metric_clusters(truth)
    rep["aa"], base_rows = aa_rule_off(res, truth, keys, mids, clusters, sources)
    rep.update(weights=WEIGHTS, n_clusters=len(set(clusters.values())), contract=contract_check(res),
               base_ranks=base_ranks(base_rows), control=None)
    k_rows = {n: paired_rows(res, truth, keys, k, mids, clusters, sources) for n, k in control_sets(res).items()}
    if k_rows:
        rep["control"] = dict(name=CONTROL, score="−позиция в финале: ближайший претендент с формулой лидера; у "
                              "конфигурации с третьим гейтом — ближайший, прошедший этот гейт",
                              verdict="контроль: GO не даёт",
                              regions={n: paired_summary([r for r in t if r["status"] == "fired"])
                                       for n, t in k_rows.items()})
    for c, d in res["decisions"].items():
        gate = fl.CONFIGS[c].gate
        rr0, rr1, rows = [], [], []
        fix = brk = neu = top1 = 0
        for mid in mids:
            if mid not in res["mols"]:
                rr0.append(0.0)
                rr1.append(0.0)
                continue
            ks = keys[mid]
            r0 = rr_of(ks, truth[mid])
            v = d.get(mid) or {}
            w = v.get("winner") if v.get("status") == "fired" else None
            k1 = fl.apply_decision(ks, w)
            r1 = rr_of(k1, truth[mid])
            rr0.append(r0)
            rr1.append(r1)
            if w:
                kind = "fix" if ks[w] in truth[mid] else "brk" if ks[0] in truth[mid] else "neutral"
                fix += kind == "fix"
                brk += kind == "brk"
                neu += kind == "neutral"
                top1 += ks[w] != ks[0]
                a = next(x for x in v["contenders"] if x["pos"] == w)
                rows.append(dict(mid=mid, pos=w + 1, outcome=kind, dRR=r1 - r0,
                                 **{k: a.get(k) for k in ("margin_new", "margin_old", "frag_new", "chunk_share",
                                                          "supports", "vote", "nmargin", "e1_gap")}))
        F = sum(1 for mid in mids if (d.get(mid) or {}).get("status") == "fired")
        F_all = sum(1 for v in d.values() if v.get("status") == "fired")      # и у молекул без годного ответа
        diff = np.array(rr1) - np.array(rr0)
        lo, hi = bootstrap_ci(diff)
        rep["configs"][c] = dict(gate=gate, F=F, F_all=F_all, f=F / N if N else None, fix=fix, brk=brk, neutral=neu,
                                 net=fix - brk,
                                 top1_changes=top1, mrr_before=float(np.mean(rr0)) if N else None,
                                 mrr_after=float(np.mean(rr1)) if N else None,
                                 dmrr=float(diff.mean()) if N else None, dmrr_mol=float(diff.sum()),
                                 dmrr_ci90=[lo, hi], verdict=verdict(F, fix, brk, gate), firings=rows)
        table = paired_rows(res, truth, keys, d, mids, clusters, sources)
        paired = paired_summary(table)
        rep["configs"][c].update(
            paired=paired, per_mol=table, by_source=by_source(table), amendment=amended_verdict(F, paired, gate),
            control=control_compare(table, k_rows[control_name(res, c)]) if k_rows else None,
            fix_not_by_rank=fix - paired["events"]["leader_fix"],     # fix по ключу победителя, а RR не изменился
            d_matches_diff=bool(np.array_equal(diff, [r["d"] for r in table])),
            outside_nonzero=sum(r["d"] != 0 for r in table if r["status"] != "fired"))
    go = rep["configs"].get(GO_CONFIG)
    rep["go"] = dict(config=GO_CONFIG, passed=bool(go and go["amendment"]["verdict"] == "проходит на этом наборе"))
    return rep


def _events_line(p: dict) -> str:
    e, x = p["events"], p["rr"]
    return (f"fix {e['leader_fix']} ({x['fix_gain']:+.3f}) | brk {e['leader_break']} ({x['brk_loss']:+.3f}) | "
            f"промежуточные {e['intermediate']} (потери {x['int_loss']:+.3f}, выигрыши {x['int_gain']:+.3f}) | "
            f"без влияния {e['no_effect']}, из них срабатываний {p['fired_no_effect']} | Σd {p['total_exact']} "
            f"= {x['total']:+.4f}")


def _ci(b: dict) -> str:
    return f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]"


def print_paired(r: dict) -> None:
    p = r["paired"]
    print(f"   события: {_events_line(p)}")
    if p["n"]:
        b = p["boot"]
        print(f"   d_i: N {p['n']}, ненулевых {p['n_nonzero']}, кластеров {b['n_clusters']}, "
              f"SE (iid) {p['se_iid'] or 0:.4f} | "
              f"{b['level']:.0%} бутстреп: веса строк {_ci(b['row'])}, веса структур {_ci(b['cluster'])}")
    if r["fix_not_by_rank"] or not r["d_matches_diff"] or r["outside_nonzero"]:
        print(f"   ВНИМАНИЕ: fix без смены ранга {r['fix_not_by_rank']}, d_i вне срабатываний {r['outside_nonzero']}, "
              f"d_i = разность RR: {r['d_matches_diff']}")
    k = r["control"]
    if k:
        print(f"   контроль: те же срабатывания Σ правило {k['sum_rule']:+.3f}, K {k['sum_control']:+.3f} "
              f"(тот же победитель {k['same_winner']}/{k['F']}) | F случайных из области {k['region_n']}: "
              + (f"{k['expect_F']:+.3f} ± {k['expect_F_sd'] if k['expect_F_sd'] is not None else float('nan'):.3f}"
                 if k["region_n"] else "—"))
    print(f"   GO §60 (по рангам, Σd ≥ 0): {r['amendment']['verdict']}")
    for s, q in (r["by_source"] or {}).items():
        print(f"   источник {s}: N {q['n']}, F {q['fired']} | {_events_line(q)}")


def print_score(rep: dict) -> None:
    print(f"молекул с ответом: {rep['N']} (в решениях {rep['n_mols']}, гейт открыт {rep['gate_open']})")
    print(f"ответ в базе, места {rep['base_ranks']} | кластеров {rep['n_clusters']} | A/A: "
          + ("ok" if rep["aa"]["ok"] else f"НАРУШЕНО {rep['aa']}")
          + " | проверки файла: " + ("ok" if rep["contract"]["ok"] else f"НАРУШЕНЫ {rep['contract']['errors']}"))
    for name, bad in (("official", rep.get("official") and not rep["official"]["ok"]),
                      ("provenance", rep.get("provenance") and not (rep["provenance"]["code_same"]
                                                                    and rep["provenance"]["final_ok"]))):
        if bad:
            print(f"ВНИМАНИЕ: {name}: {rep[name]}")
    if rep.get("answer_weights", {}).get("n_ne_1"):
        print(f"ВНИМАНИЕ: весов ≠ 1 в ответах: {rep['answer_weights']['n_ne_1']}; здесь они не применяются")
    for c, r in rep["configs"].items():
        print(f"{c} [{r['gate']}]: F {r['F']} (всего {r['F_all']}) | fix {r['fix']} brk {r['brk']} "
              f"neutral {r['neutral']} net {r['net']} | "
              f"смен 1-го места {r['top1_changes']} | MRR {r['mrr_before']:.4f} → {r['mrr_after']:.4f} "
              f"(Δ {r['dmrr']:+.4f} = {r['dmrr_mol']:+.2f} мол., "
              f"90% [{r['dmrr_ci90'][0]:+.4f}, {r['dmrr_ci90'][1]:+.4f}]) "
              f"| по ключу, справочно: {r['verdict']}")
        for x in r["firings"]:
            print("   ", json.dumps(x, default=lambda o: round(o, 4) if isinstance(o, float) else str(o)))
        print_paired(r)
    print(f"GO X1 (только {rep['go']['config']}): {'да' if rep['go']['passed'] else 'нет'}")
    if rep.get("control"):
        print(f"контроль {rep['control']['name']} ({rep['control']['score']}; {rep['control']['verdict']}):")
        for n, k in rep["control"]["regions"].items():
            print(f"   {n}: область {k['n']} | {_events_line(k)}")
    for pop, rows in rep["shares"].items():
        print(f"доля «сигнал ставит ответ первым среди финальных 25» ({pop}):")
        for s, row in rows.items():
            if row["n"]:
                print(f"   {s:14s} n {row['n']:4d} | сигнал {row['share']:.3f} | финал {row['final_share']:.3f} | "
                      f"не хуже финала {'да' if row['beats_final'] else 'нет'}"
                      + (f" | порог {'пройден' if row['pass'] else 'нет'}" if "pass" in row else ""))


# --------------------------------------------------------------------------------------------- verify-replay ----
OWN_FUSE = {"gl_fuse": ROOT / "src" / "casmi" / "glr" / "fuse.py",
            "ice_fuse": ROOT / "src" / "casmi" / "icr" / "fuse.py"}


def safe_sources(dump: dict) -> tuple[dict, dict]:
    """Дамп с подменёнными исходниками: gl_fuse / ice_fuse — наши модули, ячейки covered-only и rank2 — текст текущего
    сборщика. Встроенные в дамп исходники не исполняются. → (дамп, {имя: совпал ли sha встроенного с подставленным})."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import prepare_kaggle_e006 as pk
    for p in OWN_FUSE.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    src = dict(dump.get("sources") or {})
    new = {n: p.read_text(encoding="utf-8") for n, p in OWN_FUSE.items()}
    new["gl_covered_cell"] = pk.GL_COVERED_CELL
    new["e2rank2_cell"] = pk.E2RANK2_CELL
    h = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest() if t is not None else None   # noqa: E731
    same = {n: (h(src.get(n)) == h(t)) if n in src else None for n, t in new.items()}
    d = dict(dump)
    d["sources"] = {**src, **new}
    return d, same


def verify_replay(dump: dict, final_dump: dict | None) -> dict:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import pseudo_eval as pe
    d, same = safe_sources(dump)
    print("встроенный исходник = подставленный:", same, flush=True)
    rep = pe.Replay(d, final_dump).verify()
    return dict(same=same, verify=rep)


# ------------------------------------------------------------------------------------------------------- CLI ----
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--dump", required=True)
    d.add_argument("--final-dump")
    d.add_argument("--spectra", required=True, help="pseudo_test.parquet (test.parquet-подобная таблица)")
    d.add_argument("--configs", default="C0,C2")
    d.add_argument("--neural", help="C1: {mid: {SMILES: {ok, cos, fp, combined}}}")
    d.add_argument("--tau-e1", type=float)
    d.add_argument("--share-min", type=float, help="порог доли «сигнал ставит ответ первым» (до меток)")
    d.add_argument("--signal-scope", choices=("all", "formula", "rule"), default="all")
    d.add_argument("--jobs", type=int, default=1)
    d.add_argument("--max-atoms", type=int, default=0)
    d.add_argument("--frag-cache")
    d.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--decisions", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--expect-sha")
    s.add_argument("--spot", type=int, default=3)
    s.add_argument("--json")
    s.add_argument("--source-col", default="auto", help="колонка источника в ответах: auto, none или имя")
    s.add_argument("--no-official", action="store_true", help="без сверки с _official_metric.score")
    v = sub.add_parser("verify-replay")
    v.add_argument("--dump", required=True)
    v.add_argument("--final-dump")
    a = ap.parse_args(argv)

    if a.cmd == "decide":
        configs = [c.strip() for c in a.configs.split(",") if c.strip()]
        bad = [c for c in configs if c not in fl.CONFIGS]
        if bad:
            ap.error(f"конфигурации {bad} не из {sorted(fl.CONFIGS)}")
        if "C1" in configs and not a.neural:
            ap.error("C1 требует --neural (скоры sanpier v1 для всех кандидатов финальных 25)")
        dump = json.load(open(a.dump))
        fpath = a.final_dump or (Path(a.dump).with_name("pseudo_dump_final.json")
                                 if Path(a.dump).with_name("pseudo_dump_final.json").is_file() else None)
        final_dump = json.load(open(fpath)) if fpath else None
        if "C2" in configs and not dump.get("base_e1"):
            ap.error("C2 требует base_e1 в дампе (ячейка PSEUDO-E1 сборщика)")
        meta = dump.get("meta") or {}
        if meta.get("keys_mode") == "offline" and not meta.get("keys_filled"):
            ap.error("дамп с keys_mode offline не дозаполнен: сначала scripts/pseudo_keys.py")
        if (final_dump or {}).get("rank2_applied") is False:
            ap.error("rank2_applied False: ячейка rank2 упала, финал без rank2 (D6)")
        final, fsrc = final_lists(dump, final_dump)
        if fsrc != "final":
            print(f"ВНИМАНИЕ: нет pseudo_dump_final.json — финал = {fsrc}", flush=True)
        spectra = spectra_by_mol(pd.read_parquet(a.spectra))
        neural = json.load(open(a.neural)) if a.neural else None
        mols, extra = build_inputs(dump, final, spectra, neural)
        store = fl.FragStore()
        if a.frag_cache and Path(a.frag_cache).is_file():
            print("кэш фрагментов:", load_frag_cache(a.frag_cache, store), "SMILES", flush=True)
        t0 = time.time()
        res = run_decide(mols, extra, configs, store, tau_e1=a.tau_e1, signal_scope=a.signal_scope, jobs=a.jobs,
                         max_atoms=a.max_atoms)
        if a.frag_cache:
            save_frag_cache(a.frag_cache, store)
        res["meta"] = dict(
            created=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), final_source=fsrc,
            dump=str(a.dump), dump_sha256=sha256_file(a.dump), final_dump=str(fpath) if fpath else None,
            final_sha256=sha256_file(fpath) if fpath else None, spectra_sha256=sha256_file(a.spectra),
            neural_sha256=sha256_file(a.neural) if a.neural else None,
            code_sha256={p.name: sha256_file(p) for p in (Path(fl.__file__), Path(__file__))},
            configs={c: fl.cfg_dict(fl.CONFIGS[c]) for c in configs},
            frag_cfgs=[fl.cfg_dict(fl.DEFAULT_CFG), fl.cfg_dict(fl.BASELINE_CFG)],
            share_min=a.share_min, signal_scope=a.signal_scope, max_atoms=a.max_atoms,
            seconds=round(time.time() - t0, 1), contract=contract_meta(meta, res))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f)
        for ln in summary_decide(res):
            print(ln)
        print(f"решения: {a.out} sha256 {sha256_file(a.out)} ({res['meta']['seconds']} s)")
    elif a.cmd == "score":
        got = sha256_file(a.decisions)
        if a.expect_sha and got != a.expect_sha:
            raise SystemExit(f"sha256 файла решений {got} != записанного в карточке {a.expect_sha}")
        res = json.load(open(a.decisions))
        prov = score_ready(res, a.expect_sha)
        answers = pd.read_csv(a.answers, dtype={"molecule_id": str})
        truth = truth_keys(answers, spot=a.spot)
        src_col, sources = truth_sources(answers, a.source_col)
        rep = run_score(res, truth, share_min=(res.get("meta") or {}).get("share_min"), sources=sources)
        rep.update(decisions_sha256=got, source_col=src_col, answer_weights=answer_weights(answers),
                   provenance=prov)
        if not a.no_official:
            rep["official"] = official_check(res, answers, rep)
        print_score(rep)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(rep, f, indent=1, default=str)
    else:
        dump = json.load(open(a.dump))
        fpath = a.final_dump or (Path(a.dump).with_name("pseudo_dump_final.json")
                                 if Path(a.dump).with_name("pseudo_dump_final.json").is_file() else None)
        rep = verify_replay(dump, json.load(open(fpath)) if fpath else None)
        print(json.dumps(rep, default=str)[:3000])


if __name__ == "__main__":
    main()
