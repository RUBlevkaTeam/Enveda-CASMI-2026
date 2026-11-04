"""X1 — офлайн-гейт правила лидера «проверка фрагментов» (casmi.fragleader) на дампе c-линии с псевдотестом.

Два шага; решения считаются до меток:
  decide — без ответов. Вход: дамп кернела --pseudo (pseudo_dump.json + pseudo_dump_final.json, то есть финал после
           rank2 и FILL) и спектры псевдотеста (pseudo_test.parquet датасета kratosyan/casmi-pseudo). Выход: файл
           решений (финальные списки, ключи метрики, решения конфигураций C0/C1/C2, сигналы кандидатов, τ_E1, sha
           входов и кода) и его sha256. Этот sha записывается в карточку до шага score.
  score  — с ответами (artifacts/pseudo/answers.csv). По каждой конфигурации:
           - F — срабатывания; fix — претендент = ответ; brk — лидер = ответ; neutral; net = fix − brk;
           - смены 1-го места;
           - MRR@25 до и после и ΔMRR (как метрика соревнования: ключ метрики, первые 25), с бутстрепом по молекулам;
           - доля молекул, где сигнал ставит ответ первым среди финальных 25 (EXPERIMENTS §53; порог — --share-min на
             шаге decide, то есть до меток);
           - вердикт по набору (month-plan п. 8): F ≥ 3, fix ≥ 2·brk, fix − brk ≥ 3. Полный GO требует этого на всех
             размеченных наборах, плюс enveda_bb ≥ −0.002, и только для C1/C2: проход одной C0 — NO-GO.
  verify-replay — по желанию: переигровка цепочки pseudo_eval.Replay с побайтной сверкой. Встроенные в дамп gl_fuse /
           ice_fuse НЕ исполняются: вместо них подставляются src/casmi/glr/fuse.py и src/casmi/icr/fuse.py, вместо ячеек
           covered-only и rank2 — текст текущего сборщика. Нужно byte-equal.

Ключи SMILES: ident[0] (ключ метрики) из таблицы smiles дампа, затем key (score_key), затем сама строка SMILES. Если у
дампа keys_mode 'offline' и он не дозаполнен (scripts/pseudo_keys.py), ранги каналов сопоставляются по меньшему
числу ключей — шаг decide об этом предупреждает. Ответы: колонка metric_key (сверка RDKit на --spot строках),
иначе RDKit.

  python scripts/x1_gate.py decide --dump R1N/pseudo_dump.json --spectra pseudo_test.parquet --configs C0,C2 \\
      --jobs 24 --out /dev/shm/x1/decisions.json [--final-dump R1N/pseudo_dump_final.json] [--neural neural_r1.json]
      [--tau-e1 X] [--share-min 0.X] [--frag-cache /dev/shm/x1/frag.npz] [--signal-scope all|formula|rule]
  python scripts/x1_gate.py score --decisions /dev/shm/x1/decisions.json --answers artifacts/pseudo/answers.csv \\
      --expect-sha <sha256 из карточки> [--json report.json]
  python scripts/x1_gate.py verify-replay --dump R1N/pseudo_dump.json [--final-dump ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
TOP = 25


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
    return dict(mols=out_mols, decisions=dec, tau_e1=tau_info, frag_stats=fst)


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


def run_score(res: dict, truth: dict, share_min=None) -> dict:
    keys = {mid: _keys(m) for mid, m in res["mols"].items()}
    mids = sorted(truth)
    N = len(mids)
    g = sum(1 for m in res["mols"].values() if m["gate"]["open"])
    rep = dict(N=N, n_mols=len(res["mols"]), gate_open=g, configs={}, shares=signal_shares(res, truth, keys, share_min))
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
    return rep


def print_score(rep: dict) -> None:
    print(f"молекул с ответом: {rep['N']} (в решениях {rep['n_mols']}, гейт открыт {rep['gate_open']})")
    for c, r in rep["configs"].items():
        print(f"{c} [{r['gate']}]: F {r['F']} (всего {r['F_all']}) | fix {r['fix']} brk {r['brk']} "
              f"neutral {r['neutral']} net {r['net']} | "
              f"смен 1-го места {r['top1_changes']} | MRR {r['mrr_before']:.4f} → {r['mrr_after']:.4f} "
              f"(Δ {r['dmrr']:+.4f} = {r['dmrr_mol']:+.2f} мол., "
              f"90% [{r['dmrr_ci90'][0]:+.4f}, {r['dmrr_ci90'][1]:+.4f}]) "
              f"| {r['verdict']}")
        for x in r["firings"]:
            print("   ", json.dumps(x, default=lambda o: round(o, 4) if isinstance(o, float) else str(o)))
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
            ap.error("C2 требует base_e1 в дампе (ячейка PSEUDO-E1 сборщика, /dev/shm/wk1/x1/builder_patch.diff)")
        meta = dump.get("meta") or {}
        if meta.get("keys_mode") == "offline" and not meta.get("keys_filled"):
            print("ВНИМАНИЕ: дамп с keys_mode offline не дозаполнен (scripts/pseudo_keys.py) — ранги каналов "
                  "сопоставляются только по имеющимся ключам и строкам SMILES", flush=True)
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
            seconds=round(time.time() - t0, 1))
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
        if not a.expect_sha:
            print(f"ВНИМАНИЕ: sha256 решений {got} не сверен с карточкой (--expect-sha): это не предрегистрация")
        res = json.load(open(a.decisions))
        truth = truth_keys(pd.read_csv(a.answers, dtype={"molecule_id": str}), spot=a.spot)
        rep = run_score(res, truth, share_min=(res.get("meta") or {}).get("share_min"))
        rep["decisions_sha256"] = got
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
