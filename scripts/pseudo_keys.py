"""Офлайн-ключи SMILES дампа PSEUDO / BENCH (prepare_kaggle_e006.py, ячейка PSEUDO-DUMP с keys_mode 'offline'):
дозаполняет пустые key / ident / formula таблицы smiles дампа теми же функциями, что считает ноутбук, и склеивает
шарды (несколько дампов одного прогона на разных молекулах) в один.

  key     = chem.score_key(s) — MIT-порт src/casmi/e1/chem.py (sha256 сверяется с meta.chem_sha256 дампа: тот же файл,
            что работал в кернеле, E1CODE);
  ident   = metric_identity(s) — ячейка финального аудита ноутбука (canonicalize_smiles_to_ik14: стереохимия снимается
            до канонизации таутомера, + состав тяжёлых атомов);
  formula = _form2(s) — ячейка слияния двух движков (CalcMolFormula, при ошибке — сам SMILES).
Обе функции ноутбука — исходники его ячеек (exec, как pseudo_eval.covered_rerank), из скачанного E006
(artifacts/kaggle/e006_src, $CASMI_E006_SRC) или --nb (любой собранный ноутбук форка; у сборок --pseudo / --bench
metric_identity определяет и обёртка PSEUDO-IDENT — берётся ячейка метрики с lru_cache). RDKit — только 2026.3.3
(ключи метрики другой версии канонизируют таутомеры иначе).

В кернеле бесплатные ключи уже есть (pc_keys PubChem, ключи Engine 2, key = ident[0] у SMILES без стереометок @ / \\):
здесь — остальное, пулом процессов (spawn), длинные SMILES первыми (~1.6 с на SMILES в среднем, у крупных NP — минуты).
Постоянный кэш artifacts/pseudo/keycache.parquet (SMILES → key, formula, ident; версия RDKit и sha chem.py — в
метаданных): SMILES прежних дампов (m7 / m8 / m9 — почти одни и те же) не считаются заново. В кэш идут посчитанные здесь
записи; ключи кернела — только если кернел записал ту же версию RDKit (meta.rdkit) и сверка --check без расхождений
(с расхождениями кэш не пишется вовсе). После заполнения meta.keys_filled — отметка для pseudo_eval.Replay (пустые ключи
после неё — неразбираемые SMILES).

  python scripts/pseudo_keys.py --dump pseudo_dump.json [--jobs 24]                    # на месте
  python scripts/pseudo_keys.py --dump s0/pseudo_dump.json s1/pseudo_dump.json --out bench_dump.json \\
      --final s0/pseudo_dump_final.json s1/pseudo_dump_final.json --final-out bench_dump_final.json
  python scripts/pseudo_keys.py --dump pseudo_dump.json --check 200 --dry-run          # сверка с ключами кернела
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import random
import re
import time
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
CHEM_PY = REPO / "src" / "casmi" / "e1" / "chem.py"
E006_NB = REPO / "artifacts" / "kaggle" / "e006_src" / "casmi26-e006-window-40-ice-fallback-true.ipynb"
CACHE = REPO / "artifacts" / "pseudo" / "keycache.parquet"
RDKIT = (2026, 3, 3)
STEREO = re.compile(r"[@/\\]")
# поля дампа «молекула → значение» (склейка шардов: объединение, молекулы шардов не пересекаются)
MOL_KEYED = ("ice", "gl", "lib_max", "pc_meta", "eng_keys", "base_keys", "pc_raw", "pc_raw_fz", "ours_conf", "ice_meta",
             "gl_meta", "base_tail_keys", "base_gen")
# ячейка метрики финального прохода (как PSEUDO_IDENT_AT prepare_kaggle_e006): у сборок --pseudo / --bench
# metric_identity определяет ещё обёртка PSEUDO-IDENT — без lru_cache
IDENT_AT = "@lru_cache(maxsize=150000)\ndef metric_identity(smiles):\n"
SAME = ("consts", "sources")                   # обязаны совпасть у всех шардов


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_rdkit() -> str:
    import rdkit
    v = rdkit.__version__
    if tuple(int(x) for x in v.split(".")[:3]) != RDKIT:
        raise RuntimeError(f"RDKit {v}, нужен 2026.3.3: ключи метрики другой версии канонизируют таутомеры иначе")
    return v


def notebook_sources(nb_path) -> tuple[str, str]:
    """(ячейка metric_identity целиком, импорты + def _form2 из ячейки слияния двух движков) ноутбука."""
    nb = json.load(open(nb_path))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ident = [c for c in cells if "def metric_identity(" in c]
    if len(ident) > 1:                        # обёртка PSEUDO-IDENT сборок --pseudo / --bench — не та ячейка
        ident = [c for c in ident if IDENT_AT in c]
    form = [c for c in cells if "def _form2(" in c]
    if len(ident) != 1 or len(form) != 1:
        raise ValueError(f"{nb_path}: ячеек с metric_identity {len(ident)}, с _form2 {len(form)} (нужно по одной)")
    tree = ast.parse(form[0])                 # в ячейке слияния ещё работа ноутбука (чтение submission.csv и т.п.)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.FunctionDef) and n.name == "_form2")]
    return ident[0], "\n".join(ast.get_source_segment(form[0], n) for n in keep) + "\n"


# ---- рабочие процессы ---------------------------------------------------------------------------------------------
_FN: tuple = ()


def _init(ident_src: str, form_src: str, chem_path: str) -> None:
    global _FN
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    spec = importlib.util.spec_from_file_location("_casmi_e1_chem", chem_path)
    chem = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chem)
    g, f = {}, {}
    exec(compile(ident_src, "metric_identity_cell", "exec"), g)
    exec(compile(form_src, "form2_cell", "exec"), f)
    _FN = (chem.score_key, g["metric_identity"], f["_form2"])


def _one(task):
    """(SMILES, нужен key, нужен ident, нужна formula) → (SMILES, key, ident как в json дампа, formula)."""
    s, nk, ni, nf = task
    score_key, metric_identity, form2 = _FN
    k = score_key(s) if nk else None
    i = metric_identity(s) if ni else None
    return s, k, (json.loads(json.dumps(i)) if i is not None else None), (form2(s) if nf else None)


def compute(tasks: list, jobs: int, srcs: tuple, log=print) -> list:
    """Задачи — пулом spawn (initializer грузит chem.py и ячейки ноутбука), длинные SMILES первыми."""
    tasks = sorted(tasks, key=lambda t: -len(t[0]))
    if not tasks:
        return []
    t0, out = time.time(), []
    step = max(1, len(tasks) // 20)
    if jobs <= 1:
        _init(*srcs)
        it = map(_one, tasks)
        pool = None
    else:
        pool = get_context("spawn").Pool(jobs, initializer=_init, initargs=srcs)
        it = pool.imap_unordered(_one, tasks, chunksize=1)
    try:
        for r in it:
            out.append(r)
            if len(out) % step == 0 or len(out) == len(tasks):
                log(f"  ключи: {len(out)}/{len(tasks)} {time.time() - t0:.0f} с", flush=True)
    finally:
        if pool is not None:
            pool.close(); pool.join()
    return out


# ---- кэш ------------------------------------------------------------------------------------------------------------
def load_cache(path, prov: dict) -> dict:
    """{SMILES: (key, ident, formula)}; кэш другой версии RDKit / другого chem.py / других ячеек ноутбука (prov —
    метаданные parquet) — ошибка (--no-cache или другой путь --cache)."""
    path = Path(path)
    if not path.is_file():
        return {}
    t = pq.read_table(path)
    md = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
    bad = sorted(k for k, v in prov.items() if md.get(k) != v)
    if bad:
        raise RuntimeError(f"кэш {path}: другие {', '.join(bad)} ({[md.get(k, '')[:12] for k in bad]} ≠ "
                           f"{[prov[k][:12] for k in bad]}) — --no-cache или другой путь --cache")
    d = t.to_pydict()
    return {s: (k, json.loads(i) if i is not None else None, f)
            for s, k, i, f in zip(d["smiles"], d["key"], d["ident"], d["formula"])}


def save_cache(path, cache: dict, prov: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(cache.items())
    t = pa.table({"smiles": pa.array([s for s, _ in rows], pa.string()),
                  "key": pa.array([v[0] for _, v in rows], pa.string()),
                  "ident": pa.array([json.dumps(v[1]) if v[1] is not None else None for _, v in rows], pa.string()),
                  "formula": pa.array([v[2] for _, v in rows], pa.string())})
    t = t.replace_schema_metadata(prov)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, path)


# ---- склейка шардов ---------------------------------------------------------------------------------------------------
def _union(dicts: list, what: str) -> dict:
    out = {}
    for d in dicts:
        for k, v in d.items():
            if k in out and out[k] != v:
                raise ValueError(f"шарды расходятся: {what}[{k!r}]")
            out[k] = v
    return out


def concat_dumps(dumps: list) -> dict:
    """Один дамп из шардов одного прогона: списки и поля по молекулам — объединение (общая молекула — только с тем же
    значением), таблица smiles — объединение по полям (известное значение побеждает пустое, разные — ошибка),
    consts / sources / meta (кроме keys_filled) — обязаны совпасть."""
    if len(dumps) == 1:
        return dumps[0]
    out = {}
    for k in dict.fromkeys(k for d in dumps for k in d):
        vals = [d[k] for d in dumps if k in d]
        if len(vals) != len(dumps) and k not in MOL_KEYED:
            raise ValueError(f"поле {k!r} есть не во всех шардах")
        if k == "lists":
            names = dict.fromkeys(n for v in vals for n in v)
            out[k] = {n: _union([v.get(n, {}) for v in vals], f"lists.{n}") for n in names}
        elif k == "smiles":
            sm = {}
            for v in vals:
                for s, e in v.items():
                    cur = sm.setdefault(s, dict(e))
                    for f, x in e.items():
                        if cur.get(f) is None:
                            cur[f] = x
                        elif x is not None and x != cur[f]:
                            raise ValueError(f"шарды расходятся: smiles[{s[:60]!r}].{f}")
            out[k] = sm
        elif k == "meta":
            strip = [{f: x for f, x in v.items() if f != "keys_filled"} for v in vals]
            if any(m != strip[0] for m in strip[1:]):
                raise ValueError(f"шарды расходятся: meta {strip}")
            out[k] = strip[0]
        elif k in SAME or not all(isinstance(v, dict) for v in vals):
            if any(v != vals[0] for v in vals[1:]):
                bad = sorted(f for f in vals[0] if any(v.get(f) != vals[0].get(f) for v in vals[1:])) \
                    if isinstance(vals[0], dict) else []
                raise ValueError(f"шарды расходятся: {k} {bad}")
            out[k] = vals[0]
        else:
            out[k] = _union(vals, k)
    return out


# ---- заполнение -------------------------------------------------------------------------------------------------------
def fill(dump: dict, *, jobs: int = 1, cache_path=None, nb_path=None, strict: bool = False, check: int = 0,
         save: bool = True, log=print) -> dict:
    """Дозаполняет dump['smiles'] на месте; → сводка (сколько бесплатно / из кэша / посчитано, расхождения --check).
    cache_path — постоянный кэш (save=False — только читать; strict — без кэша: в нём key = ident[0] без пересчёта)."""
    rdkit_v = check_rdkit()
    chem_sha = sha256(CHEM_PY)
    chem_up = hashlib.sha256(b"\n".join(CHEM_PY.read_bytes().split(b"\n")[3:])).hexdigest()   # файл ahmed: порт без шапки
    meta = dump.setdefault("meta", {})
    want = meta.get("chem_sha256") or ((dump.get("consts") or {}).get("PC_E1") or {}).get("code_sha256", {}).get("chem.py")
    if want and want not in (chem_sha, chem_up):
        raise RuntimeError(f"chem.py дампа (sha {want[:12]}) ≠ {CHEM_PY} (sha {chem_sha[:12]}): ключи будут не те")
    if meta.get("rdkit") and meta["rdkit"] != rdkit_v:
        log(f"ВНИМАНИЕ. ключи кернела посчитаны RDKit {meta['rdkit']}, здесь {rdkit_v}: в кэш не идут", flush=True)
    nb_path = nb_path or os.environ.get("CASMI_E006_SRC") or E006_NB
    ident_src, form_src = notebook_sources(nb_path)
    srcs = (ident_src, form_src, str(CHEM_PY))
    prov = dict(rdkit=rdkit_v, chem_sha256=chem_sha, ident_cell_sha256=hashlib.sha256(ident_src.encode()).hexdigest(),
                form_cell_sha256=hashlib.sha256(form_src.encode()).hexdigest())
    cache_path = None if strict else cache_path
    cache = load_cache(cache_path, prov) if cache_path else {}
    S = dump["smiles"]
    st = dict(smiles=len(S), complete=0, free=0, cache=0, computed=0, check=0, check_bad=0, cached_new=0)
    tasks, complete = [], []
    # SMILES, у которых key или ident дал кернел (в том числе key = ident[0] из его ident): в кэш — только при доверии
    kernel = {s for s, v in S.items() if v.get("key") is not None or v.get("ident") is not None}
    for s, v in S.items():
        k, i, f = v.get("key"), v.get("ident"), v.get("formula")
        if k is not None and i is not None and f is not None:
            complete.append(s)
            continue
        if s in cache:
            ck, ci, cf = cache[s]
            v["key"] = ck if k is None else k
            v["ident"] = ci if i is None else i
            v["formula"] = cf if f is None else f
            st["cache"] += 1
            continue
        if k is None and i is not None and not strict and not STEREO.search(s):
            v["key"] = k = i[0]                    # без стереометок score_key == ключ метрики (6920/6920 в дампе E006)
            st["free"] += 1
        if k is None or i is None or f is None:
            tasks.append((s, k is None, i is None, f is None))
    st["complete"] = len(complete)
    log(f"pseudo_keys: SMILES {len(S)}: полных {st['complete']}, из кэша {st['cache']}, key = ident[0] {st['free']}, "
        f"считать {len(tasks)} (процессов {jobs}; RDKit {rdkit_v}, chem.py {chem_sha[:12]})", flush=True)
    t0 = time.time()
    for s, k, i, f in compute(tasks, jobs, srcs, log=log):
        v = S[s]
        v["key"] = k if v.get("key") is None else v["key"]
        v["ident"] = i if v.get("ident") is None else v["ident"]
        v["formula"] = f if v.get("formula") is None else v["formula"]
        st["computed"] += 1
    if check:                                      # сверка: SMILES, у которых всё посчитал кернел
        sample = random.Random(1).sample(sorted(complete), min(check, len(complete)))
        bad = []
        for s, k, i, f in compute([(s, True, True, True) for s in sample], jobs, srcs, log=lambda *a, **k: None):
            v = S[s]
            if (k, i, f) != (v["key"], v["ident"], v["formula"]):
                bad.append(s)
        st["check"], st["check_bad"] = len(sample), len(bad)
        log(f"pseudo_keys: сверка {len(sample)} SMILES с ключами дампа: расхождений {len(bad)} {bad[:3]}", flush=True)
    trust = meta.get("rdkit") == rdkit_v and not st["check_bad"]   # ключи кернела той же версии RDKit, сверка чиста
    if cache_path is not None and save and st["check_bad"]:
        log(f"pseudo_keys: сверка с ключами кернела — {st['check_bad']} расхождений: кэш не пишется", flush=True)
    elif cache_path is not None and save:          # после заполнения каждая запись окончательна (пусто — не разбирается)
        n0 = len(cache)
        for s, v in S.items():
            if trust or s not in kernel:
                cache.setdefault(s, (v.get("key"), v.get("ident"), v.get("formula")))
        st["cached_new"] = len(cache) - n0
        if len(cache) > n0:
            save_cache(cache_path, cache, prov)
    st["seconds"] = round(time.time() - t0, 1)
    meta["keys_filled"] = dict(prov, strict=bool(strict), **{k: st[k] for k in ("smiles", "free", "cache", "computed")})
    return st


def write_json(obj, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", nargs="+", required=True, help="pseudo_dump.json (несколько — шарды одного прогона)")
    ap.add_argument("--out", default=None, help="куда записать (по умолчанию — на место единственного --dump)")
    ap.add_argument("--final", nargs="*", default=[], help="pseudo_dump_final.json шардов (склейка lists.final)")
    ap.add_argument("--final-out", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--cache", default=str(CACHE), help="постоянный кэш ключей (parquet)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--nb", default=None, help="ноутбук с ячейками metric_identity и _form2 (по умолчанию E006)")
    ap.add_argument("--strict", action="store_true", help="score_key считать и у SMILES без стереометок")
    ap.add_argument("--check", type=int, default=0, help="пересчитать N SMILES с ключами кернела и сверить")
    ap.add_argument("--dry-run", action="store_true", help="ничего не записывать (сверка / оценка объёма)")
    args = ap.parse_args(argv)
    if len(args.dump) > 1 and not args.out and not args.dry_run:
        ap.error("несколько --dump: нужен --out")
    if args.final and not args.final_out and not args.dry_run:
        ap.error("--final: нужен --final-out")
    dump = concat_dumps([json.load(open(p)) for p in args.dump])
    st = fill(dump, jobs=args.jobs, cache_path=None if args.no_cache else args.cache, nb_path=args.nb,
              strict=args.strict, check=args.check, save=not args.dry_run)
    print(f"pseudo_keys: {st}", flush=True)
    if args.check and st["check_bad"]:
        raise SystemExit(f"сверка с ключами кернела: {st['check_bad']} расхождений из {st['check']}")
    if args.dry_run:
        return
    write_json(dump, args.out or args.dump[0])
    print(f"записан {args.out or args.dump[0]}", flush=True)
    if args.final:
        fins = [json.load(open(p)) for p in args.final]
        fin = {"lists": {"final": _union([f["lists"]["final"] for f in fins], "lists.final")}}
        applied = {f.get("rank2_applied") for f in fins}        # rank2 упал в шарде — его список до rank2
        if len(applied) > 1:
            raise SystemExit(f"шарды расходятся: rank2_applied {sorted(map(str, applied))} — склейка в один режим "
                             f"rank2 невозможна")
        if applied != {None}:
            fin["rank2_applied"] = applied.pop()
        missing = sorted(set(dump["lists"]["submission.csv"]) - set(fin["lists"]["final"]))
        if missing:
            raise SystemExit(f"в lists.final нет молекул дампа: {len(missing)}, напр. {missing[:3]}")
        write_json(fin, args.final_out)
        print(f"записан {args.final_out}: {len(fin['lists']['final'])} молекул", flush=True)


if __name__ == "__main__":
    main()
