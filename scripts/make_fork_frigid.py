"""База 0.492 (casmi26-fork-ml492-net) + генератор FRIGID для молекул, которых нет в базах (EXPERIMENTS §119).

  .venv/bin/python scripts/make_fork_frigid.py probe   # artifacts/kaggle/fork_ml492_frigidp_kernel (kratosyan/casmi26-fork-ml492-frigidp)
  .venv/bin/python scripts/make_fork_frigid.py ins2    # artifacts/kaggle/fork_ml492_frigid2_kernel (kratosyan/casmi26-fork-ml492-frigid2)
  .venv/bin/python scripts/make_fork_frigid.py probe1 | probefz | probefreq   # пробы: только первый новый кандидат; первые 10 по f·z; по частоте сэмпла

Ячейка сразу после ячейки ExtLib базы. Драйвер — отдельный процесс: голова кернела casmi-c3-frigid0 (ассеты FRIGID из вывода кернела
kratosyan/casmi-c3-assets, наш раннер casmi.gen3.frigid_run; образ базы тот же, что у ассетов) + тело: условие — логиты нашей FPNet H
(kratosyan/casmi-e1fpnet-hs0) по спектрам молекулы, формулы — первые две разные формулы среди первых трёх кандидатов списка базы,
128 сэмплов на молекулу, обе GPU, стоп по времени. Молекулы идут по возрастанию library_max (библиотечные — последними).
probe: в списках только кандидаты FRIGID с верной формулой, которых нет в списке базы (остальным 'CCO') — счёт × 127 = сумма обратных
       рангов ответов, достижимых только генерацией. Это измерение, а не кандидат в финалы.
ins2:  первый кандидат FRIGID, которого нет в списке базы, вставляется на 2-е место (последний выпадает); лидер не меняется.
ins3:  то же на 3-е место (первые два места базы не меняются).
       Выбор и ворота те же, что у пробы probe1 (17.11, замечание из разбора GPT: раньше вставка брала первого сгенерированного,
       даже если он уже в списке, и пропускала молекулы с library_max ≥ 0.9 — проба мерила другую операцию).
Сбой, срок или непрошедшая проверка оставляют файл базы. В быстром коммите — смоук на 6 видимых молекулах (`FRIGID SMOKE`).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_ml492_net_kernel"
OUT = {"probe": ("fork_ml492_frigidp_kernel", "casmi26-fork-ml492-frigidp"), "ins2": ("fork_ml492_frigid2_kernel", "casmi26-fork-ml492-frigid2"),
       "probe1": ("fork_ml492_frigidp1_kernel", "casmi26-fork-ml492-frigidp1"), "probefz": ("fork_ml492_frigidpz_kernel", "casmi26-fork-ml492-frigidpz"),
       "probefreq": ("fork_ml492_frigidpf_kernel", "casmi26-fork-ml492-frigidpf"),
       "probe1g05": ("fork_ml492_frigidg5_kernel", "casmi26-fork-ml492-frigidg5"), "probe1g07": ("fork_ml492_frigidg7_kernel", "casmi26-fork-ml492-frigidg7"),
       "ins2g05": ("fork_ml492_frigidi5_kernel", "casmi26-fork-ml492-frigidi5"), "ins2g07": ("fork_ml492_frigidi7_kernel", "casmi26-fork-ml492-frigidi7"),
       "probe1g06": ("fork_ml492_frigidg6_kernel", "casmi26-fork-ml492-frigidg6"), "ins2g06": ("fork_ml492_frigidi6_kernel", "casmi26-fork-ml492-frigidi6"),
       "ins3g05": ("fork_ml492_frigidj5_kernel", "casmi26-fork-ml492-frigidj5"), "ins3g06": ("fork_ml492_frigidj6_kernel", "casmi26-fork-ml492-frigidj6")}
KIND = {"probe": ("probe", "tan", 10, 0.0, 0), "probe1": ("probe", "tan", 1, 0.0, 0), "probefz": ("probe", "fz", 10, 0.0, 0), "probefreq": ("probe", "freq", 10, 0.0, 0),
        "ins2": ("ins2", "tan", 1, 0.0, 0),
        # ворота heliosli (§117): сходство с предсказанным отпечатком ≥ порога и ≤ 30 тяжёлых атомов
        "probe1g05": ("probe", "tan", 1, 0.5, 30), "probe1g07": ("probe", "tan", 1, 0.7, 30), "ins2g05": ("ins2", "tan", 1, 0.5, 30), "ins2g07": ("ins2", "tan", 1, 0.7, 30),
        # 0.6 (§127): на 61 молекуле офлайн-прогона верные первые кандидаты имеют сходство 0.53–0.67 — ворота 0.7 не проходит ни один
        "probe1g06": ("probe", "tan", 1, 0.6, 30), "ins2g06": ("ins2", "tan", 1, 0.6, 30),
        # вставка на 3-е место (19.11, §129): проба r2 = 9 ответов на 2-м месте и ни одного на 3-м — сдвиг с 3-го места бесплатен, со 2-го стоит 1/6 за ответ
        "ins3g05": ("ins3", "tan", 1, 0.5, 30), "ins3g06": ("ins3", "tan", 1, 0.6, 30)}
HEAD_SRC = ROOT / "artifacts/kaggle/casmi-c3-frigid0/run.py"

BODY = r'''
import numpy as np
import torch
MODE, SUB, EVID, TEST, HOURS, BUDGET = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
rule = "thr=-1.5"                      # лучшее правило условия на контролях (casmi-c3-prep, EXPERIMENTS §33)
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog("rdApp.*")
from casmi.e1 import fpnet
from casmi.gen3.prep import query_logits


def formula_of(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    f = CalcMolFormula(m)
    return None if ("+" in f or "-" in f) else f


def as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except Exception:
            return []
    try:
        return [float(v) for v in np.atleast_1d(np.asarray(x, dtype=float)) if np.isfinite(v)]
    except Exception:
        return []


sub = pd.read_csv(SUB, dtype=str, keep_default_na=False)
test = pd.read_parquet(TEST)
test["molecule_id"] = test.molecule_id.astype(str)
lib = {}
if EVID != "-":
    try:
        ev = pd.read_parquet(EVID, columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    except Exception as e:
        log("evidence unreadable:", repr(e))
lists = {str(m): [x for x in str(v).split(";") if x] for m, v in zip(sub.molecule_id, sub.smiles)}
ids = [m for m in dict.fromkeys(test.molecule_id) if m in lists]
if MODE == "smoke":
    ids = ids[:6]
ids.sort(key=lambda m: lib.get(m, 0.0))
dev = "cuda" if torch.cuda.is_available() else "cpu"
B = fpnet.ModelBank([find("H/holdout_H.pt")], device=dev)
rows, zs, skipped = [], [], 0
for m in ids:
    forms = []
    for s in lists[m][:3]:
        f = formula_of(s)
        if f and f not in forms:
            forms.append(f)
    if MODE == "smoke":
        forms = ["C16H18O9"]
    g = test[test.molecule_id == m]
    sp = []
    for r in g.itertuples():
        ce = as_list(r.collision_energy_ev)
        mz, it = np.asarray(r.ms2_mzs, np.float32), np.asarray(r.ms2_normalized_intensities, np.float32)
        if not len(mz):
            continue
        sp.append(dict(mz=mz, it=it, prec=float(r.precursor_mz), adduct=str(r.adduct), ce=float(np.mean(ce)) if ce else None, ce_n=max(len(ce), 1),
                       mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))
    if not sp or not forms:
        skipped += 1
        continue
    try:
        z = query_logits(B, sp)
    except Exception as e:
        skipped += 1
        log("logits failed", m, repr(e)[:200])
        continue
    zs.append(z)
    rows.append(dict(gid=len(rows), set="clean", name=m, smiles=lists[m][0], formula=forms[0], key="", v14="", a_formulas=forms[:2], true_ecfp4=[0]))
del B
if dev == "cuda":
    torch.cuda.empty_cache()
pd.DataFrame(rows).to_parquet(f"{OUT}/c3_queries_x.parquet", index=False)
np.savez_compressed(f"{OUT}/c3_z_x.npz", gid=np.array([r["gid"] for r in rows], np.int64), z=np.stack(zs))
NG = max(1, torch.cuda.device_count())
log("запросов", len(rows), "пропущено", skipped, "| GPU", NG, "| часов", HOURS, "| бюджет", BUDGET)
ps = [frigid(f"x{k}", k, "--sets", "clean", "--variants", "ours", "--cond-rule", rule, "--budget", BUDGET, "--part", f"{k}/{NG}", "--hours", str(HOURS),
             "--score-workers", "1", "--device", dev, wait=False) for k in range(NG)]
for p in ps:
    p.wait()
    frigid_tail(p, 1500)
S, C = samples([f"x{k}" for k in range(NG)])
out = {}
if len(S):
    S = fr.merge_calls(S)
    name = {r["gid"]: r["name"] for r in rows}
    for gid, d in S.groupby("gid", sort=False):
        d = fr.rank_frigid(d, "tan").head(40)
        out[name[int(gid)]] = [[str(a), str(b), bool(c), float(t), int(n), (float(z) if z == z else -1e9)]
                               for a, b, c, t, n, z in zip(d.smiles, d.key_v14, d.formula_ok, d.tan_cond, d["count"], d.fz)]
json.dump(out, open(f"{OUT}/frigid_candidates.json", "w"))
sec = float(C["sec_gen"].median()) if len(C) and "sec_gen" in C else None
json.dump(dict(rc=[p.returncode for p in ps], queries=len(rows), skipped=skipped, with_samples=len(out), calls=int(len(C)), sec_gen_median=sec, gpus=NG,
               with_formula_ok=int(sum(any(x[2] for x in v) for v in out.values()))), open(f"{OUT}/frigid_done.json", "w"))
log("FRIGID DRIVER DONE", open(f"{OUT}/frigid_done.json").read())
'''

CELL = r'''# ── kratosyan (EXPERIMENTS §119): FRIGID candidates for molecules outside every database; the leader is never moved ──
import os as _ofr, sys as _sfr, json as _jfr, time as _tfr, subprocess as _spfr, shutil as _shfr
FR_MODE = __MODE__
FR_ORDER = __ORDER__  # order of FRIGID's own candidates: tan (similarity to the predicted fingerprint), fz (FPNet logits), freq (sample count)
FR_TOPK = __TOPK__    # probe: how many new candidates per molecule
FR_TAN = __TAN__      # gate: minimal similarity of the generated candidate to the predicted fingerprint
FR_HEAVY = __HEAVY__  # gate: maximal number of heavy atoms of the generated candidate (0 = no limit)
FR_BUDGET = '128'
FR_DIR = str(ROOT / 'frigid')
_ofr.makedirs(FR_DIR, exist_ok=True)
import base64 as _b64fr, zlib as _zfr
open(FR_DIR + '/frigid_drive.py', 'w', encoding='utf-8').write(_zfr.decompress(_b64fr.b64decode(__DRIVER__)).decode('utf-8'))   # driver source, zlib + base64
_FR_ENV = dict(_ofr.environ, PYTHONPATH=_ofr.pathsep.join(p for p in _sfr.path if p), C3_INPUT='/kaggle/input', C3_OUT=FR_DIR, C3_TMP='/tmp',
               PYTHONUNBUFFERED='1')


def _fr_run(mode, hours, sub_p, ev_p):
    log_p = FR_DIR + '/frigid_drive_' + mode + '.log'
    with open(log_p, 'w') as fo:
        r = _spfr.run([_sfr.executable, FR_DIR + '/frigid_drive.py', mode, sub_p, ev_p, str(COMP / 'test.parquet'), '%.3f' % hours, FR_BUDGET],
                      stdout=fo, stderr=_spfr.STDOUT, timeout=hours * 3600 + 2400, env=_FR_ENV)
    print(open(log_p, errors='replace').read()[-3500:], flush=True)
    return r.returncode


def _fr_keys(ev_p):
    try:
        ev = pd.read_parquet(ev_p, columns=['smiles', 'metric_key'])
        return {str(s): str(k) for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str) and len(k) == 14}
    except Exception as e:
        print('FRIGID evidence keys unreadable:', repr(e), flush=True)
        return {}


_FR_MK = {}


def _fr_mkey(smi):
    """Metric key (tautomer-canonical InChIKey first block) of a SMILES that is absent from the evidence table: candidates added
    after the pipeline (P5 tail and other late layers) are not there, and the duplicate check must see all 25 final entries."""
    if smi not in _FR_MK:
        k = None
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem.MolStandardize import rdMolStandardize
            RDLogger.DisableLog('rdApp.*')
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                try:      # the metric's own order (casmi._official_metric): strip stereo, canonical tautomer, first block of the InChIKey
                    m2 = Chem.Mol(mol)
                    Chem.RemoveStereochemistry(m2)
                    k = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m2))[:14]
                except Exception:
                    k = None
                k = k or Chem.MolToInchiKey(mol)[:14]
        except Exception:
            k = None
        _FR_MK[smi] = k or None
    return _FR_MK[smi]


def _fr_heavy(smi):
    try:
        from rdkit import Chem as _chfr
        _m = _chfr.MolFromSmiles(smi)
        return _m.GetNumHeavyAtoms() if _m is not None else 999
    except Exception:
        import re as _refr
        return len(_refr.findall(r'Cl|Br|[BCNOPSFI]|[cnops]', smi))


def _fr_layer():
    sub_p = str(ROOT / 'submission.csv')
    ev_p = str(ROOT / 'frozen_candidate_evidence.parquet')
    left = 8.55 * 3600 - (_tfr.time() - NB_T0)
    hours = min(4.5, (left - 2700) / 3600)
    if hours < 0.3:
        print('FRIGID skipped: no time left (%.0f s)' % left, flush=True)
        return
    rc = _fr_run('full', hours, sub_p, ev_p if _ofr.path.exists(ev_p) else '-')
    cand_p = FR_DIR + '/frigid_candidates.json'
    if rc != 0 or not _ofr.path.exists(cand_p):
        print('FRIGID failed -> base submission kept', flush=True)
        return
    cands = _jfr.load(open(cand_p))
    kc = _fr_keys(ev_p) if _ofr.path.exists(ev_p) else {}
    lib = {}
    try:
        _e = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
        lib = {str(m): float(v) for m, v in _e.groupby('molecule_id', sort=False).library_max.first().items()}
    except Exception:
        pass
    old = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    rows, n_new, n_ins = [], 0, 0
    for m, v in zip(old.molecule_id, old.smiles):
        lst = [x for x in str(v).split(';') if x]
        have = {kc.get(x) or _fr_mkey(x) for x in lst} - {None}     # 20.11: keys of all 25 final entries, not only those in the pre-P5 evidence table
        gen = [c for c in cands.get(str(m), []) if c[2]]
        if FR_TAN > 0 or FR_HEAVY > 0:     # the gate looks at FRIGID's first candidate in the 'tan' order
            if not gen or gen[0][3] < FR_TAN or (FR_HEAVY > 0 and _fr_heavy(gen[0][0]) > FR_HEAVY):
                gen = []
        if FR_ORDER == 'fz':
            gen = sorted(gen, key=lambda c: -c[5])
        elif FR_ORDER == 'freq':
            gen = sorted(gen, key=lambda c: (-c[4], -c[3]))
        if FR_MODE == 'probe':
            new = [c[0] for c in gen if c[1] not in have][:FR_TOPK]
            n_new += bool(new)
            rows.append(';'.join(new) if new else 'CCO')
            continue
        top = next((c for c in gen if c[1] not in have), None)   # the same selector as the probe: first candidate absent from the list
        if top is None or not lst:
            rows.append(v)
            continue
        _pos = 2 if FR_MODE == 'ins3' else 1     # ins3 (§129: r2 = 9 answers at place 2, none at place 3): the insert goes below place 2
        lst = (lst[:_pos] + [top[0]] + lst[_pos:])[:25]
        n_ins += 1
        rows.append(';'.join(lst))
    new = old.assign(smiles=rows)
    ok = (new.molecule_id.tolist() == old.molecule_id.tolist() and new.smiles.str.split(';').map(len).between(1, 25).all()
          and new.smiles.str.split(';').map(lambda a: all(x.strip() for x in a)).all())
    if FR_MODE != 'probe':
        ok = ok and all(a.split(';')[0] == b.split(';')[0] for a, b in zip(new.smiles, old.smiles))
    if not ok:
        print('FRIGID result failed validation -> base submission kept', flush=True)
        return
    _shfr.copy(sub_p, str(ROOT / 'submission_pre_frigid.csv'))
    new.to_csv(sub_p + '.frigid.tmp', index=False)
    _ofr.replace(sub_p + '.frigid.tmp', sub_p)
    print('FRIGID APPLIED', FR_MODE, 'molecules with candidates', len(cands), 'probe rows', n_new, 'inserted', n_ins, flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _fr_layer()
    else:
        _rc = _fr_run('smoke', 0.1, str(ROOT / 'submission.csv'), '-')
        _c = _jfr.load(open(FR_DIR + '/frigid_candidates.json')) if _ofr.path.exists(FR_DIR + '/frigid_candidates.json') else {}
        print('FRIGID SMOKE rc', _rc, 'molecules with candidates', len(_c), 'with right formula', sum(any(x[2] for x in v) for v in _c.values()),
              open(FR_DIR + '/frigid_done.json').read() if _ofr.path.exists(FR_DIR + '/frigid_done.json') else '', flush=True)
except Exception as _e:
    print('FRIGID cell failed -> base submission kept:', repr(_e), flush=True)
for _d in ('frigid_env',):
    _shfr.rmtree('/tmp/' + _d, ignore_errors=True)
_fr_final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert _fr_final.molecule_id.is_unique and _fr_final.smiles.str.split(';').map(len).between(1, 25).all()
'''

PREFER = ("casmi-e1fpnet-code", "casmi26-v2-pool", "casmi-c3-assets", "casmi-e1fpnet-hs0")


def driver() -> str:
    run = HEAD_SRC.read_text()
    head = run[:run.index('"""A2-0 трека A')]
    a = 'hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]'
    assert a in head
    head = head.replace(a, 'hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=lambda h: (not any(t in h for t in %r), len(h))) '
                           'if pred is None or pred(h)]' % (PREFER,))
    line = [x for x in head.split("\n") if x.startswith("PREP = ")][0]
    head = head.replace(line, 'PREP = [f"{OUT}/c3_queries_x.parquet", f"{OUT}/c3_z_x.npz"]')
    a = 'env = dict(os.environ, PYTHONPATH=f"{SITE}:{SRC}/src:{ovl}",'
    assert a in head
    head = head.replace(a, 'env = dict(os.environ, PYTHONPATH=f"{SITE}:{SRC}/src:{ovl}" + os.pathsep + os.environ.get("PYTHONPATH", ""),')
    # RDKit — тот, что у ноутбука (PYTHONPATH = sys.path ноутбука); ничего не ставим в сессию
    m = re.search(r"def ensure_rdkit\(\):.*?\n\n\ndef code_dir", head, re.S)
    assert m
    head = head.replace(m.group(0), 'def ensure_rdkit():\n    import rdkit\n    log("rdkit:", rdkit.__version__)\n\n\ndef code_dir')
    return head + "\n" + BODY


def main(kind):
    ddir_name, slug = OUT[kind]
    sdir, ddir = ROOT / "artifacts/kaggle" / BASE, ROOT / "artifacts/kaggle" / ddir_name
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, hit
    drv = driver()
    compile(drv, "frigid_drive.py", "exec")
    import base64
    import zlib
    mode, order, topk, tan, heavy = KIND[kind]
    cell = CELL.replace("__MODE__", repr(mode)).replace("__ORDER__", repr(order)).replace("__TOPK__", repr(topk)).replace("__TAN__", repr(tan)).replace(
        "__HEAVY__", repr(heavy)).replace("__DRIVER__", repr(base64.b64encode(zlib.compress(drv.encode("utf-8"), 9)).decode("ascii")))
    compile(cell, "cell", "exec")
    nb["cells"].insert(hit[0] + 1, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False,
                dataset_sources=meta["dataset_sources"] + ["kratosyan/casmi-e1fpnet-code", "ahmedberatozer/casmi26-v2-pool"],
                kernel_sources=meta.get("kernel_sources", []) + ["kratosyan/casmi-c3-assets", "kratosyan/casmi-e1fpnet-hs0"])
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "driver", len(drv), "private", meta["is_private"], "kernels", meta["kernel_sources"])


if __name__ == "__main__":
    main(sys.argv[1])
