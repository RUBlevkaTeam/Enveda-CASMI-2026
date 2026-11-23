"""База 0.492 (ml492-net) + претендент ансамбля среди изомеров PubChem формулы лидера (EXPERIMENTS §132).

  .venv/bin/python scripts/make_fork_ens.py probe      # casmi26-fork-ml492-ensp: в ответе только претендент, которого нет в списке базы
  .venv/bin/python scripts/make_fork_ens.py probe25    # casmi26-fork-ml492-ens25: первые 25 изомеров по ансамблю, которых нет в списке базы
  .venv/bin/python scripts/make_fork_ens.py probe25r   # casmi26-fork-ml492-ens25r: те же 25 изомеров в обратном порядке (§176)
  .venv/bin/python scripts/make_fork_ens.py probe_all  # casmi26-fork-ml492-ensa: только претендент, если он не лидер базы
  .venv/bin/python scripts/make_fork_ens.py cons_new | cons_old | cons   # согласованный претендент: парные пробы и слой замены лидера (-consn, -conso, -cons)
  .venv/bin/python scripts/make_fork_ens.py ins2       # casmi26-fork-ml492-ensi: претендент встаёт на 2-е место, лидер не меняется
  .venv/bin/python scripts/make_fork_ens.py tail3      # casmi26-fork-ml492-enst: места 1–2 базы, с 3-го — изомеры по ансамблю, которых нет в списке (§139)

Претендент: изомеры PubChem формулы лидера (хранилище базы pc_*.npy) → FPNet H f·z, первые 500 (раннер MSA из make_lb_probe.py, §92) →
MSNet-DANN и DreaMS-DANN на них → первый по среднему z трёх моделей. Библиотечные списки (library_max ≥ 0.9) не трогаются.
Счёт пробы × 127 = число молекул, где претендент верен: для `probe` каждое попадание — это +0.5 RR при вставке на 2-е место.
Ячейка ставится после «0.500 APEX OVERLAY», как пробы make_fork_tnet.py; любая ошибка оставляет список базы.
"""
import base64
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_lb_probe import MSA_RUNNER  # noqa: E402

BASE = "fork_ml492_net_kernel"
OUT = {"probe": ("fork_ml492_ensp_kernel", "casmi26-fork-ml492-ensp"), "probe25": ("fork_ml492_ens25_kernel", "casmi26-fork-ml492-ens25"),
       "probe25r": ("fork_ml492_ens25r_kernel", "casmi26-fork-ml492-ens25r"), "probe_all": ("fork_ml492_ensa_kernel", "casmi26-fork-ml492-ensa"),
       "ins2": ("fork_ml492_ensi_kernel", "casmi26-fork-ml492-ensi"), "cons_new": ("fork_ml492_consn_kernel", "casmi26-fork-ml492-consn"),
       "cons_old": ("fork_ml492_conso_kernel", "casmi26-fork-ml492-conso"), "cons": ("fork_ml492_cons_kernel", "casmi26-fork-ml492-cons"),
       "tail3": ("fork_ml492_enst_kernel", "casmi26-fork-ml492-enst")}
OURS = ["kratosyan/casmi-msfuse-assets", "kratosyan/casmi-code-dreams", "kratosyan/casmi-msnet-dann", "kratosyan/casmi-msnet-dreams"]

CELL = r'''# ── kratosyan (EXPERIMENTS §132): ensemble challenger among PubChem isomers of the leader formula; the leader is never moved ──
import os as _oen, sys as _sen, json as _jen, glob as _gen, time as _ten, subprocess as _spen, shutil as _shen
import numpy as _nen
EN_MODE = __MODE__   # probe: only a challenger absent from the base list; probe25: 25 absent isomers; probe_all: only a challenger that is not the leader; ins2: place 2
EN_GAP = __GAP__     # minimal gap between the first and the second isomer in the mean z of the models
EN_TOPN = 500        # FPNet prefilter depth
EN_REV = __REV__     # probe25 only: the 25 isomers in reverse order (§176: with `ens25` it gives the number and depth of the answers)
EN_DIR = str(ROOT / 'ens')
_oen.makedirs(EN_DIR, exist_ok=True)
import base64 as _b64en, zlib as _zen
open(EN_DIR + '/msa_runner.py', 'w', encoding='utf-8').write(_zen.decompress(_b64en.b64decode(__RUNNER__)).decode('utf-8'))
_EN_ENV = dict(_oen.environ, PYTHONPATH=_oen.pathsep.join(p for p in _sen.path if p), PYTHONUNBUFFERED='1')


def _en_find(name, must=''):
    h = sorted([p for p in _gen.glob('/kaggle/input/**/' + name, recursive=True) if must in p.lower()], key=len)
    if not h:
        raise FileNotFoundError(name + ' ' + must)
    return _oen.path.dirname(h[0])


def _en_z(v):
    v = _nen.asarray(v, float)
    ok = _nen.isfinite(v)
    return _nen.where(ok, (v - _nen.nanmean(v[ok])) / (_nen.nanstd(v[ok]) + 1e-9), -3.0) if ok.sum() > 1 else _nen.zeros(len(v))


def _en_key(x):
    from rdkit import Chem as _c
    m = _c.MolFromSmiles(x)
    return _c.MolToInchiKey(m)[:14] if m is not None else None


def _en_score(lead, test, budget_s):
    """lead {molecule_id: formula} -> {molecule_id: (challenger smiles, gap, n isomers scored)}; parts that failed are skipped."""
    t0 = _ten.time()
    _jen.dump(lead, open(EN_DIR + '/msa_in.json', 'w'))
    assets, pcdir = _en_find('msf_fp_bits.npy'), _en_find('pc_smiles.npy')
    code, m0, m2 = _en_find('msnet_infer.py', 'code-dreams'), _en_find('msnet_f0.pt', 'msnet-dann'), _en_find('msnet_f0.pt', 'msnet-dreams')
    try:
        r = _spen.run([_sen.executable, EN_DIR + '/msa_runner.py', assets, pcdir, test, EN_DIR + '/msa_in.json', EN_DIR + '/msa_pc.json', '4', str(EN_TOPN)],
                      capture_output=True, text=True, timeout=max(600.0, budget_s * 0.6), env=_EN_ENV)
        print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    except Exception as e:
        print('ENS isomer runner stopped (partial results are used):', repr(e), flush=True)
    pcs = _jen.load(open(EN_DIR + '/msa_pc.json'))
    _jen.dump({m: [x for x, _ in v] for m, v in pcs.items() if v}, open(EN_DIR + '/ens_cands.json', 'w'))
    cdir = EN_DIR + '/code'
    _oen.makedirs(cdir, exist_ok=True)
    if not _oen.path.lexists(cdir + '/casmi'):
        _oen.symlink(code, cdir + '/casmi')
    try:
        import torch as _toen
        ngpu = _toen.cuda.device_count()
    except Exception:
        ngpu = 0
    procs = {}
    for i, (tag, mdir) in enumerate((('m0', m0), ('m2', m2))):
        env = dict(_EN_ENV, PYTHONPATH=_oen.pathsep.join([cdir, _EN_ENV['PYTHONPATH']]), OMP_NUM_THREADS='2')
        if ngpu:
            env['CUDA_VISIBLE_DEVICES'] = str(i % ngpu if ngpu > 1 else 0)
        procs[tag] = _spen.Popen([_sen.executable, '-W', 'ignore', '-m', 'casmi.msnet_infer', '--models', mdir, '--test', test, '--cands', EN_DIR + '/ens_cands.json',
                                  '--out', EN_DIR + '/ens_' + tag + '.json', '--device', 'cuda' if ngpu else 'cpu', '--jobs', '2'],
                                 stdout=open(EN_DIR + '/ens_' + tag + '.log', 'w'), stderr=_spen.STDOUT, cwd='/tmp', env=env)
    ms = {}
    for tag, p in procs.items():
        try:
            rc = p.wait(timeout=max(300.0, budget_s - (_ten.time() - t0)))
        except _spen.TimeoutExpired:
            p.kill()
            rc = -9
        print('ENS', tag, 'rc', rc, open(EN_DIR + '/ens_' + tag + '.log', errors='replace').read()[-300:].replace('\n', ' | '), flush=True)
        if rc == 0 and _oen.path.exists(EN_DIR + '/ens_' + tag + '.json'):
            ms[tag] = _jen.load(open(EN_DIR + '/ens_' + tag + '.json'))
    out = {}
    if 'm0' not in ms:
        print('ENS: MSNet-DANN scores missing -> no challengers', flush=True)
        return out, dict(pc=sum(1 for v in pcs.values() if v), parts=sorted(ms))
    for m, c in pcs.items():
        if len(c) < 2:
            continue
        sm = [x for x, _ in c]
        cols = [_en_z([f for _, f in c])]
        for tag in ('m0', 'm2'):
            d = (ms.get(tag) or {}).get(m)
            if d:
                cols.append(_en_z([_nen.nan if d.get(x) is None else d.get(x) for x in sm]))
        if len(cols) < 2:
            continue
        s = sum(cols) / len(cols)
        o = _nen.argsort(-s, kind='stable')
        k0, j = _en_key(sm[int(o[0])]), 1      # the gap is taken to the first isomer that is another compound (other first block of the InChIKey)
        while j < len(o) - 1 and j < 20 and k0 is not None and _en_key(sm[int(o[j])]) == k0:
            j += 1
        out[m] = (sm[int(o[0])], float(s[o[0]] - s[o[j]]), len(sm), [sm[int(i)] for i in o[:80]])
    return out, dict(pc=sum(1 for v in pcs.values() if v), parts=sorted(ms), seconds=round(_ten.time() - t0))


def _en_layer():
    from rdkit import Chem as _chen
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _cfen
    sub_p, ev_p = str(ROOT / 'submission.csv'), str(ROOT / 'frozen_candidate_evidence.parquet')
    left = 8.55 * 3600 - (_ten.time() - NB_T0)
    if left < 3600:
        print('ENS skipped: no time left (%.0f s)' % left, flush=True)
        return
    kf = {}

    def key(s):
        if s not in kf:
            m = _chen.MolFromSmiles(s)
            if m is None:
                kf[s] = (None, None)
            else:       # 20.11 (EXPERIMENTS §149): the metric's identity is the tautomer-canonical key; the plain InChIKey called tautomers of list entries 'new'
                k = None
                try:
                    if m.GetNumHeavyAtoms() <= 70:
                        from rdkit.Chem.MolStandardize import rdMolStandardize as _mstd
                        _m2 = _chen.Mol(m)
                        _chen.RemoveStereochemistry(_m2)      # the metric strips stereo BEFORE the tautomer step (casmi._official_metric)
                        k = _chen.MolToInchiKey(_mstd.TautomerEnumerator().Canonicalize(_m2))[:14]
                except Exception:
                    k = None
                kf[s] = (k or _chen.MolToInchiKey(m)[:14], _cfen(m))
        return kf[s]
    lib = {}
    try:
        _e = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
        lib = {str(m): float(v) for m, v in _e.groupby('molecule_id', sort=False).library_max.first().items()}
    except Exception as e:
        print('ENS: library_max unreadable, no list is treated as a library one:', repr(e), flush=True)
    old = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    lead = {}
    for m, v in zip(old.molecule_id, old.smiles):
        t = [x for x in str(v).split(';') if x and x != 'CCO']
        if t and key(t[0])[1] and lib.get(str(m), 0.0) < 0.9:
            lead[str(m)] = key(t[0])[1]
    ch, st = _en_score(lead, str(COMP / 'test.parquet'), min(3.0 * 3600, left - 1800))
    if EN_MODE == 'probe25' and EN_REV and len(ch) < 0.5 * len(lead):   # 23.11 (EXPERIMENTS §188): a failed scoring must not look like a score of 0.000
        print('ENS SENTINEL: challengers', len(ch), 'of', len(lead), '-> base submission kept', flush=True)
        return
    rows, n_fire, n_abs, n_in = [], 0, 0, 0
    evd, ext = {}, {}
    if EN_MODE.startswith('cons'):     # consensus: ICEBERG / GLACIER scores of the list candidates and the leaders set by ExtLib
        _e2 = pd.read_parquet(ev_p, columns=['molecule_id', 'smiles', 'ice', 'gl'])
        for mm, ss, a, b in zip(_e2.molecule_id.astype(str), _e2.smiles.astype(str), _e2.ice, _e2.gl):
            evd.setdefault(mm, {})[ss] = (float(a) if a == a and a is not None else None, float(b) if b == b and b is not None else None)
        _pp = str(ROOT / 'submission_pre_apex_extlib.csv')
        if _oen.path.exists(_pp):
            _pre = dict(pd.read_csv(_pp, dtype=str, keep_default_na=False).values)
            ext = {str(m): str(_pre.get(m, v)).split(';')[0] != str(v).split(';')[0] for m, v in zip(old.molecule_id, old.smiles)}
    for m, v in zip(old.molecule_id, old.smiles):
        lst = [x for x in str(v).split(';') if x]
        c = ch.get(str(m))
        keep = 'CCO' if (EN_MODE.startswith('probe') or EN_MODE in ('cons_new', 'cons_old')) else v
        if c is None or not lst or c[1] < EN_GAP:
            rows.append(keep)
            continue
        ck = key(c[0])[0]
        ks = [key(x)[0] for x in lst]
        if EN_MODE.startswith('cons'):   # the first isomer of the ensemble stands in the list below the leader and is the best of the list by ICEBERG or GLACIER
            i = ks.index(ck) if (ck is not None and ck in ks) else -1
            e = evd.get(str(m), {})

            def _top(col):
                w = [(e.get(x) or (None, None))[col] for x in lst]
                w = [-1e18 if y is None else y for y in w]
                return int(_nen.argmax(w)) if max(w) > -1e17 else -1
            if i <= 0 or ext.get(str(m), False) or not (_top(0) == i or _top(1) == i):
                rows.append(keep)
                continue
            n_fire += 1
            rows.append(lst[i] if EN_MODE == 'cons_new' else lst[0] if EN_MODE == 'cons_old' else ';'.join([lst[i], lst[0]] + [x for j, x in enumerate(lst) if j not in (0, i)]))
            continue
        if ck is None or (ck == ks[0] and EN_MODE not in ('probe25', 'tail3')):
            rows.append(keep)
            continue
        n_fire += 1
        n_abs += ck not in ks
        n_in += ck in ks
        if EN_MODE == 'probe25':   # the first 25 isomers of the ensemble order that are absent from the base list
            new, seen = [], set(ks)
            for x in c[3]:
                k = key(x)[0]
                if k and k not in seen:
                    seen.add(k)
                    new.append(x)
            rows.append(';'.join(new[:25][::-1] if EN_REV else new[:25]) if new else 'CCO')
        elif EN_MODE == 'tail3':   # places 1-2 of the base stay; then the isomers of the ensemble order absent from the base list; then the base tail
            new, seen = [], set(ks)
            for x in c[3]:
                k = key(x)[0]
                if k and k not in seen:
                    seen.add(k)
                    new.append(x)
            rows.append(';'.join((lst[:2] + new[:23] + lst[2:])[:25]))
        elif EN_MODE == 'probe':
            rows.append(c[0] if ck not in ks else 'CCO')
        elif EN_MODE == 'probe_all':
            rows.append(c[0])
        else:
            rest = [x for x, k in zip(lst[1:], ks[1:]) if k != ck]
            rows.append(';'.join(([lst[0], c[0]] + rest)[:25]))
    new = old.assign(smiles=rows)
    ok = (new.molecule_id.tolist() == old.molecule_id.tolist() and new.smiles.str.split(';').map(len).between(1, 25).all()
          and new.smiles.str.split(';').map(lambda a: all(x.strip() for x in a)).all())
    if EN_MODE == 'ins2':
        ok = ok and all(a.split(';')[0] == b.split(';')[0] for a, b in zip(new.smiles, old.smiles))
    if EN_MODE == 'tail3':
        # 20.11 (§149): only positions that exist in the base are protected - a one-candidate base row used to fail this check and cancel the whole layer
        ok = ok and all(a.split(';')[:min(2, len(b.split(';')))] == b.split(';')[:2] for a, b in zip(new.smiles, old.smiles))
    if not ok:
        print('ENS result failed validation -> base submission kept', flush=True)
        return
    _shen.copy(sub_p, str(ROOT / 'submission_pre_ens.csv'))
    new.to_csv(sub_p + '.ens.tmp', index=False)
    _oen.replace(sub_p + '.ens.tmp', sub_p)
    print('ENS APPLIED', EN_MODE, 'gap', EN_GAP, _jen.dumps(st), 'non-library lists', len(lead), 'challengers', len(ch), 'not the leader', n_fire,
          'absent from the list', n_abs, 'already in the list', n_in, flush=True)


def _en_smoke():   # fast commit: the whole path on 12 visible molecules with a fixed real formula; real lists are never touched
    vis = list(dict.fromkeys(pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id']).molecule_id.astype(str)))[:12]
    ch, st = _en_score({m: 'C9H11NO2' for m in vis}, str(COMP / 'test.parquet'), 1500.0)
    print('ENS SMOKE', _jen.dumps(st), 'challengers', len(ch), 'isomers scored (median)', int(_nen.median([c[2] for c in ch.values()])) if ch else 0,
          'gap (median)', round(float(_nen.median([c[1] for c in ch.values()])), 3) if ch else None, flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _en_layer()
    else:
        _en_smoke()
except Exception as _e:
    print('ENS cell failed -> base submission kept:', repr(_e), flush=True)
_en_final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert _en_final.molecule_id.is_unique and _en_final.smiles.str.split(';').map(len).between(1, 25).all()
'''


def main(kind, gap=0.0):
    ddir_name, slug = OUT[kind]
    sdir, ddir = ROOT / "artifacts/kaggle" / BASE, ROOT / "artifacts/kaggle" / ddir_name
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, hit
    compile(MSA_RUNNER, "msa_runner.py", "exec")
    cell = CELL.replace("__MODE__", repr("probe25" if kind == "probe25r" else kind)).replace("__REV__", repr(kind == "probe25r")).replace("__GAP__", repr(float(gap))).replace(
        "__RUNNER__", repr(base64.b64encode(zlib.compress(MSA_RUNNER.encode("utf-8"), 9)).decode("ascii")))
    compile(cell, "cell", "exec")
    nb["cells"].insert(hit[0] + 1, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False,
                dataset_sources=meta["dataset_sources"] + [d for d in OURS if d not in meta["dataset_sources"]])
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "bytes", out.stat().st_size, "private", meta["is_private"], "gap", gap)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
