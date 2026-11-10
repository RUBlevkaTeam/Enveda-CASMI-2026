"""Neural tail on A0 (EXPERIMENTS §66): first place fixed, places 2-25 by RRF of the list rank and the sanpier v1 score.

  python scripts/make_neural_tail.py a0        # A0 unchanged plus one last cell, kernel casmi26-e006-a0nt
  python scripts/make_neural_tail.py a0v8      # the same rule with the v8 scorer of bgunshui (EXPERIMENTS §81), kernel casmi26-e006-a0v8
  python scripts/make_neural_tail.py offline   # CPU kernel on the R1n outputs: scores and new lists, labels stay local

The rule follows sanpier / romanrozen (`rrf_order`, `leader_safe_order`; EXPERIMENTS §66 has the sources), rewritten here.
The kit (sanpier/casmi-spectrum-model-v1, Apache-2.0) runs only inside Kaggle kernels, never on this machine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A0 = ROOT / "artifacts" / "kaggle" / "e006_a0_kernel"
KIT = "sanpier/casmi-spectrum-model-v1"
RDKIT = "metric/rdkit-2026-3-3-wheel"
R1N = "kratosyan/casmi26-e006-r1n"
V8 = "bgunshui/casmi26-scorer-v8-model"

CORE = '''# NEURAL-TAIL (kratosyan, EXPERIMENTS §66): rule after sanpier / romanrozen, kit sanpier/casmi-spectrum-model-v1 (Apache-2.0).
import glob as _gq, hashlib as _hq, json as _jq, math as _mq, os as _oq, sys as _sq
NT_K, NT_W, NT_SHA = 1.0, 0.75, '44436b2d'

def nt_order(toks, sc, k=NT_K, w=NT_W):
    """First place stays. Places 2.. by 1/(k+b) + w/(k+n): b list rank, n neural rank among all of the list."""
    n = len(toks)
    if n < 3 or not any(_mq.isfinite(x) for x in sc):
        return list(toks)
    by = sorted(range(n), key=lambda i: (-sc[i], i))
    nr = {i: r + 1 for r, i in enumerate(by)}
    s = [1.0 / (k + i + 1) + w / (k + nr[i]) for i in range(n)]
    return [toks[0]] + [toks[i] for i in sorted(range(1, n), key=lambda i: (-s[i], i))]

def nt_scorer():
    hits = _gq.glob('/kaggle/input/**/casmi_spectrum_model_v1/final_model.pt', recursive=True)
    assert len(hits) == 1, hits
    root = _oq.path.dirname(hits[0])
    assert _hq.sha256(open(hits[0], 'rb').read()).hexdigest().startswith(NT_SHA), 'final_model.pt is not the audited one'
    names = ('features', 'model', 'inference')
    saved = {m: _sq.modules.pop(m) for m in names if m in _sq.modules}
    _sq.path.insert(0, root)
    try:
        import inference as _inf
        return _inf.Scorer(root), _inf.peaks
    finally:
        _sq.path.remove(root)
        for m in names:
            _sq.modules.pop(m, None)
        _sq.modules.update(saved)

NT_V8_SHA = '46167adad14a248e'
def nt_scorer_v8():
    """Kit of sanpier v1 with the model files of bgunshui/casmi26-scorer-v8-model (CC0), as zz3t3rn41 `_swap_to_ours` builds it."""
    import shutil as _shv
    kit = _gq.glob('/kaggle/input/**/casmi_spectrum_model_v1/final_model.pt', recursive=True)
    v8 = [p for p in _gq.glob('/kaggle/input/**/final_model.pt', recursive=True) if 'scorer-v8' in p]
    assert len(kit) == 1 and len(v8) == 1, (kit, v8)
    assert _hq.sha256(open(v8[0], 'rb').read()).hexdigest().startswith(NT_V8_SHA), 'v8 final_model.pt is not the audited one'
    root, src = '/kaggle/working/v8_bundle', _oq.path.dirname(v8[0])
    _shv.rmtree(root, ignore_errors=True)
    _shv.copytree(_oq.path.dirname(kit[0]), root)
    for f in ('model.py', 'features.py', 'final_model.pt'):
        _shv.copy2(_oq.path.join(src, f), _oq.path.join(root, f))
    _shv.copy2(_oq.path.join(src, 'config_used.json'), _oq.path.join(root, 'config.json'))
    names = ('features', 'model', 'inference')
    saved = {m: _sq.modules.pop(m) for m in names if m in _sq.modules}
    _sq.path.insert(0, root)
    try:
        import inference as _inf
        return _inf.Scorer(root), _inf.peaks
    finally:
        _sq.path.remove(root)
        for m in names:
            _sq.modules.pop(m, None)
        _sq.modules.update(saved)

def nt_spectra(test, peaks):
    """{molecule_id: spectra of the kit's schema}; a spectrum with no valid peaks is left out."""
    out = {}
    for r in test.to_dict('records'):
        sp = dict(mzs=r['ms2_mzs'], intensities=r['ms2_normalized_intensities'], precursor_mz=r['precursor_mz'], adduct=r['adduct'],
                  ionization_mode=r['ionization_mode'], collision_energy=r['collision_energy_ev'])
        try:
            peaks(sp['mzs'], sp['intensities'], sp['precursor_mz'])
        except ValueError:
            continue
        out.setdefault(str(r['molecule_id']), []).append(sp)
    return out

def nt_lists(lists, scorer, spectra, keep=None):
    """{molecule: list} -> ({molecule: new list}, stats). Fillers 'CCO' stay at the end, a molecule without spectra is unchanged."""
    st = dict(rows=0, no_spectra=0, short=0, changed=0, second_changed=0)
    out = {}
    for m, toks in lists.items():
        st['rows'] += 1
        real = [t for t in toks if t != 'CCO']
        if len(real) < 3:
            st['short'] += 1
            out[m] = list(toks)
            continue
        if m not in spectra:
            st['no_spectra'] += 1
            out[m] = list(toks)
            continue
        sc = [float(x) for x in scorer.score_candidates(spectra[m], real)]
        if keep is not None:
            keep[m] = sc
        new = nt_order(real, sc)
        st['changed'] += new != real
        st['second_changed'] += new[1] != real[1]
        out[m] = new + [t for t in toks if t == 'CCO']
    return out, st
'''

A0_CELL = CORE + '''
import shutil as _shq
_shq.copyfile('submission.csv', 'submission_a0.csv')
_base = pd.read_csv('submission_a0.csv')
_nt_s, _nt_p = __SCORER__()
_nt_t = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
_nt_l = {str(m): [t for t in str(s).split(';') if t] for m, s in zip(_base.molecule_id, _base.smiles)}
_nt_o, _nt_st = nt_lists(_nt_l, _nt_s, nt_spectra(_nt_t, _nt_p))
_fs = pd.DataFrame({'molecule_id': _base.molecule_id, 'smiles': [';'.join(_nt_o[str(m)]) for m in _base.molecule_id]})
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert all(_nt_o[m][0] == _nt_l[m][0] and sorted(_nt_o[m]) == sorted(_nt_l[m]) for m in _nt_l)
_fs.to_csv('submission.csv', index=False)
open('neural_tail.json', 'w').write(_jq.dumps(_nt_st))
print('NEURAL-TAIL APPLIED:', _jq.dumps(_nt_st), flush=True)
'''

OFFLINE_SETUP = '''import glob, json, os, subprocess, sys
import pandas as pd
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True) if 'cp%d%d' % sys.version_info[:2] in w]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], check=True)
'''

OFFLINE_RUN = '''
def one(name):
    hits = glob.glob('/kaggle/input/**/' + name, recursive=True)
    assert len(hits) == 1, (name, hits)
    return hits[0]
fin = json.load(open(one('pseudo_dump_final.json')))['lists']['final']
test = pd.read_parquet(one('pseudo_comp/test.parquet'))
scorer, peaks = nt_scorer()
keep = {}
new, st = nt_lists({str(m): v for m, v in fin.items()}, scorer, nt_spectra(test, peaks), keep)
json.dump(dict(lists=new, scores=keep, stats=st), open('neural_tail_r1n.json', 'w'))
print('NEURAL-TAIL OFFLINE:', json.dumps(st), flush=True)
'''


def code(src: str) -> dict:
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def write(slug: str, out: str, nb: dict, meta: dict) -> Path:
    d = ROOT / "artifacts" / "kaggle" / out
    d.mkdir(exist_ok=True)
    (d / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return d


def build_a0(v8: bool = False) -> Path:
    slug = "casmi26-e006-a0v8" if v8 else "casmi26-e006-a0nt"
    nb = json.loads((A0 / "casmi26-e006-a0.ipynb").read_text())
    meta = json.loads((A0 / "kernel-metadata.json").read_text())
    nb["cells"].append(code(A0_CELL.replace("__SCORER__", "nt_scorer_v8" if v8 else "nt_scorer")))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb", dataset_sources=meta["dataset_sources"] + [KIT] + ([V8] if v8 else []))
    return write(slug, "e006_a0v8_kernel" if v8 else "e006_a0nt_kernel", nb, meta)


def build_offline() -> Path:
    slug = "casmi26-nt-r1n"
    a0 = json.loads((A0 / "casmi26-e006-a0.ipynb").read_text())
    nb = dict(cells=[code(OFFLINE_SETUP), code(CORE), code(OFFLINE_RUN)], metadata=a0["metadata"], nbformat=a0["nbformat"],
              nbformat_minor=a0["nbformat_minor"])
    src = json.loads((A0 / "kernel-metadata.json").read_text())
    meta = dict(id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook", is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=[KIT, RDKIT], competition_sources=[],
                kernel_sources=[R1N], model_sources=[], docker_image=src["docker_image"])
    return write(slug, "nt_r1n_kernel", nb, meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("a0", "a0v8", "offline"))
    print({"a0": build_a0, "a0v8": lambda: build_a0(v8=True), "offline": build_offline}[ap.parse_args().what]())
