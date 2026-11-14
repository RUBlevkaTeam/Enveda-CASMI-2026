"""Fork zz3t3rn41 v2 with our scorers as a third member of its neural blend (EXPERIMENTS §107).

  .venv/bin/python scripts/make_fork_nblend.py lb       # artifacts/kaggle/fork_zz3v2_nblend_kernel   (kratosyan/casmi26-fork-zz3v2-nblend)
  .venv/bin/python scripts/make_fork_nblend.py pseudo   # artifacts/kaggle/fork_pseudo_nblend_kernel  (kratosyan/casmi26-fork-pseudo-nblend)

A new cell before the fork's BUNDLE cell holds scripts/kaggle_nblend_runner.py. Right after the fork's pipeline has exported its
final lists (frozen_candidate_evidence.parquet) the runner starts in the background and scores the same candidates with FPNet H,
MSNet-DANN and DreaMS-DANN while the fork's own two neural scorers run (~40 min on T4). After the fork's 0.5/0.5 ensemble the
runner's blend replaces neural_score by (1-W) z(fork) + W z(ours) before the consensus and every later layer. Any failure or
a missed deadline (7.4 h of session time) keeps the fork's file. In a fast commit (no pipeline) a smoke test on 12 visible molecules
runs right after the fork installs its RDKit wheel (materialise_sources) and prints `NBLEND SMOKE`.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = 0.6
BASES = {"lb": ("fork_zz3v2_kernel", "fork_zz3v2_nblend_kernel", "casmi26-fork-zz3v2-nblend"),
         "pseudo": ("fork_pseudo_kernel", "fork_pseudo_nblend_kernel", "casmi26-fork-pseudo-nblend")}
OURS = ["kratosyan/casmi-msfuse-assets", "kratosyan/casmi-code-dreams", "kratosyan/casmi-msnet-dann", "kratosyan/casmi-msnet-dreams"]

CELL = r'''# ── kratosyan (EXPERIMENTS §107): our scorers FPNet H + MSNet-DANN + DreaMS-DANN as a third member of the neural blend ──
import os as _onb, sys as _snb, json as _jnb, glob as _gnb, time as _tnb, signal as _sgnb, subprocess as _spnb
NB_W = __W__
NB_DEADLINE_H = 7.4
NB_RUNNER = __RUNNER__
NB_DIR = str(ROOT / 'nblend')
_onb.makedirs(NB_DIR, exist_ok=True)
open(NB_DIR + '/nb_runner.py', 'w').write(NB_RUNNER)


def _nb_find(name, must=''):
    h = sorted([p for p in _gnb.glob('/kaggle/input/**/' + name, recursive=True) if must in p.lower()], key=len)
    if not h:
        raise FileNotFoundError(name + ' ' + must)
    return _onb.path.dirname(h[0])


def _nb_paths():
    return dict(assets=_nb_find('msf_fp_bits.npy'), code=_nb_find('msnet_infer.py', 'code-dreams'),
                m0=_nb_find('msnet_f0.pt', 'msnet-dann'), m2=_nb_find('msnet_f0.pt', 'msnet-dreams'))


def nblend_start(evidence, test, outdir=NB_DIR):
    try:
        p = _nb_paths()
        print('NBLEND paths', _jnb.dumps(p), flush=True)
        return _spnb.Popen([_snb.executable, NB_DIR + '/nb_runner.py', 'score', str(evidence), str(test), outdir, p['assets'], p['code'], p['m0'], p['m2']],
                           stdout=open(outdir + '/runner.log', 'w'), stderr=_spnb.STDOUT, start_new_session=True,
                           env=dict(_onb.environ, PYTHONPATH=_onb.pathsep.join(p for p in _snb.path if p)))
    except Exception as e:
        print('NBLEND start failed -> fork neural kept:', repr(e), flush=True)
        return None


def nblend_finish(proc, neural, outdir=NB_DIR, deadline=None):
    if proc is None:
        return None
    try:
        left = (NB_T0 + NB_DEADLINE_H * 3600 - _tnb.time()) if deadline is None else deadline
        try:
            proc.wait(timeout=max(1.0, left))
        except _spnb.TimeoutExpired:
            _onb.killpg(proc.pid, _sgnb.SIGKILL)
            print('NBLEND deadline: scorers stopped, finished parts are used', flush=True)
        print(open(outdir + '/runner.log').read()[-3000:], flush=True)
        r = _spnb.run([_snb.executable, NB_DIR + '/nb_runner.py', 'blend', str(neural), outdir, str(NB_W)], capture_output=True, text=True, timeout=900,
                      env=dict(_onb.environ, PYTHONPATH=_onb.pathsep.join(p for p in _snb.path if p)))
        print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
        return _jnb.load(open(outdir + '/nblend_report.json'))
    except Exception as e:
        print('NBLEND blend failed -> fork neural kept:', repr(e), flush=True)
        return None


def nblend_smoke():   # fast commit: the whole path on 12 visible molecules (real lists are never touched); after the RDKit wheel
    try:
        import pandas as _pnb, numpy as _nnb
        _sd = NB_DIR + '/smoke'
        _onb.makedirs(_sd, exist_ok=True)
        _vis = list(dict.fromkeys(_pnb.read_parquet(COMP / 'test.parquet', columns=['molecule_id']).molecule_id.astype(str)))[:12]
        _sm = ['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C', 'CC(C)Cc1ccc(C(C)C(=O)O)cc1', 'OC(=O)c1ccccc1O',
               'COc1cc(C=O)ccc1O', 'NCCc1ccc(O)c(O)c1']
        _ev = _pnb.DataFrame([(m, s) for m in _vis for s in _sm], columns=['molecule_id', 'smiles'])
        _ev.to_parquet(_sd + '/evidence.parquet', index=False)
        _ev.assign(neural_ok=True, neural_score=_nnb.tile(_nnb.arange(len(_sm), 0, -1, dtype=float), len(_vis))).to_parquet(_sd + '/neural.parquet', index=False)
        _t = _tnb.time()
        _rep = nblend_finish(nblend_start(_sd + '/evidence.parquet', COMP / 'test.parquet', _sd), _sd + '/neural.parquet', _sd, deadline=2400)
        print('NBLEND SMOKE', f'{_tnb.time() - _t:.0f}s', _jnb.dumps(_rep), flush=True)
    except Exception as e:
        print('NBLEND SMOKE failed:', repr(e), flush=True)
'''


def main(kind):
    src, dst, slug = BASES[kind]
    sdir, ddir = ROOT / "artifacts/kaggle" / src, ROOT / "artifacts/kaggle" / dst
    nbf = next(sdir.glob("*.ipynb"))
    nb = json.loads(nbf.read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("BUNDLE = materialise_sources()")]
    assert len(hit) == 1, hit
    i = hit[0]
    s = srcs[i]
    s = s.replace("BUNDLE = materialise_sources()\n", "BUNDLE = materialise_sources()\nif not RUN_PIPELINE:\n    nblend_smoke()\n", 1)
    a = "PIPELINE_DONE = run_public_pipeline()\n"
    b = "    BUNDLE = OURS_BUNDLE\n    if not NEURAL_OK:\n"
    assert s.count(a) == 1 and s.count(b) == 1
    s = s.replace(a, a + "_NB_PROC = nblend_start(ROOT / 'frozen_candidate_evidence.parquet', COMP / 'test.parquet') if PIPELINE_DONE else None\n")
    s = s.replace(b, "    NBLEND_REPORT = nblend_finish(_NB_PROC, ROOT / 'neural_candidate_features.parquet')\n" + b)
    nb["cells"][i]["source"] = s.splitlines(keepends=True)
    runner = (ROOT / "scripts/kaggle_nblend_runner.py").read_text()
    cell = CELL.replace("__W__", repr(W)).replace("__RUNNER__", repr(runner))
    nb["cells"].insert(i, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True)
    meta["dataset_sources"] = [d for d in meta["dataset_sources"] if d not in OURS] + OURS
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "datasets", len(meta["dataset_sources"]))


if __name__ == "__main__":
    main(sys.argv[1])
