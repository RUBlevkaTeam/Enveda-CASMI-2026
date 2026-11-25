"""Полные прогоны новых баз на псевдотестах — со всеми слоями, для GPU сокомандников (EXPERIMENTS §204).

  .venv/bin/python scripts/make_fork_pseudo3.py vt509b h      # casmi26-pseudo-vt509b-h: R1h (kratosyan/casmi-fork-pseudo-h)
  .venv/bin/python scripts/make_fork_pseudo3.py p509b tln     # casmi26-pseudo-p509b-tln: R1t + R1l + R1n (kratosyan/casmi-fork-pseudo)

Тест подменяется: первая ячейка собирает /kaggle/working/pcomp (train соревнования + наш fpz_test.parquet) и направляет туда поиск test.parquet /
sample_submission.csv через glob.glob, Path.rglob, Path.glob; внешний COMP и замороженный конвейер правятся, как в make_fork_pseudo2.py (хэш и base64 пересчитываются).
Без GPU ноутбук сразу останавливается (квота не тратится). Последняя ячейка складывает списки всех стадий в pseudo_lists.zip и чистит /kaggle/working. Ответов в датасетах нет.
"""
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_fork_pseudo as MP  # noqa: E402

SETS = {"h": "kratosyan/casmi-fork-pseudo-h", "tln": "kratosyan/casmi-fork-pseudo"}
GUARD = '''# PSEUDO3 (kratosyan, EXPERIMENTS 204): stop at once without a GPU
import torch as _t
if not _t.cuda.is_available():
    raise SystemExit('run this notebook on GPU T4 x2 (Copy & Edit -> Accelerator -> Save & Run All)')
'''
PATCH = '''
import glob as _pg, pathlib as _pp
_P3 = {'test.parquet': _PC + '/test.parquet', 'sample_submission.csv': _PC + '/sample_submission.csv'}
_p3_glob, _p3_rglob, _p3_pglob = _pg.glob, _pp.Path.rglob, _pp.Path.glob


def _p3_name(p):
    n = str(p).rsplit('/', 1)[-1]
    return n if n in _P3 else None


def _p3_g(pathname, *a, **k):
    n = _p3_name(pathname)
    return [_P3[n]] if n and str(pathname).startswith('/kaggle/input') else _p3_glob(pathname, *a, **k)


def _p3_r(self, pattern, *a, **k):
    n = _p3_name(pattern)
    return iter([_pp.Path(_P3[n])]) if n and str(self).startswith('/kaggle/input') else _p3_rglob(self, pattern, *a, **k)


def _p3_pg(self, pattern, *a, **k):
    n = _p3_name(pattern)
    return iter([_pp.Path(_P3[n])]) if n and '**' in str(pattern) and str(self).startswith('/kaggle/input') else _p3_pglob(self, pattern, *a, **k)


_pg.glob, _pp.Path.rglob, _pp.Path.glob = _p3_g, _p3_r, _p3_pg
'''
LAST = '''# PSEUDO3: keep only the lists of every stage
import glob as _lg, os as _lo, shutil as _ls, zipfile as _lz
_w = '/kaggle/working'
_keep = [f for f in sorted(_p3_glob(_w + '/submission*.csv') + _p3_glob(_w + '/variants/*.csv') + _p3_glob(_w + '/*audit*.json') + _p3_glob(_w + '/alead/*.json')
                            + _p3_glob(_w + '/alead/submission_alead.csv') + _p3_glob(_w + '/vt_lists.json')) if _lo.path.isfile(f)]
_ev = _w + '/frozen_candidate_evidence.parquet'
if _lo.path.exists(_ev):
    pd.read_parquet(_ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().reset_index().to_csv(_w + '/libmax.csv', index=False)
    _keep.append(_w + '/libmax.csv')
_z = '/tmp/pseudo_lists.zip'
with _lz.ZipFile(_z, 'w', _lz.ZIP_DEFLATED) as _f:
    for _p in _keep:
        _f.write(_p, _lo.path.relpath(_p, _w))
_lo.chdir('/')
for _p in _lo.listdir(_w):
    _q = _lo.path.join(_w, _p)
    if _p not in ('submission.csv', '__notebook__.ipynb', '__results__.html'):
        _ls.rmtree(_q, ignore_errors=True) if _lo.path.isdir(_q) and not _lo.path.islink(_q) else _lo.unlink(_q)
_ls.copy(_z, _w + '/pseudo_lists.zip')
print('PSEUDO3 DONE', len(_keep), [(_lo.path.basename(p)) for p in _keep], flush=True)
'''


def main(base, which):
    bdir = ROOT / f"artifacts/kaggle/fork_ml492_{base}_kernel"
    nb = json.loads(next(bdir.glob("*.ipynb")).read_text())
    meta = json.loads((bdir / "kernel-metadata.json").read_text())
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    def cell(pred, what):
        hit = [i for i, s in enumerate(src) if pred(s)]
        assert len(hit) == 1, (what, hit)
        return hit[0]

    i = cell(lambda s: "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26" in s, "outer COMP")
    m = re.search(r"COMP = next\(\(p for p in \(.*?\), None\)\n", src[i], re.S)
    src[i] = src[i].replace(m.group(0), "COMP = Path(os.environ['CASMI_COMP_DIR'])   # PSEUDO3: our pseudotest folder\n")
    i = cell(lambda s: "FROZEN_B64 = '" in s, "frozen")
    s = src[i]
    b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", s).group(1)
    old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", s).group(1)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw)
    guard = "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
    comp = "COMP = os.path.dirname(find('test.parquet'))"
    g = n = 0
    for c in fz["cells"]:
        t = "".join(c["source"])
        if guard in t:
            t = t.replace(guard, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}', os.path.realpath(os.environ.get('CASMI_COMP_DIR', '/nonexistent'))}")
            g += 1
        if comp in t:
            t = t.replace(comp, "COMP = os.environ.get('CASMI_COMP_DIR') or os.path.dirname(find('test.parquet'))")
            n += 1
        c["source"] = t.splitlines(keepends=True)
    assert g == 1 and n == 1, (g, n)
    new_raw = json.dumps(fz, ensure_ascii=False).encode()
    new_sha = hashlib.sha256(new_raw).hexdigest()
    assert s.count(b64) == 1 and s.count(old_sha) == 1
    src[i] = s.replace(b64, base64.b64encode(new_raw).decode()).replace(old_sha, new_sha)
    assert not any(old_sha in x for x in src), "старый хэш остался"
    assert src[0].count("raise SystemExit") == 0
    out_src = [GUARD, MP.FIRST + PATCH, *src, LAST]
    for s in out_src:
        compile(s, "cell", "exec")
    sub = [(k, l.strip()[:120]) for k, s in enumerate(src) for l in s.split("\n") if len(l) < 400 and re.search(r"subprocess\.(run|Popen)|run_stage\(", l)]
    print("подпроцессы:", len(sub))
    nb["cells"] = [dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s.splitlines(keepends=True)) for s in out_src]
    slug = f"casmi26-pseudo-{base}-{which}"
    d = ROOT / f"artifacts/kaggle/pseudo_{base}_{which}_kernel"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{slug}.ipynb"
    f.write_text(json.dumps(nb, ensure_ascii=False))
    assert f.stat().st_size < 1_048_576, f.stat().st_size
    meta.pop("machine_shape", None)
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f.name, is_private=True, enable_internet=False, enable_gpu=False,
                dataset_sources=[x for x in meta["dataset_sources"] if x != SETS[which]] + [SETS[which]])
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f, f.stat().st_size, "cells", len(out_src), old_sha[:10], "->", new_sha[:10])


if __name__ == "__main__":
    main(*sys.argv[1:3])
