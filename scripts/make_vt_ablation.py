"""Четыре варианта на одних списках: база, атлас, ярус ishankarnick, оба (EXPERIMENTS §202; предложено внешним разбором 24.11).

  .venv/bin/python scripts/make_vt_ablation.py     # датасет kratosyan/casmi-vt-ablation (списки, без ответов) + CPU-кернел kratosyan/casmi-vt-ablation-run

Код яруса — дословно из ячейки `vt509a` (чужой код исполняется только в кернеле). Записи яруса (vt_lists) считаются один раз на списках базы; для
атласа переставляются tower_keys / tower_fz. Списки — до ExtLib (у ExtLib на псевдотестах утечка), поэтому правило отбора списков яруса:
library_max ≥ 0.825 или есть отрицательный спектр. Слой атласа — хранилище 33 тыс., отрыв 0.75, как в `k505a`.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SRC, DS, KD = ROOT / "artifacts/kaggle/casmi_c3ins_pseudo", ROOT / "artifacts/kaggle/casmi_vt_ablation", ROOT / "artifacts/kaggle/vt_ablation_kernel"
STORE = ROOT / "artifacts/kaggle/casmi_atlas_store_33k"
VT509A = ROOT / "artifacts/kaggle/fork_ml492_vt509a_kernel"

TAIL = r'''
W = '/kaggle/working'
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/k_lists_base.csv', recursive=True))[0])
vdir = os.path.join(W, 'vt_channel'); os.makedirs(vdir, exist_ok=True)
for name, b64 in _VT_FILES.items():
    open(os.path.join(vdir, name), 'wb').write(base64.b64decode(b64))
sys.path.insert(0, vdir)
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True) if f'cp{sys.version_info.major}{sys.version_info.minor}' in w]
assert whl, 'RDKit wheel missing'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], check=True)
import vt_core
v3code = os.path.dirname(os.path.dirname(_vt_find('casmi26-v3-models/**/casmi/engine.py')))
v3mod = os.path.dirname(_vt_find('casmi26-v3-models/**/ranker_0.pkl'))
pool = os.path.dirname(_vt_find('pool_meta.parquet')); fold0 = _vt_find('fpnet_fold0.pt'); vt = os.path.dirname(_vt_find('vt_tfmask.npy'))
RULES = {'author': VT_RULE, 'c1_125': {**VT_RULE, 'c1': 1.25}, 'fill12': {**VT_RULE, 'fill': [3, 12]}, 'nofill': {k: v for k, v in VT_RULE.items() if k != 'fill'},
         'rank2only': {**VT_RULE, 'c1': 1e9}}
assert VT_RULE['c1'] == 1.5 and VT_RULE['fill'] == [3, 8] and VT_RULE['strat'] == 'notrestpos'
MAXM = __MAXM__
for tag in ('h', 't', 'k'):
    t0 = time.time()
    cfg = dict(VT_CFG); cfg['BUDGET_S'] = 12000
    cfg['NEURAL'] = [[_vt_find(p), w] for p, w in cfg['NEURAL']]; cfg['LP_PATH'] = _vt_find(cfg.pop('LP'))
    test, base, out = f'{src}/{tag}_test.parquet', f'{src}/{tag}_lists_base.csv', f'{W}/{tag}_vt_lists.json'
    cmd = [sys.executable, os.path.join(vdir, 'vt_runner.py'), v3code, v3mod, pool, vt, fold0, test, out, str(os.cpu_count() or 4), json.dumps(cfg), base] + ([str(MAXM)] if MAXM else [])
    subprocess.run(cmd, check=True)
    R = json.load(open(out))
    lm = pd.read_csv(f'{src}/{tag}_libmax.csv', dtype={'molecule_id': str}).set_index('molecule_id').library_max.to_dict()
    te = pd.read_parquet(test, columns=['molecule_id', 'ionization_mode'])
    po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    lists = {n: dict(pd.read_csv(f'{src}/{tag}_lists_{n}.csv', dtype=str, keep_default_na=False).values) for n in ('base', 'atlas')}
    strat = {m: not (not lm.get(m, 0.0) >= 0.825 and bool(po.get(m, False))) for m in lists['base']}      # True = ярус применяется правилом автора
    rows = []
    for n, d0 in lists.items():
        for m, x in d0.items():
            L = [t for t in x.split(';') if t][:25]; d = R.get(m)
            rec = dict(molecule_id=m, lists=n, strat=strat[m], scored=d is not None, plain=';'.join(L))
            if d is not None:
                B = [t for t in lists['base'][m].split(';') if t][:25]
                assert sorted(B) == sorted(L) and len(d['tower_keys']) == len(B), m
                ix = [B.index(t) for t in L]
                e = dict(d, tower_keys=[d['tower_keys'][i] for i in ix], tower_fz=[d['tower_fz'][i] for i in ix])
                for r, rule in RULES.items():
                    rec[r] = ';'.join(vt_core.merge(L, e, rule))
            else:
                for r in RULES:
                    rec[r] = ';'.join(L)
            rows.append(rec)
    pd.DataFrame(rows).to_parquet(f'{W}/{tag}_merged.parquet')
    print('VT ABLATION', tag, 'молекул', len(lists['base']), 'оценено', len(R), 'в правиле автора', sum(strat.values()), f'{time.time() - t0:.0f} с', flush=True)
'''


def main(maxm=0):
    from casmi import alead, isdb
    DS.mkdir(parents=True, exist_ok=True)
    KD.mkdir(parents=True, exist_ok=True)
    npz = sorted(STORE.glob("*.npz"))
    assert len(npz) == 1, npz
    st = isdb.Store(str(npz[0]))
    for tag in "htk":
        sub = pd.read_csv(SRC / f"{tag}_lists.csv", dtype=str, keep_default_na=False)[["molecule_id", "smiles"]]
        test = pd.read_parquet(SRC / f"{tag}_test.parquet")
        assert "ionization_mode" in test, list(test.columns)
        lm = pd.read_csv(SRC / f"{tag}_libmax.csv", dtype={"molecule_id": str})
        lib = {m: float(v) for m, v in zip(lm.molecule_id, lm.library_max)}
        new, rep = alead.apply_layer(sub, test, st, lib, [], gap2=0.75, log=lambda *a: None)
        sub.to_csv(DS / f"{tag}_lists_base.csv", index=False)
        new = new[["molecule_id", "smiles"]]
        assert new.molecule_id.tolist() == sub.molecule_id.tolist()
        new.to_csv(DS / f"{tag}_lists_atlas.csv", index=False)
        print(tag, "молекул", len(sub), "замен атласа", sum(bool(r.get("swapped")) for r in rep["rows"]), "изменено списков", int((sub.smiles != new.smiles).sum()))
        for f in (f"{tag}_test.parquet", f"{tag}_libmax.csv"):
            shutil.copy(SRC / f, DS / f)
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-vt-ablation", id="kratosyan/casmi-vt-ablation", licenses=[dict(name="other")])))
    nb = json.loads(next(VT509A.glob("*.ipynb")).read_text())
    cell = [c for c in ("".join(x["source"]) for x in nb["cells"]) if "VT_RULE =" in c]
    assert len(cell) == 1
    head = cell[0].split("\ndef _vt_overlay(")[0]
    code = "# kratosyan (EXPERIMENTS §202): the public virtual tier on saved pseudo-test lists, base vs atlas (CPU)\n" + head + TAIL.replace("__MAXM__", str(maxm))
    compile(code, "run", "exec")
    (KD / "run.py").write_text(code)
    meta = json.loads((VT509A / "kernel-metadata.json").read_text())
    drop = ("atlas-store",)
    ds = [d for d in meta["dataset_sources"] if not any(x in d for x in drop)] + ["kratosyan/casmi-vt-ablation"]
    (KD / "kernel-metadata.json").write_text(json.dumps(dict(id="kratosyan/casmi-vt-ablation-run", title="casmi-vt-ablation-run", code_file="run.py", language="python", kernel_type="script", is_private=True,
        enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=ds, kernel_sources=meta["kernel_sources"], competition_sources=meta["competition_sources"], model_sources=[],
        docker_image=meta["docker_image"]), indent=1))
    print(ds)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
