"""Вставка аналогов «class-3» из публичного ноутбука borisbezmenov/casmi26-x24-nop5 отдельно на сохранённых списках псевдотестов (EXPERIMENTS §170).

  CASMI_R1H_RUN=artifacts/pseudo_h/run2 .venv/bin/python scripts/make_c3ins_pseudo.py
      → датасет kratosyan/casmi-c3ins-pseudo и кернел kratosyan/casmi26-c3ins-pseudo (CPU, без интернета)

Слой автора: молекулам, у которых лучшее библиотечное совпадение ниже 0.87, по спектральным соседям из train строятся аналоги
массы запроса, ранжировщик LambdaRank выбирает три новые структуры и ставит их на место 3 (остальные сдвигаются, список режется
до 25). Счёта на LB автор не называет. Здесь — его же модули (блок C3_FILES из ячейки ноутбука дословно, sha256 сверяются), его же
настройки (`CLASS3_CFG`), на списках стадии `pre_apex_extlib` (у автора слой стоит перед оверлеем ExtLib) наборов R1t / R1l / R1n,
R1k и R1h; библиотечное совпадение — из frozen_candidate_evidence соответствующего прогона.
Конвейер базы не запускается. Чужой код исполняется только на Kaggle; нейро-скорер читает веса sanpier/casmi-spectrum-model-v1
на CPU. Оценка: scripts/layer_pseudo_eval.py c3ins.
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "artifacts/pubnb_1121/borisbezmenov_casmi26-x24-nop5/casmi26-x24-nop5.ipynb"
SRC = {"t": ("artifacts/x1/fork_pseudo_t2", "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"),
       "k": ("artifacts/pseudo_k/run", "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"),
       "h": ("artifacts/pseudo_h/run2", "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")}
SLUG = "casmi26-c3ins-pseudo"

CELL = r'''# kratosyan (EXPERIMENTS §170): borisbezmenov's class-3 analog insertion on saved pseudo-test lists, layer only (CPU)
import glob, hashlib, json, os, shutil, sys, time, traceback, zlib, base64
from pathlib import Path
import pandas as pd
W = Path('/kaggle/working')
import subprocess
_whl = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-cp312-*.whl', recursive=True))      # the image has no RDKit
assert _whl, 'RDKit wheel not found'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[0]], check=True)
C3_FILES = json.loads(zlib.decompress(base64.b64decode('__BLOB__')))
C3_SHA256 = __SHA__
C3_DIR = W / 'class3'
for _name, _text in C3_FILES.items():
    (C3_DIR / _name).parent.mkdir(parents=True, exist_ok=True)
    assert hashlib.sha256(_text.encode()).hexdigest() == C3_SHA256[_name], _name
    (C3_DIR / _name).write_text(_text)
# the stage imports `frag_rescore` (Spectral Parallax fragment check): in the author's notebook the base pipeline writes it to ROOT
shutil.copy(sorted(glob.glob('/kaggle/input/**/frag_rescore.py', recursive=True))[0], C3_DIR / 'frag_rescore.py')
# debug only: show the first failures instead of counting them silently as time-outs
_st = (C3_DIR / 'stage.py').read_text()
_old = "            except Exception:  # timeout or a failed molecule: that molecule keeps its list\n                timed_out += 1\n"
assert _st.count(_old) == 1
(C3_DIR / 'stage.py').write_text(_st.replace(_old, "            except Exception:  # timeout or a failed molecule: that molecule keeps its list\n"
    "                if timed_out < 2:\n                    __import__('traceback').print_exc()\n                timed_out += 1\n"))
sys.path.insert(0, str(C3_DIR))
CLASS3_CFG = dict(gate=0.87, position=3, n_insert=3, seconds=2400, rerank=None)      # the author's settings
bundle = Path(sorted(glob.glob('/kaggle/input/**/casmi_spectrum_model_v1/config.json', recursive=True))[0]).parent
train = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))[0]
src = Path(sorted(glob.glob('/kaggle/input/**/k_lists.csv', recursive=True))[0]).parent
import stage as _c3
report = {}
for tag in ('k', 'h', 't'):
    t0 = time.time()
    root, comp = W / f'run_{tag}', W / f'comp_{tag}'
    root.mkdir(exist_ok=True); comp.mkdir(exist_ok=True)
    shutil.copy(src / f'{tag}_lists.csv', root / 'submission.csv')
    if not (comp / 'train.parquet').exists():
        os.symlink(train, comp / 'train.parquet')
    shutil.copy(src / f'{tag}_test.parquet', comp / 'test.parquet')
    lm = pd.read_csv(src / f'{tag}_libmax.csv', dtype={'molecule_id': str})
    lib_max = dict(zip(lm.molecule_id, lm.library_max.astype(float)))
    try:
        rep = _c3.run(root, comp, bundle, lib_max, CLASS3_CFG, ranker_dir=C3_DIR / 'ranker', cache=W / 'class3_cache')
        a = pd.read_csv(src / f'{tag}_lists.csv', dtype=str, keep_default_na=False)
        b = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
        assert a.molecule_id.tolist() == b.molecule_id.tolist() and b.smiles.str.split(';').map(len).between(1, 25).all()
        shutil.copy(root / 'submission.csv', W / f'{tag}_lists_c3ins.csv')
        report[tag] = dict(rows=len(a), changed=int((a.smiles != b.smiles).sum()), seconds=round(time.time() - t0),
                           stage={k: v for k, v in rep.items() if k not in ('cfg', 'variants') and not isinstance(v, (list, dict))})
    except Exception as e:
        traceback.print_exc()
        report[tag] = dict(error=repr(e)[:400], seconds=round(time.time() - t0))
    print('C3INS PSEUDO', tag, json.dumps(report[tag], default=str), flush=True)
    shutil.rmtree(root, ignore_errors=True); shutil.rmtree(comp, ignore_errors=True)
shutil.rmtree(W / 'class3_cache', ignore_errors=True)
json.dump(report, open(W / 'c3ins_pseudo_report.json', 'w'), default=str)
assert any('rows' in v for v in report.values()), report
'''


def main():
    nb = json.loads(NB.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    big = [s for s in code if s.startswith("# ── Class-3 analog insertion")]
    assert len(big) == 1
    blob = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", big[0]).group(1)
    sha = re.search(r"^C3_SHA256 = (\{.*\})$", big[0], re.M).group(1)
    cfg = [s for s in code if s.startswith("# ── X5")]
    assert len(cfg) == 1 and "CLASS3_CFG = dict(gate=0.87, position=3, n_insert=3, seconds=2400, rerank=None)" in cfg[0], "настройки автора изменились"
    cell = CELL.replace("__BLOB__", blob).replace("__SHA__", sha)
    compile(cell, "cell", "exec")
    ds = ROOT / "artifacts/kaggle/casmi_c3ins_pseudo"
    ds.mkdir(parents=True, exist_ok=True)
    for tag, (run, test) in SRC.items():
        shutil.copy(ROOT / run / "submission_pre_apex_extlib.csv", ds / f"{tag}_lists.csv")
        shutil.copy(ROOT / test, ds / f"{tag}_test.parquet")
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        ev.groupby(ev.molecule_id.astype(str), sort=False).library_max.first().rename_axis("molecule_id").reset_index().to_csv(ds / f"{tag}_libmax.csv", index=False)
    shutil.copy(ROOT / "artifacts/x1/fork_pseudo_t2/frag_rescore.py", ds / "frag_rescore.py")      # модуль базы (Spectral Parallax), как его пишет конвейер в ROOT
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-c3ins-pseudo", id="kratosyan/casmi-c3ins-pseudo", licenses=[dict(name="other")])))
    kd = ROOT / "artifacts/kaggle/c3ins_pseudo_kernel"
    kd.mkdir(parents=True, exist_ok=True)
    out = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True))],
               metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
    (kd / f"{SLUG}.ipynb").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    base = json.loads((ROOT / "artifacts/kaggle/fork_ml492_t495_kernel/kernel-metadata.json").read_text())
    (kd / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=False,
        enable_tpu=False, enable_internet=False, dataset_sources=["sanpier/casmi-spectrum-model-v1", "kratosyan/casmi-c3ins-pseudo", "metric/rdkit-2026-3-3-wheel"],
        kernel_sources=[], competition_sources=base["competition_sources"], model_sources=[], docker_image=base["docker_image"]), indent=1))
    print(ds, sorted(p.name for p in ds.iterdir()), "|", kd, (kd / f"{SLUG}.ipynb").stat().st_size)


if __name__ == "__main__":
    main()
