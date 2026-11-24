"""Виртуальные структуры ishankarnick/casmi26-vt0 в окнах масс псевдотестов: сколько ответов туда попадает (EXPERIMENTS §198).

  .venv/bin/python scripts/make_vt_windows.py     # датасет kratosyan/casmi-vt-windows (только id и массы, без ответов) + CPU-кернел kratosyan/casmi-vt-windows-run

Молекулы — промахи псевдотестов h / t (tasks.json из full_iso_build: ответа нет в списке, 157–1159 Да) и вся R1k вне MULTIPLEX; масса — нейтральная масса формулы лидера
списка (как её видит конвейер). Кернел отдаёт строки яруса в окне ±5 ppm: SMILES, число родителей, маску правил, признак «есть в PubChem». Ответы остаются локально.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import isomer_top_local as I  # noqa: E402

DS, KD = ROOT / "artifacts/kaggle/casmi_vt_windows", ROOT / "artifacts/kaggle/vt_windows_kernel"
CODE = r'''
import glob, json, gzip, os, numpy as np
vt = os.path.dirname(sorted(glob.glob('/kaggle/input/**/vt_tfmask.npy', recursive=True), key=len)[0])
mass, off, txt = (np.load(os.path.join(vt, f), mmap_mode='r') for f in ('vt_mass.npy', 'vt_off.npy', 'vt_smiles.npy'))
npar, pc = np.load(os.path.join(vt, 'vt_npar.npy'), mmap_mode='r'), np.load(os.path.join(vt, 'vt_pc.npy'), mmap_mode='r')
q = json.load(open(glob.glob('/kaggle/input/**/vt_queries.json', recursive=True)[0]))
print('строк яруса', len(mass), 'запросов', len(q), 'отсортирован', bool(mass[0] <= mass[-1]), flush=True)
out, n = {}, 0
for m, w in q.items():
    d = w * 5e-6
    lo, hi = int(np.searchsorted(mass, w - d, 'left')), int(np.searchsorted(mass, w + d, 'right'))
    out[m] = [[bytes(txt[off[i]:off[i + 1]]).decode('ascii', 'replace'), int(npar[i]), int(pc[i])] for i in range(lo, hi)]
    n += hi - lo
print('строк в окнах', n, flush=True)
with gzip.open('/kaggle/working/vt_windows.json.gz', 'wt') as f:
    json.dump(out, f)
'''


def main():
    tasks = json.load(open("/mnt/raid/ashot/gen/full_iso/tasks.json"))
    q = {t["m"]: float(I.formula_mass(t["formula"])) for t in tasks if I.formula_mass(t["formula"])}
    DS.mkdir(parents=True, exist_ok=True)
    KD.mkdir(parents=True, exist_ok=True)
    json.dump(q, open(DS / "vt_queries.json", "w"))
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-vt-windows", id="kratosyan/casmi-vt-windows", licenses=[dict(name="other")])))
    (KD / "run.py").write_text(CODE)
    base = json.loads((ROOT / "artifacts/kaggle/fork_ml492_k505_kernel/kernel-metadata.json").read_text())
    (KD / "kernel-metadata.json").write_text(json.dumps(dict(id="kratosyan/casmi-vt-windows-run", title="casmi-vt-windows-run", code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=["kratosyan/casmi-vt-windows", "ishankarnick/casmi26-vt0"], kernel_sources=[],
        competition_sources=[], model_sources=[], docker_image=base["docker_image"]), indent=1))
    print("запросов", len(q))


if __name__ == "__main__":
    main()
