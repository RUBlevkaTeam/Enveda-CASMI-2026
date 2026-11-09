"""Corpus of our generator in K parallel Kaggle CPU kernels (EXPERIMENTS §79): the columns MS-GPT's PreprocessedMLMDataset reads.

  python scripts/make_gen_corpus.py --parts 4      # kernels casmi26-gen-corpus-p0..p3

Each part takes every K-th row of one SAFE dataset file (its smiles column, Apache-2.0) and of the natural products (COCONUT pool
and LOTUS / NPAtlas): stereo removed, Morgan r2 4096 on bits, formula with H and its 14-element vector (formula_str_to_vec of
MS-GPT, Apache-2.0). InChIKey only for molecules whose formula is one of the excluded structures': those are checked against
the keys of our labelled sets (casmi-gen-exclude) and left out. The authors' prepare_mlm_corpus.py computed InChI for every
molecule and took over 11.7 h on 4 cores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELL = r'''import glob, json, os, re, subprocess, sys, time
from multiprocessing import Pool
PART, PARTS = {part}, {parts}
W, T = '/kaggle/working', '/kaggle/temp'
os.makedirs(W + '/corpus/train', exist_ok=True)
t0 = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit', 'huggingface_hub'], check=True)
import numpy as np, pandas as pd, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
ELEMENTS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "As"]
def formula_vec(f):
    c = {{e: int(n) if n else 1 for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f) if e}}
    return [c.get(e, 0) for e in ELEMENTS]
EX_KEYS = set(open(glob.glob('/kaggle/input/**/exclude_inchikeys.txt', recursive=True)[0]).read().split())
EX_FORM = set(open(glob.glob('/kaggle/input/**/exclude_formulas.txt', recursive=True)[0]).read().split())
def prep(s):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(s)
        if m is None or len(Chem.GetMolFrags(m)) != 1:
            return None
        Chem.RemoveStereochemistry(m)
        can = Chem.MolToSmiles(m)
        m = Chem.MolFromSmiles(can)
        if m is None:
            return None
        f = CalcMolFormula(Chem.AddHs(m))
        if f in EX_FORM and Chem.MolToInchiKey(m)[:14] in EX_KEYS:
            return 'EXCL'
        fp = AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=4096)
        return (can, f, formula_vec(f), list(fp.GetOnBits()))
    except Exception:
        return None
p = hf_hub_download('datamol-io/safe-gpt', 'data/train/train-00000.parquet', repo_type='dataset', local_dir=T + '/hf')
sm = pd.read_parquet(p, columns=['smiles']).smiles.tolist()[PART::PARTS]
os.remove(p)
def np_smiles(name):
    hits = glob.glob('/kaggle/input/**/' + name, recursive=True)
    return pq.read_table(hits[0], columns=['smiles']).column(0).to_pylist() if hits else []
nps = sorted({{s for s in np_smiles('pool_meta.parquet') + np_smiles('natural_products.parquet') if isinstance(s, str) and s}})[PART::PARTS]
todo = [(s, 'np') for s in nps] + [(s, 'safe') for s in sm]
print('part', PART, 'np', len(nps), 'safe', len(sm), round(time.time() - t0), flush=True)
st = dict(np=0, safe=0, excluded=0, failed=0)
rows, shard = [], 0
def flush():
    global rows, shard
    if rows:
        pd.DataFrame(rows, columns=['smiles', 'formula', 'formula_vec', 'fp_indices']).to_parquet(f'{{W}}/corpus/train/shard_p{{PART}}_{{shard:03d}}.parquet', index=False)
        shard += 1
        rows = []
with Pool(os.cpu_count()) as pool:
    for (s, src), r in zip(todo, pool.imap(prep, [s for s, _ in todo], chunksize=2000)):
        if r is None:
            st['failed'] += 1
        elif r == 'EXCL':
            st['excluded'] += 1
        else:
            rows.append(r)
            st[src] += 1
            if len(rows) >= 500000:
                flush()
                print(st, round(time.time() - t0), flush=True)
flush()
info = dict(part=PART, parts=PARTS, shards=shard, seconds=round(time.time() - t0), **st)
json.dump(info, open(W + f'/corpus_p{{PART}}.json', 'w'))
print('CORPUS PART DONE', json.dumps(info), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, default=4)
    a = ap.parse_args()
    for k in range(a.parts):
        slug = f"casmi26-gen-corpus-p{k}"
        src = CELL.format(part=k, parts=a.parts)
        compile(src, slug, "exec")
        d = ROOT / "artifacts" / "kaggle" / f"gen_corpus_p{k}_kernel"
        d.mkdir(exist_ok=True)
        nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))],
                  metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=5)
        (d / f"{slug}.ipynb").write_text(json.dumps(nb))
        (d / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=False,
            enable_tpu=False, enable_internet=True, competition_sources=[], kernel_sources=[], model_sources=[],
            dataset_sources=["kratosyan/casmi-gen-exclude", "ahmedberatozer/casmi26-v2-pool", "dmitriigluzdov/casmi26-natural-product-knowledge-table"]), indent=1))
        print(d)


if __name__ == "__main__":
    main()
