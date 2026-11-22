"""Проверка MS-GPT (веса с Hugging Face, EXPERIMENTS §165) на промахах R1h: набор входов и кернел Kaggle.

  CASMI_R1H_RUN=artifacts/pseudo_h/run2 .venv/bin/python scripts/make_msgpt_r1h.py
      → датасет kratosyan/casmi-msgpt-r1h (artifacts/kaggle/casmi_msgpt_r1h) и кернел kratosyan/casmi26-msgpt-r1h

Набор: молекулы R1h со спектром [M+H]+, не якоря; «промахи» — ответа нет в списке базы до ExtLib (`pre_apex_extlib`), и контроль —
30 молекул, где ответ стоит первым (умеет ли модель воспроизвести то, что база и так находит). На вход модели идёт формула ЛИДЕРА
списка (в бою верная формула неизвестна), один спектр на молекулу (с наибольшим числом пиков). SMILES и InChIKey в файле входа —
тоже лидера, а не ответа: в генерацию ответ не попадает ни в каком виде; попадания считаются локально по ключу метрики.
Разметка пиков подформулами (вход энкодера MIST, поле `peak_formula`) — своя: для каждого из 60 самых интенсивных пиков
подформула данной формулы с массой [фрагмент + H]+ в пределах 20 ppm (не меньше 2 мДа), ближайшая по массе.
Кернел (GPU, интернет: git clone github.com/VIKI623/MS-GPT и pip) — чужой код запускается только на Kaggle: кэш апостериора
(`build_posterior_cache.py --mist_variant frigid_legacy`, энкодер и адаптер NPLIB1) → `query_mlm.py` (100 сэмплов на спектр,
два зерна) → `rank_candidates.py`; выход — ranked_seed*.jsonl. Оценка: scripts/msgpt_r1h_eval.py.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402

MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.972071}
PROTON = 1.007276466
SLUG = "casmi26-msgpt-r1h"

CELL = r'''# kratosyan (EXPERIMENTS §165): MS-GPT (public weights mirrored on Hugging Face) on R1h misses, leader's formula as input
import glob, json, os, shutil, subprocess, sys, time
W, T = '/kaggle/working', '/kaggle/temp'
os.makedirs(T, exist_ok=True)
rep = {}


def sh(*a, env=None, check=True, tail=1500):
    t0 = time.time()
    r = subprocess.run(list(a), capture_output=True, text=True, env=env)
    print('$', ' '.join(a)[:200], '->', r.returncode, f'{time.time() - t0:.0f}s', flush=True)
    if r.returncode or tail:
        print((r.stdout + r.stderr)[-tail:], flush=True)
    if check and r.returncode:
        raise RuntimeError(a[0] + ' failed')
    return r


def one(pattern):
    hits = sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True), key=len)
    assert hits, pattern
    return hits[0]


sh('git', 'clone', 'https://github.com/VIKI623/MS-GPT.git', T + '/msgpt', tail=300)
rep['head'] = subprocess.run(['git', '-C', T + '/msgpt', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
sh(sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'peft==0.19.1', 'safe-mol==0.1.14', 'datamol', 'omegaconf', tail=600)
R = T + '/msgpt'
mlm, mist = one('ms_gpt_mlm.pt'), one('mist_nplib1.pt')
adapter = os.path.dirname([p for p in glob.glob('/kaggle/input/**/adapter_model.safetensors', recursive=True) if 'NPLIB1' in p][0])
safe_dir = os.path.dirname([p for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True) if 'SAFE' in p][0])
data = os.path.dirname(one('msgpt_r1h_test.parquet'))
os.makedirs(T + '/data/test', exist_ok=True)
shutil.copy(data + '/msgpt_r1h_test.parquet', T + '/data/test/part0.parquet')
cal = json.load(open(R + '/density_calibration/frigid_legacy/canonical_band.json'))['benchmarks']['nplib1']
rep.update(mlm=mlm, mist=mist, adapter=adapter, safe=safe_dir, thr=[cal['threshold_low'], cal['threshold_high']])
print(json.dumps(rep), flush=True)
env = {**os.environ, 'PYTHONPATH': R + '/src', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
       'MS_GPT_SAFE_GPT_CKPT': safe_dir, 'MS_GPT_MIST_NPLIB1_CKPT': mist}
C = T + '/cache'
os.chdir(R)
sh(sys.executable, 'scripts/build_posterior_cache.py', '--benchmark', 'nplib1', '--split', 'test', '--spectrum_parquet', T + '/data/test', '--cache_dir', C,
   '--mist_variant', 'frigid_legacy', '--mist_checkpoint', mist, '--max_peaks', '40', '--batch_size', '16', env=env)
sh(sys.executable, 'scripts/merge_posterior_cache.py', '--cache_dir', C, '--benchmark', 'nplib1', '--split', 'test', '--n_shards', '1', '--cleanup', env=env, check=False)
print(sorted(os.listdir(C + '/nplib1')), flush=True)
for f in glob.glob(C + '/nplib1/*_shard00*'):       # one shard: the merged names are the shard names without the suffix
    g = f.replace('_shard00', '')
    if not os.path.exists(g):
        shutil.copy(f, g)
# Two variants: Base (no adapter) at the repository's band for the legacy encoder, and the mirrored LoRA adapter at the band it was
# trained with. The mirror's adapter_config.json says task_type "CUSTOM", which peft rejects; the authors create it with
# task_type=None, so a copy of the adapter folder gets null there (weights untouched).
ad2 = T + '/adapter_nplib1'
shutil.copytree(adapter, ad2, dirs_exist_ok=True)
_cfg = json.load(open(ad2 + '/adapter_config.json')); _cfg['task_type'] = None
json.dump(_cfg, open(ad2 + '/adapter_config.json', 'w'), indent=1)
_tr = json.load(open(adapter + '/training_config.json'))
variants = [('base', None, cal['threshold_low'], cal['threshold_high']), ('adapter', ad2, _tr['threshold_low'], _tr['threshold_high'])]
rep['variants'] = [(v[0], v[2], v[3]) for v in variants]
for name, adir, tlo, thi in variants:
    for seed in (42, 7):
        tag = f'{name}_seed{seed}'
        out = f'{W}/post_{tag}.jsonl'
        r = sh(sys.executable, 'scripts/query_mlm.py', '--cache_dir', C, '--benchmark', 'nplib1', '--split', 'test', '--mlm_checkpoint', mlm,
               '--mlm_config', R + '/configs/mlm_pretraining.yaml', '--tokenizer_path', safe_dir, *(['--adapter_checkpoint', adir] if adir else []),
               '--threshold_low', str(tlo), '--threshold_high', str(thi), '--batch_size', '4', '--seed', str(seed), '--output', out, env=env, check=False)
        if r.returncode:
            rep[tag] = dict(query_rc=r.returncode)
            continue
        r = sh(sys.executable, 'scripts/rank_candidates.py', '--candidates_jsonl', out, '--cache_dir', C, '--benchmark', 'nplib1', '--split', 'test',
               '--threshold_low', str(tlo), '--threshold_high', str(thi), '--top_k', '25', '--num_workers', '4',
               '--output_jsonl', f'{W}/ranked_{tag}.jsonl', env=env, check=False)
        rep[tag] = dict(post=os.path.getsize(out), ranked=os.path.exists(f'{W}/ranked_{tag}.jsonl'), rank_rc=r.returncode)
shutil.copy(C + '/nplib1/meta_real_test.parquet', W + '/meta_real_test.parquet')
json.dump(rep, open(W + '/msgpt_r1h_report.json', 'w'), indent=1)
print('MSGPT R1H DONE', json.dumps(rep), flush=True)
'''


def counts(formula):
    c = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return c


def annotate(mz, inten, formula, top=60):
    """[(подформула, интенсивность)]: пики с подформулой данной формулы, масса [фрагмент + H]+ в пределах 20 ppm."""
    f = counts(formula)
    if not set(f) <= set(MASS):
        return []
    grid = [(c, n, o, s, c * MASS["C"] + n * MASS["N"] + o * MASS["O"] + s * MASS["S"])
            for c in range(f.get("C", 0) + 1) for n in range(f.get("N", 0) + 1) for o in range(f.get("O", 0) + 1) for s in range(f.get("S", 0) + 1)]
    base = np.array([g[4] for g in grid])
    out = []
    for i in np.argsort(-np.asarray(inten))[:top]:
        target = float(mz[i]) - PROTON
        h = np.rint((target - base) / MASS["H"]).astype(int)
        err = np.abs(base + h * MASS["H"] - target)
        ok = (h >= 0) & (h <= f.get("H", 0)) & (err <= max(20e-6 * float(mz[i]), 0.002)) & (base > 0)
        if not ok.any():
            continue
        j = int(np.flatnonzero(ok)[np.argmin(err[ok])])
        c, n, o, s, _ = grid[j]
        form = "".join(f"{el}{k if k > 1 else ''}" for el, k in (("C", c), ("H", int(h[j])), ("N", n), ("O", o), ("S", s)) if k)
        out.append((form, float(inten[i])))
    return out


def main():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    run, af = P.SETS["h"]
    run = ROOT / run
    ans = P.answers(af)
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv").set_index("molecule_id")
    sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
    rk = P.ranks(sub, ans, kc)
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    te = te[te.adduct == "[M+H]+"].assign(_m=te.molecule_id.astype(str))
    lead = dict(zip(sub.molecule_id.astype(str), sub.smiles.str.split(";").str[0]))
    form = lambda s: CalcMolFormula(Chem.MolFromSmiles(s))  # noqa: E731
    ok = [m for m in rk if m in set(te._m) and str(a.cls.get(m)) != "1"]
    miss = [m for m in ok if rk[m] == 0]
    ctrl = sorted(m for m in ok if rk[m] == 1)
    ctrl = list(np.random.default_rng(0).choice(ctrl, min(30, len(ctrl)), replace=False))
    recs, rows = [], []
    for kind, ms in (("промах", miss), ("контроль", ctrl)):
        for m in ms:
            g = te[te._m == m]
            r = g.iloc[int(np.argmax(g.ms2_mzs.map(len).values))]
            fl = form(lead[m])
            pf = annotate(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float), fl)
            rows.append(dict(molecule_id=m, kind=kind, answer_key=ans[m], answer_smiles=a.smiles[m], lead_formula=fl, formula_ok=fl == form(a.smiles[m]),
                             n_peaks=len(r.ms2_mzs), n_annotated=len(pf), mass=float(a.mass[m])))
            if len(pf) < 2 or "+" in fl or "-" in fl:
                continue
            ce = r.collision_energy_ev
            recs.append(dict(identifier=m, formula=fl, smiles=lead[m], inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(lead[m])), precursor_mz=float(r.precursor_mz),
                             adduct="[M+H]+", collision_energy=float(ce[0]) if ce is not None and len(ce) else 40.0,
                             peak_formula=dict(formula=[p[0] for p in pf], inten=[p[1] for p in pf])))
    t = pd.DataFrame(rows)
    ds = ROOT / "artifacts/kaggle/casmi_msgpt_r1h"
    ds.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(recs), ds / "msgpt_r1h_test.parquet")
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-msgpt-r1h", id="kratosyan/casmi-msgpt-r1h", licenses=[dict(name="other")])))
    out = ROOT / "artifacts/pseudo_h/msgpt_r1h_set.csv"
    t.to_csv(out, index=False)
    kd = ROOT / "artifacts/kaggle/msgpt_r1h_kernel"
    kd.mkdir(parents=True, exist_ok=True)
    compile(CELL, "cell", "exec")
    nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL.splitlines(keepends=True))],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
    (kd / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    (kd / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
        enable_tpu=False, enable_internet=True, dataset_sources=["kratosyan/casmi-msgpt-assets", "kratosyan/casmi-msgpt-r1h"], kernel_sources=[],
        competition_sources=[], model_sources=[]), indent=1))
    g = t.groupby("kind")
    print(pd.DataFrame({"молекул": g.size(), "формула лидера верна": g.formula_ok.sum(), "пиков (медиана)": g.n_peaks.median(),
                        "размечено подформулой (медиана)": g.n_annotated.median(), "доля размеченных": (g.n_annotated.sum() / g.n_peaks.sum().clip(lower=1)).round(2)}))
    print(f"строк входа {len(recs)} → {ds / 'msgpt_r1h_test.parquet'}; таблица набора {out}; кернел {kd}")


if __name__ == "__main__":
    main()
