"""MS-GPT с официальным энкодером MIST (EXPERIMENTS §218): тот же набор промахов R1h, что в §173, но энкодер — MIST 2M-aug для NPLIB1
(`mist_canopus_aug.ckpt` с Zenodo 10.5281/zenodo.23303289, sha256 из coleygroup/MIST src/mist/artifacts.json; README FRIGID: «MIST 2M-aug on
NPLIB1» — им MS-GPT заменил энкодеры FRIGID в выпуске ec032f87). Адаптер под этот энкодер только на SJTU Cloud — считаем MS-GPT-Base
(по табл. авторов NPLIB1 15.87 / 23.93 % top-1 / top-10 против 17.09 / 27.59 с адаптером).

  .venv/bin/python scripts/make_msgpt_official.py      # → artifacts/kaggle/msgpt_official_kernel (kratosyan/casmi26-msgpt-official)

Вход — датасет kratosyan/casmi-msgpt-r1h (собран make_msgpt_r1h.py: формула ЛИДЕРА, ответ в генерацию не попадает), модель MLM —
kratosyan/casmi-msgpt-assets. Чекпойнт MIST качает кернел (интернет), локально ничего не скачивается; чужой код — только на Kaggle.
Оценка — scripts/msgpt_r1h_eval.py по ranked_base_seed*.jsonl.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUG = "casmi26-msgpt-official"
COMMIT = "da4e73fc"
URL = "https://zenodo.org/records/23303289/files/mist_canopus_aug.ckpt"
SHA = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"

CELL = r'''# kratosyan (EXPERIMENTS §218): MS-GPT-Base with the official MIST 2M-aug NPLIB1 encoder on R1h misses, leader's formula as input
import glob, hashlib, json, os, shutil, subprocess, sys, time, urllib.request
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


mist = T + '/mist_canopus_aug.ckpt'
for k in range(5):
    try:
        t0 = time.time(); urllib.request.urlretrieve(__URL__, mist); break
    except Exception as e:
        print('download retry', k, repr(e)[:200], flush=True); time.sleep(60)
h = hashlib.sha256(open(mist, 'rb').read()).hexdigest()
rep['mist_sha256'] = h; rep['mist_bytes'] = os.path.getsize(mist)
print('MIST', rep, f'{time.time() - t0:.0f}s', flush=True)
assert h == __SHA__, 'sha256 mismatch'
sh('git', 'clone', 'https://github.com/VIKI623/MS-GPT.git', T + '/msgpt', tail=300)
sh('git', '-C', T + '/msgpt', 'checkout', '-q', __COMMIT__)
rep['head'] = subprocess.run(['git', '-C', T + '/msgpt', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
sh(sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'safe-mol==0.1.14', 'datamol', 'omegaconf', tail=600)
R = T + '/msgpt'
mlm = one('ms_gpt_mlm.pt')
safe_dir = os.path.dirname([p for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True) if 'SAFE' in p][0])
data = os.path.dirname(one('msgpt_r1h_test.parquet'))
os.makedirs(T + '/data/test', exist_ok=True)
shutil.copy(data + '/msgpt_r1h_test.parquet', T + '/data/test/part0.parquet')
cal = json.load(open(R + '/density_calibration/mist_official/canonical_band.json'))['benchmarks']['nplib1']
rep.update(mlm=mlm, safe=safe_dir, thr=[cal['threshold_low'], cal['threshold_high']])
print(json.dumps(rep), flush=True)
env = {**os.environ, 'PYTHONPATH': R + '/src', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
       'MS_GPT_SAFE_GPT_CKPT': safe_dir, 'MS_GPT_MIST_OFFICIAL_NPLIB1_CKPT': mist}
C = T + '/cache'
os.chdir(R)
sh(sys.executable, 'scripts/build_posterior_cache.py', '--benchmark', 'nplib1', '--split', 'test', '--spectrum_parquet', T + '/data/test', '--cache_dir', C,
   '--mist_variant', 'mist_official', '--mist_checkpoint', mist, '--batch_size', '16', env=env)
sh(sys.executable, 'scripts/merge_posterior_cache.py', '--cache_dir', C, '--benchmark', 'nplib1', '--split', 'test', '--n_shards', '1', '--cleanup', env=env, check=False)
print(sorted(os.listdir(C + '/nplib1')), flush=True)
for f in glob.glob(C + '/nplib1/*_shard00*'):       # one shard: the merged names are the shard names without the suffix
    g = f.replace('_shard00', '')
    if not os.path.exists(g):
        shutil.copy(f, g)
tlo, thi = cal['threshold_low'], cal['threshold_high']
for seed in (42, 7):
    tag = f'base_seed{seed}'
    out = f'{W}/post_{tag}.jsonl'
    r = sh(sys.executable, 'scripts/query_mlm.py', '--cache_dir', C, '--benchmark', 'nplib1', '--split', 'test', '--mlm_checkpoint', mlm,
           '--mlm_config', R + '/configs/mlm_pretraining.yaml', '--tokenizer_path', safe_dir,
           '--threshold_low', str(tlo), '--threshold_high', str(thi), '--batch_size', '4', '--seed', str(seed), '--output', out, env=env, check=False)
    if r.returncode:
        rep[tag] = dict(query_rc=r.returncode)
        continue
    r = sh(sys.executable, 'scripts/rank_candidates.py', '--candidates_jsonl', out, '--cache_dir', C, '--benchmark', 'nplib1', '--split', 'test',
           '--threshold_low', str(tlo), '--threshold_high', str(thi), '--top_k', '25', '--num_workers', '4',
           '--output_jsonl', f'{W}/ranked_{tag}.jsonl', env=env, check=False)
    rep[tag] = dict(post=os.path.getsize(out), ranked=os.path.exists(f'{W}/ranked_{tag}.jsonl'), rank_rc=r.returncode)
shutil.copy(C + '/nplib1/meta_real_test.parquet', W + '/meta_real_test.parquet')
json.dump(rep, open(W + '/msgpt_official_report.json', 'w'), indent=1)
print('MSGPT OFFICIAL DONE', json.dumps(rep), flush=True)
'''.replace("__URL__", repr(URL)).replace("__SHA__", repr(SHA)).replace("__COMMIT__", repr(COMMIT))

compile(CELL, "cell", "exec")
kd = ROOT / "artifacts/kaggle/msgpt_official_kernel"
kd.mkdir(parents=True, exist_ok=True)
nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL.splitlines(keepends=True))],
          metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
(kd / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
(kd / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
    enable_tpu=False, enable_internet=True, dataset_sources=["kratosyan/casmi-msgpt-assets", "kratosyan/casmi-msgpt-r1h"], kernel_sources=[],
    competition_sources=[], model_sources=[]), indent=1))
print(kd)
