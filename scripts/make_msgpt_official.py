"""MS-GPT с официальным энкодером MIST (EXPERIMENTS §218): тот же набор промахов R1h, что в §173, но энкодер — MIST 2M-aug для NPLIB1
(README FRIGID: «MIST 2M-aug on NPLIB1» — им MS-GPT заменил энкодеры FRIGID в выпуске ec032f87). Энкодер `mist_official/mist_nplib1.pt`
и адаптер LoRA `posterior_aligned_adapters/ms_gpt_mlm/mist_official/nplib1` кернел берёт из открытой ссылки авторов на SJTU Cloud (README
MS-GPT; анонимный доступ, размеры сверяются со списком), запасной путь энкодера — `mist_canopus_aug.ckpt` с Zenodo (sha256 из coleygroup/MIST).
Варианты: MS-GPT-Base и MS-GPT с адаптером (табл. авторов NPLIB1 15.87 / 23.93 % и 17.09 / 27.59 % top-1 / top-10), по два зерна.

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
SIZES = {"adapter_config.json": 1245, "adapter_model.safetensors": 2811920, "inference_config.json": 771, "training_config.json": 1170,
         "mist": 289228396}   # SJTU share listing 06.12
SHA = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"

CELL = r'''# kratosyan (EXPERIMENTS §218): MS-GPT (Base + posterior adapter) with the official MIST NPLIB1 encoder on R1h misses, leader's formula as input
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


SJ_SHARE, SJ = 'b1789d4d6ef298565f7f4e8c07603eb9', 'https://pan.sjtu.edu.cn'
SJ_DIR = 'ms-gpt-assets/checkpoints/'


def sjtu(rel, dst, size):
    """Authors' public SJTU Cloud share (anonymous link from the MS-GPT README); size checked against the share listing."""
    import urllib.parse
    for k in range(5):
        try:
            d = json.load(urllib.request.urlopen(f'{SJ}/user/v1/share/verify-extraction-code/{SJ_SHARE}', timeout=60))
            u = f"{SJ}/api/v1/file/{d['libraryId']}/{d['spaceId']}/{urllib.parse.quote(SJ_DIR + rel)}?access_token={d['accessToken']}"
            urllib.request.urlretrieve(u, dst)
            if size is None or os.path.getsize(dst) == size:
                return True
            print('size mismatch', rel, os.path.getsize(dst), size, flush=True)
        except Exception as e:
            print('sjtu retry', k, rel, repr(e)[:200], flush=True)
        time.sleep(30)
    return False


t0 = time.time()
mist = T + '/mist_nplib1.pt'
SIZES = __SIZES__
rep['mist_src'] = 'sjtu' if sjtu('mist/mist_official/mist_nplib1.pt', mist, SIZES['mist']) else None
if not rep['mist_src']:                               # fallback: the same encoder family from Zenodo (MIST 2M-aug, sha256 pinned)
    urllib.request.urlretrieve(__URL__, mist)
    assert hashlib.sha256(open(mist, 'rb').read()).hexdigest() == __SHA__, 'sha256 mismatch'
    rep['mist_src'] = 'zenodo'
rep['mist_sha256'] = hashlib.sha256(open(mist, 'rb').read()).hexdigest(); rep['mist_bytes'] = os.path.getsize(mist)
AD = T + '/adapter_nplib1'
os.makedirs(AD, exist_ok=True)
rep['adapter'] = all(sjtu('posterior_aligned_adapters/ms_gpt_mlm/mist_official/nplib1/' + f, AD + '/' + f, SIZES.get(f))
                     for f in ('adapter_config.json', 'adapter_model.safetensors', 'inference_config.json', 'training_config.json'))
print('ASSETS', rep, f'{time.time() - t0:.0f}s', flush=True)
sh('git', 'clone', 'https://github.com/VIKI623/MS-GPT.git', T + '/msgpt', tail=300)
sh('git', '-C', T + '/msgpt', 'checkout', '-q', __COMMIT__)
rep['head'] = subprocess.run(['git', '-C', T + '/msgpt', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
sh(sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao', check=False)   # §173: peft import broke on the image's torchao
sh(sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'peft==0.19.1', 'safe-mol==0.1.14', 'datamol', 'omegaconf', tail=600)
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
variants = [('base', None, cal['threshold_low'], cal['threshold_high'])]
if rep['adapter']:
    _tr = json.load(open(AD + '/training_config.json'))
    variants.append(('adapter', AD, _tr['threshold_low'], _tr['threshold_high']))
rep['variants'] = [(v[0], v[2], v[3]) for v in variants]
for (name, adir, tlo, thi), seed in [(v, s_) for v in variants for s_ in (42, 7)]:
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
json.dump(rep, open(W + '/msgpt_official_report.json', 'w'), indent=1)
print('MSGPT OFFICIAL DONE', json.dumps(rep), flush=True)
'''.replace("__SIZES__", repr(SIZES)).replace("__URL__", repr(URL)).replace("__SHA__", repr(SHA)).replace("__COMMIT__", repr(COMMIT))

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
