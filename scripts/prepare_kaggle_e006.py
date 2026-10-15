"""Форк публичного E006 (canqiang/casmi26-e006-window-40-ice-fallback-true, LB 0.440 = наш ours0) + наши варианты,
каждый включается своим флагом (без флагов — копия E006):

--join-n N (j1, LB 0.398 при N 50 — отвергнут): PubChem join, см. ниже.
--pairtail: третий ранкер Engine 2 — LambdaRank на megayak sim_rank_rows_fppair.npz (imranarif536 «V44 PairTail»,
   код из shafiquatali/casmi26-pub-dreams), ранги смешиваются 0.85 / 0.15, топ-1 Engine 2 закреплён. Данные уже в E006.
--ours-gap-beta B: наш A4P (пайплайн notebooks/casmi26_submission.ipynb в отдельном процессе, как в
   prepare_kaggle_fusion.py) третьим голосом слияния по ключу метрики (вес B) — только у молекул без GLACIER и без
   конечных скоров ICEBERG, где у E006 нет различения изомеров (v7c там же ставит MetFrag-lite).

PubChem join (huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421, Apache-2.0, модуль pc_join.py): лучшие
N кандидатов PubChem-канала (структуры вне пула) входят в набор кандидатов движка v1 и получают все его признаки и место
от его ранкера, а не только фиксированные слоты 2/4/6/8/10 или 4/8/12/16/20. На базе v4n 0.409 → 0.420.

Публичные ноутбуки в репозиторий не кладутся: скрипт берёт скачанные копии (`kaggle kernels pull … -m`) и меняет в E006:
1. ячейку PubChem-канала — глубина списка CASMI_PC_K (K = 25 в probe_core2 → из окружения); первые 25 (всё, что видит
   остальной E006: слоты, правило продвижения, вход ICEBERG/GLACIER, хвост) не меняются, глубокий список — PC_DEEP;
2. ячейку движка v1 — pc_join.install(E, V, 'first');
3. ячейку базовых списков — инъекция первых N из PC_DEEP перед V.run, если lib_max < PC_JOIN_MAX_LIB (на коммите —
   без ворот, чтобы код прошёл на всех 12 молекулах); в BASE у вставленных строк — исходный SMILES PubChem.
   Вставленные строки идут с pid −1, как продукты генератора: популярность пула их не двигает, группа формулы '|gen'
   (так же в оригинальном join).
Слияние PubChem по слотам дальше видит те же 25 структур и пропускает уже попавшие в список (merge сравнивает ключи).

  python scripts/prepare_kaggle_e006.py --user kratosyan --src <E006 .ipynb> --src-meta <его kernel-metadata.json> \
      --join-src <ноутбук huseyinemreaksoy .ipynb> --join-n 50 --join-max-lib 0.7
  python scripts/prepare_kaggle_e006.py ... --pairtail --slug casmi26-e006-pairtail --out e006_pairtail_kernel
  python scripts/prepare_kaggle_e006.py ... --ours-gap-beta 1.0 --slug casmi26-e006-oursgap --out e006_oursgap_kernel
  kaggle kernels push -p artifacts/kaggle/<out> --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

from casmi import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_kaggle_fusion import OURS_CELL, ours_runner_source  # noqa: E402

GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

PC_RUN_OLD = "PC = {}\ntry:\n    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py'"
PC_WRITE_OLD = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n"
PC_WRITE_NEW = '''PC_JOIN_N, PC_JOIN_MAX_LIB = {n}, {max_lib}   # JOIN (kratosyan): PubChem join huseyinemreaksoy
assert CORE.count('\\nK = 25\\n') == 1, 'probe_core2: K = 25 не найден'
CORE = CORE.replace('\\nK = 25\\n', "\\nK = int(os.environ.get('CASMI_PC_K', 25))\\n")   # JOIN: глубина списка
os.environ['CASMI_PC_K'] = str(max(25, PC_JOIN_N))
''' + PC_WRITE_OLD
PC_LOADED_OLD = "print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')\n"
PC_LOADED_NEW = '''PC_DEEP = {}                                 # JOIN: глубокий список — для инъекции; остальной E006 видит первые 25
for _m, _p in PC.items():
    PC_DEEP[_m] = dict(pc=list(_p['pc']), pc_fz=list(_p['pc_fz']), pc_keys=list(_p['pc_keys']),
                       best_pool_fz=_p.get('best_pool_fz'))
    for _k in ('pc', 'pc_fz', 'pc_keys'):
        _p[_k] = _p[_k][:25]
print('JOIN: deep PubChem lists', len(PC_DEEP), 'max depth', max([len(v['pc']) for v in PC_DEEP.values()] or [0]))
''' + PC_LOADED_OLD

ENGINE_OLD = "print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')\n"
ENGINE_ADD = '''PC_JOIN_SRC = {src!r}   # JOIN: pc_join.py из huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Apache-2.0)
open('/kaggle/working/pc_join.py', 'w').write(PC_JOIN_SRC)
if '/kaggle/working' not in sys.path:
    sys.path.append('/kaggle/working')
import pc_join
from casmi import frag as fragmod
pc_join.install(E, V, 'first')
print('JOIN: installed, N', PC_JOIN_N, 'max lib', PC_JOIN_MAX_LIB, flush=True)
'''

LOOP_INIT_OLD = "BASE, n_err = {}, 0\n"
LOOP_INIT_NEW = "BASE, n_err = {}, 0\nn_join, n_join_mol, n_join_err = 0, 0, 0   # JOIN\n"
RUN_OLD = '''        try:
            C, X, F, names, info = V.run(spectra, target)
            lib_max = float(info.get('lib_max', 0.0))
'''
RUN_NEW = '''        try:
            recs, _out = [], {}                      # JOIN: инъекция PubChem-кандидатов (pc_join), без неё — как в E006
            try:
                _p = PC_DEEP.get(mid) or PC_DEEP.get(str(mid))
                _gate = PC_JOIN_MAX_LIB if IS_RERUN else None     # коммит: join на каждой молекуле — баг должен уронить коммит
                if _p and PC_JOIN_N > 0 and (_gate is None or pc_join.library_max(E, spectra, target) < _gate):
                    _ix = pc_join.select_injection(_p, PC_JOIN_N)
                    recs = pc_join.build_records([_p['pc'][i] for i in _ix], [_p['pc_keys'][i] for i in _ix], chem, fragmod,
                                                 P.bits, fz=[_p['pc_fz'][i] for i in _ix])
                    recs = [r for r in recs if abs(r['mass'] - target) <= target * 30e-6]
            except Exception as e:
                if not IS_RERUN:
                    raise
                print('PC JOIN FAILED -> no injection', mid, repr(e)); recs = []; n_join_err += 1
            pc_join.set_injection(E, recs)
            try:
                C, X, F, names, info = V.run(spectra, target)
            except Exception as e:
                if not recs or not IS_RERUN:
                    raise
                print('JOINED RUN FAILED -> run without injection', mid, repr(e)); n_join_err += 1
                pc_join.set_injection(E, []); C, X, F, names, info = V.run(spectra, target)
            _ji = pc_join.injected_info(E)
            n_join += len(_ji); n_join_mol += int(len(_ji) > 0)
            _out = {len(C.pid) - len(_ji) + t: d['pc_smiles'] for t, d in enumerate(_ji)}   # исходный SMILES PubChem
            pc_join.set_injection(E, [])
            if (gi + 1) % 50 == 0:                   # кэши строк pid < 0 по SMILES (~33 МБ на молекулу при N 50)
                for _fm, _c in (('fragnet', '_GEN'), ('frag2', '_GF'), ('frag2', '_GC')):
                    if _fm in V.mods and hasattr(V.mods[_fm], _c):
                        getattr(V.mods[_fm], _c).clear()
            lib_max = float(info.get('lib_max', 0.0))
'''
APPEND_OLD = "seen.add(k); smis.append(C.smiles[i]); keys.append(k)"
APPEND_NEW = "seen.add(k); smis.append(_out.get(int(i), C.smiles[i])); keys.append(k)"
DONE_OLD = "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n"
DONE_NEW = DONE_OLD + "print('JOIN: injected rows', n_join, 'in', n_join_mol, 'molecules, failures', n_join_err, flush=True)\n"


ENG_WRITE_OLD = "ENG = {}\ntry:\n"
PAIRTAIL = r'''# PAIRTAIL (kratosyan): третий ранкер Engine 2 (imranarif536 V44 PairTail через shafiquatali/casmi26-pub-dreams)
def _pt_patch(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:70], s.count(old))
        s = s.replace(old, new)
    open(path, 'w').write(s)
_pt_patch(os.path.join(ENG_DIR, 'casmi_engine.py'), [
    ('def main(test_path, train_path, sample_path, our_rank_path, pv_rank_path, fp_model_paths, workers=4, limit=0, w_pv=0.88):',
     """def fit_lambda_rankers(rank_train_path, priors=(0.35, 0.55)):
    from lightgbm import LGBMRanker
    z = np.load(rank_train_path, allow_pickle=True)
    X, Y, S, G = z["X"], z["Y"], z["S"], z["G"]
    _, group = np.unique(G, return_counts=True)
    models = []
    for i, prior in enumerate(priors):
        model = LGBMRanker(objective="lambdarank", metric="map", eval_at=(1, 5, 25), lambdarank_truncation_level=25,
                           n_estimators=350, learning_rate=0.035, num_leaves=31, min_child_samples=80,
                           colsample_bytree=0.85, reg_lambda=1.0, random_state=20261003 + i, n_jobs=-1, verbosity=-1)
        model.fit(X, Y, group=group.astype(np.int32), sample_weight=np.where(S == 0, prior, 1.0 - prior))
        models.append(model)
    log(f"pair LambdaRank: {len(models)} models on {X.shape[0]:,} rows x {X.shape[1]} features")
    return models, [str(b) for b in z["blocks"]]


def main(test_path, train_path, sample_path, our_rank_path, pv_rank_path, fp_model_paths, pair_rank_path=None, workers=4, limit=0, w_pv=0.88):"""),
    ('out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)',
     'out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] if hasattr(m, "predict_proba") else m.predict(Xm) for m in rankers], axis=0)'),
    ('    del pvr\n',
     '    del pvr\n    s_pair = None\n    if pair_rank_path:\n        pair_models, pair_blocks = fit_lambda_rankers(pair_rank_path)\n'
     '        s_pair = score_molecules(recs, pair_models, pair_blocks, use_fp=True)\n        del pair_models\n'),
    ('    return subs, recs, {"pv": s_pv, "ours": s_ours}', '    return subs, recs, {"pv": s_pv, "ours": s_ours, "pair_lambda": s_pair}'),
])
_pt_patch(os.path.join(ENG_DIR, 'eng_runner.py'), [
    ("workers=os.cpu_count(), w_pv=0.88)", "pair_rank_path=E.find('sim_rank_rows_fppair.npz'), workers=os.cpu_count(), w_pv=0.88)"),
    ("    res = {}\n", """    pair = S['pair_lambda']
    def rank01(x):
        x = np.asarray(x, dtype=float)
        order = np.argsort(-x, kind='mergesort')
        ranks = np.empty(len(x), dtype=float); ranks[order] = np.arange(len(x))
        return 1.0 - ranks / max(1, len(x) - 1)
    chosen, gate_stats = {}, {'top1_locked_pair_tail': 0, 'baseline_only': 0}
    for r in recs:
        mid = r['mid']
        if mid not in bl:
            continue
        base = np.asarray(bl[mid], dtype=float)
        if pair is None or mid not in pair or len(pair[mid]) != len(base) or not np.isfinite(pair[mid]).all():
            chosen[mid] = base; gate_stats['baseline_only'] += 1
            continue
        score = 0.85 * rank01(base) + 0.15 * rank01(pair[mid]) + 1e-9 * base
        top = int(np.argmax(base)); score[top] = float(np.max(score)) + 1.0
        chosen[mid] = score; gate_stats['top1_locked_pair_tail'] += 1
    print('PAIRTAIL lambda gate', gate_stats, flush=True)
    bl = chosen
    res = {}
"""),
])
print('PAIRTAIL: engine and runner patched', flush=True)
'''
PAIRTAIL_CHECK_OLD = "    ENG = json.load(open('/kaggle/working/eng_lists.json'))\n"
PAIRTAIL_CHECK_NEW = (PAIRTAIL_CHECK_OLD + "    assert 'PAIRTAIL lambda gate' in rr.stdout, 'PairTail не отработал'\n")

GAP_FUSE3 = '''# OURS-GAP (kratosyan): слияние трёх списков по ключу метрики (как metric_fusion, третий список — наш A4P, вес beta)
OURS_GAP_BETA = {beta}
OURS_ALL_BETA = {beta_all}
OURS_NOGL_BETA = {beta_nogl}
def ours_metric_fusion3(first, second, third, identity, alpha, beta, offset=3.0, limit=40):
    scores, reps = {{}}, {{}}
    for cands, weight in ((first, 1.0), (second, alpha), (third, beta)):
        seen = set()
        for c in cands:
            key = identity(c)
            if key is None or key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (offset + len(seen))
            reps.setdefault(key, c)
    ordered = sorted(scores, key=lambda key: -scores[key])[:limit]
    return [reps[k] for k in ordered], [scores[k] for k in ordered]
'''
GAP_BRANCH_OLD = '        elif ice_fallback and ice and not gl:\n'
GAP_BRANCH_NEW = '''        elif (ice_fallback and not gl and scope.get("OURS_GAP_BETA") and scope.get("OURS", {}).get(mid)
              and not _finite_coverage(ice, candidates, keys)):
            # OURS-GAP (kratosyan): ни GLACIER, ни конечных ICE — наш A4P третьим голосом слияния
            candidates, scores = scope["ours_metric_fusion3"](first, engine["smiles"], scope["OURS"][mid],
                scope["metric_identity"], scope["ALPHA"], scope["OURS_GAP_BETA"], offset=scope["KRR"], limit=window)
            keys = [scope["chem"].score_key(s) or s for s in candidates]
            audit["branch"] = "ours_gap"
''' + GAP_BRANCH_OLD
ALL_BRANCH_OLD = '        before = list(candidates)\n'
ALL_BRANCH_NEW = '''        _ob = scope.get("OURS_ALL_BETA") or (scope.get("OURS_NOGL_BETA") if not gl else None)
        if ice_fallback and _ob and scope.get("OURS", {}).get(mid):   # не в контроле E004
            # OURS-ALL / OURS-NOGL (kratosyan): наш A4P третьим голосом слияния у всех молекул (c5: 0.424, вредит) или
            # только без GLACIER — «пустые» и только ICEBERG (запасной ICE переставляет изомеры уже после слияния)
            candidates, scores = scope["ours_metric_fusion3"](first, engine["smiles"], scope["OURS"][mid],
                scope["metric_identity"], scope["ALPHA"], _ob, offset=scope["KRR"], limit=window)
            keys = [scope["chem"].score_key(s) or s for s in candidates]
            audit["ours_all"] = True
''' + ALL_BRANCH_OLD
GAP_REPORT_OLD = '            "fallback_rows": sum(a["branch"] == "ice_fallback" for a in audits),\n'
GAP_REPORT_NEW = GAP_REPORT_OLD + ('            "ours_gap_rows": sum(a["branch"] == "ours_gap" for a in audits),\n'
                                   '            "ours_all_rows": sum(bool(a.get("ours_all")) for a in audits),\n')


PSEUDO_COMP_OLD = "COMP = os.path.dirname(find('test.parquet'))\n"
PSEUDO_COMP_NEW = PSEUDO_COMP_OLD + """# PSEUDO (kratosyan): псевдотест MassBank (scripts/build_pseudotest.py) вместо test.parquet — тот же train
_pt = find('pseudo_test.parquet'); _ps = os.path.join(os.path.dirname(_pt), 'pseudo_sample_submission.csv')
_pd = '/kaggle/working/pseudo_comp'; os.makedirs(_pd, exist_ok=True)
if not os.path.exists(os.path.join(_pd, 'train.parquet')):
    os.symlink(os.path.join(COMP, 'train.parquet'), os.path.join(_pd, 'train.parquet'))
import shutil; shutil.copy(_pt, os.path.join(_pd, 'test.parquet')); shutil.copy(_ps, os.path.join(_pd, 'sample_submission.csv'))
COMP = _pd
print('PSEUDO: COMP ->', COMP, flush=True)
"""
PSEUDO_ENG_FILL = """# PSEUDO (kratosyan): Engine 2 выдаёт списки не для всех молекул псевдотеста (на скрытом тесте — для всех,
# E006 это проверяет) — недостающим пустой список: финальное слияние оставит им базовый список
_te_ids = set(pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
_miss = sorted(_te_ids - set(map(str, ENG)))
for _m in _miss:
    ENG[_m] = {'smiles': [], 'keys': []}
print('PSEUDO: Engine 2 без списка:', len(_miss), _miss[:10], flush=True)
"""
PSEUDO_PRE_OLD = "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n"
PSEUDO_PRE_NEW = "    assert comp == '/kaggle/working/pseudo_comp', comp   # PSEUDO: псевдотест\n"
PSEUDO_DUMP = r'''# PSEUDO-DUMP (kratosyan): всё для офлайн-оценки вариантов финального слияния (scripts/pseudo_eval.py)
import inspect
_lists = {}
for _name, _d in (('prefusion', PREFUSION_LISTS), ('base_tail', BASE_TAIL_CANDIDATES), ('fusion_overflow', FUSION_OVERFLOW),
                  ('ours', globals().get('OURS', {}))):
    _lists[_name] = {str(k): list(v) for k, v in _d.items()}
_lists['engine'] = {str(k): v['smiles'] for k, v in ENG.items()}
_lists['pubchem'] = {str(k): list(v.get('pc', [])) for k, v in PC.items()}
for _f in ('submission.csv', 'submission_reference.csv', 'submission_e004_control.csv'):
    _lists[_f] = {str(r.molecule_id): str(r.smiles).split(';') for r in pd.read_csv(_f).itertuples(index=False)}
_all = sorted({s for _d in _lists.values() for v in _d.values() for s in v if s})
_t0 = time.time()
_smi = {s: dict(key=chem.score_key(s), formula=_form2(s), ident=metric_identity(s)) for s in _all}
print('PSEUDO-DUMP: SMILES', len(_all), f'{time.time() - _t0:.0f}s', flush=True)
_mols = sorted(set(te.molecule_id.astype(str)))
_dump = dict(lists=_lists, smiles=_smi, ice={m: ICE_SCORES.get(m, {}) for m in _mols} if isinstance(ICE_SCORES, dict) else {},
             gl={m: gl_of(m) for m in _mols}, lib_max={str(k): float(v[2]) for k, v in BASE.items()},
             pc_meta={str(k): {kk: v.get(kk) for kk in ('fz_top', 'best_pool_fz', 'S', 'top_pop')} for k, v in PC.items()},
             consts=dict(ALPHA=ALPHA, KRR=KRR, ICE_LAM=ICE_LAM, GL_LAM=GL_LAM, LIB_TAU=LIB_TAU,
                         OURS_GAP_BETA=globals().get('OURS_GAP_BETA')),
             sources={n: inspect.getsource(mod) for n, mod in (('gl_fuse', gl_fuse), ('ice_fuse', ice_fuse))})
def _jd(o):
    try:
        return float(o)
    except Exception:
        return str(o)
json.dump(_dump, open('/kaggle/working/pseudo_dump.json', 'w'), default=_jd)
print('PSEUDO-DUMP written', os.path.getsize('/kaggle/working/pseudo_dump.json') // 1024, 'KB', flush=True)
'''


# ZOLI (kratosyan): основной поиск V7 сокомандника zoli800 (свой движок: модели «спектр → фингерпринт», каталог +
# экран PubChem, ранкеры) без GLACIER и без генерации — только для молекул без [M+H]+ (у E006 там нет GLACIER);
# его список — ещё один голос слияния в пробелах симуляторов. Использование согласовано с автором (2026-10-15).
# Проверка: casmi-zoli-core-check (20 молекул, 430 с).
ZOLI_DATASETS = ["zoli800/casmi-pubchem-screen-v2", "zoli800/casmi-v3-assets", "zoli800/casmi-v4-evidence-assets",
                 "zoli800/casmi-v4-offline-torch", "zoli800/casmi-v6-chemical-production-serial-inputs",
                 "zoli800/casmi-v4-release"]
ZOLI_CELL = """# ZOLI (kratosyan): основной поиск V7 zoli800 без GLACIER/генерации для молекул без [M+H]+ → ZOLI {{mid: [SMILES]}}
ZOLI_GAP_BETA = {beta}
ZOLI = {{}}
def _zoli_run():
    import json as _j, shutil as _sh, pyarrow.parquet as _pq, pyarrow as _pa
    from pathlib import Path as _P
    _I = _P('/kaggle/input')
    def _u(name):
        p = list(_I.rglob(name)); assert len(p) == 1, (name, p); return p[0]
    SOURCE = _u('casmi_v4_release_manifest.json').parent; ORIGINAL = _u('casmi_v3_asset_manifest.json').parent
    EVIDENCE = _u('extension_manifest.json').parent; TORCH = _u('offline_torch_manifest.json').parent
    PUBCHEM = _u('pubchem_candidates.sqlite'); PACK = _u('chemical_production_manifest.json').parent
    release = _j.loads((SOURCE / 'casmi_v4_release_manifest.json').read_text())
    W = _P('/tmp/zoli'); CODE = W / 'code'; _sh.copytree(SOURCE / 'src', CODE, dirs_exist_ok=True)
    for q in (PACK / 'baseline_runtime').glob('*.py'):
        _sh.copy2(q, CODE / q.name)
    ver = f'{{sys.version_info.major}}.{{sys.version_info.minor}}'; cpv = 'cp' + ver.replace('.', '')
    sci = _j.loads((ORIGINAL / 'wheelhouse/manifest.json').read_text())
    fw = _j.loads((TORCH / 'offline_torch_manifest.json').read_text())
    wh = [str(ORIGINAL / 'wheelhouse' / r['wheels'][ver]) for r in sci['core'].values()]
    wh += [str(TORCH / q) for q in fw['python'][ver]] + [str(next(EVIDENCE.rglob('ms_entropy-*' + cpv + '-*x86_64.whl')))]
    CORE = W / 'core'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--quiet', '--target', str(CORE), *wh],
                   check=True, timeout=900)
    zenv = dict(os.environ, PYTHONPATH=os.pathsep.join([str(CORE), str(CODE)]), OMP_NUM_THREADS='4', POLARS_MAX_THREADS='4',
                NUMBA_CACHE_DIR=str(W / 'numba'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0, str(CODE))
    from asset_overlay_v4 import assemble_assets
    sys.path.remove(str(CODE))
    A = assemble_assets(ORIGINAL, SOURCE, W / 'assets', ['solution_config.json', *release['model_files'], *release['catalog_overrides']])
    cfg = _j.loads((A / 'solution_config.json').read_text()); cfg['glacier']['enabled'] = False
    (A / 'solution_config.json').write_text(_j.dumps(cfg, indent=2))
    EXT = W / 'ext'; EXT.mkdir(exist_ok=True)
    for name in ('analog_index', 'public_fp'):
        if not (EXT / name).exists():
            (EXT / name).symlink_to(EVIDENCE / name, target_is_directory=True)
    t = _pq.read_table(os.path.join(COMP, 'test.parquet'))
    mids, adds = t['molecule_id'].to_pylist(), t['adduct'].to_pylist()
    sel = set(mids) - {{m for m, a in zip(mids, adds) if a == '[M+H]+'}}
    if not sel:
        return {{}}
    sub = W / 'test'; sub.mkdir(exist_ok=True)
    _pq.write_table(t.filter(_pa.array([m in sel for m in mids])), sub / 'test.parquet')
    r = subprocess.run([sys.executable, str(CODE / 'infer_fast_v6.py'), '--train', os.path.join(COMP, 'train.parquet'),
                        '--test', str(sub / 'test.parquet'), '--assets', str(A), '--pubchem', str(PUBCHEM),
                        '--extensions', str(EXT), '--output', str(W / 'out'), '--device', 'cpu',
                        '--total-budget-seconds', '5400'], env=zenv, capture_output=True, text=True, timeout=6000)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    rows = pd.read_csv(W / 'out' / 'submission.csv', dtype=str)
    return {{str(m): str(s).split(';') for m, s in zip(rows.molecule_id, rows.smiles)}}
try:
    _t0 = time.time(); ZOLI = _zoli_run()
    print('zoli lists', len(ZOLI), f'{{time.time() - _t0:.0f}}s', flush=True)
except Exception as _e:
    print('ZOLI FAILED -> without zoli:', repr(_e), flush=True)
def ours_metric_fusion_n(lists, identity, offset=3.0, limit=40):
    scores, reps = {{}}, {{}}
    for cands, weight in lists:
        seen = set()
        for c in cands:
            key = identity(c)
            if key is None or key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (offset + len(seen))
            reps.setdefault(key, c)
    ordered = sorted(scores, key=lambda key: -scores[key])[:limit]
    return [reps[k] for k in ordered], [scores[k] for k in ordered]
"""
GAP_BRANCH_ZOLI = '''        elif (ice_fallback and not gl and not _finite_coverage(ice, candidates, keys)
              and ((scope.get("OURS_GAP_BETA") and scope.get("OURS", {}).get(mid))
                   or (scope.get("ZOLI_GAP_BETA") and scope.get("ZOLI", {}).get(mid)))):
            # OURS-GAP + ZOLI (kratosyan): ни GLACIER, ни конечных ICE — наш A4P и список zoli800 голосами слияния
            _lists = [(first, 1.0), (engine["smiles"], scope["ALPHA"])]
            if scope.get("OURS_GAP_BETA") and scope.get("OURS", {}).get(mid):
                _lists.append((scope["OURS"][mid], scope["OURS_GAP_BETA"]))
            if scope.get("ZOLI_GAP_BETA") and scope.get("ZOLI", {}).get(mid):
                _lists.append((scope["ZOLI"][mid], scope["ZOLI_GAP_BETA"]))
                audit["zoli"] = True
            candidates, scores = scope["ours_metric_fusion_n"](_lists, scope["metric_identity"], offset=scope["KRR"],
                                                               limit=window)
            keys = [scope["chem"].score_key(s) or s for s in candidates]
            audit["branch"] = "ours_gap"
''' + GAP_BRANCH_OLD


# MSNET (kratosyan): скоры MSNet (спектры молекулы ↔ кандидат; модель на трудных декоях, casmi.msnet_infer — код из
# casmi-code-gnn, модель — casmi-msnet-models) для кандидатов финального слияния (списки движков 1 и 2); слагаемое
# MS_LAM · z(MSNet) рядом с GLACIER в перестановке групп одной формулы. Псевдотест (MLU, растительные NP): 0.836 → 0.850.
# E2RANK2 (antriksharya/casmi26-e006-e2rank2, LB 0.442 на E006; ячейка дословно из seyitkaangunes/casmi26-e006-pubchem-
# promo-rel-150-lb-0-446): если топ-1 Engine 2 (ENG) по ключу метрики не совпадает с итоговым первым — он вставляется вторым.
# Последней ячейкой, после _factorial_entry; с --pairtail топ-1 Engine 2 тот же (PairTail его закрепляет).
E2RANK2_CELL = '''# E2RANK2 (kratosyan fork): ячейка antriksharya/casmi26-e006-e2rank2 (через seyitkaangunes LB 0.446) без изменений
# ---- E006 + engine-2 cell, MODE = 'rank2' ----
# probe : x1 where it differs from E006 r1, else CCO          | r1probe: E006 r1 where x1 differs, else CCO
# swap  : on disagreement [x1] + E006 list (metric-key dedup)  | rank2  : on disagreement r1, x1, rest of E006 list
MODE = 'rank2'
import shutil as _shp
from rdkit import Chem as _Chp
_shp.copyfile('submission.csv', 'submission_e006.csv')
_sub = pd.read_csv('submission_e006.csv')
def _keyp(s):
    if not isinstance(s, str) or not s or s == 'CCO':
        return None
    try:
        return (chem.score_key(s) or None) if _Chp.MolFromSmiles(s) is not None else None
    except Exception:
        return None
_st = dict(rows=0, x1_missing=0, x1_invalid=0, same_as_r1=0, guess=0)
_rows = []
for m, s in zip(_sub.molecule_id, _sub.smiles):
    _st['rows'] += 1
    toks = [t for t in str(s).split(';') if t]
    r1 = toks[0] if toks else 'CCO'
    e = ENG.get(str(m)) if isinstance(ENG, dict) else None
    l = [x for x in (e.get('smiles') or []) if x and x != 'CCO'] if e else []
    out = 'CCO'
    if not l:
        _st['x1_missing'] += 1
    else:
        kx = _keyp(l[0])
        if kx is None:
            _st['x1_invalid'] += 1
        elif kx == _keyp(r1):
            _st['same_as_r1'] += 1
        else:
            _st['guess'] += 1
            if MODE == 'probe':
                out = l[0]
            elif MODE == 'r1probe':
                out = r1
            else:
                x1 = l[0]
                new = [x1] + toks if MODE == 'swap' else toks[:1] + [x1] + toks[1:]
                seen, out_l = set(), []
                for t in new:
                    k = _keyp(t) or t
                    if k not in seen:
                        seen.add(k); out_l.append(t)
                out = ';'.join(out_l[:25])
    if MODE in ('swap', 'rank2') and out == 'CCO':
        out = str(s)
    _rows.append((m, out))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_sub) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('probe_applied.txt', 'w').write(json.dumps(_st))
print(f'E006 ENGINE-2 CELL APPLIED mode={MODE}:', json.dumps(_st), flush=True)
'''
# порог продвижения топ-1 PubChem по структурному отрыву (seyitkaangunes: 250 → 150 даёт 0.442 → 0.446)
PC_REL_OLD = "or (rel > 250.0):"

MSNET_CELL = """# MSNET (kratosyan): скоры MSNet для кандидатов слияния → MS_SCORES {{mid: {{SMILES: скор}}}} (свой процесс)
MS_LAM = {lam}
MS_SCORES = {{}}
try:
    _t0 = time.time()
    _mc = {{}}
    for _m, _l in PREFUSION_LISTS.items():
        _mc.setdefault(str(_m), []).extend(s for s in _l if s and s != 'CCO')
    for _m, _e in ENG.items():
        _mc.setdefault(str(_m), []).extend(_e.get('smiles', []))
    json.dump({{m: list(dict.fromkeys(v)) for m, v in _mc.items()}}, open('/kaggle/working/ms_cands.json', 'w'))
    _pkg = sorted({{os.path.dirname(p) for p in glob.glob('/kaggle/input/**/msnet_infer.py', recursive=True)
                   if 'casmi-code-gnn' in p}}, key=len)
    _mdl = sorted({{os.path.dirname(p) for p in glob.glob('/kaggle/input/**/msnet_f0.pt', recursive=True)
                   if 'casmi-msnet-models' in p}}, key=len)
    assert _pkg and _mdl, (_pkg, _mdl)
    os.makedirs('/tmp/ms_code', exist_ok=True)
    if not os.path.islink('/tmp/ms_code/casmi'):
        os.symlink(_pkg[0], '/tmp/ms_code/casmi')
    _r = subprocess.run([sys.executable, '-m', 'casmi.msnet_infer', '--models', _mdl[0], '--test',
                         os.path.join(COMP, 'test.parquet'), '--cands', '/kaggle/working/ms_cands.json',
                         '--out', '/kaggle/working/ms_scores.json', '--jobs', '4'],
                        env=dict(os.environ, PYTHONPATH='/tmp/ms_code'), capture_output=True, text=True, timeout=5400)
    print(_r.stdout[-1500:], _r.stderr[-1500:], flush=True)
    MS_SCORES = json.load(open('/kaggle/working/ms_scores.json'))
    print('ms scores', len(MS_SCORES), f'{{time.time() - _t0:.0f}}s', flush=True)
except Exception as _e:
    print('MSNET FAILED -> without MSNet:', repr(_e), flush=True)
"""
MS_GL_OLD = '''                [{}, gl],
                [scope["ICE_LAM"], scope["GL_LAM"]],
'''
MS_GL_NEW = '''                [{}, gl] + ([scope["MS_SCORES"].get(mid, {})] if ice_fallback and scope.get("MS_LAM") else []),
                [scope["ICE_LAM"], scope["GL_LAM"]] + ([scope["MS_LAM"]] if ice_fallback and scope.get("MS_LAM") else []),
'''


def embedded_module(nb: dict, name: str) -> str:
    """Исходник модуля из словаря EMBED ноутбука huseyinemreaksoy."""
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or "EMBED = {" not in src:
            continue
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMBED":
                return ast.literal_eval(node.value)[name]
    raise KeyError(name)


def patch_cell(nb: dict, marker: str, pairs: list[tuple[str, str]]) -> None:
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1, (marker, len(hit))
    s = "".join(hit[0]["source"])
    for old, new in pairs:
        assert s.count(old) == 1, (marker, old[:60], s.count(old))
        s = s.replace(old, new)
    hit[0]["source"] = s.splitlines(keepends=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--src", required=True, help="скачанный .ipynb E006 (canqiang)")
    ap.add_argument("--src-meta", required=True, help="его kernel-metadata.json (датасеты)")
    ap.add_argument("--join-src", default=None, help="скачанный .ipynb huseyinemreaksoy с pc_join.py (для --join-n)")
    ap.add_argument("--join-n", type=int, default=0, help="PubChem join: сколько кандидатов входит в движок v1 (0 — выкл.)")
    ap.add_argument("--join-max-lib", type=float, default=0.7, help="инъекция только при lib_max < порога")
    ap.add_argument("--pairtail", action="store_true", help="третий ранкер Engine 2 (PairTail, вес 0.15, топ-1 закреплён)")
    ap.add_argument("--ours-gap-beta", type=float, default=None,
                    help="наш A4P третьим голосом слияния у молекул без GLACIER и ICE (вес; без флага — выкл.)")
    ap.add_argument("--ours-all-beta", type=float, default=None,
                    help="наш A4P третьим голосом слияния у всех молекул (вес; без флага — выкл.)")
    ap.add_argument("--ours-nogl-beta", type=float, default=None,
                    help="наш A4P третьим голосом слияния у молекул без GLACIER — пустые и только ICEBERG (вес)")
    ap.add_argument("--ours-model", default="A4P", help="наша LTR-модель для голоса OURS (A4G3 — из выхода этапа обучения)")
    ap.add_argument("--ours-kernel", default=None,
                    help="выход кернела с моделью --ours-model (kernel_sources; например casmi-train-a4g3)")
    ap.add_argument("--msnet-lam", type=float, default=None,
                    help="вес MSNet рядом с GLACIER в перестановке групп одной формулы (без флага — выкл.)")
    ap.add_argument("--zoli-gap-beta", type=float, default=None,
                    help="список V7 zoli800 (без GLACIER) голосом слияния у молекул без GLACIER и ICE (вес; с --ours-gap-beta)")
    ap.add_argument("--e2rank2", action="store_true",
                    help="топ-1 Engine 2 вторым, если он не совпадает с итоговым первым (antriksharya e006-e2rank2)")
    ap.add_argument("--pc-rel", type=float, default=None,
                    help="порог rel в правиле продвижения PubChem (E006: 250; seyitkaangunes 0.446: 150)")
    ap.add_argument("--pseudo", default=None, help="датасет с pseudo_test.parquet (псевдотест H9): прогон на нём + дамп")
    ap.add_argument("--docker-image", default=GOOD_IMAGE)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    nb = json.load(open(args.src))
    notes = []
    if args.join_n > 0:
        assert args.join_src, "--join-n требует --join-src"
        join_src = embedded_module(json.load(open(args.join_src)), "pc_join.py")
        patch_cell(nb, PC_RUN_OLD, [(PC_WRITE_OLD, PC_WRITE_NEW.format(n=args.join_n, max_lib=args.join_max_lib)),
                                    (PC_LOADED_OLD, PC_LOADED_NEW)])
        patch_cell(nb, ENGINE_OLD, [(ENGINE_OLD, ENGINE_OLD + ENGINE_ADD.format(src=join_src))])
        patch_cell(nb, "POOLPOP_MU = 0.15", [(LOOP_INIT_OLD, LOOP_INIT_NEW), (RUN_OLD, RUN_NEW), (APPEND_OLD, APPEND_NEW),
                                             (DONE_OLD, DONE_NEW)])
        notes.append(f"the PubChem join of huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Apache-2.0, "
                     f"pc_join.py): the best {args.join_n} PubChem-only candidates of molecules with lib_max < "
                     f"{args.join_max_lib} are ranked by the main engine together with the pool candidates")
    if args.pairtail:
        patch_cell(nb, "ENG_FILES = {", [(ENG_WRITE_OLD, PAIRTAIL + ENG_WRITE_OLD), (PAIRTAIL_CHECK_OLD, PAIRTAIL_CHECK_NEW)])
        notes.append("the PairTail ranker in engine 2 (imranarif536 V44 PairTail, megayak sim_rank_rows_fppair.npz): "
                     "LambdaRank ranks blended 0.85/0.15 with the engine-2 blend, engine-2 top-1 locked")
    ours_ds = []
    if args.ours_gap_beta or args.ours_all_beta or args.ours_nogl_beta:
        code = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
        i_eng = next(i for i in code if "ENG_FILES = {" in "".join(nb["cells"][i]["source"]))
        src = ours_runner_source(config.PROJECT_ROOT / "notebooks" / "casmi26_submission.ipynb", k=40,
                                 model=args.ours_model)
        cell = OURS_CELL
        if args.ours_kernel:                    # выход этапа обучения — ещё один вход нашего пайплайна (find по имени)
            old = "'casmi-static', 'rdkit-wheel')"
            assert cell.count(old) == 1
            cell = cell.replace(old, f"'casmi-static', 'rdkit-wheel', {args.ours_kernel!r})")
        body = cell.format(src=src, user=args.user) + "\n" + GAP_FUSE3.format(
            beta=args.ours_gap_beta, beta_all=args.ours_all_beta, beta_nogl=args.ours_nogl_beta)
        if args.zoli_gap_beta:
            body += "\n" + ZOLI_CELL.format(beta=args.zoli_gap_beta)
        nb["cells"].insert(i_eng + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                       "source": body.splitlines(keepends=True)})
        zoli_report = '            "zoli_rows": sum(bool(a.get("zoli")) for a in audits),\n' if args.zoli_gap_beta else ""
        patch_cell(nb, "def _factorial_entry(scope):", [
            (GAP_BRANCH_OLD, GAP_BRANCH_ZOLI if args.zoli_gap_beta else GAP_BRANCH_NEW),
            (GAP_REPORT_OLD, GAP_REPORT_NEW + zoli_report), (ALL_BRANCH_OLD, ALL_BRANCH_NEW)])
        ours_ds = [f"{args.user}/casmi-code", f"{args.user}/casmi-artifacts", f"{args.user}/casmi-static",
                   f"{args.user}/rdkit-wheel"] + (ZOLI_DATASETS if args.zoli_gap_beta else [])
        if args.zoli_gap_beta:
            notes.append(f"the core retrieval of teammate zoli800's V7 (no GLACIER, no generation) for molecules without "
                         f"[M+H]+, as another fusion vote (weight {args.zoli_gap_beta}) where E006 has no GLACIER/ICE")
        notes.append(f"our {args.ours_model} list as a third metric-identity fusion vote: weight {args.ours_all_beta} for all "
                     f"molecules, {args.ours_nogl_beta} for molecules without GLACIER, {args.ours_gap_beta} only for "
                     "molecules with no GLACIER and no finite ICEBERG score")
    ms_ds = []
    if args.msnet_lam:
        i_fac = next(i for i, c in enumerate(nb["cells"]) if "def _factorial_entry(scope):" in "".join(c["source"]))
        nb["cells"].insert(i_fac, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                   "source": MSNET_CELL.format(lam=args.msnet_lam).splitlines(keepends=True)})
        patch_cell(nb, "def _factorial_entry(scope):", [(MS_GL_OLD, MS_GL_NEW)])
        ms_ds = [f"{args.user}/casmi-code-gnn", f"{args.user}/casmi-msnet-models"]
        notes.append(f"MSNet scores (multi-spectrum bi-encoder trained against hard isomer decoys) as an extra "
                     f"same-formula re-scorer next to GLACIER, weight {args.msnet_lam}")
    if args.pc_rel is not None:
        patch_cell(nb, PC_REL_OLD, [(PC_REL_OLD, f"or (rel > {args.pc_rel!r}):  # kratosyan fork: E006 250.0")])
        notes.append(f"the PubChem promote-to-rank-1 structure-margin threshold rel > {args.pc_rel:g} instead of 250 "
                     "(seyitkaangunes/casmi26-e006-pubchem-promo-rel-150-lb-0-446)")
    pseudo_ds = []
    if args.pseudo:
        patch_cell(nb, PSEUDO_COMP_OLD, [(PSEUDO_COMP_OLD, PSEUDO_COMP_NEW)])
        patch_cell(nb, PSEUDO_PRE_OLD, [(PSEUDO_PRE_OLD, PSEUDO_PRE_NEW)])
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": PSEUDO_DUMP.splitlines(keepends=True)})
        i_eng = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
        nb["cells"].insert(i_eng + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                       "source": PSEUDO_ENG_FILL.splitlines(keepends=True)})
        pseudo_ds = [args.pseudo]
        notes.append(f"PSEUDO run on {args.pseudo} (MassBank structures outside train) with a dump for offline evaluation")
    if args.e2rank2:                            # после PSEUDO_DUMP: дамп — вывод слияния до хеджа (pseudo_eval)
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": E2RANK2_CELL.splitlines(keepends=True)})
        notes.append("the engine-2 rank-2 insert of antriksharya/casmi26-e006-e2rank2 (engine-2 top-1 at rank 2 when it "
                     "differs from the final rank 1)")
    for c in nb["cells"]:                       # все ячейки должны компилироваться
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
        f"# CASMI26 E006 fork: {args.slug}\n\n",
        "Fork of canqiang/casmi26-e006-window-40-ice-fallback-true (LB 0.440; credits there). Added: "
        + ("; ".join(notes) or "nothing (control copy)") + ".\n"]})
    out = config.artifacts_dir() / "kaggle" / args.out
    out.mkdir(parents=True, exist_ok=True)
    fn = f"{args.slug}.ipynb"
    json.dump(nb, open(out / fn, "w"), ensure_ascii=False, indent=1)
    meta = json.load(open(args.src_meta))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": fn, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [d for d in meta.get("dataset_sources", []) if d] + ours_ds + ms_ds + pseudo_ds,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [f"{args.user}/{args.ours_kernel}"] if args.ours_kernel else [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": args.docker_image}, indent=1))
    print(f"готово: {out / fn}; ячеек {len(nb['cells'])}; join N {args.join_n}; PairTail {args.pairtail}; "
          f"{args.ours_model} в пробелах {args.ours_gap_beta}")


if __name__ == "__main__":
    main()
