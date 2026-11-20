"""Пять сидов рецепта v80 в нейро-смеси базы 0.492 (EXPERIMENTS §135).

  .venv/bin/python scripts/make_fork_seeds.py dataset   # artifacts/kaggle/scorer_seeds_dataset (kratosyan/casmi26-scorer-seeds, приватный)
  .venv/bin/python scripts/make_fork_seeds.py half      # casmi26-fork-ml492-seeds:  0.5 z(публичная) + 0.5 z(v80 + 5 сидов)
  .venv/bin/python scripts/make_fork_seeds.py equal     # casmi26-fork-ml492-seedsx: все семь моделей с равным весом
  .venv/bin/python scripts/make_fork_seeds.py equal t495a   # casmi26-fork-ml492-t495as: то же поверх t495a (0.501, §142)

База — `casmi26-fork-ml492-net`: neural_score = 0.5 z(публичная sanpier v1, 16 эпох) + 0.5 z(popwenman v80). Сиды обучены локально
тем же китом и тем же конфигом, что v80 (scripts/scorer_seeds.py), только на train соревнования. Скоры сидов считает
scripts/kaggle_seeds_scores.py (один проход, структуры кандидатов считаются один раз), смесь подменяет neural_candidate_features.parquet
сразу после смеси базы, до сбора внешних кандидатов и консенсуса. Сбой, меньше двух файлов сидов или 6.5 ч сессии → смесь базы.
Файлы сидов названы scorer_seed_<n>.pt, а не final_model.pt: ячейка базы ищет «нашу» модель по имени final_model.pt и не должна
принять сид за v80. В быстром коммите — смоук: скоры сидов для шести видимых молекул на GPU и проверка смеси.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_ml492_net_kernel"
WORK = Path("/mnt/raid/ashot/gen/scorer_seeds")
SEEDS = [20261023, 1, 2, 3, 4]
DATASET = "kratosyan/casmi26-scorer-seeds"
MODES = {"half": "seeds", "equal": "seedsx"}

CELL = r'''# ── kratosyan (EXPERIMENTS §135): five more seeds of the 80-epoch scorer recipe (kit sanpier v1) in the neural blend ──
SEEDS_MODE = __MODE__        # 'half': 0.5 z(public) + 0.5 z(v80 + seeds); 'equal': every model the same weight
SEEDS_RUNNER = __RUNNER__
SEED_FILES = sorted(str(p) for p in Path('/kaggle/input').rglob('scorer_seed_*.pt'))
SEEDS_KEY = ['molecule_id', 'smiles']


def seeds_blend(a, b, c, mode):
    """a: public scorer, b: the 80-epoch scorer of the base, c: seeds; all indexed by (molecule_id, smiles) in the order of a."""
    _k = sum(1 for _c in c.columns if _c.startswith('score_'))

    def _z(_s):
        _g = _s.groupby(level=0)
        return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    _ok = c['seeds_ok'].fillna(False).astype(bool)
    _za, _zb = _z(a['neural_score'].fillna(0.0)), _z(b['neural_score'].fillna(0.0))
    _zc = sum(_z(c[f'score_{_i}'].fillna(0.0)) for _i in range(_k))
    _wa = 0.5 if mode == 'half' else 1.0 / (_k + 2)
    _new = 0.5 * _za + 0.5 * _z(_zb + _zc) if mode == 'half' else (_za + _zb + _zc) / (_k + 2)
    out = a.copy()
    out['neural_score'] = _new.where(_ok, 0.5 * _za + 0.5 * _zb)
    for _c in ('cos', 'fp', 'std'):
        _fam = (b[f'neural_{_c}'].fillna(0.0) + sum(c[f'{_c}_{_i}'].fillna(0.0) for _i in range(_k))) / (_k + 1)
        out[f'neural_{_c}'] = (_wa * a[f'neural_{_c}'] + (1 - _wa) * _fam).where(_ok, 0.5 * a[f'neural_{_c}'] + 0.5 * b[f'neural_{_c}'].fillna(0.0))
    out['neural_ok'] = a['neural_ok'].astype(bool) & b['neural_ok'].fillna(False).astype(bool)
    return out, _k, int(_ok.groupby(level=0).all().sum())


def seeds_score(bundle, evidence, queries, output):
    (CODE / 'seeds_scores.py').write_text(SEEDS_RUNNER)
    run_stage([sys.executable, CODE / 'seeds_scores.py', bundle, ','.join(SEED_FILES), evidence, queries, output, 'cuda'],
              ROOT / 'seeds_neural.log', 'Neural scorer · seeds', quiet=False)
    return pd.read_parquet(output).set_index(SEEDS_KEY)


def seeds_apply():
    """After the blend of the base: neural_public.parquet, neural_ours.parquet and the blended neural_candidate_features.parquet exist."""
    try:
        if len(SEED_FILES) < 2:
            raise RuntimeError(f'seed checkpoints not found: {len(SEED_FILES)}')
        if (time.time() - NB_T0) / 3600 > 6.5:
            raise RuntimeError('time guard 6.5 h')
        _a = pd.read_parquet(ROOT / 'neural_public.parquet').set_index(SEEDS_KEY)
        _b = pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(SEEDS_KEY).reindex(_a.index)
        _c = seeds_score(PUB_BUNDLE, ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                         ROOT / 'neural_seeds.parquet').reindex(_a.index)
        _old = pd.read_parquet(ROOT / 'neural_candidate_features.parquet').set_index(SEEDS_KEY).reindex(_a.index)
        _new, _k, _n = seeds_blend(_a, _b, _c, SEEDS_MODE)
        assert len(_new) == len(_old) and np.isfinite(_new['neural_score'].to_numpy(dtype=float)).all()
        _moved = int(((_new['neural_score'].groupby(level=0).rank(ascending=False, method='first')
                       != _old['neural_score'].groupby(level=0).rank(ascending=False, method='first')).groupby(level=0).any()).sum())
        _new.reset_index()[list(pd.read_parquet(ROOT / 'neural_public.parquet').columns)].to_parquet(ROOT / 'neural_seeds_blend.tmp', index=False)
        shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_base_blend.parquet')
        os.replace(ROOT / 'neural_seeds_blend.tmp', ROOT / 'neural_candidate_features.parquet')
        print('SEEDS APPLIED mode', SEEDS_MODE, 'checkpoints', _k, 'molecules with seeds', _n, 'of', _a.index.get_level_values(0).nunique(),
              'neural order changed in', _moved, flush=True)
    except Exception as _e:
        print('SEEDS failed -> base neural blend kept:', repr(_e), flush=True)


def seeds_smoke(bundle):
    """Fast commit: real seed scores for six visible molecules on the GPU and a check of the blend."""
    try:
        assert len(SEED_FILES) >= 2, SEED_FILES
        _t = pd.read_parquet(COMP / 'test.parquet')
        _ids = _t.molecule_id.astype(str).drop_duplicates().head(6).tolist()
        _sm = ['CCO', 'c1ccccc1O', 'CC(=O)Nc1ccc(O)cc1', 'OC1CCCCC1']
        _ev = pd.DataFrame([dict(molecule_id=_m, smiles=_s, baseline_rank=_r + 1, processed=True) for _m in _ids for _r, _s in enumerate(_sm)])
        _ev.to_parquet(ROOT / 'seeds_smoke_evidence.parquet', index=False)
        _c = seeds_score(bundle, ROOT / 'seeds_smoke_evidence.parquet', COMP / 'test.parquet', ROOT / 'seeds_smoke.parquet')
        assert bool(_c.seeds_ok.all()) and len(_c) == len(_ev)
        _a = _c[['score_0', 'cos_0', 'fp_0', 'std_0']].set_axis(['neural_score', 'neural_cos', 'neural_fp', 'neural_std'], axis=1).assign(neural_ok=True)
        _b = _c[['score_1', 'cos_1', 'fp_1', 'std_1']].set_axis(['neural_score', 'neural_cos', 'neural_fp', 'neural_std'], axis=1).assign(neural_ok=True)
        for _mode in ('half', 'equal'):
            _new, _k, _n = seeds_blend(_a, _b, _c, _mode)
            assert _k == len(SEED_FILES) and _n == len(_ids) and np.isfinite(_new['neural_score'].to_numpy(dtype=float)).all()
        print('SEEDS SMOKE ok: files', len(SEED_FILES), [Path(_f).name for _f in SEED_FILES], 'mode', SEEDS_MODE, 'molecules', _n,
              'score_0 head', [round(float(_v), 3) for _v in _c.score_0.head(4)], 'score spread across seeds',
              round(float(_c[[f'score_{_i}' for _i in range(_k)]].std(axis=1).mean()), 3), flush=True)
    except Exception as _e:
        print('SEEDS SMOKE failed:', repr(_e), flush=True)
'''


def dataset():
    d = ROOT / "artifacts/kaggle/scorer_seeds_dataset"
    d.mkdir(parents=True, exist_ok=True)
    info = {}
    for s in SEEDS:
        src = WORK / f"seed_{s}"
        shutil.copy2(src / "final_model.pt", d / f"scorer_seed_{s}.pt")
        info[str(s)] = json.loads((src / "training_result.json").read_text())
    (d / "seeds_info.json").write_text(json.dumps(dict(
        recipe="kit sanpier/casmi-spectrum-model-v1 (Apache-2.0), config of popwenman/casmi26-scorer-train-v80: epochs 80, competition train only",
        split_seed=20261023, note="final models: refit on all train structures for best_epoch epochs", seeds=info), indent=1))
    (d / "dataset-metadata.json").write_text(json.dumps(dict(
        title="casmi26-scorer-seeds", id=DATASET, licenses=[dict(name="apache-2.0")]), indent=1))
    print(d, sorted(p.name for p in d.iterdir()))


def kernel(mode, base="net"):
    suffix, sbase = MODES[mode], BASE
    if base == "t495a":      # §142: поверх лучшего кернела (база 0.495 + слой атласа, 0.501)
        suffix, sbase = {"half": "t495ah", "equal": "t495as"}[mode], "fork_ml492_t495a_kernel"
    else:
        assert base == "net", base
    slug = f"casmi26-fork-ml492-{suffix}"
    sdir, ddir = ROOT / "artifacts/kaggle" / sbase, ROOT / "artifacts/kaggle" / f"fork_ml492_{suffix}_kernel"
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("BUNDLE = materialise_sources()")]
    assert len(hit) == 1, hit
    i = hit[0]
    s = srcs[i]
    a = "BUNDLE = materialise_sources()\n"
    b = "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
    assert s.count(a) == 1 and s.count(b) == 1
    s = s.replace(a, a + "if not RUN_PIPELINE:\n    seeds_smoke(BUNDLE)\n").replace(b, b + "        seeds_apply()\n")
    compile(s, "run_cell", "exec")
    nb["cells"][i]["source"] = s.splitlines(keepends=True)
    cell = CELL.replace("__MODE__", repr(mode)).replace("__RUNNER__", repr((ROOT / "scripts/kaggle_seeds_scores.py").read_text()))
    compile(cell, "seeds_cell", "exec")
    nb["cells"].insert(i, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True)
    meta["dataset_sources"] = [d for d in meta["dataset_sources"] if d != DATASET] + [DATASET]
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "private", meta["is_private"], "internet", meta["enable_internet"], "mode", mode)


if __name__ == "__main__":
    dataset() if sys.argv[1] == "dataset" else kernel(*sys.argv[1:3])
