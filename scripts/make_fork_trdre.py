"""Проба двух поисков «знакомой молекулы» в train поверх базы t495 (EXPERIMENTS §141).

  .venv/bin/python scripts/make_fork_trdre.py probe    # оба поиска вместе   → kratosyan/casmi26-fork-ml492-trdre
  .venv/bin/python scripts/make_fork_trdre.py probe_tr # только поиск EXP317 → kratosyan/casmi26-fork-ml492-trdret
  .venv/bin/python scripts/make_fork_trdre.py probe_dre # только DreaMS      → kratosyan/casmi26-fork-ml492-trdred

Два чужих приёма из публичных ноутбуков 19.11 (`artifacts/pubnb_1119`):
- TR — ячейка «EXP317 train-spectrum class-1 retrieval» (ноутбук moranzavdi/casmi26-v147-t495-trainret, она же в
  adityaraj0612/casmi26-exp320-sovereign-0498-apex): спектр train с предшественником в 10 ppm, той же полярностью и косинусом ≥ 0.98
  ставит свою структуру первой (если её нет в списке — только при косинусе ≥ 0.995). Функция вложена без изменений и запускается на
  копии submission.csv во временной папке.
- DRE — поиск по эмбеддингам DreaMS (идея ноутбука moranzavdi/casmi26-v151-dreams-r1; его справочник — закрытый датасет, поэтому
  здесь свой поиск по открытому `hengck23/hengck23-dreams-enveda-casmi26`: модель, код предобработки и эмбеддинги 1 153 785 спектров
  Enveda-180 из train). Пороги те же, что у автора: сходство лучшей структуры ≥ 0.8, отрыв от второй структуры ≥ 0.05, совпадения
  ≥ 0.9995 считаются копиями и не учитываются, списки с library_max ≥ 0.9 не трогаются.

Проба: молекуле, у которой хотя бы один поиск предлагает лидера, отличного от лидера базы (по ключу метрики), отдаётся только этот
новый лидер; остальным — `CCO`. Счёт × 127 = число верных новых лидеров. Сбой оставляет ответ базы (счёт ≈ 0.495 — отличим от пробы).
В быстром коммите — смоук на видимом тесте: DreaMS без отсева копий должен вернуть сходство ≈ 1 (тот же спектр лежит в train), TR на
копии заглушки должен сменить лидера почти везде.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_ml492_t495_kernel"
SRC_NB = ROOT / "artifacts/pubnb_1119/casmi26-v147-t495-trainret/casmi26-v147-t495-trainret.ipynb"
OUT = {"probe": "trdre", "probe_tr": "trdret", "probe_dre": "trdred"}
DREAMS = "hengck23/hengck23-dreams-enveda-casmi26"

CELL = r'''# ── kratosyan (EXPERIMENTS §141): probe of two "known molecule" retrievals — train cosine (EXP317) and DreaMS embeddings ──
import os as _otd, glob as _gtd, shutil as _shtd, time as _ttd, tempfile as _tftd, json as _jtd
import numpy as np, pandas as pd
TD_MODE = __MODE__
TD_SIM, TD_MARGIN, TD_DUP, TD_LIB = 0.8, 0.05, 0.9995, 0.9
TD_TR_SRC = __TRSRC__      # public cell EXP317 (function only), unchanged


def _td_key(s, _c={}):
    if s not in _c:
        try:
            from rdkit import Chem
            from rdkit.Chem.MolStandardize import rdMolStandardize
            m = Chem.MolFromSmiles(s)
            if m is not None:
                Chem.RemoveStereochemistry(m)      # the metric strips stereo BEFORE the tautomer step (casmi._official_metric)
            _c[s] = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14] if m is not None else None
        except Exception:
            _c[s] = None
    return _c[s]


def _td_train_ret(sub_path):
    """EXP317 on a copy of the answer file: {molecule_id: new leader} where its leader differs from the input leader."""
    ns = {}
    exec(compile(TD_TR_SRC, 'exp317_train_ret', 'exec'), ns)
    tmp = _tftd.mkdtemp(prefix='td_tr_')
    _shtd.copy(sub_path, _otd.path.join(tmp, 'submission.csv'))
    ns['_train_retrieval_k14'](work=tmp)
    a = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    b = pd.read_csv(_otd.path.join(tmp, 'submission.csv'), dtype=str, keep_default_na=False)
    assert a.molecule_id.tolist() == b.molecule_id.tolist()
    out = {}
    for mid, x, y in zip(a.molecule_id.astype(str), a.smiles, b.smiles):
        x0, y0 = x.split(';')[0], y.split(';')[0]
        if y0 and y0 != x0 and _td_key(y0) is not None and _td_key(y0) != _td_key(x0):
            out[mid] = y0
    _shtd.rmtree(tmp, ignore_errors=True)
    return out


def _td_dreams(test_path, mids=None, dup=TD_DUP):
    """DreaMS retrieval over the Enveda-180 train spectra: {molecule_id: (smiles, best similarity, margin to the second structure)}."""
    import torch, importlib.util
    hits = sorted(_gtd.glob('/kaggle/input/**/embedding_model_state_dict.pt', recursive=True), key=len)
    hits = [p for p in hits if 'hengck23' in p.lower()] or hits
    mdir = _otd.path.dirname(hits[0])
    spec = importlib.util.spec_from_file_location('td_dreams_minimal', _otd.path.join(mdir, 'dreams_minimal_model.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    q = pd.read_parquet(test_path, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz'])
    q['molecule_id'] = q.molecule_id.astype(str)
    if mids is not None:
        q = q[q.molecule_id.isin(set(mids))]
    X, own = [], []
    for r in q.itertuples(index=False):
        try:
            X.append(mod.preprocess_spectrum(np.asarray(r.ms2_mzs, np.float32), np.asarray(r.ms2_normalized_intensities, np.float32), float(r.precursor_mz)))
            own.append(r.molecule_id)
        except Exception:
            pass
    assert X, 'no usable spectra'
    X = np.stack(X)
    model = mod.load_model(_otd.path.join(mdir, 'embedding_model_state_dict.pt'), device=dev)
    E = np.concatenate([mod.embed_preprocessed(model, X[i:i + 256]) for i in range(0, len(X), 256)]).astype(np.float32)
    del model
    idx = pd.read_parquet(_otd.path.join(mdir, 'Enveda180_DreaMS_index.parquet'), columns=['normalized_smiles'])
    codes, uniq = pd.factorize(idx.normalized_smiles)
    R = np.load(_otd.path.join(mdir, 'Enveda180_DreaMS_embeddings.npy'), mmap_mode='r')
    assert R.shape[0] == len(idx) and R.shape[1] == E.shape[1], (R.shape, len(idx), E.shape)
    with torch.inference_mode():
        Q = torch.nn.functional.normalize(torch.tensor(E, device=dev), dim=1)
        inv = torch.tensor(codes, device=dev, dtype=torch.long)
        best = torch.full((len(Q), len(uniq)), -1e9, device=dev)
        STEP, QS = 32768, 256
        for lo in range(0, R.shape[0], STEP):
            r = torch.nn.functional.normalize(torch.tensor(np.asarray(R[lo:lo + STEP], dtype=np.float32), device=dev), dim=1)
            ix = inv[lo:lo + STEP]
            for a in range(0, len(Q), QS):
                s = Q[a:a + QS] @ r.T
                s = torch.where(s >= dup, torch.full_like(s, -1e9), s)
                best[a:a + QS].scatter_reduce_(1, ix.unsqueeze(0).expand(s.shape[0], -1).contiguous(), s, reduce='amax', include_self=True)
        own = np.asarray(own)
        out = {}
        for mid in pd.unique(own):
            rows = torch.tensor(np.where(own == mid)[0], device=dev)
            v, i = torch.topk(best[rows].max(0).values, 2)
            out[str(mid)] = (str(uniq[int(i[0])]), float(v[0]), float(v[0] - v[1]))
    del best, Q, inv
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return out


def _td_run():
    sub_p = str(ROOT / 'submission.csv')
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    lead = {str(m): s.split(';')[0] for m, s in zip(sub.molecule_id, sub.smiles)}
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib = ev.groupby(ev.molecule_id.astype(str)).library_max.max().to_dict()
    new_tr, new_dre, rep = {}, {}, {}
    if TD_MODE in ('probe', 'probe_tr'):
        try:
            new_tr = _td_train_ret(sub_p)
        except Exception as e:
            rep['tr_error'] = repr(e)
            if TD_MODE == 'probe_tr':
                raise
    if TD_MODE in ('probe', 'probe_dre'):
        try:
            free = [m for m in lead if float(lib.get(m, 0.0)) < TD_LIB]
            for m, (smi, sim, gap) in _td_dreams(str(COMP / 'test.parquet'), free).items():
                if sim >= TD_SIM and gap >= TD_MARGIN and _td_key(smi) is not None and _td_key(smi) != _td_key(lead[m]):
                    new_dre[m] = smi
        except Exception as e:
            rep['dre_error'] = repr(e)
            if TD_MODE == 'probe_dre':
                raise
    if TD_MODE == 'probe':      # 20.11 (§149): both branches must finish, otherwise a zero would not close the failed one
        assert 'tr_error' not in rep and 'dre_error' not in rep, rep
    new = {}
    for m in sub.molecule_id.astype(str):      # TR's leader first; DreaMS's leader second when it is another structure (used to be overwritten)
        c = [new_tr[m]] if m in new_tr else []
        if m in new_dre and (not c or _td_key(new_dre[m]) != _td_key(c[0])):
            c.append(new_dre[m])
        if c:
            new[m] = ';'.join(c)
    rep['dre_second'] = sum(';' in v for v in new.values())
    out = sub.copy()
    out['smiles'] = [new.get(str(m), 'CCO') for m in sub.molecule_id]
    assert len(out) == len(sub) and out.smiles.str.len().gt(0).all()
    _shtd.copy(sub_p, str(ROOT / 'submission_pre_trdre.csv'))
    out.to_csv(sub_p + '.td.tmp', index=False)
    _otd.replace(sub_p + '.td.tmp', sub_p)
    rep.update(mode=TD_MODE, molecules=len(sub), tr_new=len(new_tr), dre_new=len(new_dre), both=len(set(new_tr) & set(new_dre)), total=len(new))
    print('TRDRE APPLIED', _jtd.dumps(rep), flush=True)


def _td_smoke():
    t0 = _ttd.time()
    t = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id'])
    mids = [str(m) for m in pd.unique(t.molecule_id)[:6]]
    rep = {}
    if TD_MODE in ('probe', 'probe_dre'):
        d = _td_dreams(str(COMP / 'test.parquet'), mids, dup=2.0)       # copies are kept: the same spectrum is in train
        rep['dre_sims'] = [round(d[m][1], 4) for m in mids if m in d]
        rep['dre_gaps'] = [round(d[m][2], 4) for m in mids if m in d]
        d2 = _td_dreams(str(COMP / 'test.parquet'), mids)                # copies dropped, as in the scoring run
        rep['dre_sims_nodup'] = [round(d2[m][1], 4) for m in mids if m in d2]
        rep['dre_same_structure'] = int(sum(_td_key(d[m][0]) == _td_key(d2[m][0]) for m in mids if m in d and m in d2))
        assert len(rep['dre_sims']) == len(mids) and min(rep['dre_sims']) > 0.99, rep
    if TD_MODE in ('probe', 'probe_tr'):
        sp = str(ROOT / 'submission.csv')
        if _otd.path.exists(sp):
            rep['tr_new_on_placeholder'] = len(_td_train_ret(sp))
        else:
            rep['tr_new_on_placeholder'] = 'no submission.csv'
    assert _td_key('CCO') == 'LFQSCWFLJHTTHZ'
    print('TRDRE SMOKE ok', _jtd.dumps(rep), 'seconds', round(_ttd.time() - t0), flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _td_run()
    else:
        _td_smoke()
except Exception as _e:
    import traceback as _trtd
    _trtd.print_exc()
    print('TRDRE failed -> base submission kept:', repr(_e), flush=True)
'''


def main(kind):
    suffix = OUT[kind]
    slug = f"casmi26-fork-ml492-{suffix}"
    sdir, ddir = ROOT / "artifacts/kaggle" / BASE, ROOT / "artifacts/kaggle" / f"fork_ml492_{suffix}_kernel"
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    pub = [("".join(c["source"])) for c in json.loads(SRC_NB.read_text())["cells"] if c["cell_type"] == "code"]
    tr = [s for s in pub if s.startswith("# ===== EXP317: ULTRA-FAST 2-PASS INCHIKEY-14 TRAIN-SPECTRUM")]
    assert len(tr) == 1, len(tr)
    cut = tr[0].index("\ntry:\n    _train_retrieval_k14()")
    tr_src = tr[0][:cut] + "\n"
    assert "def _train_retrieval_k14(" in tr_src and "_train_retrieval_k14()" not in tr_src
    compile(tr_src, "exp317", "exec")
    cell = CELL.replace("__MODE__", repr(kind)).replace("__TRSRC__", repr(tr_src))
    compile(cell, "trdre_cell", "exec")
    last = max(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
    assert "".join(nb["cells"][last]["source"]).startswith("# ── H-A-130 s5: P5 tail"), "".join(nb["cells"][last]["source"])[:60]
    nb["cells"].insert(last + 1, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False,
                dataset_sources=meta["dataset_sources"] + [DREAMS])
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, out.stat().st_size // 1024, "КБ; cells", len(nb["cells"]), "private", meta["is_private"], "mode", kind, "datasets", len(meta["dataset_sources"]))


if __name__ == "__main__":
    main(sys.argv[1])
