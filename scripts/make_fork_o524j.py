"""o524j = o524s + судья яруса VT (GLACIER + ICEBERG + место автора, идея 1б, EXPERIMENTS §229 / §233).

  .venv/bin/python scripts/make_fork_o524j.py      # artifacts/kaggle/fork_o524j_kernel

Отдельная последняя ячейка (как o524w, §232): входы всех слоёв o524s не меняются. Для каждой записи яруса (vt_lists.json) в итоговом
списке находятся «слоты яруса» — места 2–25, где стоит кандидат яруса с ключом не из tower_keys (его вставил ярус). Судья стенда §229
(лучший там, gl+ice · w 1: +4 первых, 0 потерь на 15 молекулах) упорядочивает все кандидаты яруса: −log(1 + место автора) +
z(GL) + z(ICE) (z по кандидатам яруса со скором, при < 3 скорах — 0); новые кандидаты яруса в порядке судьи, кроме уже стоящих в
списке вне слотов, занимают слоты по порядку. Место 1 и все остальные места не трогаются. GL и ICE — те же обёртки, что e160 (модули
`fuse` / `gl_fuse` уже на sys.path), входы — build_ice_input(test, кандидаты яруса) (только [M+H]+ / [M+Na]+, как на стенде).
В коммите (видимый тест) — самопроверка без записи в submission.csv (ошибка → падение коммита); в скрытом прогоне ошибка любой молекулы
→ её список без изменений, ошибка ячейки → файл без изменений. Бюджет GL / ICE — не больше 900 с каждому и не дальше 8.75 ч сессии.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/kaggle/fork_o524s_kernel"
OUT = ROOT / "artifacts/kaggle/fork_o524j_kernel"

CELL = r'''# ── kratosyan (EXPERIMENTS §233): GLACIER + ICEBERG judge for the virtual-tier slots (author rank + z(GL) + z(ICE)), applied after every other layer ──
VTJ_W = 1.0
def _vtj(work='/kaggle/working'):
    import json as _j, os as _o, sys as _s, time as _t, math as _m
    import numpy as _np, pandas as _p
    t0 = _t.time()
    rerun = bool(globals().get('IS_RERUN'))
    sp = _o.path.join(work, 'submission.csv')
    sub = _p.read_csv(sp, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    R = _j.load(open(_o.path.join(work, 'vt_lists.json')))
    lists = {str(m): [t for t in x.split(';') if t][:25] for m, x in zip(sub.molecule_id, sub.smiles)}
    # slots: ranks 2-25 holding a tier candidate the tier itself added (key not among the keys of the list it was given)
    added = None                               # review: only candidates the tier cell itself put into the list (before_vt -> pre_overlay)
    pb, pa = _o.path.join(work, 'submission_before_vt.csv'), _o.path.join(work, 'submission_pre_overlay.csv')
    if _o.path.exists(pb) and _o.path.exists(pa):
        b0 = {str(m): set(x.split(';')) for m, x in _p.read_csv(pb, dtype=str, keep_default_na=False).values}
        added = {str(m): set(x.split(';')) - b0.get(str(m), set()) for m, x in _p.read_csv(pa, dtype=str, keep_default_na=False).values}
    slots, cands = {}, {}
    for m, d in R.items():
        L = lists.get(str(m))
        if not L or not d.get('smiles'):
            continue
        have = {k for k in (d.get('tower_keys') or []) if k}
        newset = {s for s, k in zip(d['smiles'], d['keys']) if k and k not in have}
        if added is not None:
            newset &= added.get(str(m), set())
        sl = [i for i, t in enumerate(L) if i >= 1 and t in newset]
        if sl:
            slots[str(m)] = sl; cands[str(m)] = list(d['smiles'][:50])
    info = dict(rerun=rerun, records=len(R), with_slots=len(slots), slots=sum(len(v) for v in slots.values()))
    if not slots:
        print('[vtj] no tier slots:', _j.dumps(info), flush=True); return
    import fuse as _ice_fuse, gl_fuse as _gl_fuse
    ice_pkg, gl_pkg = _o.path.dirname(_ice_fuse.__file__), _o.path.dirname(_gl_fuse.__file__)
    comp = globals().get('COMP')               # as e160: COMP if set, else the competition's test.parquet below /kaggle/input
    tp = _o.path.join(str(comp), 'test.parquet') if comp is not None else ''
    if not _o.path.isfile(tp):
        import glob as _g
        tp = sorted([q for q in _g.glob('/kaggle/input/**/test.parquet', recursive=True) if 'sample_submission' not in q],
                    key=lambda q: ('mass-spectra' not in q.lower(), len(q)))[0]
    info['test'] = tp
    test = _p.read_parquet(tp)
    items = _ice_fuse.build_ice_input(test, cands, covered_only=True)
    info['with_spectra'] = sum(bool(it['spectra']) for it in items)
    _t0 = globals().get('NB_T0')
    left = (8.75 * 3600 - (_t.time() - float(_t0)) - 600) if _t0 else 3600.0
    bgt = min(900.0, (left - 120) / 2.0) if rerun else 300.0
    info['budget_s'] = round(bgt)
    if bgt < 60:
        print('[vtj] session nearly over: judge skipped', _j.dumps(info), flush=True); return
    dev = 'cuda'
    try:
        import torch as _tc
        dev = 'cuda' if _tc.cuda.is_available() else 'cpu'
        if dev == 'cuda': _tc.cuda.empty_cache()
    except Exception:
        pass
    site = _o.path.join(work, 'ice_site')
    jw = _o.path.join(work, 'vtj_work'); _o.makedirs(jw, exist_ok=True)
    if _o.path.isfile(_o.path.join(site, '.ice_site_ok')):
        ice = _ice_fuse.run_ice(ice_pkg, items, workdir=_o.path.join(jw, 'ice'), device=dev, budget_s=bgt, site=site)
        gl = _gl_fuse.run_gl(gl_pkg, items, workdir=_o.path.join(jw, 'gl'), device=dev, budget_s=bgt, site=site, wheels=_o.path.join(ice_pkg, 'wheels'))
    else:
        import tempfile as _tf
        with _tf.TemporaryDirectory(prefix='vtj-ice-', dir=work) as stg:
            xa = _v9_stage_ice_pkg(ice_pkg, stg, '/kaggle/input')
            ice = _ice_fuse.run_ice(stg, items, workdir=_o.path.join(jw, 'ice'), device=dev, budget_s=bgt, site=site, extra_args=xa)
            gl = _gl_fuse.run_gl(gl_pkg, items, workdir=_o.path.join(jw, 'gl'), device=dev, budget_s=bgt, site=site, wheels=_o.path.join(stg, 'wheels'), extra_args=xa)
    ice, gl = ice or {}, gl or {}
    def z(dd, lst):
        v = _np.array([dd.get(s) if isinstance(dd.get(s), (int, float)) and _m.isfinite(dd.get(s)) else _np.nan for s in lst], float)
        ok = _np.isfinite(v)
        if ok.sum() < 3:
            return _np.zeros(len(lst)), 0
        return _np.where(ok, (v - _np.nanmean(v)) / (_np.nanstd(v) + 1e-9), 0.0), int(ok.sum())
    def judge(m, L):
        d = R[m]; T = cands[m]
        zg, ng = z(gl.get(m) or {}, T); zi, ni = z(ice.get(m) or {}, T)
        if ng == 0 and ni == 0:
            return L, False
        sc = -_np.log1p(_np.arange(len(T))) + VTJ_W * (zg + zi)
        order = [T[i] for i in _np.argsort(-sc, kind='stable')]
        have = {k for k in (d.get('tower_keys') or []) if k}
        key = dict(zip(d['smiles'], d['keys']))
        sl = slots[m]; fixed = {t for i, t in enumerate(L) if i not in set(sl)}
        pick = [s for s in order if key.get(s) and key[s] not in have and s not in fixed][:len(sl)]
        assert len(pick) == len(sl), (m, len(pick), len(sl))
        M = list(L)
        for i, s in zip(sl, pick):
            M[i] = s
        assert M[0] == L[0] and len(M) == len(L) and len(set(M)) == len(M) and all(t and ';' not in t for t in M), M[:3]
        assert [t for i, t in enumerate(M) if i not in set(sl)] == [t for i, t in enumerate(L) if i not in set(sl)]
        return M, True
    out, n_sc, n_ch, n_top = [], 0, 0, 0
    for m, x in zip(sub.molecule_id.astype(str), sub.smiles):
        L = lists[m]
        if m not in slots:
            out.append(x); continue
        try:
            M, scored = judge(m, L)
        except Exception as e:                 # rerun: one molecule's failure costs that molecule only; commit: raise
            if not rerun:
                raise
            print('[vtj] molecule skipped', m, repr(e)[:160], flush=True); M, scored = L, False
        n_sc += scored; n_ch += M != L; n_top += (M[slots[m][0]] != L[slots[m][0]])
        out.append(';'.join(M))
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    assert all(a.split(';')[0] == b.split(';')[0] for a, b in zip(res.smiles, sub.smiles))
    info.update(scored=n_sc, changed=n_ch, top_slot_changed=n_top,
                ice_mols=sum(1 for v in ice.values() if isinstance(v, dict) and any(x is not None for x in v.values())),
                gl_mols=sum(1 for v in gl.values() if isinstance(v, dict) and any(x is not None for x in v.values())),
                seconds=round(_t.time() - t0, 1))
    info['added_files'] = added is not None
    if not rerun:
        assert n_sc > 0 and info['ice_mols'] > 0 and info['gl_mols'] > 0, info   # review: the judges must really score in the commit
        res.to_csv(_o.path.join(work, 'vtj_dryrun.csv'), index=False)
        print('[vtj] commit self-test ok (submission.csv unchanged):', _j.dumps(info), flush=True)
        return
    sub.to_csv(_o.path.join(work, 'submission_pre_vtj.csv'), index=False)
    res.to_csv(sp + '.vtj_tmp', index=False); _o.replace(sp + '.vtj_tmp', sp)
    print('[vtj] applied:', _j.dumps(info), flush=True)


try:
    _vtj()
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[vtj] failed in the scoring rerun: submission.csv kept', flush=True)
'''


def main():
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text())
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    compile(CELL, "vtj", "exec")
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "casmi26-fork-o524j.ipynb"
    f.write_text(json.dumps(nb, ensure_ascii=False))
    assert f.stat().st_size < 1_048_576, f.stat().st_size
    meta.update(id="kratosyan/casmi26-fork-o524j", title="casmi26-fork-o524j", code_file=f.name, is_private=True)
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f, f.stat().st_size, len(nb["cells"]))


if __name__ == "__main__":
    main()
