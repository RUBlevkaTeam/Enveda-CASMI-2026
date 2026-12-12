"""o524w = o524s + ярус VT в «слабой» страте блоком на места 2–9, лидер не трогается (идея 1 третьего разбора, EXPERIMENTS §232).

  .venv/bin/python scripts/make_fork_o524w.py      # artifacts/kaggle/fork_o524w_kernel

Отдельная последняя ячейка (после всех слоёв o524s, ревью 12.12: вставка внутри ячейки яруса меняла бы входы e160 / ICE / GL и swap).
Слабые молекулы — `_weak_group` (только положительные спектры, библиотека < 0.825, ExtLib не менял лидера). Для них из vt_lists.json
берутся кандидаты яруса, чей ключ не среди tower_keys (список, данный ярусу; у слабых молекул ярус его не менял, дальше — только
перестановки) и чьего SMILES нет в итоговом списке; первые 8 встают на места 2–9, лидер и порядок остальных сохраняются, длина ≤ 25.
Списки, где лидера сменил атлас (как в ячейке §213 / §215), и молекулы без записи яруса не трогаются. В коммите (видимый тест) —
самопроверка на всех записях яруса без записи в submission.csv (ошибка → падение коммита); в скрытом прогоне ошибка → файл без изменений.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/kaggle/fork_o524s_kernel"
OUT = ROOT / "artifacts/kaggle/fork_o524w_kernel"

CELL = r'''# ── kratosyan (EXPERIMENTS §232): virtual-tier block at ranks 2-9 in the weak stratum (leader kept), applied after every other layer ──
WEAK_POS = list(range(2, 10))
def _vtw(work='/kaggle/working'):
    import json as _j, os as _o, time as _t
    import pandas as _p
    t0 = _t.time()
    rerun = bool(globals().get('IS_RERUN'))
    sp = _o.path.join(work, 'submission.csv')
    sub = _p.read_csv(sp, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    R = _j.load(open(_o.path.join(work, 'vt_lists.json')))
    weak = set(_weak_group(work))
    al = set()
    p0, p1 = _o.path.join(work, 'submission_pre_alead.csv'), _o.path.join(work, 'alead', 'submission_alead.csv')
    if _o.path.exists(p0) and _o.path.exists(p1):
        o = dict(_p.read_csv(p0, dtype=str, keep_default_na=False).values)
        al = {str(m) for m, x in _p.read_csv(p1, dtype=str, keep_default_na=False)[['molecule_id', 'smiles']].values if o.get(m, x).split(';')[0] != x.split(';')[0]}
    def ins(L, d):
        have = {k for k in (d.get('tower_keys') or []) if k}
        ls = set(L)
        new = [s for s, k in zip(d['smiles'], d['keys']) if k and k not in have and s not in ls]
        M = list(L)
        for p, s in zip(WEAK_POS, new):
            M.insert(min(p - 1, len(M)), s)
        M = M[:25]
        assert M and M[0] == L[0] and len(set(M)) == len(M) and all(t and ';' not in t for t in M), M[:3]
        return M
    out, n_rec, n_ch = [], 0, 0
    for m, x in zip(sub.molecule_id.astype(str), sub.smiles):
        L = [t for t in x.split(';') if t][:25]
        d = R.get(m)
        take = (m in weak and m not in al and d is not None and L) if rerun else (d is not None and L)   # commit: self-test on every record
        if not take:
            out.append(x); continue
        n_rec += 1
        try:
            M = ins(L, d)
        except Exception as e:                 # rerun: one molecule's failure costs that molecule only; commit: raise
            if not rerun:
                raise
            print('[vtw] molecule skipped', m, repr(e)[:120], flush=True); M = L
        n_ch += M != L
        out.append(';'.join(M))
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    info = dict(rerun=rerun, weak=len(weak), atlas_kept=len(al), records=len(R), applied=n_rec, changed=n_ch, seconds=round(_t.time() - t0, 1))
    if not rerun:
        res.to_csv(_o.path.join(work, 'vtw_dryrun.csv'), index=False)
        print('[vtw] commit self-test ok (submission.csv unchanged):', _j.dumps(info), flush=True)
        return
    sub.to_csv(_o.path.join(work, 'submission_pre_vtw.csv'), index=False)
    res.to_csv(sp + '.vtw_tmp', index=False); _o.replace(sp + '.vtw_tmp', sp)
    print('[vtw] applied:', _j.dumps(info), flush=True)


try:
    _vtw()
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[vtw] failed in the scoring rerun: submission.csv kept', flush=True)
'''


def main():
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text())
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    compile(CELL, "vtw", "exec")
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "casmi26-fork-o524w.ipynb"
    f.write_text(json.dumps(nb, ensure_ascii=False))
    assert f.stat().st_size < 1_048_576, f.stat().st_size
    meta.update(id="kratosyan/casmi26-fork-o524w", title="casmi26-fork-o524w", code_file=f.name, is_private=True)
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f, f.stat().st_size, len(nb["cells"]))


if __name__ == "__main__":
    main()
