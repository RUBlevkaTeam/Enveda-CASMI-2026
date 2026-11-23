"""Считывание «канал PubChem вне итогового списка» на лучшей базе k505a (EXPERIMENTS §190, внешний разбор 23.11).

  .venv/bin/python scripts/make_fork_pcnew.py      # → artifacts/kaggle/fork_ml492_k505apc_kernel (kratosyan/casmi26-fork-ml492-k505apc)

Исходник — ноутбук k505a (0.510) без изменений + последняя ячейка: ответ молекулы = кандидаты канала PubChem базы (pc_lists.json, до 25, в
порядке канала), ключей которых нет в итоговых 25; если таких нет — CCO. Счёт × 127 = Σ 1/место ответов, которые канал нашёл, а слияние
выбросило (в том числе в списках с library_max ≥ 0.9, где база канал не подмешивает). Не финал.
Сторож: нет pc_lists.json, покрыто меньше половины молекул или исключение → остаётся ответ базы (≈ 0.510), а не CCO.
"""
import json
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
CELL = r'''# ── kratosyan (EXPERIMENTS §190): readout - PubChem-channel candidates that are absent from the final list; failure keeps the base answer ──
import json as _jpc, time as _tpc, os as _opc


def _pcn_keys(x, taut, cache):
    """(plain InChIKey14, tautomer key or None); both are kept so that a switch of the mode never makes a listed structure look new."""
    from rdkit import Chem as _c
    if x not in cache:
        m = _c.MolFromSmiles(x)
        cache[x] = [None if m is None else _c.MolToInchiKey(m)[:14], None, False]
    r = cache[x]
    if taut and not r[2] and r[0] is not None:
        r[2] = True
        m = _c.MolFromSmiles(x)
        try:
            if m.GetNumHeavyAtoms() <= 70:
                from rdkit.Chem.MolStandardize import rdMolStandardize as _ms
                _c.RemoveStereochemistry(m)      # the metric strips stereo before the tautomer step
                r[1] = _c.MolToInchiKey(_ms.TautomerEnumerator().Canonicalize(m))[:14]
        except Exception:
            r[1] = None
    return r[0], r[1]


def _pcn_rows(sub, pc, budget_s=1800.0):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0, cache, rows, n, plain = _tpc.time(), {}, [], 0, 0
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        taut = _tpc.time() - t0 < budget_s           # one mode per molecule
        plain += not taut
        seen = set()
        for x in str(v).split(';'):
            if x:
                seen.update(k for k in _pcn_keys(x, taut, cache) if k)
        new = []
        for x in ((pc.get(m) or {}).get('pc') or []):
            ks = [k for k in _pcn_keys(x, taut, cache) if k]
            if ks and not any(k in seen for k in ks):
                seen.update(ks)
                new.append(x)
        n += bool(new)
        rows.append(';'.join(new[:25]) or 'CCO')
    print('PCNEW molecules keyed without the tautomer step:', plain, flush=True)
    return rows, n, round(_tpc.time() - t0)


try:
    if PIPELINE_DONE or IS_RERUN:
        _pc = _jpc.load(open(ROOT / 'pc_lists.json'))
        _sb = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _cov = sum(bool((_pc.get(str(m)) or {}).get('pc')) for m in _sb.molecule_id)
        if _cov < 0.5 * len(_sb):
            print('PCNEW SENTINEL: channel lists for', _cov, 'of', len(_sb), '-> base submission kept', flush=True)
        else:
            _rw, _nn, _sec = _pcn_rows(_sb, _pc)
            assert len(_rw) == len(_sb) and all(1 <= len(r.split(';')) <= 25 for r in _rw)
            _sb.to_csv(ROOT / 'submission_full.csv', index=False)
            _sb.assign(smiles=_rw).to_csv(ROOT / 'submission.pcn.tmp', index=False)
            _opc.replace(ROOT / 'submission.pcn.tmp', ROOT / 'submission.csv')
            print('PCNEW APPLIED lists with channel', _cov, 'rows with new candidates', _nn, 'seconds', _sec, flush=True)
    else:
        _d = pd.DataFrame(dict(molecule_id=['a', 'b', 'c'], smiles=['CCO;CC(=O)C', 'c1ccccc1', 'C']))
        _rw, _nn, _sec = _pcn_rows(_d, {'a': {'pc': ['CC(C)=O', 'CCN', 'OCC']}, 'b': {'pc': ['C1=CC=CC=C1']}})
        assert _rw == ['CCN', 'CCO', 'CCO'], _rw
        _rw2, _, _ = _pcn_rows(_d, {'a': {'pc': ['CC(C)=O', 'CCN', 'OCC']}}, budget_s=-1.0)
        assert _rw2 == ['CCN', 'CCO', 'CCO'], _rw2
        print('PCNEW SMOKE ok', _rw, 'pc_lists.json present', _opc.path.exists(ROOT / 'pc_lists.json'), flush=True)
except Exception as _e:
    print('PCNEW failed -> base submission kept:', repr(_e), flush=True)
'''


def main():
    slug = "casmi26-fork-ml492-k505apc"
    nb = json.loads((A / "fork_ml492_k505a_kernel/casmi26-fork-ml492-k505a.ipynb").read_text())
    meta = json.loads((A / "fork_ml492_k505a_kernel/kernel-metadata.json").read_text())
    compile(CELL, "cell", "exec")
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL.splitlines(keepends=True)))
    d = A / "fork_ml492_k505apc_kernel"
    d.mkdir(exist_ok=True)
    out = d / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    assert out.stat().st_size < 1_048_576
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, out.stat().st_size, "private", meta["is_private"])


if __name__ == "__main__":
    main()
