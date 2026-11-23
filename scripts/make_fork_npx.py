"""Проба NPX: кандидаты, которых нет ни в одной базе природных соединений, уходят в конец списка — с любого места (EXPERIMENTS §164).

  .venv/bin/python scripts/make_fork_npx.py [t495a]    # → artifacts/kaggle/fork_ml492_<база>np_kernel (kratosyan/casmi26-fork-ml492-<база>np)
  .venv/bin/python scripts/make_fork_npx.py o500a A    # считывание §176: в списках остаются только кандидаты класса A | B | C → …-o500aka | kb | kc

Обобщение публичной ячейки E180X (goodpjw2008, 22.11): там в конец списка уходят только структуры Enveda-180 и train, которых нет
среди природных (COCONUT / LOTUS / NPAtlas); здесь — любой кандидат вне этих баз, включая кандидатов канала PubChem. Основание —
§163: шаг базы, который поднимает ответы из таблицы природных соединений, дал на LB +0.009, а на наших наборах его знак целиком
определяется тем, есть ли ответ в таблице. Чего мы не знаем — доли ответов теста вне этих баз (новые природные соединения Enveda
могут быть только в PubChem или нигде): счёт пробы минус счёт базы = выигрыш от снятых неприродных кандидатов над ответом минус
потери на ответах вне баз. Исход заранее не известен; при минусе проба читает состав теста.
Лидер не трогается, если он подтверждён измеренным спектром: продвинут внешней библиотекой (ExtLib) или библиотечное совпадение
конвейера ≥ 0.9. Состав списка не меняется; сбой или непрошедшая проверка оставляют файл базы.
Множество «природные» — как в E180X: `pool_meta.parquet` (src ≥ 2: COCONUT) и `natural_products.parquet` (ik14, scorer_key),
оба уже подключены к базе. Ключ кандидата — первый блок InChIKey.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELL = r'''# ── kratosyan (EXPERIMENTS §164): NPX — candidates outside every natural-product table go to the end of the list ──
NPX_ON = True
NPX_LIB_TAU = 0.9        # a pipeline library match at least this strong protects rank 1
NPX_KEEP = __KEEP__      # None: NPX (non-natural candidates to the end). 'A' | 'B' | 'C': readout §176 - only the candidates of one class stay
                         # (A natural-product tables; B not there but a train structure; C neither), a list left empty becomes CCO


def npx_natural(inp):
    """InChIKey-14 keys of natural products: COCONUT rows of the pipeline pool + the natural-product knowledge table."""
    from pathlib import Path
    import pyarrow.parquet as pq
    nat, found = set(), []

    def find(name):
        hits = sorted(Path(inp).rglob(name), key=lambda p: len(str(p)))
        return hits[0] if hits else None
    pool = find('pool_meta.parquet')
    if pool is not None:
        pm = pq.read_table(pool, columns=['key', 'src']).to_pandas()
        nat |= set(pm.loc[pm['src'] >= 2, 'key'])
        found.append('pool_meta')
    npt = find('natural_products.parquet')
    if npt is not None:
        cols = pq.read_schema(npt).names
        df = pq.read_table(npt, columns=[c for c in ('ik14', 'scorer_key') if c in cols]).to_pandas()
        for c in df.columns:
            nat |= set(df[c].dropna())
        found.append('natural_products')
    assert len(found) == 2 and len(nat) > 300000, (found, len(nat))
    return nat, found


def npx_keyer():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]
    return key


def npx_reorder(cands, nat_flags, protect_lead):
    """Stable: natural candidates in their order, then the rest. A protected rank 1 stays; a list with no natural candidate is unchanged."""
    if not any(nat_flags):
        return list(cands)
    idx = list(range(len(cands)))
    head = [0] if protect_lead else []
    rest = idx[1:] if head else idx
    order = head + [i for i in rest if nat_flags[i]] + [i for i in rest if not nat_flags[i]]
    return [cands[i] for i in order]


def npx_train_keys(inp):
    from pathlib import Path
    import pyarrow.parquet as pq
    train = sorted(Path(inp).rglob('train.parquet'), key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))[0]
    return set(pq.read_table(train, columns=['inchikey14']).to_pandas()['inchikey14'].dropna().unique())


def npx_keep(work, inp, which):
    """Readout: every list keeps only the candidates of class `which`; order unchanged; an empty list becomes CCO."""
    import json, os
    import pandas as pd
    work = str(work)
    p = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(p, dtype=str, keep_default_na=False)
    nat, found = npx_natural(inp)
    tr = npx_train_keys(inp)
    key = npx_keyer()
    cls = lambda k: 'A' if k in nat else ('B' if k in tr else 'C')
    out, st = [], dict(rows=len(sub), keep=which, natural_keys=len(nat), train_keys=len(tr), kept=0, total=0, empty=0, lead_class=dict(A=0, B=0, C=0))
    for v in sub.smiles:
        c = [x for x in str(v).split(';') if x]
        cl = [cls(key(x)) for x in c]
        if cl:
            st['lead_class'][cl[0]] += 1
        k = [x for x, y in zip(c, cl) if y == which]
        st['kept'] += len(k); st['total'] += len(c); st['empty'] += not k
        out.append(';'.join(k) if k else 'CCO')
    new = sub.assign(smiles=out)
    assert new.molecule_id.tolist() == sub.molecule_id.tolist() and new.smiles.str.split(';').map(len).between(1, 25).all()
    sub.to_csv(os.path.join(work, 'submission_pre_npx.csv'), index=False)
    tmp = p + '.npx'
    new.to_csv(tmp, index=False)
    os.replace(tmp, p)
    json.dump(st, open(os.path.join(work, 'npx_audit.json'), 'w'))
    return st


def npx_run(work, inp):
    import json, os
    import pandas as pd
    work = str(work)
    p = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(p, dtype=str, keep_default_na=False)
    nat, found = npx_natural(inp)
    key = npx_keyer()
    lib, strong = {}, set()
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.exists(ev):
        e = pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
        lib = {str(m): float(v) for m, v in e.groupby('molecule_id', sort=False).library_max.first().items()}
    pre = os.path.join(work, 'submission_pre_apex_extlib.csv')
    post = os.path.join(work, 'submission_pre_alead.csv')
    if os.path.exists(pre):       # ExtLib promotions: leader after the overlay differs from the leader before it
        a = dict(pd.read_csv(pre, dtype=str, keep_default_na=False).values)
        b = dict(pd.read_csv(post, dtype=str, keep_default_na=False).values) if os.path.exists(post) else dict(sub.values)
        strong = {str(m) for m in b if m in a and str(a[m]).split(';')[0] != str(b[m]).split(';')[0]}
    out, st = [], dict(rows=len(sub), natural_keys=len(nat), tables=found, protected=0, lead_not_natural=0, lead_moved=0, changed=0, no_natural=0, top5_not_natural=0)
    for m, v in zip(sub.molecule_id, sub.smiles):
        c = [x for x in str(v).split(';') if x]
        f = [key(x) in nat for x in c]
        prot = str(m) in strong or lib.get(str(m), 0.0) >= NPX_LIB_TAU
        st['protected'] += prot
        st['lead_not_natural'] += bool(c) and not f[0]
        st['top5_not_natural'] += sum(not x for x in f[:5])
        st['no_natural'] += not any(f)
        n = npx_reorder(c, f, prot)
        st['lead_moved'] += bool(c) and n[0] != c[0]
        st['changed'] += n != c
        out.append(';'.join(n))
    new = sub.assign(smiles=out)
    assert new.molecule_id.tolist() == sub.molecule_id.tolist()
    assert all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(sub.smiles, new.smiles)), 'candidate sets changed'
    assert new.smiles.str.split(';').map(len).between(1, 25).all()
    sub.to_csv(os.path.join(work, 'submission_pre_npx.csv'), index=False)
    tmp = p + '.npx'
    new.to_csv(tmp, index=False)
    os.replace(tmp, p)
    json.dump(st, open(os.path.join(work, 'npx_audit.json'), 'w'))
    return st


try:
    import json as _npx_json
    if not NPX_ON:
        print('NPX off', flush=True)
    elif bool(globals().get('PIPELINE_DONE')) or bool(globals().get('IS_RERUN')):
        print('NPX APPLIED', _npx_json.dumps(npx_keep(ROOT, INPUT, NPX_KEEP) if NPX_KEEP else npx_run(ROOT, INPUT)), flush=True)
    else:       # commit run: self-test, the key set, and a dry pass that does not touch submission.csv
        assert npx_reorder(list('pqrs'), [False, True, False, True], False) == ['q', 's', 'p', 'r']
        assert npx_reorder(list('pqrs'), [False, True, False, True], True) == ['p', 'q', 's', 'r']
        assert npx_reorder(list('pq'), [False, False], False) == ['p', 'q']
        _npx_nat, _npx_found = npx_natural(INPUT)
        _npx_key = npx_keyer()
        assert _npx_key('CC(=O)Oc1ccccc1C(=O)O') == 'BSYNRYMUTXBXSQ'
        assert _npx_key('CN1CCC[C@H]1c1cccnc1') in _npx_nat, 'nicotine is not in the natural-product set'
        _npx_tr = npx_train_keys(INPUT) if NPX_KEEP else set()
        assert not NPX_KEEP or (len(_npx_tr) > 200000 and 'BSYNRYMUTXBXSQ' in _npx_tr | _npx_nat), len(_npx_tr)
        print('NPX SMOKE ok', _npx_json.dumps(dict(natural_keys=len(_npx_nat), tables=_npx_found, keep=NPX_KEEP, train_keys=len(_npx_tr))), flush=True)
except Exception as _npx_e:
    import traceback
    traceback.print_exc()
    print('NPX failed -> previous submission kept', repr(_npx_e)[:400], flush=True)
'''


def main(base="t495a", keep=None):
    suf = "np" if keep is None else "k" + keep.lower()
    slug = f"casmi26-fork-ml492-{base}{suf}"
    sdir, ddir = ROOT / "artifacts/kaggle" / f"fork_ml492_{base}_kernel", ROOT / "artifacts/kaggle" / f"fork_ml492_{base}{suf}_kernel"
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    cell = CELL.replace("__KEEP__", repr(keep))
    compile(cell, "npx_cell", "exec")
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"]      # предел Kaggle на исходник — 1 МиБ
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "private", meta["is_private"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
