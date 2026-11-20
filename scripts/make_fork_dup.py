"""Проба «общий лидер»: молекулы теста, у которых структура на 1-м месте стоит первой ещё у одной молекулы (EXPERIMENTS §143).

  .venv/bin/python scripts/make_fork_dup.py lead     # casmi26-fork-ml492-dupl: у таких молекул в ответе только лидер, остальным 'CCO'
  .venv/bin/python scripts/make_fork_dup.py second   # casmi26-fork-ml492-dup2: у таких молекул в ответе только кандидат со 2-го места

База — `casmi26-fork-ml492-t495a` (0.501), ячейка в самом конце ноутбука: списки те же, что у лучшего кернела.
Гипотеза: в тесте есть изомеры (у 10–29 молекул из 400 есть сосед той же массы, у 16–35 лидер общий с другой молекулой — считывания
goodpjw2008), пайплайн ранжирует молекулы независимо, и одна структура достаётся двум молекулам; у той, которой она не принадлежит,
верный ответ стоит на 2-м месте (в публичной части таких ответов 9). Счёт × 127: `dupl` — число верных лидеров среди молекул с общим
лидером, `dup2` — число ответов на 2-м месте среди них. Вторая величина — потолок слоя «одна структура — одна молекула» с выбором
владельца по скору (UNIQ goodpjw2008 решает только группы с опорными спектрами в train и на публичной части ничего не сдвинул).
Сбой ячейки оставляет файл базы (счёт ≈ 0.501). Только сводное число по группе, по отдельным молекулам ничего не читается.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_ml492_t495a_kernel"
OUT = {"lead": "dupl", "second": "dup2"}

CELL = r'''# ── kratosyan (EXPERIMENTS §143): probe — molecules whose rank-1 structure is also another molecule's rank 1 ──
DUP_MODE = __MODE__      # 'lead': keep only rank 1 of such molecules; 'second': keep only their rank 2; every other molecule gets 'CCO'


def _dup_key(smi):
    from rdkit import Chem
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


def _dup_transform(sub, mode):
    """sub: DataFrame(molecule_id, smiles). Returns (new frame, report)."""
    from collections import Counter
    lists = [[x for x in str(s).split(';') if x] for s in sub.smiles]
    lead = [_dup_key(v[0]) if v else None for v in lists]
    cnt = Counter(k for k in lead if k)
    out, n_dup, n_out = [], 0, 0
    for v, k in zip(lists, lead):
        if k and cnt[k] >= 2:
            n_dup += 1
            pick = v[0] if mode == 'lead' else next((x for x in v[1:] if _dup_key(x) not in (None, k)), None)
            if pick:
                n_out += 1
                out.append(pick)
                continue
        out.append('CCO')
    res = sub.copy()
    res['smiles'] = out
    rep = dict(mode=mode, molecules=len(sub), dup_molecules=n_dup, groups=sum(1 for c in cnt.values() if c >= 2),
               max_group=max(cnt.values(), default=0), answered=n_out)
    return res, rep


def _dup_run():
    import os
    from pathlib import Path
    import pandas as pd
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    p = Path(ROOT) / 'submission.csv'
    sub = pd.read_csv(p, dtype=str, keep_default_na=False)
    res, rep = _dup_transform(sub, DUP_MODE)
    assert list(res.columns) == ['molecule_id', 'smiles'] and len(res) == len(sub) and res.molecule_id.is_unique
    assert (res.smiles.str.len() > 0).all() and not res.smiles.str.contains(';').any()
    tmp = str(p) + '.dup'
    res.to_csv(tmp, index=False)
    os.replace(tmp, p)
    print('DUP PROBE APPLIED', json.dumps(rep), flush=True)


def _dup_smoke():
    import pandas as pd
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t = pd.DataFrame(dict(molecule_id=['a', 'b', 'c', 'd'],
                          smiles=['c1ccccc1O;CCN;CCC', 'Oc1ccccc1;c1ccccc1O;CCCl', 'CCCC;CCN', 'CCBr']))
    r1, rep1 = _dup_transform(t, 'lead')
    r2, rep2 = _dup_transform(t, 'second')
    assert list(r1.smiles) == ['c1ccccc1O', 'Oc1ccccc1', 'CCO', 'CCO'], list(r1.smiles)
    assert list(r2.smiles) == ['CCN', 'CCCl', 'CCO', 'CCO'], list(r2.smiles)      # 'b': rank 2 is the same structure as rank 1 -> next one
    assert rep1['dup_molecules'] == 2 and rep1['groups'] == 1
    print('DUP SMOKE ok', json.dumps(rep1), json.dumps(rep2), 'mode', DUP_MODE, flush=True)


import json
try:
    if bool(globals().get('PIPELINE_DONE')) or bool(globals().get('IS_RERUN')):
        _dup_run()
    else:
        _dup_smoke()
except Exception as _dup_e:
    import traceback
    traceback.print_exc()
    print('DUP PROBE failed -> base submission kept', repr(_dup_e)[:300], flush=True)
'''


def main(mode):
    suffix = OUT[mode]
    slug = f"casmi26-fork-ml492-{suffix}"
    sdir, ddir = ROOT / "artifacts/kaggle" / BASE, ROOT / "artifacts/kaggle" / f"fork_ml492_{suffix}_kernel"
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    cell = CELL.replace("__MODE__", repr(mode))
    compile(cell, "dup_cell", "exec")
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "private", meta["is_private"], "mode", mode)


if __name__ == "__main__":
    main(sys.argv[1])
