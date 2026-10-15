"""Полнота источников кандидатов E006 на псевдотесте: почему ответа нет в списках (CPU-кернел; публикует оркестратор).

Разложение ошибки E006 на псевдотесте (MassBank вне train, scripts/build_pseudotest.py) делит молекулы на R1 / ISO /
FORM / DEEP / ABSENT. Этот кернел отвечает на вопрос ABSENT: есть ли структура ответа хоть в одном источнике
кандидатов E006 — пул v2 (Engine 1: ahmedberatozer/casmi26-v2-pool), окно PubChem ±10 ppm (PubChem-канал:
ahmedberatozer/casmi26-pubchem-tier), COCONUT и ChEBI/LIPID MAPS (Engine 2: prvsiyan/coconut-casmi26-candidates,
prvsiyan/chebi-lipidmaps-casmi26). Структуры train не проверяются: псевдотест собран из структур вне train.

Для каждого ответа: ключ метрики (стереохимия снимается до канонизации таутомера, как в официальной метрике;
RDKit 2026.3.3), ключ без снятия стереохимии и стандартный InChIKey14 (сверка с хранимыми ключами источников), масса
по структуре, мишень E006 (медиана нейтральных масс прекурсоров молекулы). В окне ±10 ppm вокруг массы ответа у каждой
структуры источника считается ключ метрики — членство не зависит от того, как источник хранит ключи. Ключ дорогой
(до 2 с у пептидов), поэтому считается только у структур с тем же скелетом (граф элементов без порядков связей,
зарядов, водородов и стереохимии — инвариант канонизации таутомера; проверено на всех 141 ответах); фильтр выборочно
проверяется полным ключом у структур того же тяжёлого состава в пределах бюджета времени (`*_gate_miss` > 0 — фильтр
что-то пропустил). Попутно: размер окна вокруг мишени E006 (первый проход PubChem-канала берёт 5000 по ECFP), число
изомеров той же формулы, популярность PubChem-попадания и её ранг в окне (объединение v17 добавляет 200 самых
популярных).

Ответы (molecule_id, smiles, metric_key, formula, contributor) встраиваются в run.py литералом — в датасете
kratosyan/casmi-pseudo их нет. Выход кернела: recall.csv (строка на молекулу) и recall_summary.md (сводка, она же
в логе).

  python scripts/prepare_kaggle_recall.py --user kratosyan [--answers answers.csv]   # → artifacts/kaggle/…
  python scripts/prepare_kaggle_recall.py --user kratosyan --selftest   # + чистые функции, run.py на игрушечных входах
  kaggle kernels push -p artifacts/kaggle/pseudo_recall_kernel
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import config
from prepare_kaggle_train import IMAGE

SLUG = "casmi-pseudo-recall"
DATASETS = ["ahmedberatozer/casmi26-v2-pool", "ahmedberatozer/casmi26-pubchem-tier",
            "prvsiyan/coconut-casmi26-candidates", "prvsiyan/chebi-lipidmaps-casmi26",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior"]
OWN_DATASETS = ["casmi-pseudo", "rdkit-wheel"]
ANSWER_COLS = ["molecule_id", "smiles", "metric_key", "formula", "contributor"]

HEAD = '''"""Полнота источников кандидатов E006 на псевдотесте (scripts/prepare_kaggle_recall.py): есть ли ответ
в пуле v2, окне PubChem ±10 ppm, COCONUT, ChEBI/LIPID MAPS. Выход: recall.csv и recall_summary.md в /kaggle/working."""
'''

# ---------------------------------------------------------------------------------------------------------------------
# Чистые функции кернела: исполняются и в run.py, и в --selftest (exec), поэтому импорты — свои.
# ---------------------------------------------------------------------------------------------------------------------
LIB = r'''
import collections
import os
import time

import numpy as np

PPM = 10.0                      # окно E006 вокруг нейтральной массы (CORE.PPM, Engine 2 CFG.PPM_WIN)
PC_N1, POP_UNION = 5000, 200    # PubChem-канал E006: первый проход по ECFP и объединение по популярности (v17)
GATE_CHECK_S = 3.0              # бюджет (с) на молекулу и источник: проверка фильтра по скелету полным ключом
PROTON = 1.007276
ADDUCT_DELTA = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
                '[M+NH4]+': 18.033823, '[M+Cl]-': 34.969402, '[M+CH2O2-H]-': 44.998201, '[M+FA-H]-': 44.998201,
                '[M+HCOO]-': 44.998201}
SOURCES = (('pool', 'пул v2 (Engine 1)'), ('coco', 'COCONUT (Engine 2)'), ('bio', 'ChEBI/LIPID MAPS (Engine 2)'),
           ('pc', 'PubChem tier'))


def neutral_mass(prec, adduct):
    """Нейтральная масса по прекурсору (аддукты теста; неизвестный аддукт — NaN)."""
    d = ADDUCT_DELTA.get(str(adduct))
    return float('nan') if d is None else float(prec) - d


def ppm_bounds(mass_sorted, center, ppm=PPM):
    """Полуинтервал [a, b) отсортированного массива масс в окне ±ppm вокруг center — как CORE._window."""
    tol = center * ppm * 1e-6
    return (int(np.searchsorted(mass_sorted, center - tol, 'left')),
            int(np.searchsorted(mass_sorted, center + tol, 'right')))


def ppm_mask(mass, center, ppm=PPM):
    """Индексы неотсортированного массива масс в окне ±ppm (NaN не попадает)."""
    m = np.asarray(mass, np.float64)
    return np.flatnonzero(np.abs(m - center) <= center * ppm * 1e-6)


def window_strings(off, buf, a, b):
    """SMILES хранилища PubChem с позиций [a, b): buf — байты подряд, off — смещения длины n + 1 (как CORE._window)."""
    if b <= a:
        return []
    o = np.asarray(off[a:b + 1]).astype(np.int64)
    raw = bytes(np.asarray(buf[o[0]:o[-1]]))
    return [raw[o[i] - o[0]:o[i + 1] - o[0]].decode('ascii', 'replace') for i in range(b - a)]


_R = {}


def rd():
    if not _R:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolHash
        from rdkit.Chem.Descriptors import ExactMolWt
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog('rdApp.*')
        _R.update(Chem=Chem, MolHash=rdMolHash.MolHash, EG=rdMolHash.HashFunction.ElementGraph, emw=ExactMolWt,
                  te=rdMolStandardize.TautomerEnumerator(), formula=CalcMolFormula)
    return _R


def official_key(mol):
    """Ключ метрики (_official_metric.canonicalize_smiles_to_ik14) у разобранной молекулы: стереохимия снимается
    до канонизации таутомера, InChIKey[:14]; ошибка — None."""
    r = rd()
    try:
        m = r['Chem'].Mol(mol)
        r['Chem'].RemoveStereochemistry(m)
        return r['Chem'].MolToInchiKey(r['te'].Canonicalize(m))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def taut_key(mol):
    """Ключ без снятия стереохимии (canon_key Engine 2 и score_key старых версий метрики)."""
    r = rd()
    try:
        return r['Chem'].MolToInchiKey(r['te'].Canonicalize(r['Chem'].Mol(mol)))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def std_key(mol):
    """Стандартный InChIKey14 (так хранят ключи COCONUT, ChEBI/LIPID MAPS и колонка inchikey14 train)."""
    try:
        return rd()['Chem'].MolToInchiKey(mol)[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_comp(mol):
    """Состав тяжёлых атомов без заряда — дешёвый фильтр официальной метрики (heavy_atom_composition)."""
    return tuple(sorted(collections.Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() != 1).items()))


def skeleton(mol):
    """Граф элементов без порядков связей, зарядов, водородов и стереохимии: канонизация таутомера его не меняет,
    поэтому одинаковый ключ метрики требует одинакового скелета."""
    r = rd()
    m = r['Chem'].Mol(mol)
    r['Chem'].RemoveStereochemistry(m)
    return r['MolHash'](m, r['EG'])


def answer_info(smiles):
    """Ключи, масса, формула, состав и скелет ответа; маркушевы структуры и неразборчивые SMILES — None."""
    if not isinstance(smiles, str) or '*' in smiles or '|' in smiles:
        return None
    r = rd()
    m = r['Chem'].MolFromSmiles(smiles)
    if m is None:
        return None
    return dict(key=official_key(m), key_taut=taut_key(m), key_std=std_key(m), mass=float(r['emw'](m)),
                formula=r['formula'](m), comp=heavy_comp(m), skel=skeleton(m),
                n_frag=len(r['Chem'].GetMolFrags(m)), charge=int(r['Chem'].GetFormalCharge(m)))


def scan(smis, ans, budget=GATE_CHECK_S):
    """Структуры окна против ответа. Возвращает (позиции совпадений по ключу метрики, счётчики): n, n_bad
    (не разобраны), n_formula (та же формула — изомеры), n_comp (тот же тяжёлый состав), n_skel (тот же скелет),
    n_keyed (ключей посчитано: стереоизомеры одного скелета — один ключ, кэш по SMILES без стереохимии),
    gate_checked / gate_miss (полный ключ у структур того же состава с другим скелетом в пределах budget секунд)."""
    r = rd()
    Chem, formula = r['Chem'], r['formula']
    st = dict(n=len(smis), n_bad=0, n_formula=0, n_comp=0, n_skel=0, n_keyed=0, gate_checked=0, gate_miss=0)
    hits, t_end, cache = [], None, {}
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            st['n_bad'] += 1
            continue
        if formula(m) == ans['formula']:
            st['n_formula'] += 1
        if heavy_comp(m) != ans['comp']:
            continue
        st['n_comp'] += 1
        if skeleton(m) == ans['skel']:
            st['n_skel'] += 1
            flat = Chem.Mol(m)
            Chem.RemoveStereochemistry(flat)
            cs = Chem.MolToSmiles(flat)
            if cs not in cache:
                cache[cs] = official_key(m)
                st['n_keyed'] += 1
            if cache[cs] == ans['key']:
                hits.append(i)
            continue
        if t_end is None:
            t_end = time.time() + budget
        if time.time() < t_end:
            st['gate_checked'] += 1
            if official_key(m) == ans['key']:
                st['gate_miss'] += 1
                hits.append(i)
    return hits, st


def num(x):
    """Число или None (None и NaN из pandas — нет значения)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def keyset(row, s):
    """Варианты ключа ответа, найденные среди хранимых ключей источника: {'off', 'taut', 'std'}."""
    v = row.get(f'{s}_key')
    return set(v.split('|')) if isinstance(v, str) and v else set()


def present(row, s):
    """Есть ли ответ в источнике s: пересчёт ключа в окне, а без SMILES источника — хранимый ключ метрики."""
    h = num(row.get(f'{s}_hit'))
    return 'off' in keyset(row, s) if h is None else bool(h)


def classify(row):
    """Первый источник, где есть ответ (пул → COCONUT → ChEBI/LM → PubChem в окне мишени E006); иначе
    pc_outside (PubChem, но вне окна мишени) / absent; маркушевы и неразборчивые — свой статус."""
    if row.get('status') != 'ok':
        return row.get('status')
    for s, _ in SOURCES:
        if present(row, s) and (s != 'pc' or num(row.get('pc_hit_inT')) != 0):
            return s
    return 'pc_outside' if present(row, 'pc') else 'absent'


def _cell(x):
    if isinstance(x, float):
        return '—' if x != x else (str(int(x)) if x.is_integer() else f'{x:.2f}')
    return '—' if x is None else str(x)


def _md_table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(_cell(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def summary_md(df, sources=None):
    """Сводка markdown: по источникам, по первому источнику, PubChem-канал, по вкладчикам, список ABSENT."""
    sources = [s for s in (sources or [s for s, _ in SOURCES]) if f'{s}_n' in df.columns]
    names = dict(SOURCES)
    rows = df.to_dict('records')
    ok = [r for r in rows if r.get('status') == 'ok']
    n_ok = len(ok)

    def pct(k, n):
        return f'{k} ({100.0 * k / n:.0f}%)' if n else str(k)

    def vals(col):
        return [v for v in (num(r.get(col)) for r in ok) if v is not None]

    def first(r):
        fs = r.get('first_source')
        return fs if isinstance(fs, str) else classify(r)

    out = [f'## Полнота источников кандидатов E006 на псевдотесте: {len(rows)} молекул', '']
    bad = collections.Counter(r.get('status') for r in rows if r.get('status') != 'ok')
    out.append(f'- разобрано {n_ok}; исключены: {dict(bad) or "нет"}')
    if n_ok:
        same = sum(1 for r in ok if r.get('key') == r.get('key_csv'))
        salts = [r['molecule_id'] for r in ok if (num(r.get('n_frag')) or 1) > 1]
        ppm = np.abs(np.array(vals('ppm_target') or [np.nan], np.float64))
        out.append(f'- ключ метрики из answers.csv совпал с пересчитанным: {same}/{n_ok}')
        out.append(f'- соли (несколько фрагментов; ключ включает противоион, однофрагментные кандидаты не совпадут): '
                   f'{len(salts)} {salts}')
        if np.isfinite(ppm).any():
            out.append(f'- |мишень E006 − масса ответа|, ppm: медиана {np.nanmedian(ppm):.2f}, '
                       f'макс {np.nanmax(ppm):.2f}, > {PPM:g} ppm: {int(np.sum(ppm > PPM))}')
    out.append('')
    head = ['источник', 'есть (ключ метрики в окне ±10 ppm)', 'хранимый ключ: метрика / таутомер / IK14',
            'только хранимый ключ', 'окно у ответа: медиана', 'изомеров той же формулы: медиана',
            'фильтр скелета: проверено / пропусков']
    trs = []
    for s in sources:
        hit = [r for r in ok if present(r, s)]
        ks = [keyset(r, s) for r in ok]
        keyonly = sum(1 for r in ok if num(r.get(f'{s}_hit')) == 0 and 'off' in keyset(r, s))
        has_smi = bool(vals(f'{s}_hit'))
        nf, nw = vals(f'{s}_n_formula'), vals(f'{s}_n')
        trs.append([names.get(s, s), pct(len(hit), n_ok) + ('' if has_smi else ' (только ключ)'),
                    ' / '.join(str(sum(v in k for k in ks)) for v in ('off', 'taut', 'std')), keyonly,
                    f'{np.median(nw):.0f}' if nw else '—', f'{np.median(nf):.0f}' if nf else '—',
                    f"{int(sum(vals(f'{s}_gate_checked')))} / {int(sum(vals(f'{s}_gate_miss')))}"])
    anyh = [r for r in ok if any(present(r, s) for s in sources)]
    trs.append(['любой источник', pct(len(anyh), n_ok), '', '', '', '', ''])
    trs.append(['нигде (ABSENT)', pct(n_ok - len(anyh), n_ok), '', '', '', '', ''])
    out += [_md_table(head, trs), '']
    cls = collections.Counter(first(r) for r in ok)
    out.append('Первый источник (пул → COCONUT → ChEBI/LM → PubChem в окне мишени): '
               + ', '.join(f'{k} {v}' for k, v in sorted(cls.items(), key=lambda kv: -kv[1])))
    if 'pc' in sources:
        pco = [r for r in ok if first(r) == 'pc']
        nT = vals('pc_nT')
        out.append(f'- только PubChem (нет в пуле/COCONUT/ChEBI-LM): {len(pco)}; из них ранг популярности в окне '
                   f'≤ {POP_UNION}: {sum(1 for r in pco if (num(r.get("pc_pop_rank")) or 1e9) <= POP_UNION)}, '
                   f'окно > {PC_N1}: {sum(1 for r in pco if (num(r.get("pc_nT")) or 0) > PC_N1)}')
        if nT:
            out.append(f'- окно PubChem вокруг мишени: медиана {np.median(nT):.0f}, p90 {np.percentile(nT, 90):.0f}, '
                       f'макс {max(nT):.0f}; окон > {PC_N1} (первый проход по ECFP режет): '
                       f'{sum(1 for v in nT if v > PC_N1)}')
        if pco:
            out += ['', _md_table(['molecule_id', 'вкладчик', 'окно у мишени', 'изомеров формулы', 'ранг популярности'],
                                  [[r['molecule_id'], r.get('contributor'), r.get('pc_nT'), r.get('pc_n_formula'),
                                    r.get('pc_pop_rank', '—')] for r in pco])]
    out.append('')
    by = collections.defaultdict(list)
    for r in ok:
        by[r.get('contributor')].append(r)
    crow = []
    for c, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        crow.append([c, len(rs)] + [sum(1 for r in rs if present(r, s)) for s in sources]
                    + [sum(1 for r in rs if any(present(r, s) for s in sources)),
                       sum(1 for r in rs if not any(present(r, s) for s in sources))])
    out += ['### По вкладчикам', '', _md_table(['вкладчик', 'N'] + list(sources) + ['любой', 'нигде'], crow), '']
    ab = [r for r in ok if not any(present(r, s) for s in sources)]
    if ab:
        out += ['### Нет ни в одном источнике', '',
                _md_table(['molecule_id', 'вкладчик', 'формула', 'масса', 'изомеров в PubChem-окне', 'SMILES'],
                          [[r['molecule_id'], r.get('contributor'), r.get('formula_rdkit'),
                            f"{num(r.get('mass')) or 0:.4f}", r.get('pc_n_formula', '—'),
                            str(r.get('smiles', ''))[:90]] for r in ab]), '']
    return '\n'.join(out)
'''

# ---------------------------------------------------------------------------------------------------------------------
# Kaggle: входы, источники, прогон по молекулам (fork-пул), вывод.
# ---------------------------------------------------------------------------------------------------------------------
MAIN = r'''
import glob
import pickle
import subprocess
import sys

INPUT = os.environ.get('RECALL_INPUT', '/kaggle/input')
OUT = os.environ.get('RECALL_OUT', '/kaggle/working')
ONLY = [x for x in os.environ.get('RECALL_IDS', '').split(',') if x]
NPROC = int(os.environ.get('RECALL_NPROC', '0')) or (os.cpu_count() or 4)
T0 = time.time()
SRC = {}
TARGET = {}


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def find(name, hint=''):
    """Файл во входах при любой схеме монтирования (/kaggle/input/<slug>/…, /kaggle/input/datasets/<owner>/<slug>/…):
    сначала пути с hint, затем короче."""
    hits = glob.glob(os.path.join(INPUT, '**', name), recursive=True)
    return sorted(hits, key=lambda p: (hint not in p, len(p)))[0] if hits else None


def listing(d):
    fs = sorted(os.listdir(d))
    log(f'{d}: ' + ', '.join(f'{f} ({os.path.getsize(os.path.join(d, f)) / 1e6:.1f} МБ)' for f in fs[:40])
        + (f' … ещё {len(fs) - 40}' if len(fs) > 40 else ''))


def ensure_rdkit():
    try:
        import rdkit
    except ImportError:                       # в CPU-образе RDKit нет: колесо 2026.3.3 из kratosyan/rdkit-wheel
        tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        whl = [w for w in glob.glob(os.path.join(INPUT, '**', 'rdkit-2026.3.3-*.whl'), recursive=True) if tag in w]
        assert whl, f'нет колеса RDKit 2026.3.3 под {tag}'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], check=True)
        import rdkit
    assert rdkit.__version__ == '2026.03.3', rdkit.__version__   # ключи решения посчитаны этой версией
    return rdkit.__version__


def load_pool():
    import pandas as pd
    import pyarrow.parquet as pq
    p = find('pool_meta.parquet', 'casmi26-v2-pool')
    if p:
        d = os.path.dirname(p)
        listing(d)
        cols = pq.read_schema(p).names
        log(f'pool_meta.parquet: колонки {cols}')
        kc = 'key' if 'key' in cols else next((c for c in cols if 'key' in c.lower()), None)
        sc = next((c for c in cols if 'smi' in c.lower()), None)
        df = pd.read_parquet(p, columns=[c for c in dict.fromkeys([kc, 'mass', sc, 'pid']) if c and c in cols])
        mass = df['mass'].to_numpy(np.float64)
        s = dict(mass=mass, sorted=bool(np.all(np.diff(mass) >= 0)), smiles=None, keys=None, key_arr=None)
        if kc:
            s['key_arr'] = df[kc].astype(str).to_numpy(object)
            s['keys'] = set(s['key_arr'].tolist())
        if sc:
            s['smiles'] = df[sc].to_numpy(object)
        if 'pid' in df.columns:
            s['pid'] = df['pid'].to_numpy(np.int64)
        pp = find('pool_lsid.npy', 'popularity')
        if pp and 'pid' in s:
            s['pop'] = (np.load(pp).astype(np.float64)
                        + np.load(os.path.join(os.path.dirname(pp), 'pool_lpmid.npy')).astype(np.float64))
            npf = os.path.join(os.path.dirname(pp), 'pool_np.npy')
            s['np'] = np.load(npf) if os.path.exists(npf) else None
        SRC['pool'] = s
        log(f'пул v2: {len(mass):,} строк, отсортирован {s["sorted"]}, SMILES {"есть (" + sc + ")" if sc else "нет"}')
    else:
        log('пул v2 не найден')


def load_meta(name, meta_f, mass_f, hint):
    """COCONUT / ChEBI+LIPID MAPS prvsiyan: {keys, smiles} в *_meta.pkl и массы в *_mass.npy (порядок общий)."""
    p = find(meta_f, hint)
    if not p:
        log(f'{meta_f} не найден')
        return
    d = os.path.dirname(p)
    listing(d)
    meta = pickle.load(open(p, 'rb'))
    log(f'{meta_f}: {type(meta).__name__} {list(meta.keys())[:10] if hasattr(meta, "keys") else ""}')
    keys = np.asarray(meta['keys'], dtype=object).astype(str)
    smi = np.asarray(meta['smiles'], dtype=object)
    mass = np.load(os.path.join(d, mass_f)).astype(np.float64)
    assert len(mass) == len(keys) == len(smi), (len(mass), len(keys), len(smi))
    SRC[name] = dict(mass=mass, sorted=False, smiles=smi, keys=set(keys.tolist()), key_arr=keys)
    log(f'{name}: {len(mass):,} структур, масса NaN {int(np.isnan(mass).sum())}')


def load_pc():
    p = find('pc_smiles.npy', 'pubchem-tier')
    if p:
        d = os.path.dirname(p)
        listing(d)
        s = dict(mass=np.load(os.path.join(d, 'pc_mass.npy'), mmap_mode='r'),
                 off=np.load(os.path.join(d, 'pc_off.npy'), mmap_mode='r'), buf=np.load(p, mmap_mode='r'),
                 sorted=True, smiles=None, keys=None, key_arr=None)
        assert len(s['off']) == len(s['mass']) + 1, (len(s['off']), len(s['mass']))
        pp = find('pc_lsid.npy', 'popularity')
        if pp:
            ls = np.load(pp, mmap_mode='r')
            lp = np.load(os.path.join(os.path.dirname(pp), 'pc_lpmid.npy'), mmap_mode='r')
            if len(ls) == len(s['mass']) == len(lp):
                s['ls'], s['lp'] = ls, lp
            else:
                log(f'популярность PubChem не выровнена с хранилищем: {len(ls)} != {len(s["mass"])}')
        SRC['pc'] = s
        log(f'PubChem tier: {len(s["mass"]):,} структур, {s["buf"].nbytes / 1e9:.1f} ГБ SMILES, '
            f'популярность {"есть" if "ls" in s else "нет"}')
    else:
        log('PubChem tier не найден')


def load_sources():
    """Каждый источник — отдельно: сбой одного (другая структура файлов) не отменяет проверку остальных."""
    for name, fn, args in (('pool', load_pool, ()),
                           ('coco', load_meta, ('coco', 'coco_meta.pkl', 'coco_mass.npy', 'coconut')),
                           ('bio', load_meta, ('bio', 'bio_meta.pkl', 'bio_mass.npy', 'chebi')),
                           ('pc', load_pc, ())):
        try:
            fn(*args)
        except Exception as e:                # noqa: BLE001
            SRC.pop(name, None)
            log(f'ИСТОЧНИК {name} НЕ ЗАГРУЖЕН: {e!r}')
    assert SRC, 'ни один источник не загружен'


def window_smiles(s, idx, a=None, b=None):
    if s.get('off') is not None:
        return window_strings(s['off'], s['buf'], a, b)
    if s.get('smiles') is None:
        return None
    return [s['smiles'][i] for i in idx]


def check_source(name, ans, T, variants):
    s = SRC[name]
    M = ans['mass']
    out = {}
    a = b = None
    if s['sorted']:
        a, b = ppm_bounds(s['mass'], M)
        idx = np.arange(a, b)
        aT, bT = ppm_bounds(s['mass'], T) if np.isfinite(T) else (0, 0)
        out['nT'] = bT - aT
    else:
        idx = ppm_mask(s['mass'], M)
        out['nT'] = int(len(ppm_mask(s['mass'], T))) if np.isfinite(T) else 0
    out['n'] = int(len(idx))
    if s.get('keys') is not None:
        out['key'] = '|'.join(v for v, k in variants.items() if k and k in s['keys'])
        win = set(s['key_arr'][idx].tolist()) if len(idx) else set()
        out['key_win'] = '|'.join(v for v, k in variants.items() if k and k in win)
    smis = window_smiles(s, idx, a, b)
    if smis is None:                          # SMILES нет: строка совпадения — по хранимому ключу метрики в окне
        rows = [int(i) for i in idx if s['key_arr'][i] == ans['key']] if s.get('key_arr') is not None else []
        j = rows[0] if rows else None
    else:
        hits, st = scan(smis, ans)
        out.update(hit=bool(hits), n_hits=len(hits))
        out.update({k: v for k, v in st.items() if k != 'n'})
        j = int(idx[hits[0]]) if hits else None
    if j is not None:
        mh = float(s['mass'][j])
        out['hit_row'] = j
        out['hit_ppmT'] = (mh - T) / T * 1e6 if np.isfinite(T) else float('nan')
        out['hit_inT'] = bool(np.isfinite(T) and abs(mh - T) <= T * PPM * 1e-6)
        if name == 'pc' and 'ls' in s and np.isfinite(T):
            aT, bT = ppm_bounds(s['mass'], T)
            pop = np.asarray(s['ls'][aT:bT], np.float64) + np.asarray(s['lp'][aT:bT], np.float64)
            ph = float(s['ls'][j]) + float(s['lp'][j])
            out['pop'] = ph
            out['pop_rank'] = int(np.sum(pop > ph)) + 1
        if name == 'pool' and 'pop' in s:
            pid = int(s['pid'][j])
            out['pop'] = float(s['pop'][pid]) if 0 <= pid < len(s['pop']) else float('nan')
            if s.get('np') is not None and 0 <= pid < len(s['np']):
                out['np'] = float(s['np'][pid])
    return out


def run_one(task):
    mid, smiles, key_csv, formula_csv, contributor = task
    t0 = time.time()
    T, n_spec, adducts = TARGET.get(mid, (float('nan'), 0, ''))
    row = dict(molecule_id=mid, contributor=contributor, formula=formula_csv, smiles=smiles, key_csv=key_csv,
               target=T, n_spectra=n_spec, adducts=adducts)
    try:
        ans = answer_info(smiles)
    except Exception as e:                    # noqa: BLE001 — одна плохая структура не роняет прогон
        row.update(status='error', error=repr(e)[:200])
        return row
    if ans is None:
        row['status'] = 'markush' if isinstance(smiles, str) and ('*' in smiles or '|' in smiles) else 'unparsed'
        return row
    row.update(status='ok', key=ans['key'], key_taut=ans['key_taut'], key_std=ans['key_std'], mass=ans['mass'],
               formula_rdkit=ans['formula'], n_frag=ans['n_frag'], charge=ans['charge'],
               ppm_target=(T - ans['mass']) / ans['mass'] * 1e6 if np.isfinite(T) else float('nan'))
    variants = {'off': ans['key'], 'taut': ans['key_taut'], 'std': ans['key_std']}
    for name in ('pool', 'coco', 'bio', 'pc'):
        if name not in SRC:
            continue
        try:
            for k, v in check_source(name, ans, T, variants).items():
                row[f'{name}_{k}'] = v
        except Exception as e:                # noqa: BLE001
            row[f'{name}_error'] = repr(e)[:200]
    row['secs'] = round(time.time() - t0, 2)
    return row


def main():
    import multiprocessing as mp
    import pandas as pd
    log(f'RDKit {ensure_rdkit()}, процессов {NPROC}')
    p = find('pseudo_test.parquet', 'casmi-pseudo')
    assert p, 'нет pseudo_test.parquet (kratosyan/casmi-pseudo)'
    te = pd.read_parquet(p, columns=['molecule_id', 'adduct', 'precursor_mz'])
    te['nm'] = [neutral_mass(m, a) for m, a in zip(te.precursor_mz, te.adduct)]
    for mid, g in te.groupby('molecule_id', sort=False):   # мишень E006: медиана нейтральных масс спектров
        nm = g.nm.to_numpy(np.float64)
        nm = nm[np.isfinite(nm)]
        TARGET[mid] = (float(np.median(nm)) if len(nm) else float('nan'), int(len(g)),
                       ';'.join(sorted(set(g.adduct.astype(str)))))
    log(f'псевдотест: {len(te)} спектров, {len(TARGET)} молекул ({p})')
    load_sources()
    tasks = [tuple(a) for a in ANSWERS if not ONLY or a[0] in ONLY]
    tasks.sort(key=lambda t: -len(str(t[1])))          # длинные (медленные) — первыми
    rows = []
    with mp.get_context('fork').Pool(NPROC) as P:
        for k, r in enumerate(P.imap_unordered(run_one, tasks, chunksize=1)):
            rows.append(r)
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                log(f'  {k + 1}/{len(tasks)}')
    for r in rows:
        r['first_source'] = classify(r)
    order = {a[0]: i for i, a in enumerate(ANSWERS)}
    df = pd.DataFrame(rows).sort_values('molecule_id', key=lambda c: c.map(order))
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, 'recall.csv'), index=False)
    md = summary_md(df)
    open(os.path.join(OUT, 'recall_summary.md'), 'w').write(md + '\n')
    print(md, flush=True)
    log(f'готово: {os.path.join(OUT, "recall.csv")} ({len(df)} строк)')


if __name__ == '__main__':
    main()
'''


def build_run(answers: pd.DataFrame) -> str:
    lit = [tuple(None if (isinstance(v, float) and np.isnan(v)) else v for v in r)
           for r in answers[ANSWER_COLS].itertuples(index=False, name=None)]
    body = ",\n".join("    " + repr(t) for t in lit)
    return HEAD + f"\n# Ответы псевдотеста: {', '.join(ANSWER_COLS)}\nANSWERS = [\n{body},\n]\n" + LIB + MAIN


# ---------------------------------------------------------------------------------------------------------------------
# --selftest: чистые функции на игрушечных массивах и прогон run.py на игрушечных входах
# ---------------------------------------------------------------------------------------------------------------------
def selftest_lib() -> None:
    from casmi.metric import metric_ik14
    ns: dict = {}
    exec(LIB, ns)
    assert abs(ns["neutral_mass"](101.007276, "[M+H]+") - 100.0) < 1e-9
    assert abs(ns["neutral_mass"](98.992724, "[M-H]-") - 100.0) < 1e-9
    assert np.isnan(ns["neutral_mass"](100.0, "[M+X]+"))
    m = np.array([99.9989, 99.99905, 100.0, 100.00095, 100.0011])          # ±10 ppm у 100 — ±0.001
    assert ns["ppm_bounds"](m, 100.0) == (1, 4)
    assert ns["ppm_bounds"](m, 50.0) == (0, 0)
    assert ns["ppm_mask"](m[::-1], 100.0).tolist() == [1, 2, 3]
    assert ns["ppm_mask"](np.array([np.nan, 100.0]), 100.0).tolist() == [1]
    smis = ["CCO", "COC", "O=c1cccc[nH]1", "C[C@H](N)C(=O)O"]
    off = np.cumsum([0] + [len(s) for s in smis]).astype(np.int64)
    buf = np.frombuffer("".join(smis).encode(), np.uint8)
    assert ns["window_strings"](off, buf, 1, 3) == smis[1:3]
    assert ns["window_strings"](off, buf, 0, 4) == smis
    assert ns["window_strings"](off, buf, 2, 2) == []
    rd = ns["rd"]()
    for s in ["Oc1ccccn1", "O=c1cccc[nH]1", "C[C@H](N)C(=O)O", "C/C=C/C(=O)O", "CC(=O)CC(C)=O", "OC(=N)c1ccccc1",
              "O=C1C=C[C@@H](O)CC1", "[Na+].CC(=O)[O-]"]:
        mol = rd["Chem"].MolFromSmiles(s)
        assert ns["official_key"](mol) == metric_ik14(s), s
    k = ns["official_key"]
    M = rd["Chem"].MolFromSmiles
    assert k(M("Oc1ccccn1")) == k(M("O=c1cccc[nH]1"))                       # таутомеры — один ключ
    assert ns["skeleton"](M("Oc1ccccn1")) == ns["skeleton"](M("O=c1cccc[nH]1"))
    assert ns["skeleton"](M("C[C@H](N)C(=O)O")) == ns["skeleton"](M("C[C@@H](N)C(=O)O"))
    assert ns["skeleton"](M("Oc1ccccn1")) != ns["skeleton"](M("Oc1ccncc1"))
    assert ns["heavy_comp"](M("CCO")) == ns["heavy_comp"](M("COC"))
    ans = ns["answer_info"]("O=c1cccc[nH]1")
    assert ans["formula"] == "C5H5NO" and abs(ans["mass"] - 95.037114) < 1e-5 and ans["n_frag"] == 1
    assert ns["answer_info"]("*NC1=NC(=NC(=N1)Cl)N* |$R1;;$|") is None and ns["answer_info"]("C1CC") is None
    window = ["Oc1ccncc1", "CCO", "Oc1ccccn1", "xx", "O=c1cccc[nH]1", "Nc1ccco1", "O=c1cccc[nH]1"]
    hits, st = ns["scan"](window, ans)
    assert hits == [2, 4, 6], hits                                           # 4-гидроксипиридин — другой скелет
    assert st == dict(n=7, n_bad=1, n_formula=4, n_comp=4, n_skel=3, n_keyed=2, gate_checked=1, gate_miss=0), st
    hits, st = ns["scan"](window, ans, budget=0.0)
    assert hits == [2, 4, 6] and st["gate_checked"] == 0
    hits, st = ns["scan"]([], ans)
    assert hits == [] and st["n"] == 0
    base = dict(status="ok")
    assert ns["classify"](dict(base, pool_hit=True, pc_hit=True, pc_hit_inT=True)) == "pool"
    assert ns["classify"](dict(base, pool_key="off|std", pc_hit=False)) == "pool"            # пул без SMILES
    assert ns["classify"](dict(base, pool_key="std", pc_hit=False)) == "absent"
    assert ns["classify"](dict(base, pool_hit=False, coco_hit=False, bio_hit=True)) == "bio"
    assert ns["classify"](dict(base, pool_hit=False, pc_hit=True, pc_hit_inT=True)) == "pc"
    assert ns["classify"](dict(base, pool_hit=False, pc_hit=True, pc_hit_inT=False)) == "pc_outside"
    assert ns["classify"](dict(status="markush")) == "markush"
    df = pd.DataFrame([dict(base, molecule_id="a", contributor="X", key="K", key_csv="K", n_frag=1, mass=95.0,
                            ppm_target=1.0, pool_n=3, pool_hit=True, pool_key="off", pc_n=10, pc_nT=6000, pc_hit=True,
                            pc_hit_inT=True, pc_n_formula=4, pc_pop_rank=3),
                       dict(base, molecule_id="b", contributor="Y", key="L", key_csv="L", n_frag=2, mass=120.0,
                            ppm_target=-2.0, pool_n=0, pool_hit=False, pool_key="", pc_n=5, pc_nT=5, pc_hit=False,
                            pc_n_formula=1, formula_rdkit="C2", smiles="CC"),
                       dict(status="markush", molecule_id="c", contributor="X")])
    df["first_source"] = [ns["classify"](r) for r in df.to_dict("records")]
    md = ns["summary_md"](df)
    assert "| нигде (ABSENT) | 1 (50%) |" in md and "| b | Y | C2 |" in md and "'markush': 1" in md, md
    print("selftest: чистые функции — OK")


def fake_inputs(root: Path, answers: pd.DataFrame) -> dict:
    """Игрушечные входы в обеих схемах монтирования: A1 — пул + PubChem, A2 — только PubChem (другая запись SMILES,
    со стереохимией), A3 — COCONUT + ChEBI/LM, A4 — нигде; плюс маркушева структура, если есть."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from casmi.metric import metric_ik14
    rows = []
    for r in answers.itertuples():
        if "*" in r.smiles or "|" in r.smiles:
            continue
        m = Chem.MolFromSmiles(r.smiles)
        if m is not None and len(Chem.GetMolFrags(m)) == 1:
            rows.append((ExactMolWt(m), r.molecule_id, r.smiles))
    rows.sort()
    (m1, a1, s1), (m2, a2, s2), (m3, a3, s3), (m4, a4, s4) = rows[:4]
    decoys = ["CCO", "COC", "c1ccccc1", "CC(=O)O", "CCN"]
    mk = [x for x in answers.itertuples() if "*" in x.smiles]
    ids = [a1, a2, a3, a4] + [mk[0].molecule_id] if mk else [a1, a2, a3, a4]
    # псевдотест: [M+H]+ с +1 ppm и [M-H]- без сдвига; у маркушевой — произвольная масса
    te = []
    for mid, mass in [(a1, m1), (a2, m2), (a3, m3), (a4, m4)] + ([(mk[0].molecule_id, 200.0)] if mk else []):
        te.append(dict(molecule_id=mid, adduct="[M+H]+", precursor_mz=mass * (1 + 1e-6) + 1.007276))
        te.append(dict(molecule_id=mid, adduct="[M-H]-", precursor_mz=mass - 1.007276))
    d = root / "datasets" / "kratosyan" / "casmi-pseudo"
    d.mkdir(parents=True)
    pd.DataFrame(te).to_parquet(d / "pseudo_test.parquet")
    # пул v2 (отсортирован по массе): A1 + приманки в окне A1 и A3 (без ключа A3)
    pool = [(m1, metric_ik14(s1), s1)] + [(m1 * (1 + 3e-6), metric_ik14(x), x) for x in decoys[:2]] \
        + [(m3, metric_ik14(decoys[2]), decoys[2]), (500.0, metric_ik14(decoys[3]), decoys[3])]
    pool.sort()
    d = root / "datasets" / "ahmedberatozer" / "casmi26-v2-pool"
    d.mkdir(parents=True)
    pd.DataFrame({"key": [p[1] for p in pool], "pid": np.arange(len(pool)), "mass": [p[0] for p in pool],
                  "smiles": [p[2] for p in pool]}).to_parquet(d / "pool_meta.parquet")
    # PubChem tier: A1, A2 (случайная запись SMILES), приманки; популярность у A2 — вторая по величине в окне
    s2r = Chem.MolToSmiles(Chem.MolFromSmiles(s2), doRandom=True, isomericSmiles=True)
    pc = [(m1, s1, 1.0), (m2 * (1 - 2e-6), decoys[0], 9.0), (m2, s2r, 5.0), (m2 * (1 + 2e-6), decoys[1], 1.0),
          (m2 * (1 + 4e-6), decoys[4], 0.5), (m4 * (1 + 30e-6), s4, 3.0), (900.0, decoys[3], 0.0)]
    pc.sort()
    smis = [p[1] for p in pc]
    d = root / "casmi26-pubchem-tier"
    d.mkdir(parents=True)
    np.save(d / "pc_mass.npy", np.array([p[0] for p in pc], np.float64))
    np.save(d / "pc_off.npy", np.cumsum([0] + [len(s) for s in smis]).astype(np.int64))
    np.save(d / "pc_smiles.npy", np.frombuffer("".join(smis).encode(), np.uint8))
    d = root / "casmi26-pubchem-popularity-prior"
    d.mkdir(parents=True)
    np.save(d / "pc_lsid.npy", np.array([p[2] for p in pc], np.float16))
    np.save(d / "pc_lpmid.npy", np.zeros(len(pc), np.float16))
    np.save(d / "pool_lsid.npy", np.arange(len(pool), dtype=np.float16))
    np.save(d / "pool_lpmid.npy", np.zeros(len(pool), np.float16))
    np.save(d / "pool_np.npy", np.ones(len(pool), np.float16))
    # COCONUT и ChEBI/LM: стандартные InChIKey14, массы не отсортированы
    for sub, stem, ents in (("datasets/prvsiyan/coconut-casmi26-candidates", "coco", [(500.0, decoys[3]), (m3, s3)]),
                            ("chebi-lipidmaps-casmi26", "bio", [(m3, s3), (m3 * (1 + 1e-6), decoys[2])])):
        d = root / sub
        d.mkdir(parents=True)
        keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for _, s in ents]
        pickle.dump({"keys": keys, "smiles": [s for _, s in ents]}, open(d / f"{stem}_meta.pkl", "wb"))
        np.save(d / f"{stem}_mass.npy", np.array([x for x, _ in ents], np.float32))
    return dict(ids=ids, a1=a1, a2=a2, a3=a3, a4=a4, markush=mk[0].molecule_id if mk else None)


def selftest_run(run_py: Path, answers: pd.DataFrame) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        info = fake_inputs(root / "input", answers)
        env = dict(os.environ, RECALL_INPUT=str(root / "input"), RECALL_OUT=str(root / "out"),
                   RECALL_IDS=",".join(info["ids"]), RECALL_NPROC="2")
        r = subprocess.run([sys.executable, str(run_py)], env=env, capture_output=True, text=True, timeout=1200)
        print(r.stdout[-6000:], r.stderr[-3000:])
        assert r.returncode == 0, "run.py упал на игрушечных входах"
        df = pd.read_csv(root / "out" / "recall.csv").set_index("molecule_id")
        fs = df.first_source.to_dict()
        assert fs[info["a1"]] == "pool" and bool(df.loc[info["a1"], "pc_hit"]), df.loc[info["a1"]]
        assert fs[info["a2"]] == "pc" and int(df.loc[info["a2"], "pc_pop_rank"]) == 2, df.loc[info["a2"]]
        assert not bool(df.loc[info["a2"], "pool_hit"])
        assert fs[info["a3"]] == "coco" and bool(df.loc[info["a3"], "bio_hit"]), df.loc[info["a3"]]
        assert df.loc[info["a3"], "coco_key"] in ("std", "off|std", "off|taut|std", "taut|std"), df.loc[info["a3"]]
        assert fs[info["a4"]] == "absent" and int(df.loc[info["a4"], "pc_n"]) == 0, df.loc[info["a4"]]
        assert (df.loc[[info["a1"], info["a2"], info["a3"], info["a4"]], "key"]
                == df.loc[[info["a1"], info["a2"], info["a3"], info["a4"]], "key_csv"]).all()
        assert int(df.loc[info["a1"], "pool_n"]) == 3 and int(df.loc[info["a1"], "pool_n_formula"]) == 1
        if info["markush"]:
            assert fs[info["markush"]] == "markush"
        assert (root / "out" / "recall_summary.md").exists()
        # пул без SMILES: членство по хранимому ключу метрики, строка совпадения — по ключу в окне
        pm = root / "input" / "datasets" / "ahmedberatozer" / "casmi26-v2-pool" / "pool_meta.parquet"
        pd.read_parquet(pm).drop(columns="smiles").to_parquet(pm)
        r = subprocess.run([sys.executable, str(run_py)], env=env, capture_output=True, text=True, timeout=1200)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        df = pd.read_csv(root / "out" / "recall.csv").set_index("molecule_id")
        a1 = df.loc[info["a1"]]
        assert df.first_source[info["a1"]] == "pool" and pd.isna(a1.get("pool_hit")) and "off" in a1["pool_key"], a1
        assert a1["pool_key_win"] == a1["pool_key"] and int(a1["pool_hit_row"]) >= 0 and a1["pool_pop"] >= 0, a1
        assert df.first_source[info["a2"]] == "pc", df.loc[info["a2"]]
    print("selftest: run.py на игрушечных входах — OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--answers", default=None,
                    help="answers.csv псевдотеста (build_pseudotest.py); по умолчанию $CASMI_PSEUDO_ANSWERS, "
                         "затем artifacts/pseudo/answers.csv")
    ap.add_argument("--selftest", action="store_true", help="проверить чистые функции и прогнать run.py локально")
    args = ap.parse_args()
    path = Path(args.answers or os.environ.get("CASMI_PSEUDO_ANSWERS")
                or config.artifacts_dir() / "pseudo" / "answers.csv")
    assert path.exists(), f"нет {path}: передай --answers (answers.csv из scripts/build_pseudotest.py)"
    answers = pd.read_csv(path)
    missing = set(ANSWER_COLS) - set(answers.columns)
    assert not missing, f"в {path} нет колонок {missing}"
    k = config.artifacts_dir() / "kaggle" / "pseudo_recall_kernel"
    shutil.rmtree(k, ignore_errors=True)
    k.mkdir(parents=True)
    (k / "run.py").write_text(build_run(answers))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": DATASETS + [f"{args.user}/{d}" for d in OWN_DATASETS],
        "competition_sources": [], "kernel_sources": [], "model_sources": [], "docker_image": IMAGE}, indent=1))
    print(f"кернел: {k} ({len(answers)} ответов, run.py {(k / 'run.py').stat().st_size // 1024} КБ)")
    if args.selftest:
        selftest_lib()
        selftest_run(k / "run.py", answers)


if __name__ == "__main__":
    main()
