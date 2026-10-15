"""Форк публичного ноутбука «CASMI26 | v4n + Engine Fusion + Union [LB 0.399]» (seyitkaangunes, код Apache-2.0,
на основе ahmedberatozer v4n, prvsiyan, megayak) + наш A4P третьим списком.

Сам публичный ноутбук в репозиторий не кладётся: скрипт берёт скачанную копию (`kaggle kernels pull … -m`) и вставляет:
1. после ячейки их движка — ячейку OURS: наш пайплайн (ноутбук notebooks/casmi26_submission.ipynb, MODEL=A4P, без
   генерации, топ-40) в отдельном процессе (их пакет тоже называется `casmi`) и только с нашими датасетами
   (изолированный CASMI_KAGGLE_INPUT из /kaggle/input/datasets/<user>/*), тест — тот же COMP (подмена на 12 молекул
   при коммите);
2. в ячейку ICEBERG — наши кандидаты во вход ICEBERG/GLACIER (как их движок, группы одной формулы);
3. в ячейку слияния — взвешенный RRF трёх списков: v4n (1.0), их движок (ALPHA = 0.6), наш A4P (BETA), K = 3,
   затем перестановка изомеров по ICEBERG/GLACIER, как у них.

  python scripts/prepare_kaggle_fusion.py --user kratosyan --src <скачанный .ipynb> --beta 0.5
  kaggle kernels push -p artifacts/kaggle/fusion_kernel --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import argparse
import json
import re
import textwrap

from casmi import config

OURS_CELL = '''# OURS (kratosyan): наш пайплайн A4P (casmi-code + casmi-artifacts + casmi-static) в отдельном процессе → топ-40
OURS_SRC = {src!r}
OURS = {{}}
try:
    _t0 = time.time()
    _oi = '/kaggle/working/ours_input'
    os.makedirs(_oi, exist_ok=True)
    for _slug in ('casmi-code', 'casmi-artifacts', 'casmi-static', 'rdkit-wheel'):   # монтирование зависит от образа
        _hits = [h for pat in ('/kaggle/input/{{s}}', '/kaggle/input/*/{{s}}', '/kaggle/input/*/*/{{s}}')
                 for h in glob.glob(pat.format(s=_slug)) if os.path.isdir(h)]
        _dst = os.path.join(_oi, _slug)
        if _hits and not os.path.exists(_dst):
            os.symlink(sorted(_hits, key=len)[0], _dst)
    print('ours input:', sorted(os.listdir(_oi)), flush=True)
    open('/kaggle/working/ours_runner.py', 'w').write(OURS_SRC)
    _env = dict(os.environ, CASMI_KAGGLE_INPUT=_oi, CASMI_DATA=COMP, CASMI_CODE_LINK_DIR='/kaggle/working/ours_code',
                CASMI_ARTIFACTS='/kaggle/working/ours_art', OURS_OUT='/kaggle/working/ours_lists.json')
    _rr = subprocess.run([sys.executable, '/kaggle/working/ours_runner.py'], capture_output=True, text=True,
                         timeout=3 * 3600, env=_env, cwd='/kaggle/working')
    print(_rr.stdout[-3000:]); print(_rr.stderr[-3000:])
    OURS = json.load(open('/kaggle/working/ours_lists.json'))
    try:
        OURS_CONF = json.load(open('/kaggle/working/ours_lists_conf.json'))
    except Exception:
        OURS_CONF = {{}}
    print('ours conf', len(OURS_CONF), flush=True)
    print('ours lists', len(OURS), f'{{time.time()-_t0:.0f}}s', flush=True)
except Exception as _e:
    print('OURS FAILED -> without ours:', repr(_e))
'''

ICE_ADD = '''        print('ICE_UNION: engine candidates added to ICE input:', n_add, flush=True)
    if OURS:                             # ADDED (OURS): наши кандидаты тоже во вход ICEBERG/GLACIER
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMFo
        from rdkit import Chem as _Cho
        def _fo(s):
            try:
                return _CMFo(_Cho.MolFromSmiles(s))
            except Exception:
                return s
        n_add_o = 0
        for m in mids:
            o_ = OURS.get(str(m))
            if not o_:
                continue
            bs, bf = list(BASE[m][0][:TOPN]), list(BASE[m][4][:TOPN])
            have = set(cands.get(m, [])) | set(bs)
            os_ = [s for s in o_[:40] if s not in have]
            extra = ice_fuse.ice_candidates(bs + os_, bf + [_fo(s) for s in os_], len(bs) + len(os_))
            before = len(cands.get(m, []))
            cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
            n_add_o += len(cands[m]) - before
        print('ICE_UNION: our candidates added to ICE input:', n_add_o, flush=True)'''

FUSE3 = '''BETA = {beta}                              # вес нашего списка A4P в RRF
BETA_CONF = {beta_conf}                         # вес при уверенном библиотечном совпадении базы (lib_max ≥ LIB_TAU); None — BETA
POST_ICE_LAM, POST_GL_LAM = {post_ice}, {post_gl}   # вес ICE/GL в финальной перестановке СЛИТОГО списка (до слияния — ICE_LAM/GL_LAM)
HYG = {hyg}                                     # гигиена: скоры ICE/GL по ключу метрики; без двойных голосов таутомеров в нашем списке
_SK = {{}}
def _skey(s):
    if s not in _SK:
        _SK[s] = chem.score_key(s) or s
    return _SK[s]
def _by_key(d, smis, keys):
    """{{smiles: score}} → список, выровненный по smis: сначала по строке, иначе по ключу метрики (другая запись той же
    структуры в ICE-входе)."""
    if not d:
        return d
    km = {{}}
    for s_, v in d.items():
        if v is not None:
            km.setdefault(_skey(s_), v)
    return [d.get(s_) if d.get(s_) is not None else km.get(k) for s_, k in zip(smis, keys)]
BETA_MODE, BETA_P1_THR, BETA_LOW, BETA_Q, BETA_NOICE = {beta_mode!r}, {p1_thr}, {beta_low}, {beta_q}, {beta_noice}
_P1 = {{str(m): (v or {{}}).get('p1') for m, v in (globals().get('OURS_CONF') or {{}}).items()}}
_PQ = sorted(x for x in _P1.values() if x is not None)
_PCUT = (_PQ[len(_PQ) // 3], _PQ[2 * len(_PQ) // 3]) if len(_PQ) >= 3 else None
_NB = {{}}
def _beta_of(mid):
    b = BASE.get(mid, BASE.get(str(mid)))
    if BETA_CONF is not None and b is not None and b[2] >= LIB_TAU:
        beta = BETA_CONF
    else:
        beta = BETA
        p1 = _P1.get(str(mid))
        if BETA_MODE == 'p1thr' and p1 is not None and p1 < BETA_P1_THR:
            beta = BETA_LOW            # неуверенный наш №1 — пропускаем вперёд №1 v4n
        elif BETA_MODE == 'p1q' and p1 is not None and _PCUT:
            beta = BETA_Q[0] if p1 < _PCUT[0] else (BETA_Q[1] if p1 < _PCUT[1] else BETA_Q[2])
    if BETA_NOICE is not None:          # молекулы без скоров ICE (отрицательная мода и пр.): опора на наш список
        _ice = ICE_SCORES.get(str(mid), {{}}) if isinstance(ICE_SCORES, dict) else {{}}
        if not any(v is not None for v in _ice.values()):
            beta = BETA_NOICE
    _NB[beta] = _NB.get(beta, 0) + 1
    return beta
def fuse3(v_smis, e_smis, e_keys, o_smis, n=40, beta=BETA):
    sc, smi_of = {{}}, {{}}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r); smi_of.setdefault(k, s)
    o_seen, r = set(), 0
    for s in o_smis:
        k = chem.score_key(s) or s
        if HYG and k in o_seen:             # таутомерный дубль в нашем списке не голосует дважды
            continue
        o_seen.add(k); r += 1
        sc[k] = sc.get(k, 0.0) + beta / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]

if ENG or OURS:'''


# Раннеры ICEBERG/GLACIER берут CE спектра как mean(ce_ev): суммарный спектр «20,40,60» сравнивается с предсказанием
# при 40 эВ, а склейку предсказаний 20+40+60 (SUM_CE, уже есть в раннерах) делают только при неизвестной CE.
SUM_CE_FIX = """    n_sum = 0                            # ADDED (kratosyan): суммарные спектры → склейка SUM_CE в раннерах
    for _it in items:
        for _sp in _it['spectra']:
            if _sp.get('ce_units') != 'NCE' and _sp.get('ce_ev') is not None and len(_sp['ce_ev']) > 1:
                _sp['ce_ev'] = None; n_sum += 1
    print('SUM_CE: summed spectra sent as 20+40+60 merge:', n_sum, flush=True)
"""

POP_FIX = r"""
# (kratosyan) популярность PubChem-канала: приватные pc_lsid/pc_lpmid (по позиции в хранилище) заменены поиском
# по хешу стандартного InChIKey14 в нашей таблице pop_hash/pop_lsid/pop_lpmid (датасет casmi-pop)
_POP_FN = '''
def _pop_of(keys):
    q = np.array([k if len(k) == 14 else 'AAAAAAAAAAAAAA' for k in keys], dtype='S14').view(np.uint8).reshape(-1, 14)
    lo = q[:, :8].copy().view(np.uint64).ravel()
    hi = np.zeros((len(q), 8), np.uint8); hi[:, :6] = q[:, 8:]
    h = lo ^ (hi.view(np.uint64).ravel() * np.uint64(0x9E3779B97F4A7C15))
    ph = _W['ph']; pos = np.minimum(np.searchsorted(ph, h), len(ph) - 1); hit = ph[pos] == h
    return np.where(hit, _W['pls'][pos] + _W['plp'][pos], np.float32(np.log1p(1.0))).astype(np.float32)
'''
V17_PATCH = V17_PATCH.replace("_init_worker0 = init_worker", "_init_worker0 = init_worker\n" + _POP_FN, 1)
V17_PATCH = V17_PATCH.replace(
    "        _W['ls'] = np.load(os.path.join(_POP_DIR, 'pc_lsid.npy'), mmap_mode='r')\n"
    "        _W['lp'] = np.load(os.path.join(_POP_DIR, 'pc_lpmid.npy'), mmap_mode='r')",
    "        _W['ls'] = True\n        _W['ph'] = np.load(os.path.join(_POP_DIR, 'pop_hash.npy'))\n"
    "        _W['pls'] = np.load(os.path.join(_POP_DIR, 'pop_lsid.npy')).astype(np.float32)\n"
    "        _W['plp'] = np.load(os.path.join(_POP_DIR, 'pop_lpmid.npy')).astype(np.float32)", 1)
V17_PATCH = V17_PATCH.replace(
    "    for i, s in enumerate(smis):\n        m = Chem.MolFromSmiles(s)\n        if m is None:\n            continue\n"
    "        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True",
    "    _iks = [''] * n\n    for i, s in enumerate(smis):\n        m = Chem.MolFromSmiles(s)\n        if m is None:\n"
    "            continue\n        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True\n"
    "        if 'ph' in _W and _POP_LAM > 0:\n            try:\n                _iks[i] = Chem.MolToInchiKey(m)[:14]\n"
    "            except Exception:\n                pass", 1)
V17_PATCH = V17_PATCH.replace(
    "    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32))"
    " if use_pop else np.zeros(n, np.float32)",
    "    pop = _pop_of(_iks) if use_pop else np.zeros(n, np.float32)", 1)
assert "_pop_of(_iks)" in V17_PATCH and "pop_hash.npy" in V17_PATCH and "_iks[i] = Chem.MolToInchiKey" in V17_PATCH
print('(kratosyan) V17_PATCH: популярность по хешу InChIKey14', flush=True)
"""


# Последняя ячейка: в выводе только submission.csv и run_manifest.json. Иначе остаются тысячи служебных файлов
# (кэш спектров, ice_work/gl_work, numba), и `kaggle kernels output` листает их постранично → 429 / SSL-ошибки API.
CLEANUP = """# (kratosyan) cleanup: keep only submission.csv and run_manifest.json in the output
import os as _os, shutil as _sh, hashlib as _hl, json as _js, glob as _gl
_h = {}
for _f in ['eng_lists.json', 'ours_lists.json', 'pc_lists.json', 'submission.csv', 'ice_work/ice_in.json',
           'ice_work/ice_out.json', 'gl_work/gl_out.json']:
    _fp = _os.path.join('/kaggle/working', _f)
    if _os.path.exists(_fp):
        _h[_f] = _hl.sha256(open(_fp, 'rb').read()).hexdigest()[:16]
_h['rdkit_wheels'] = sorted(_os.path.basename(w) for w in _gl.glob('/kaggle/input/**/rdkit-*.whl*', recursive=True))
try:
    _m = _js.load(open('/kaggle/working/run_manifest.json'))
except Exception:
    _m = {}
_m['kratosyan_hashes'] = _h
_js.dump(_m, open('/kaggle/working/run_manifest.json', 'w'), indent=1)
print('hashes:', _h)
_keep = {'submission.csv', 'run_manifest.json'}
for _n in _os.listdir('/kaggle/working'):
    _p = _os.path.join('/kaggle/working', _n)
    if _n in _keep:
        continue
    try:
        _sh.rmtree(_p) if (_os.path.isdir(_p) and not _os.path.islink(_p)) else _os.remove(_p)
    except Exception as _e:
        print('cleanup skip', _n, repr(_e))
print('output:', sorted(_os.listdir('/kaggle/working')))
"""

# Проба-счётчик (H5a): в сабмите только первый кандидат каждой молекулы — скор = доля молекул с верным №1
PROBE_TOP1 = """# (kratosyan) PROBE: keep only the top-1 candidate per molecule
_sub = pd.read_csv('submission.csv')
_sub['smiles'] = _sub.smiles.map(lambda s: [x for x in str(s).split(';') if x][0])
assert len(_sub) and _sub.smiles.str.len().min() > 0
_sub.to_csv('submission.csv', index=False)
print('PROBE top-1 written:', len(_sub))
"""

# GPU-образ, на котором форк работал целиком (casmi26-d3-sumce, 2026-10-02 17:08: ICEBERG/GLACIER + T4)
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

POP_PUBLIC = "dmitriigluzdov/casmi26-pubchem-popularity-prior"   # pc_*/pool_* в порядке хранилища и пула v4n (MIT/CC0)


def patch_popularity(nb, pop_lam: float | None = None, pool_mu: float | None = None, src: str = "ours") -> bool:
    """v29: приватные таблицы популярности (pc_lsid/pc_lpmid, pool_lsid/pool_lpmid) →
    src='ours' — наша хеш-таблица InChIKey14 (casmi-pop) для PubChem-канала + наши pool_*;
    src='public' — публичный датасет POP_PUBLIC: те же имена файлов и порядок строк, код v29 не меняется.
    pop_lam / pool_mu — свои веса популярности в PubChem-канале и в пуле (0 — выключить)."""
    found = False
    for c in nb["cells"]:
        if src == "public":
            s = "".join(c["source"])
            if pop_lam is not None:
                s = re.sub(r"^POP_LAM, POP_UNION = [0-9.]+, ", f"POP_LAM, POP_UNION = {pop_lam}, ", s, flags=re.M)
            if pool_mu is not None:
                s = re.sub(r"^POOLPOP_MU = [0-9.]+", f"POOLPOP_MU = {pool_mu}", s, flags=re.M)
            found |= "find('pc_lsid.npy')" in s
            c["source"] = s.splitlines(keepends=True)
            continue
        s = "".join(c["source"])
        if pop_lam is not None and re.search(r"^POP_LAM, POP_UNION = [0-9.]+, ", s, flags=re.M):
            s = re.sub(r"^POP_LAM, POP_UNION = [0-9.]+, ", f"POP_LAM, POP_UNION = {pop_lam}, ", s, flags=re.M)
        if pool_mu is not None and re.search(r"^POOLPOP_MU = [0-9.]+", s, flags=re.M):
            s = re.sub(r"^POOLPOP_MU = [0-9.]+", f"POOLPOP_MU = {pool_mu}", s, flags=re.M)
        if "find('pc_lsid.npy')" in s:
            s = s.replace("find('pc_lsid.npy')", "find('pop_hash.npy')")
            found = True
        lines = s.splitlines(keepends=True)
        at = [k for k, line in enumerate(lines) if line.startswith("V17_PATCH = ")]
        if at:
            lines.insert(at[0] + 1, POP_FIX)
            s = "".join(lines)
        c["source"] = s.splitlines(keepends=True)
    return found


# генерация в нашем списке: слитый список (топ-25 пула + топ-25 продуктов) первым, затем остаток топ-k пула
# без дублей по InChIKey14 — длина до k
GEN_MERGE = """preds = {m: _gen_then_pool(gen_preds.get(m, []), v) for m, v in preds.items()}"""
GEN_HELPER = """
def _gen_then_pool(gen, pool, k={k}):
    from rdkit import Chem
    out, seen = [], set()
    for s in list(gen) + list(pool):
        m = Chem.MolFromSmiles(s)
        ik = Chem.MolToInchiKey(m)[:14] if m is not None else s
        if ik not in seen:
            seen.add(ik); out.append(s)
    return out[:k]
"""


# Уверенность нашего списка для адаптивного BETA (H2): p1 = softmax(скоры ансамбля) №1 по всем кандидатам молекулы (T = 1),
# margin = скор №1 − скор №2 (как scratchpad/margin.py аудита; P(№1 верен) по бинам p1 ≈ 0.19/0.50/0.60/0.84/0.96)
CONF_CODE = """_cd = f[['molecule_id']].assign(_s=np.asarray(score, float))
_cd['_e'] = np.exp(_cd._s - _cd.groupby('molecule_id')._s.transform('max'))
_cg = _cd.groupby('molecule_id')
_p1 = _cg._e.max() / _cg._e.sum()
_s12 = _cg._s.apply(lambda x: np.sort(x.to_numpy())[::-1][:2])
_ours_conf = {str(m): {'p1': float(_p1[m]), 'margin': float(v[0] - v[1]) if len(v) > 1 else 10.0} for m, v in _s12.items()}
"""

# Библиотечное сходство молекулы для BASE без Engine 1 (prepare_kaggle_e006.py --no-e1): lib_max — максимум cos_max по
# кандидатам (как приоритет ICE в нашем ноутбуке; гейт PubChem LIB_TAU), lib_ent — то же по ent_max (для перекалибровки
# LIB_TAU: шкала Engine 1 другая). Нет признака у всех кандидатов → 0
EXTRA_CODE = """_lx = f.groupby('molecule_id', sort=False)[[c for c in ('cos_max', 'ent_max') if c in f.columns]].max().fillna(0.0)
_ours_extra = {str(m): {'lib_max': float(r.get('cos_max', 0.0)), 'lib_ent': float(r.get('ent_max', 0.0))}
               for m, r in _lx.iterrows()}
"""


def ours_runner_source(nb_path, k: int = 40, model: str = "A4P", gen: bool = False, extra: bool = False) -> str:
    """Скрипт из нашего ноутбука: конфиг (A4P, без проб) → библиотека → LTR (→ генерация) → топ-k в $OURS_OUT.
    extra — ещё и библиотечное сходство молекул (EXTRA_CODE) в $OURS_OUT с суффиксом _extra.json."""
    nb = json.load(open(nb_path))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cfg, setup, cache, main = cells[0], cells[1], cells[2], cells[3]
    cfg = re.sub(r"^MODEL = .*$", f"MODEL = '{model}'", cfg, flags=re.M)
    cfg = re.sub(r"^PROBE = .*$", "PROBE = None", cfg, flags=re.M)
    cfg = re.sub(r"^GEN = .*$", f"GEN = {gen}", cfg, flags=re.M)
    cfg = re.sub(r"^ICE = (\w+)", "ICE = False", cfg, flags=re.M)   # ICEBERG/GLACIER считает сам форк
    assert re.search(r"^ICE = False", cfg, flags=re.M) and re.search(rf"^GEN = {gen}$", cfg, flags=re.M)
    m = re.search(r"^( *)preds = ltr\.rank_top\(f, score\)\n", main, flags=re.M)
    assert m, "preds = ltr.rank_top(f, score) не найден"
    # CONF_CODE — с отступом строки preds: в ноутбуке она внутри ветки LTR (иначе IndentationError, oursgap v1)
    main = main[:m.start()] + f"{m.group(1)}preds = ltr.rank_top(f, score, k={k})\n" + \
        textwrap.indent(CONF_CODE + (EXTRA_CODE if extra else ""), m.group(1)) + main[m.end():]
    if gen:
        old_gen = "preds = {m: gen_preds.get(m, v) for m, v in preds.items()}"
        assert main.count(old_gen) == 1
        main = GEN_HELPER.format(k=k) + main.replace(old_gen, GEN_MERGE)
    dump = ("\nimport json as _json\n_json.dump({str(m): list(v) for m, v in preds.items()}, "
            "open(os.environ['OURS_OUT'], 'w'))\nprint('OURS: списков', len(preds))\n"
            "_ours_conf = globals().get('_ours_conf', {})\n"
            "_json.dump(_ours_conf, open(os.environ['OURS_OUT'].replace('.json', '_conf.json'), 'w'))\n"
            "print('OURS conf:', len(_ours_conf))\n")
    if extra:
        dump += ("_ours_extra = globals().get('_ours_extra', {})\n"
                 "_json.dump(_ours_extra, open(os.environ['OURS_OUT'].replace('.json', '_extra.json'), 'w'))\n"
                 "print('OURS extra (lib_max):', len(_ours_extra))\n")
    body = "\n\n".join([cfg, setup, cache, main, dump])
    # под защитой __main__: сборка кэша и фрагментация запускают процессы через spawn, а без защиты каждый дочерний
    # процесс заново выполнял бы весь скрипт (зависание; в Jupyter этого нет — у __main__ там нет файла)
    return "if __name__ == '__main__':\n" + textwrap.indent(body, "    ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--src", required=True, help="скачанный .ipynb публичного ноутбука 0.399")
    ap.add_argument("--src-meta", default=None, help="его kernel-metadata.json (датасеты, образ)")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--beta-conf", type=float, default=None,
                    help="вес нашего списка у молекул с уверенным библиотечным совпадением базы (lib_max ≥ LIB_TAU)")
    ap.add_argument("--model", default="A4P", help="наша LTR-модель для третьего списка")
    ap.add_argument("--pop-lam", type=float, default=None, help="вес популярности в PubChem-канале (v29: 0.25; 0 — выкл.)")
    ap.add_argument("--pop-src", choices=["ours", "public"], default="ours",
                    help="таблицы популярности: наши (casmi-pop) или публичные dmitriigluzdov (сумма по CID, как у автора v29)")
    ap.add_argument("--pool-mu", type=float, default=None, help="вес популярности в пуле (v29: 0.15; 0 — выкл.)")
    ap.add_argument("--ours-k", type=int, default=40, help="длина нашего списка в слиянии")
    ap.add_argument("--ours-gen", action="store_true", help="наш список с генерацией кандидатов (casmi.generate)")
    ap.add_argument("--sum-ce", action="store_true", help="суммарные спектры в ICEBERG/GLACIER — склейкой 20+40+60")
    ap.add_argument("--ice-budget", type=int, default=None, help="ICE_BUDGET, с (v29: 5400; не успевшие молекулы без ICE)")
    ap.add_argument("--gl-budget", type=int, default=None, help="GL_BUDGET, с (v29: 4000)")
    ap.add_argument("--post-ice-lam", type=float, default=None, help="вес ICE в финальной перестановке слитого списка (v29: = ICE_LAM 1.0)")
    ap.add_argument("--post-gl-lam", type=float, default=None, help="вес GL в финальной перестановке слитого списка (v29: = GL_LAM 1.0)")
    ap.add_argument("--hygiene", action="store_true", help="скоры ICE/GL по ключу метрики; без двойных голосов таутомеров нашего списка")
    ap.add_argument("--probe-top1", action="store_true", help="проба: в сабмите только первый кандидат")
    ap.add_argument("--beta-mode", choices=["const", "p1thr", "p1q"], default="const",
                    help="BETA по молекуле: const; p1thr — BETA_LOW при p1 < порога; p1q — по третям p1 в тесте (H2)")
    ap.add_argument("--p1-thr", type=float, default=0.3)
    ap.add_argument("--beta-low", type=float, default=0.95)
    ap.add_argument("--beta-q", type=float, nargs=3, default=[0.9, 1.25, 1.8])
    ap.add_argument("--beta-noice", type=float, default=None, help="BETA для молекул без скоров ICE (H2)")
    ap.add_argument("--no-ours", action="store_true", help="без нашего списка (OURS = {}): чистая база для сравнения")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ Kaggle (по умолчанию — проверенный GPU-образ)")
    ap.add_argument("--slug", default="casmi26-fusion")
    ap.add_argument("--out", default="fusion_kernel")
    args = ap.parse_args()
    nb = json.load(open(args.src))
    src = ours_runner_source(config.PROJECT_ROOT / "notebooks" / "casmi26_submission.ipynb", k=args.ours_k,
                             model=args.model, gen=args.ours_gen)
    code = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    find = lambda pat: next(i for i in code if pat in "".join(nb["cells"][i]["source"]))  # noqa: E731
    i_eng, i_ice, i_fuse = find("ENG_FILES = {"), find("ICE_SCORES, ice_stats"), find("def fuse2(")
    s = "".join(nb["cells"][i_ice]["source"])
    old = "        print('ICE_UNION: engine candidates added to ICE input:', n_add, flush=True)"
    assert s.count(old) == 1
    nb["cells"][i_ice]["source"] = s.replace(old, ICE_ADD).splitlines(keepends=True)
    s = "".join(nb["cells"][i_fuse]["source"])
    assert s.count("\nif ENG:") == 1 and "fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])" in s
    s = s.replace("\nif ENG:", "\n" + FUSE3.format(beta=args.beta, beta_conf=args.beta_conf, hyg=args.hygiene,
                                                    beta_mode=args.beta_mode, p1_thr=args.p1_thr, beta_low=args.beta_low,
                                                    beta_q=tuple(args.beta_q), beta_noice=args.beta_noice,
                                                    post_ice=("ICE_LAM" if args.post_ice_lam is None else args.post_ice_lam),
                                                    post_gl=("GL_LAM" if args.post_gl_lam is None else args.post_gl_lam)))
    old_rr = ("            if ice:\n                try:\n                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], ice, lam=ICE_LAM, top_n=len(fsm))\n"
              "                    _g = gl_of(mid)\n                    if _g:\n"
              "                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g], [ICE_LAM, GL_LAM], top_n=len(fsm))\n")
    new_rr = ("            if ice and (POST_ICE_LAM > 0 or POST_GL_LAM > 0):\n                try:\n"
              "                    _i = _by_key(ice, fsm, fk) if HYG else ice\n"
              "                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], _i, lam=POST_ICE_LAM, top_n=len(fsm))\n"
              "                    _g = gl_of(mid)\n                    if _g:\n"
              "                        _g = _by_key(_g, fsm, fk) if HYG else _g\n"
              "                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_i, _g], [POST_ICE_LAM, POST_GL_LAM], top_n=len(fsm))\n")
    assert s.count(old_rr) == 1, "финальная перестановка ICE/GL не найдена"
    s = s.replace(old_rr, new_rr)
    old_pr = "    print('fused (+ICE) submission written;"
    assert s.count(old_pr) == 1
    s = s.replace(old_pr, "    print('BETA по молекулам:', _NB)\n" + old_pr)
    s = s.replace("        e = ENG.get(str(mid))\n        if e and e['smiles']:\n            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])",
                  "        e = ENG.get(str(mid)) or {'smiles': [], 'keys': []}\n        o_ = OURS.get(str(mid), [])\n"
                  "        if e['smiles'] or o_:\n            fsm, fk, fsc = fuse3(vs, e['smiles'], e['keys'], o_, beta=_beta_of(mid))")
    assert "fuse3(vs, e['smiles'], e['keys'], o_, beta=_beta_of(mid))" in s
    nb["cells"][i_fuse]["source"] = s.splitlines(keepends=True)
    body = ("OURS = {}   # (kratosyan) без нашего списка — чистая база для сравнения\n" if args.no_ours
            else OURS_CELL.format(src=src, user=args.user))
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": body.splitlines(keepends=True)}
    nb["cells"].insert(i_eng + 1, cell)
    pop = patch_popularity(nb, args.pop_lam, args.pool_mu, args.pop_src)
    if args.ice_budget or args.gl_budget:   # бюджеты ICEBERG/GLACIER на скрытом тесте (коммит — ICE_BUDGET 300, как было)
        nb_ice = nb_gl = 0
        for c in nb["cells"]:
            s_ = "".join(c["source"])
            if args.ice_budget:
                s_, k = re.subn(r"^(TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = \d+, [0-9.]+, )\d+(, \w+)",
                                rf"\g<1>{args.ice_budget}\g<2>", s_, flags=re.M)
                nb_ice += k
            if args.gl_budget:
                s_, k = re.subn(r"^(GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = .*, [0-9.]+, )\d+$",
                                rf"\g<1>{args.gl_budget}", s_, flags=re.M)
                nb_gl += k
            c["source"] = s_.splitlines(keepends=True)
        assert nb_ice == bool(args.ice_budget) and nb_gl == bool(args.gl_budget), (nb_ice, nb_gl)
    if args.probe_top1:
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": PROBE_TOP1.splitlines(keepends=True)})
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                        "source": CLEANUP.splitlines(keepends=True)})
    if args.sum_ce:   # суммарные спектры «20,40,60» → склейка предсказаний 20+40+60 в ICEBERG/GLACIER
        old_items = "    items = ice_fuse.build_ice_input(te, cands)\n"
        hit = [c for c in nb["cells"] if c["cell_type"] == "code" and old_items in "".join(c["source"])]
        assert len(hit) == 1 and "".join(hit[0]["source"]).count(old_items) == 1
        hit[0]["source"] = "".join(hit[0]["source"]).replace(old_items, old_items + SUM_CE_FIX).splitlines(keepends=True)
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
        "# CASMI26 fusion: public v4n + engine [LB 0.399] + our A4P\n\n",
        "Fork of seyitkaangunes/casmi26-v4n-engine-fusion-union-lb-0-399 (Apache-2.0; credits there: ahmedberatozer v4n, "
        "prvsiyan, megayak, ms-pred ICEBERG/GLACIER). Added: our A4P list as a third RRF input (weight BETA) and its "
        "candidates in the ICEBERG/GLACIER union.\n"]})
    out = config.artifacts_dir() / "kaggle" / args.out
    out.mkdir(parents=True, exist_ok=True)
    fn = f"{args.slug}.ipynb"
    json.dump(nb, open(out / fn, "w"), ensure_ascii=False, indent=1)
    meta = json.load(open(args.src_meta)) if args.src_meta else {}
    ours_ds = ([] if args.no_ours else [f"{args.user}/casmi-code", f"{args.user}/casmi-artifacts",
                                        f"{args.user}/casmi-static", f"{args.user}/rdkit-wheel"]) + \
        ([(POP_PUBLIC if args.pop_src == "public" else f"{args.user}/casmi-pop")] if pop else [])
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": fn, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [d for d in meta.get("dataset_sources", []) if d] + ours_ds,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"], "kernel_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": args.docker_image}, indent=1))
    # образ закреплён: без него берётся «последний», а 2026-10-02 Kaggle сменил его — колесо RDKit cp312 у ICEBERG/GLACIER
    # перестало ставиться и пересчёт изомеров молча выключился (docker_image автора v29 — CPU-образ, тоже не годится)
    print(f"готово: {out / fn}; BETA {args.beta} (уверенные: {args.beta_conf}); ячеек {len(nb['cells'])}; популярность v29: {pop} ({args.pop_src}; λ {args.pop_lam}, μ {args.pool_mu}); наш список: топ-{args.ours_k}{' + генерация' if args.ours_gen else ''}; SUM_CE {args.sum_ce}; бюджеты ICE/GL {args.ice_budget}/{args.gl_budget}; пост-ICE/GL {args.post_ice_lam}/{args.post_gl_lam}; гигиена {args.hygiene}; проба top-1 {args.probe_top1}; BETA-режим {args.beta_mode} (порог {args.p1_thr}/{args.beta_low}, трети {args.beta_q}, без ICE {args.beta_noice})")


if __name__ == "__main__":
    main()
