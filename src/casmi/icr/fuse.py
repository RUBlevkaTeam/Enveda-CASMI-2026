"""Модуль ноутбука для ICEBERG (docs/icr-spec.md §5; docs/icr-design.md §2.7): кандидаты для пересчёта (ice_candidates),
вход раннера из тестовых спектров (build_ice_input), запуск раннера подпроцессом (run_ice), перестановка групп одной
формулы по z-нормированным скорам (rerank) и чтение журнала загрузок моделей (loads_audit).

Чистая комната: поведение — по спецификации §5 и её векторам §9.3–9.5, а не по коду обёртки. z-нормировка — та же
арифметика, что _z нашего glr/fuse.py (MIT), оракул тестов — glr.fuse.rerank_multi с одним скорером.

Только stdlib (os, sys, json, math, time, subprocess — набор §5.0), абсолютные импорты, одним файлом: ноутбук грузит
модуль по пути (spec_from_file_location) в своём процессе, псевдо-дамп сохраняет исходник через inspect.getsource и
исполняет его в пустом модуле (exec), поэтому ни numpy / torch / rdkit, ни casmi.*, ни относительных импортов, ни
правок sys.path, ни обращений к __file__ на уровне модуля.
"""
import json
import math
import os
import subprocess
import sys
import time  # noqa: F401  (набор импортов модуля — контракт §5.0)

__all__ = ['build_ice_input', 'ice_candidates', 'run_ice', 'rerank']

RUNNER = 'icr_runner.py'                 # фасад внутри каталога пакета (дизайн §1.3)
IN_NAME, OUT_NAME = 'ice_in.json', 'ice_out.json'
META_SUFFIX = '.meta.json'               # meta раннера: OUT + '.meta.json'
LOADS_NAME = 'icr_loads.jsonl'           # журнал загрузок моделей рядом с фасадом (по объекту JSON в строке)
TAIL_CHARS = 3000                        # хвост вывода раннера в лог
TIMEOUT_TAIL_CHARS = 2000                # хвост вывода убитого по тайм-ауту раннера
META_LOG_KEYS = ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands', 'n_scored', 'seconds', 'pred_per_s',
                 'device', 'rdkit', 'max_mem_gb')
COVERED_MODE = 'positive'                # covered_only: точное равенство, с учётом регистра (§5.2 п.4)
COVERED_ADDUCTS = ('[M+H]+', '[M+Na]+')


# ---------------------------------------------------------------------------------------------- ice_candidates ----
def ice_candidates(smis, formulas, top_n=40):
    """SMILES для пересчёта ICEBERG (§5.1) → list. m = min(int(top_n), len(smis)) — срез Python (отрицательное m
    отсекает |m| позиций с конца). Частоты формул — среди formulas[:m] (равенство и хеш; None — тоже значение).
    Результат — SMILES из smis[:m], формула которых встречается там ≥ 2 раз, в ранговом порядке, без повторов (первое
    вхождение); пары берутся по позициям, лишние SMILES без формулы не рассматриваются."""
    m = min(int(top_n), len(smis))
    head = list(formulas[:m])
    count = {}
    for f in head:
        count[f] = count.get(f, 0) + 1
    return list(dict.fromkeys(s for s, f in zip(smis[:m], head) if count[f] >= 2))


# --------------------------------------------------------------------------------------------- build_ice_input ----
def _text(x):
    """«Строка» (§5.2): None или python float NaN (в том числе np.float64) → None, иначе str(x) (pd.NA → '<NA>')."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return str(x)


def _floats(v):
    """«Список float» (§5.2, F-ice-4): None → None; иначе [float(x) for x in v] целиком под одной защитой от TypeError
    (значение не итерируемо или элемент не приводится → None). ValueError не ловится: он отбрасывает спектр. Проверки
    «итерируемо ли» нет — строка итерируется посимвольно."""
    if v is None:
        return None
    try:
        return [float(x) for x in v]
    except TypeError:
        return None


def _peaks(v):
    """mz / it спектра: «список float», результат None → []."""
    got = _floats(v)
    return [] if got is None else got


def _spectrum(row):
    """Спектр из строки test_df (§5.2 п.2): ключи в порядке mz, it, prec, adduct, mode, instrument, ce_ev, ce_orig,
    ce_units. Атрибуты ms2_mzs, ms2_normalized_intensities, precursor_mz обязательны, остальные — «атрибут или None»."""
    return {
        'mz': _peaks(row.ms2_mzs),
        'it': _peaks(row.ms2_normalized_intensities),
        'prec': float(row.precursor_mz),
        'adduct': _text(getattr(row, 'adduct', None)),
        'mode': _text(getattr(row, 'ionization_mode', None)),
        'instrument': _text(getattr(row, 'instrument_type', None)),
        'ce_ev': _floats(getattr(row, 'collision_energy_ev', None)),
        'ce_orig': _text(getattr(row, 'collision_energy_orig', None)),
        'ce_units': _text(getattr(row, 'collision_energy_orig_units', None)),
    }


def build_ice_input(test_df, cands_by_mid, covered_only=True):
    """Вход раннера (§5.2) → list[dict] с ключами mid (str), spectra, cands (каждый кандидат через str) в этом порядке.

    Строки test_df.itertuples(index=False) группируются по str(molecule_id) с сохранением порядка (колонки нет —
    исключение из функции). Для каждой пары cands_by_mid.items() (порядок словаря) собираются спектры строк группы
    str(mid); исключение класса Exception при сборке отбрасывает этот спектр. covered_only: только спектры с
    mode == 'positive' (точно) и аддуктом [M+H]+ / [M+Na]+. Молекулы без спектров остаются (spectra=[]); cands = None
    — исключение из функции."""
    groups = {}
    for row in test_df.itertuples(index=False):
        groups.setdefault(str(row.molecule_id), []).append(row)
    items = []
    for mid, cands in cands_by_mid.items():
        spectra = []
        for row in groups.get(str(mid), ()):
            try:
                sp = _spectrum(row)
            except Exception:
                continue
            if covered_only and not (sp['mode'] == COVERED_MODE and sp['adduct'] in COVERED_ADDUCTS):
                continue
            spectra.append(sp)
        items.append({'mid': str(mid), 'spectra': spectra, 'cands': [str(c) for c in cands]})
    return items


# ----------------------------------------------------------------------------------------------------- run_ice ----
def _timeout_tail(e, timeout):
    """Хвост при тайм-ауте: пометка + последние символы вывода ребёнка без строгого декодирования (на POSIX
    TimeoutExpired.output — байты)."""
    got = e.output or ''
    if isinstance(got, bytes):
        got = got.decode('utf-8', 'replace')
    return f'[ice] runner timed out after {timeout:.0f}s and was killed; last output:\n' + got[-TIMEOUT_TAIL_CHARS:]


def run_ice(pkg_dir, items, workdir='/tmp/ice_work', device='cuda', budget_s=2700.0, site='/tmp/ice_site', python=None,
            extra_args=(), grace_s=300.0, log=print):
    """Запустить <pkg_dir>/icr_runner.py на items → разобранный ice_out.json ({str(mid): {smiles: скор | None}}) (§5.3).

    Не бросает Exception по своим ошибкам: любая ошибка логируется через log (если он задан) и даёт {}; исключение
    самого log в этой ветке не перехватывается. Старые ice_out.json и его meta удаляются заранее, ice_in.json
    перезаписывается (json.dump по умолчанию, allow_nan включён). argv: интерпретатор, раннер, pkg_dir, вход, выход,
    --device, --budget str(float(budget_s)), --site, затем extra_args; --wheels не передаётся. Тайм-аут —
    budget_s + grace_s при budget_s > 0, иначе нет. Код возврата не проверяется. Вывод завершившегося раннера
    декодируется строго в кодировке по умолчанию (ошибка → {}); после тайм-аута ребёнок убит, хвост — без строгого
    декодирования, берётся out.json, который раннер успел записать. При заданном log и существующей meta — один вызов
    log со словарём META_LOG_KEYS (ошибка чтения meta → {})."""
    try:
        os.makedirs(workdir, exist_ok=True)
        fin = os.path.join(workdir, IN_NAME)
        fout = os.path.join(workdir, OUT_NAME)
        fmeta = fout + META_SUFFIX
        for f in (fout, fmeta):
            if os.path.exists(f):
                os.remove(f)
        with open(fin, 'w', encoding='utf-8') as f:
            json.dump(items, f)
        cmd = [python or sys.executable, os.path.join(pkg_dir, RUNNER), pkg_dir, fin, fout,
               '--device', device, '--budget', str(float(budget_s)), '--site', site, *extra_args]
        timeout = budget_s + grace_s if budget_s > 0 else None
        try:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
            tail = p.stdout[-TAIL_CHARS:]
        except subprocess.TimeoutExpired as e:  # run() уже убил ребёнка
            tail = _timeout_tail(e, timeout)
        if log:
            log(tail)
        out = {}
        if os.path.exists(fout):
            with open(fout, encoding='utf-8') as f:
                out = json.load(f)
        if log and os.path.exists(fmeta):
            with open(fmeta, encoding='utf-8') as f:
                meta = json.load(f)
            log({k: meta.get(k) for k in META_LOG_KEYS})
        return out
    except Exception as e:
        if log:
            log(f'[ice] run_ice failed -> no ICE scores: {e!r}')
        return {}


# ------------------------------------------------------------------------------------------------------ rerank ----
def _z(vals):
    """z-нормировка (§5.4 E6; арифметика glr/fuse.py _z) → список той же длины. Годное значение — экземпляр int / float
    (isinstance: bool и np.float64 годны, np.float32 и numpy-int — нет), конечное. Годных меньше двух или разброс не
    > 0 → все нули; иначе (x − среднее) / разброс у годных и 0.0 у прочих. Среднее — встроенный sum годных (как float,
    в исходном порядке; в CPython ≥ 3.12 sum компенсированный) / их число; разброс — math.sqrt(sum((x − среднее) ** 2)
    / (число − 1))."""
    res = [0.0] * len(vals)
    good = {}                                   # позиция → float годного значения, в исходном порядке
    for at, v in enumerate(vals):
        if isinstance(v, (int, float)) and math.isfinite(v):
            good[at] = float(v)
    cnt = len(good)
    if cnt < 2:
        return res
    pts = list(good.values())
    centre = sum(pts) / cnt
    spread = math.sqrt(sum([(p - centre) ** 2 for p in pts]) / (cnt - 1))
    if spread > 0:
        for at, p in good.items():
            res[at] = (p - centre) / spread
    return res


def _clean(v):
    """E4: float(v), если v не None и float(v) конечно, иначе None. TypeError / ValueError не ловятся: их ловит
    вызывающая ячейка ноутбука и оставляет порядок."""
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _value(sc, i, smis, keys):
    """E3: значение члена i. dict (isinstance) — по smis[i], при None и заданных keys — по keys[i]; иначе
    последовательность — элемент i, если он есть, иначе None."""
    if not isinstance(sc, dict):
        return None if i >= len(sc) else sc[i]
    found = sc.get(smis[i])
    if found is None and keys is not None:
        found = sc.get(keys[i])
    return found


def _formula_groups(formulas, m):
    """E2: позиции 0..m−1 по значению formulas[pos] (равенство и хеш) — группы в порядке первого появления формулы,
    позиции внутри группы по возрастанию; группы из одной позиции отброшены."""
    by_formula = {}
    for pos in range(m):
        by_formula.setdefault(formulas[pos], []).append(pos)
    return [slots for slots in by_formula.values() if len(slots) > 1]


def rerank(smis, keys, scores, formulas, ice_scores, lam=0.5, top_n=60, min_covered=2):
    """Перестановка позиций списка кандидатов 0..n−1 по сигналу ICE (§5.4, E1–E9) → list[int].

    Пустой список или ложный ice_scores — тождество (E1). Иначе среди первых min(int(top_n), n) позиций берутся группы
    с одинаковой формулой (E2, _formula_groups). У группы значения ICE членов (E3 _value) очищаются (E4 _clean); если
    не-None среди них меньше max(2, min_covered), группа остаётся как есть (E5). Иначе
    fused_j = z(сырые scores)_j + lam · z(очищенные значения)_j (E6 _z, E7: lam как передан, без сетки равенств), члены
    упорядочиваются по (−fused_j, j) и раскладываются в позиции группы по возрастанию (E8). Прочие позиции не
    меняются (E9)."""
    count = len(smis)
    perm = list(range(count))
    if not count or not ice_scores:                                       # E1
        return perm
    groups = _formula_groups(formulas, min(int(top_n), count))
    need = max(2, min_covered)                                            # E5
    for slots in groups:
        ice = [_clean(_value(ice_scores, pos, smis, keys)) for pos in slots]
        if sum(v is not None for v in ice) < need:
            continue
        z_base = _z([scores[pos] for pos in slots])
        z_ice = _z(ice)
        fused = [z_base[j] + lam * z_ice[j] for j in range(len(slots))]
        ranked = sorted(range(len(slots)), key=lambda j: (-fused[j], j))
        for pos, j in zip(slots, ranked):
            perm[pos] = slots[j]
    return perm


# ------------------------------------------------------------------------------------------------- loads_audit ----
def loads_audit(pkg_dir):
    """Журнал загрузок моделей <pkg_dir>/icr_loads.jsonl (pid, sha256 чекпойнтов gen / inten, ggc, PL, numba, CPU — по
    записи на загрузку) → список словарей в порядке строк. Пустые строки пропускаются; нет файла, ошибка чтения, строка
    не JSON или не объект → []. Никогда не бросает Exception. Вне __all__: ноутбук зовёт его по имени для манифеста."""
    try:
        rows = []
        with open(os.path.join(pkg_dir, LOADS_NAME), encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not isinstance(r, dict):
                    return []
                rows.append(r)
        return rows
    except Exception:
        return []
