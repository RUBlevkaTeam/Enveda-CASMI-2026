"""Модуль, совместимый с gl_fuse (docs/glr-spec.md §4): запуск раннера GLACIER подпроцессом (run_gl), перестановка групп
одной формулы по z-нормированным скорам (rerank_multi) и чтение журнала загрузок модели (loads_audit).

Только stdlib, абсолютные импорты, одним файлом (§1.9): ноутбук грузит модуль по пути (spec_from_file_location), а
псевдо-дамп исполняет его исходный текст в пустом модуле (exec), поэтому ни относительных импортов, ни casmi.*, ни
обращений к __file__ на уровне модуля.
"""
import json
import math
import os
import subprocess
import sys

__all__ = ['run_gl', 'rerank_multi', 'loads_audit']

RUNNER = 'gl_runner.py'                  # фасад внутри каталога пакета
IN_NAME, OUT_NAME = 'gl_in.json', 'gl_out.json'
META_SUFFIX = '.meta.json'               # meta раннера: OUT + '.meta.json'
LOADS_NAME = 'glr_loads.jsonl'           # журнал загрузок модели рядом с фасадом (по объекту JSON в строке)
TAIL_CHARS = 3000                        # хвост вывода раннера в лог
TIMEOUT_TAIL_CHARS = 2000                # хвост вывода убитого по тайм-ауту раннера
META_LOG_KEYS = ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands', 'n_scored', 'seconds', 'pred_per_s',
                 'device', 'rdkit', 'max_mem_gb')


# ------------------------------------------------------------------------------------------------------ run_gl ----
def _timeout_tail(e, timeout):
    """Хвост при тайм-ауте: пометка + последние символы вывода ребёнка (на POSIX TimeoutExpired.output — bytes)."""
    got = e.output or ''
    if isinstance(got, bytes):
        got = got.decode('utf-8', 'replace')
    return f'[gl] runner timed out after {timeout:.0f}s and was killed; last output:\n' + got[-TIMEOUT_TAIL_CHARS:]


def run_gl(pkg_dir, items, workdir='/tmp/gl_work', device='cuda', budget_s=2400.0, site='/tmp/ice_site', wheels=None,
           python=None, extra_args=(), grace_s=300.0, log=print):
    """Запустить <pkg_dir>/gl_runner.py на items и вернуть разобранный gl_out.json ({str(mid): {smiles: скор | None}}).

    Не бросает Exception: любая ошибка логируется через log (если задан) и даёт {}; исключение самого log в этой
    ветке не перехватывается (как у эталона). Старые gl_out.json и его
    meta удаляются заранее, gl_in.json перезаписывается (json.dump по умолчанию, allow_nan включён). Тайм-аут
    подпроцесса — budget_s + grace_s при budget_s > 0, иначе без тайм-аута; код возврата не проверяется: после
    тайм-аута или падения берётся последний out.json, который раннер успел записать (§4.1)."""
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
               '--device', device, '--budget', str(float(budget_s)), '--site', site]
        if wheels:
            cmd += ['--wheels', wheels]
        cmd += list(extra_args)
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
            log(f'[gl] run_gl failed -> no GLACIER scores: {e!r}')
        return {}


# ------------------------------------------------------------------------------------------------ rerank_multi ----
def _z(vals):
    """z-нормировка (§4.2 R7) → список той же длины. Годное значение — экземпляр int / float (isinstance: bool и
    подклассы float годны, np.float32 и numpy-int — нет), конечное. Годных меньше двух или разброс не > 0 → все нули;
    иначе (x − среднее) / разброс у годных и 0.0 у прочих. Среднее — встроенный sum годных (как float, в исходном
    порядке; в CPython ≥ 3.12 sum компенсированный) / их число; разброс — math.sqrt(sum((x − среднее) ** 2) / (число −
    1)). Арифметика та же, что у _gc_z в scripts/prepare_kaggle_e006.py (GL_COVERED_CELL)."""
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
    """R4: float(v), если v не None и float(v) конечно, иначе None; TypeError / ValueError → None (OverflowError — нет)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _value(sc, i, smis, keys):
    """R3: значение члена i у скорера. dict (и подклассы) — по smis[i], при отсутствии / None и заданных keys — по
    keys[i]; последовательность — элемент i, если он есть, иначе None."""
    if not isinstance(sc, dict):
        return None if i >= len(sc) else sc[i]
    found = sc.get(smis[i])
    if found is None and keys is not None:
        found = sc.get(keys[i])
    return found


def rerank_multi(smis, keys, scores, formulas, score_dicts, lams, top_n=60, min_covered=2, tie_eps=1e-9):
    """Новый порядок списка — перестановка индексов 0..n−1 (§4.2).

    Внутри групп одной формулы среди первых top_n позиций: fused = z(сырые scores) + Σ_k λ_k · z(скорер k) по
    скорерам с ≥ 2 значениями в группе (слева направо); группа обрабатывается, только если у какого-то скорера
    ≥ max(2, min_covered) значений. При ≥ 2 таких скорерах и tie_eps > 0 fused → round(fused / tie_eps) (сетка
    равенств). Члены группы сортируются по (−fused, позиция в группе) и занимают слоты группы по возрастанию;
    остальные позиции не меняются. Неактивные скореры ({}, [], None) пропускаются, их λ не читается."""
    if len(score_dicts) != len(lams):
        raise ValueError(f'rerank_multi: {len(score_dicts)} score_dicts vs {len(lams)} lams')
    act = [(sc, float(lam)) for sc, lam in zip(score_dicts, lams) if sc]
    n = len(smis)
    order = list(range(n))
    if n == 0 or not act:
        return order
    groups = {}
    for i in range(min(int(top_n), n)):
        groups.setdefault(formulas[i], []).append(i)
    gate = max(2, min_covered)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        vals = [[_clean(_value(sc, i, smis, keys)) for i in idx] for sc, _ in act]
        cov = [sum(v is not None for v in vs) for vs in vals]
        if not any(c >= gate for c in cov):
            continue
        fused = _z([scores[i] for i in idx])
        n_act = 0
        for (_, lam), vs, c in zip(act, vals, cov):
            if c >= 2:
                fused = [f + (lam * z) for f, z in zip(fused, _z(vs))]
                n_act += 1
        if n_act >= 2 and tie_eps > 0:
            fused = [round(f / tie_eps) for f in fused]
        new = sorted(range(len(idx)), key=lambda j: (-fused[j], j))
        for slot, src in zip(idx, new):
            order[slot] = idx[src]
    return order


# ------------------------------------------------------------------------------------------------- loads_audit ----
def loads_audit(pkg_dir):
    """Журнал загрузок модели <pkg_dir>/glr_loads.jsonl (§8: pid, linsat, sha чекпойнта, numba, CPU — по записи на
    загрузку) → список словарей в порядке строк. Пустые строки пропускаются; нет файла, ошибка чтения, строка не JSON
    или не объект → []. Никогда не бросает Exception."""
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
