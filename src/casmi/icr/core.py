"""Ядро раннера ICEBERG (docs/icr-spec.md §3.3–3.7; docs/icr-design.md §2.6): проверка SMILES кандидата
(accept_smiles), постобработка выхода модели (post_ice), размер батча по длине SMILES (cut_size) и пакетный
предсказатель (IcePredictor, правила P1–P8 и E1–E6).

Чистая комната: правила — по спецификации, а не по коду обёртки. План, задания, скор и цикл чанков берутся из
неизменённого glr (_glr.core.build_plans / score_all(check=accept_smiles)): у предсказателя score_all использует только
.cache и .predict(jobs, deadline).

Уровень модуля — только stdlib, numpy и модули _glr без torch: ядро импортирует api раннера, который грузит фасад
icr_runner.py до настройки окружения (дизайн §2.2). RDKit, вендор ms-pred, torch и dglsub (класс IcrUnsupported)
подключаются внутри функций — к этому моменту api.setup_env уже поставил site, вендор и замены DGL / torch_scatter.
"""
from __future__ import annotations

import time

import numpy as np

from ._glr.core import OOM_MIN_KEYS, REASON_CHARS, SPLIT_PARTS  # noqa: F401  (константы OOM и дробления — из glr)

# §3.7: пороги длины SMILES (в code point) → делитель рабочего bs; длиннее последнего порога — LONG_DIVISOR
LEN_DIVISORS = ((60, 1), (90, 2), (140, 4))
LONG_DIVISOR = 8
K_POST = 100                 # постобработка: top-k ключей m/z по сумме интенсивностей
MZ_DECIMALS = 4              # ключ пика — numpy-округление m/z до 4 знаков
MAX_NODES = 100              # predict_mol: max_nodes
THRESHOLD = 0.0              # predict_mol: threshold
PREC_MZ = 0.0                # predict_mol: precursor_mz каждого элемента батча
OOM_TEXT = 'out of memory'   # E2: подстрока текста исключения (в нижнем регистре)
LOG_CHARS = 500              # строка лога о сбое батча


# ------------------------------------------------------------------------------------------------------ SMILES ----
def _vendor_common():
    """Модуль ms_pred.common вендора (после loader.load_iceberg). Отдельной функцией — чтобы тесты могли подменить."""
    import ms_pred.common as common
    return common


def _reject(why):
    return False, str(why)[:REASON_CHARS]


def accept_smiles(smi):
    """Принят ли SMILES кандидата → (ok, причина) (§3.5). Шаги по порядку:

    1. Chem.MolFromSmiles(smi) с санитизацией по умолчанию; None или 0 атомов (в том числе пустая строка) → отказ;
    2. символы атомов (GetSymbol(), включая явные H и '*') ⊂ ms_pred.common.VALID_ELEMENTS вендора, иначе отказ;
    3. круг InChI функциями вендора: smiles_from_inchi(inchi_from_smiles(rm_stereo(smi))) — пустой / None результат или
       результат, который RDKit не разбирает, → отказ;
    4. иначе (True, '').
    Любое исключение (не-строка, сбой импорта RDKit или вендора) → отказ «исключение». Причина — до REASON_CHARS
    символов. Лимита атомов, канонического ключа и своего memo нет: memo за прогон живёт в score_all (§4.6)."""
    try:
        from rdkit import Chem
        common = _vendor_common()
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            return _reject('parse: RDKit gives no atoms')
        valid = set(common.VALID_ELEMENTS)
        outside = sorted({a.GetSymbol() for a in mol.GetAtoms()} - valid)
        if outside:
            return _reject(f'elements: {outside} outside the ICEBERG element set')
        back = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(smi)))
        if not back or Chem.MolFromSmiles(back) is None:
            return _reject('inchi: InChI round trip gives no parsable SMILES')
        return True, ''
    except Exception as e:
        return _reject(f'exception: {e!r}')


# --------------------------------------------------------------------------------------------- постобработка ----
def post_ice(arr, k=K_POST):
    """Постобработка выхода модели, ICE-вариант (§3.4) → (m/z float32, интенсивность float32).

    Вход — [r, 2] (m/z, интенсивность), float32. Строки с интенсивностью > 0 (NaN выпадает; фильтра по m/z нет: m/z ≤ 0
    и NaN остаются, NaN-ключи numpy сливает в один, последний). Ключ — numpy-округление float64(m/z) до 4 знаков;
    np.unique с обратным индексом; интенсивность ключа — сумма float64 его строк в порядке строк (np.bincount с весами).
    Ключей больше k → первые k индексов np.argsort(−суммы) (вид сортировки по умолчанию, не stable: порядок равных
    зависит от numpy и ISA), затем по возрастанию ключа. Результат — ключи и суммы / максимум (деление в float64), оба
    в float32. Строк не осталось → два пустых float32."""
    arr = np.asarray(arr)
    keep = arr[:, 1] > 0
    mz = arr[keep, 0].astype(np.float64)
    it = arr[keep, 1].astype(np.float64)
    if mz.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keys, inv = np.unique(np.round(mz, MZ_DECIMALS), return_inverse=True)
    sums = np.bincount(inv.ravel(), weights=it, minlength=len(keys))
    if len(keys) > k:
        top = np.sort(np.argsort(-sums)[:k])        # ключи уникальны и упорядочены: порядок индексов = порядок ключей
        keys, sums = keys[top], sums[top]
    return keys.astype(np.float32), (sums / sums.max()).astype(np.float32)


def cut_size(bs, L):
    """Размер батча (P6): max(1, ⌊bs / d⌋), d = 1 при L ≤ 60, 2 при L ≤ 90, 4 при L ≤ 140, иначе 8 (L — длина SMILES в
    code point). При bs ≤ 0 — 1."""
    d = LONG_DIVISOR
    for limit, div in LEN_DIVISORS:
        if L <= limit:
            d = div
            break
    return max(1, bs // d)


# ------------------------------------------------------------------------------------------------ IcePredictor ----
class IcePredictor:
    """Пакетные предсказания ICEBERG для заданий (smiles, adduct, instr, ce) (§3.6; дизайн §2.6).

    cache — задание → (m/z float64, интенсивность float64) или None; ключ — исходная строка SMILES; живёт весь прогон,
    между чанками. bs — рабочий размер батча (начальное значение --bs, E2 уменьшает его до конца прогона). Счётчики:
    n_pred — сопоставленные с выходом задания (P7, P8); n_pred_fail — из них без выхода (исключение на одиночке, E3);
    n_unsupported — пойманные IcrUnsupported (E5); t_pred — секунды отсчёта P3. model — объект с методом
    predict_mol (JointModel вендора; тесты подставляют свою модель)."""

    def __init__(self, model, dev, bs, log):
        from .dglsub import IcrUnsupported
        self.model, self.dev, self.bs, self.log = model, dev, bs, log
        self.cache = {}
        self.n_pred = self.n_pred_fail = self.n_unsupported = 0
        self.t_pred = 0.0
        self._unsupported = IcrUnsupported

    def predict(self, jobs, deadline):
        """Предсказать задания jobs, которых ещё нет в cache (P1–P8) → True; False — дедлайн (time.time()) прошёл перед
        очередным батчем верхнего уровня (сделанное остаётся в кэше). Исключение вне вызова модели (например,
        IndexError окна P6 при --bs ≤ 0) выходит наружу, t_pred тогда не растёт."""
        todo = sorted(j for j in jobs if j not in self.cache)            # P1: None — тоже «есть в кэше»
        by_cond = {}
        for smi, adduct, instr, ce in todo:
            by_cond.setdefault((adduct, instr, ce), []).append(smi)
        t0 = time.time()                                                 # P3: отсчёт — после распределения
        for cond in sorted(by_cond):
            smis = sorted(by_cond[cond], key=lambda s: (len(s), s))      # P4
            n = len(smis)
            i = 0
            while i < n:
                if time.time() > deadline:                               # P5
                    self.t_pred += time.time() - t0
                    return False
                L = len(smis[min(i + self.bs, n) - 1])                   # P6: индексация Python (bs ≤ 0 — с конца)
                part = smis[i:i + cut_size(self.bs, L)]
                outs = self._run(cond, part)
                for smi, o in zip(part, outs):                           # P7: по позиции, до более короткой
                    self.cache[(smi,) + cond] = (
                        (o[0].astype(np.float64), o[1].astype(np.float64)) if o is not None and len(o[0]) else None)
                    self.n_pred += 1                                     # P8
                    self.n_pred_fail += o is None
                i += len(part)
        self.t_pred += time.time() - t0
        return True

    # ---- батч ----
    def _forward(self, cond, smis):
        """Один вызов модели (§3.3) под torch.no_grad(): smi — всегда список (строка переключила бы вендора на
        небатчевую ветку), CE / precursor / аддукт / прибор — списки длины n; затем каждый спектр выхода: float32 на
        CPU → numpy → post_ice(·, K_POST)."""
        import torch
        adduct, instr, ce = cond
        n = len(smis)
        with torch.no_grad():
            res = self.model.predict_mol(smi=list(smis), collision_eng=[float(ce)] * n, precursor_mz=[PREC_MZ] * n,
                                         adduct=[adduct] * n, threshold=THRESHOLD, device=self.dev,
                                         max_nodes=MAX_NODES, instrument=[instr] * n, binned_out=False)
            return [post_ice(s.float().cpu().numpy(), K_POST) for s in res['spec']]

    def _run(self, cond, smis):
        """Батч с правилами E1–E6 → список выходов по порядку (None — нет выхода).

        Исключение класса Exception в вызове модели или постобработке разбирается в два этапа (E6, F-ice-19):
        1. пока исключение ещё обрабатывается (внутри except) — _on_failure: E1 (строка лога; empty_cache, если
           устройство не 'cpu'), E2 (OOM при n > OOM_MIN_KEYS: рабочий bs = min(bs, max(OOM_MIN_KEYS, ⌊n/2⌋))), E5
           (IcrUnsupported → n_unsupported);
        2. обработчик завершён: исключение не сохраняется (имя из except Python удаляет на выходе), поэтому объект
           исключения, его traceback и кадры упавшего вызова (на CUDA — с тензорами батча) уже освобождены. Только
           теперь n = 1 → [None] (E3), иначе части по max(1, ⌊n/SPLIT_PARTS⌋), каждая — снова _run (E4, рекурсивно;
           P5 и P6 к частям не применяются), выходы склеиваются по порядку.
        Следствие: на старте любого вызова модели sys.exc_info() пуст, исключение части не сцеплено с исключением
        батча (__context__ — None)."""
        n = len(smis)
        try:
            return self._forward(cond, smis)
        except Exception as exc:
            self._on_failure(cond, n, exc)
        # E6: здесь обработка исключения уже закончена — ни ссылки на него, ни его кадров
        if n == 1:                                                        # E3
            return [None]
        step = max(1, n // SPLIT_PARTS)                                   # E4
        joined = []
        for start in range(0, n, step):
            joined.extend(self._run(cond, smis[start:start + step]))
        return joined

    def _on_failure(self, cond, n, exc):
        """E1, E2, E5 для упавшего батча из n SMILES. Вызывается внутри except, пока исключение живо (E6): empty_cache
        идёт раньше освобождения кадров упавшего вызова, их блоки остаются в кэше аллокатора. exc никуда не
        записывается: ссылка живёт только в кадре этого вызова."""
        if isinstance(exc, self._unsupported):                            # E5
            self.n_unsupported += 1
        self.log(f'batch of {n} SMILES failed {cond}: {exc!r}'[:LOG_CHARS])   # E1
        if self.dev != 'cpu':
            import torch
            torch.cuda.empty_cache()
        if OOM_TEXT in str(exc).lower() and n > OOM_MIN_KEYS:             # E2
            nb = min(self.bs, max(OOM_MIN_KEYS, n // 2))
            if nb < self.bs:
                self.log(f'OOM on a batch of {n} SMILES -> bs {nb}')
            self.bs = nb
