"""Пики раннера GLACIER (docs/glr-spec.md §2.6–2.8): запрос из спектра, постобработка выхода модели, слияние
предсказаний нескольких корзин CE.

Только numpy и ядра .kernels (MIT-копия). Цепочка типов — часть паритета (§6 п.4–7): ядра получают массивы float64
C-порядка и python float / int / bool ровно этих типов (они задают специализацию numba); clean_peaks отдаёт float32,
следующий шаг получает float64 от него; post делит в float64 и только потом приводит к float32; округление m/z —
np.round (половина к чётному от rint(x·10⁴)), а не round Python.
"""
from __future__ import annotations

import numpy as np

from .kernels import clean_peaks, prep_query

FLOOR, TOPK, POWER, ENTW = 0.002, 256, 1.0, True       # prep_query: запрос и каждое предсказание
TOL, PPM = 0.01, 20.0                                  # entropy_sim: допуск max(0.01 Да, 20 ppm · m/z)
CLEAN_FLOOR, CLEAN_TOPK, CLEAN_OVER = 0.001, 512, 2.0  # clean_peaks спектра (оба прохода): порог, top-k, prec + 2 Да
CLEAN_PASSES = 2                                       # второй проход — по float32-выходу первого (§2.6)
POST_K = 100                                           # top-k пиков выхода модели
MZ_DECIMALS = 4                                        # ключ пика: m/z, округлённое np.round до 4 знаков


def prep_spectrum(sp):
    """Спектр in.json → подготовленный запрос (qm, qp), оба float64 (§2.6): clean_peaks дважды, затем prep_query.
    None в mz / it → NaN; prec — float(sp['prec']) (None, нечисло → исключение); prec = NaN → пустой запрос."""
    mz = np.array(sp['mz'], dtype=np.float64, order='C')
    it = np.array(sp['it'], dtype=np.float64, order='C')
    prec = float(sp['prec'])
    for _ in range(CLEAN_PASSES):
        m32, i32 = clean_peaks(mz, it, prec, CLEAN_FLOOR, CLEAN_TOPK, CLEAN_OVER)
        mz, it = m32.astype(np.float64), i32.astype(np.float64)
    return prep_query(mz, it, FLOOR, TOPK, POWER, ENTW)


def post(arr, k=POST_K):
    """Выход модели для одного элемента батча, float32 [r, 2] (m/z, интенсивность) → (mz float32, it float32) (§2.7).

    Строки с it > 0 и mz > 0 (NaN выпадает); ключ — np.round(float64(mz), 4); интенсивность ключа — максимум его строк
    (float64); больше k ключей → k самых интенсивных, равенство — в пользу меньшего ключа (устойчивая сортировка по
    убыванию над ключами по возрастанию), затем снова по ключу. m/z выхода — округлённые ключи; it / max — в float64,
    затем float32. Строк не осталось → два пустых float32."""
    a = np.asarray(arr)
    mz, it = a[:, 0], a[:, 1]
    keep = (it > 0) & (mz > 0)
    if not keep.any():
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keys = np.round(mz[keep].astype(np.float64), MZ_DECIMALS)
    u, inv = np.unique(keys, return_inverse=True)
    w = np.zeros(len(u), np.float64)
    np.maximum.at(w, inv.reshape(-1), it[keep].astype(np.float64))
    if len(u) > k:
        o = np.sort(np.argsort(-w, kind='stable')[:k])
        u, w = u[o], w[o]
    return u.astype(np.float32), (w / w.max()).astype(np.float32)


def merge(parts):
    """Объединённое предсказание нескольких корзин CE: список (mz float64, it float64) → (u float64, w float64) (§2.8).

    Интенсивности каждой части делятся на максимум своей части; ключи — np.round(m/z, 4), уникальные по возрастанию
    (np.unique); w[ключ] — сумма вкладов в порядке склейки частей с 0.0 (np.bincount); результат — w / max(w).
    Пустой список — исключение."""
    parts = list(parts)
    mz = np.concatenate([np.asarray(m, dtype=np.float64) for m, _ in parts])
    it = np.concatenate([np.asarray(i, dtype=np.float64) / np.max(np.asarray(i, dtype=np.float64)) for _, i in parts])
    u, inv = np.unique(np.round(mz, MZ_DECIMALS), return_inverse=True)
    w = np.bincount(inv.reshape(-1), weights=it, minlength=len(u))
    return u, w / w.max()
