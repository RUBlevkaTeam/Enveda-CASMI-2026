"""Устойчивый ключ банков Engine 2 (E2-BANKS, docs/compliance-2026-10-23.md §4): banks_key — sha256 канонического JSON
{nbits, sha256 семи файлов банков} манифеста e2banks_manifest.json (scripts/build_e2_banks.py, поля «nbits» и
«files»[имя]["sha256"]). Цепочка casmi-e2banks → casmi-pvfp-data-ob (pvfp/e2banks_ref.json) → casmi-e2rows-ob-s<k>
(e2rows_banks_s<k>.json) → casmi-e2rows-ob (e2rows_banks.json) → ноутбуки m12 / c12 (ячейка E2-BANKS, run_manifest.e2_banks)
сверяет банки по нему, а не по sha256 байтов манифеста: в манифесте есть изменчивые поля (created_utc; у источников
downloaded_utc, last_modified, etag, content_length, final_url), и LMSD — живая выгрузка без архива. Повторный прогон кернела
банков с теми же файлами даёт тот же ключ (цепочка его принимает), другой снимок (иной LMSD и т. п.) — другие sha256 файлов,
другой ключ и громкий отказ. sha256 манифеста в справках остаётся только для сведения (пишется, не сверяется).

BANKS_KEY_SRC — исходник функции e2banks_key(man) текстом. Его дословно встраивают prepare_kaggle_pvfp.py (--banks),
prepare_kaggle_e2rows.py (--banks: шард) и prepare_kaggle_e006.py (ячейка E2-BANKS): одна реализация во всех звеньях
(tests/test_prepare_e006.py исполняет встроенные копии и сверяет результаты). Функция самодостаточна (импорты внутри),
список файлов — литерал, он равен build_e2_banks.BANK_FILES (assert ниже); формула работает и на манифестах уже
запущенной версии 1 кернела банков (тот же build_e2_banks.py).
"""
from __future__ import annotations

import build_e2_banks as EB

BANKS_KEY_SRC = r'''
def e2banks_key(man):
    """Ключ банков Engine 2 по манифесту e2banks_manifest.json (dict): sha256 JSON {"nbits": …, "files": {файл: sha256}}
    семи файлов банков (sort_keys, separators без пробелов). Изменчивые поля манифеста (created_utc, даты / ETag / URL
    источников) в ключ не входят: те же файлы и ширина — тот же ключ. Нет nbits или sha256 файла — AssertionError."""
    import hashlib
    import json
    names = ('coco_fp.npy', 'coco_mass.npy', 'coco_meta.pkl', 'fp_bits.npy', 'bio_fp.npy', 'bio_mass.npy', 'bio_meta.pkl')
    files = man.get("files") or {}
    miss = [n for n in names if not isinstance(files.get(n), dict) or not files[n].get("sha256")]
    assert type(man.get("nbits")) is int and not miss, ("E2-BANKS: в манифесте банков нет nbits или sha256 файлов",
                                                        man.get("nbits"), miss)
    key = {"nbits": man["nbits"], "files": {n: files[n]["sha256"] for n in names}}
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
'''
assert f"    names = {EB.BANK_FILES!r}\n" in BANKS_KEY_SRC, "список файлов ключа ≠ build_e2_banks.BANK_FILES"
_ns: dict = {}
exec(compile(BANKS_KEY_SRC, "e2banks_key", "exec"), _ns)
e2banks_key = _ns["e2banks_key"]
