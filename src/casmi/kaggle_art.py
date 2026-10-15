"""Сборка дерева artifacts/ на Kaggle из подключённых входов (обучение LTR/A4P без локального диска).

Входы бывают двух видов:
- датасеты kratosyan/* (casmi-static, casmi-artifacts, casmi-gen-data, …) — плоские файлы, раскладываются по
  правилам RULES («имя файла → путь в artifacts»);
- выходы прошлых этапов (kernel_sources) — каталог art/ с тем же деревом, что artifacts/; кладутся как есть
  и имеют приоритет над датасетами (пересобранный structures.parquet важнее урезанного из casmi-static).
Файлы не копируются — символические ссылки; новые продукты этапа пишутся в дерево обычными файлами и
переносятся в /kaggle/working/art функцией export (её и подключает следующий этап).
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

INPUT = Path("/kaggle/input")

# имя файла в датасете → путь в artifacts (re.fullmatch; \1 — группа из имени)
RULES = [
    (r"structures\.parquet", "structures.parquet"),
    (r"(coconut|coconut_priors|popprior)\.parquet", r"external/\1.parquet"),
    (r"(lit|pmid_by_ik14)\.parquet", r"pubchem/\1.parquet"),
    (r"fp_keys\.parquet", "fp/keys.parquet"),
    (r"(morgan2048(?:_taut)?\.npy)", r"fp/\1"),
    (r"(fpnet_f\d\.pt)", r"fpnet/models/\1"),
    (r"([A-Z]\w*\.json|[A-Z]\w*__\d+\.(?:txt|cbm))", r"models/\1"),     # модели LTR: A3.json, A4P__0.txt, …
    (r"splits__(.+)", r"splits/\1"),                                    # casmi-gen-data
    (r"ltr__([^_]+(?:_[^_]+)*)__(.+)", r"ltr/\1/\2"),                   # ltr__rec2fp__train_queries.parquet
    (r"gen__(.+)", r"gen/\1"),
    (r"piece_lib\.parquet", "gen/piece_lib.parquet"),
    # датасет casmi-msg-keys (S0a/S0b, prepare_kaggle_msgkeys.py): страты MSG для bc-build (BlockGate+, §2.2)
    (r"(msg_keys|msg_spec_rows)\.parquet", r"external/\1.parquet"),
    # наборы весов CALIB (scripts/calibrate_lb.py: point + LOO) — M1 BlockGate+ требует ≥ 7 (§6.4); файл кладётся в
    # плоский датасет (casmi-msg-keys или casmi-artifacts). Точечные веса lb_calibration_weights.json пишет сам этап
    (r"(lb_calibration_weights_sets\.json)", r"results/\1"),
]


def _target(name: str) -> str | None:
    for pat, dst in RULES:
        m = re.fullmatch(pat, name)
        if m:
            return m.expand(dst)
    return None


def _link(src: Path, dst: Path) -> bool:
    if dst.exists() or dst.is_symlink():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)
    return True


def assemble(art: Path, inputs: Path = INPUT) -> dict[str, int]:
    """Раскладывает входы в art (символическими ссылками). → {источник: число файлов}."""
    art.mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {}
    # 1) выходы прошлых этапов: …/art/<путь> → art/<путь>
    for root in sorted(inputs.glob("**/art"), key=lambda p: len(p.parts)):
        if not root.is_dir():
            continue
        n = sum(_link(f, art / f.relative_to(root)) for f in root.rglob("*") if f.is_file())
        stats[str(root)] = n
    # 2) плоские датасеты по правилам
    for f in sorted(inputs.rglob("*"), key=lambda p: len(p.parts)):
        if not f.is_file() or "/art/" in str(f):
            continue
        t = _target(f.name)
        if t and _link(f, art / t):
            stats[str(f.parent)] = stats.get(str(f.parent), 0) + 1
    return stats


def export(art: Path, products: list[str], out: Path = Path("/kaggle/working/art")) -> list[str]:
    """Продукты этапа (пути внутри art: файлы или каталоги) → out; символические ссылки на входы не копируются."""
    done = []
    for p in products:
        src = art / p
        if not src.exists():
            continue
        files = [src] if src.is_file() else [f for f in src.rglob("*") if f.is_file()]
        for f in files:
            if f.is_symlink():
                continue
            dst = out / f.relative_to(art)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            done.append(str(f.relative_to(art)))
    return done
