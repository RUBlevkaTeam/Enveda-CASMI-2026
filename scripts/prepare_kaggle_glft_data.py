"""Трек B, G2: CPU-кернел подготовки данных дообучения GLACIER и бенча V2 (scripts/glft_prep.py items;
docs/glacier-ft-plan.md §2). Публикация — только по согласию пользователя.

Шаблон run.py — этапы prepare_kaggle_train.py (код из <user>/casmi-train-code, дерево artifacts в /tmp/art). Входы:
данные соревнования (train.parquet), датасеты casmi-static / casmi-artifacts (structures.parquet, coconut.parquet),
casmi-gen-data (сплиты V1), casmi-msg-keys (msg_keys.parquet), выходы этапов base (сплит enveda) и bccore
(bc/bc1/gl_cands.parquet — кандидаты блоков V1 для предохранителя). Ответы псевдотеста (ключ → формула, 141) — из
локального answers.csv, вшиваются в run.py первой командой (в датасеты не выкладываются).
Продукт: art/glft/data (items_*.parquet, v2_*.parquet, manifest.json). Время ~30–60 мин CPU, память ~6–10 ГБ.
Умолчания glft_prep: отложенные библиотеки gnps / pluskal_ms2 / spectraverse (вне B, источник V2-B), обязательные
сплиты V1 — наборы оценки bc1/meta.json, общая доля исключений ≤ 0.35 (иначе V2 уменьшается), ключи кандидатов блоков
V1 — через RDKit в 4 процесса (--extra меняет любое из них).

  python scripts/prepare_kaggle_glft_data.py --user kratosyan [--pseudo-answers artifacts/pseudo/answers.csv]
  kaggle kernels push -p artifacts/kaggle/glft_data          # (по согласию; сначала версия casmi-train-code)
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_kaggle_glft_eval as pge  # noqa: E402  метаданные и сборка папки кернела

from casmi import config  # noqa: E402

PSEUDO_JSON = "/tmp/art/glft/pseudo_answers.json"


def pseudo_map(path: Path) -> dict:
    """answers.csv псевдотеста → {ключ метрики: формула} (маркуш без ключа — мимо)."""
    a = pd.read_csv(path)
    a = a[a["metric_key"].notna() & a["metric_key"].astype(str).str.len().gt(0)]
    return {str(k): (str(f) if isinstance(f, str) else None) for k, f in zip(a["metric_key"], a["formula"])}


def stage(pseudo: dict, v2_a: int = 1500, v2_b: int = 1500, extra: str | None = None) -> dict:
    write = ("import json, pathlib; p = pathlib.Path(%r); p.parent.mkdir(parents=True, exist_ok=True); "
             "p.write_text(json.dumps(%r)); print('ответы псевдотеста:', %d, flush=True)"
             % (PSEUDO_JSON, pseudo, len(pseudo)))
    prep = ["glft_prep.py", "items", "--out", "/tmp/art/glft/data", "--pseudo", PSEUDO_JSON, "--sha",
            "--v2-a", str(v2_a), "--v2-b", str(v2_b)] + (shlex.split(extra) if extra else [])
    import glft_prep
    try:
        glft_prep.build_parser().parse_args(prep[1:])
    except SystemExit as e:
        raise SystemExit(f"команда не разбирается: {shlex.join(prep)}") from e
    return dict(cmds=[["-c", write], prep], products=["glft/data"], after=["base", "bccore"], gpu=False,
                datasets=["casmi-msg-keys"], guard=True, slug=f"{pge.SLUG}-data")


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--pseudo-answers", default=str(config.artifacts_dir() / "pseudo" / "answers.csv"))
    ap.add_argument("--v2-a", type=int, default=1500)
    ap.add_argument("--v2-b", type=int, default=1500)
    ap.add_argument("--extra", default=None, help="доп. аргументы glft_prep.py items")
    a = ap.parse_args(argv)
    p = Path(a.pseudo_answers)
    if not p.exists():
        raise SystemExit(f"нет ответов псевдотеста {p} (--pseudo-answers): без них исключение неполное")
    st = stage(pseudo_map(p), a.v2_a, a.v2_b, a.extra)
    d = pge.build(a.user, st, what="данные дообучения GLACIER (scripts/prepare_kaggle_glft_data.py)")
    print(f"кернел {st['slug']}: {d} (ответов псевдотеста {len(pseudo_map(p))})")
    return d


if __name__ == "__main__":
    main()
