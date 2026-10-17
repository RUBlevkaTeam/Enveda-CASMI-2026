"""Трек B: CPU-кернел оценки GLACIER на валидации (docs/glacier-ft-plan.md §4–5) — G0 (официальный GL, ворота K0) и G5
(дообученный против официального). Публикация кернела и версии датасета кода — только по согласию пользователя.

Кернел — этап в стиле scripts/prepare_kaggle_train.py (тот же шаблон run.py: код из датасета <user>/casmi-train-code,
дерево artifacts в /tmp/art из выходов прошлых этапов, продукты — в /kaggle/working/art). Входы:
  выходы этапов a4pfeat (ltr/rec2fpFP — SMILES строк окон), evalbb (ltr/rec2bbfpFP), bccore (bc/bc1: окна, строки,
  таблицы молекул, gl_cands, gl_queries), шарды официального GL (по умолчанию kartu72/casmi-train-bcsim0 и -bcsim1:
  bc/gl/gl_scores_<k>of2.parquet) и датасет casmi-msg-keys (наборы весов CALIB, если положены туда);
  для G5 — ещё кернелы скоринга нового GL (prepare_kaggle_glft_score.py: bc/glft/<tag>/gl_scores_<k>of<n>.parquet).
Команды: точечные веса CALIB → merge шардов официального GL (prepare_kaggle_bcsim.py merge, те же сверки) → [merge
шардов нового GL] → glft_eval.py eval. Продукты: results/glft_<name>.json и results/glft_<name>_mol.parquet.
Время: ~10–25 мин CPU (K0: 3 цели × 10 повторов перестановки по ~10 сценариям).

  python scripts/prepare_kaggle_train.py --user kratosyan --code          # датасет кода с src/casmi/glft и scripts/glft_*
  kaggle datasets version -p artifacts/kaggle/train_code -m "glft" --dir-mode zip   # (по согласию)
  python scripts/prepare_kaggle_glft_eval.py --user kratosyan --stage g0  # → artifacts/kaggle/glft_g0
  kaggle kernels push -p artifacts/kaggle/glft_g0                         # (по согласию)
  python scripts/prepare_kaggle_glft_eval.py --user kratosyan --stage g5 --ft-tag F2 --ft-kernels casmi-glft-score-F2-0 \\
      casmi-glft-score-F2-1 [--pseudo-delta -0.003]
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_kaggle_train as pt  # noqa: E402  шаблон run.py этапов, образ, датасеты, веса CALIB

from casmi import config  # noqa: E402

SLUG = "casmi-glft"
BC_TAG = pt.BC_TAG
AFTER = ["a4pfeat", "evalbb", "bccore"]
GL_SHARDS = ["kartu72/casmi-train-bcsim0", "kartu72/casmi-train-bcsim1"]   # скоры официального GL (задание A, §31)
GL_BASE = "/tmp/art/bc/gl_scores.parquet"


def stage(name: str, gl_kernels: list[str] = tuple(GL_SHARDS), ft_tag: str | None = None,
          ft_kernels: list[str] = (), k0: bool | None = None, pseudo_delta: float | None = None,
          extra: str | None = None, v2_kernels: list[str] = (), v2_base_tag: str = "official",
          base_tag: str | None = None, base_kernels: list[str] = (), k0_kernel: str | None = f"{SLUG}-g0") -> dict:
    """Этап оценки: g0 — официальный GL + K0; g5 — + новый GL (--ft-tag, кернелы скоринга --ft-kernels); с
    v2_kernels (кернелы скоринга бенча V2: база v2_base_tag и новый ft_tag) — ещё бенч V2 (merge обоих → glft_eval.py
    v2 → --v2-json в итог G5; нужен выход casmi-glft-data с v2_cands.parquet). base_tag + base_kernels — база G5 из
    своих шардов скоринга (официальный чекпойнт нашим путём, если паритет пути не прошёл), а не из шардов bcsim.
    g5 всегда подключает выход casmi-glft-data (manifest.json: сверка исключённых сплитов V1, страт NP-OUT-LHO) и
    кернел G0 k0_kernel (results/glft_g0.json: закрытая там ветка GO-NP не открывается; None — без него)."""
    if name not in ("g0", "g5"):
        raise SystemExit(f"этап {name}: только g0 / g5")
    if name == "g5" and not (ft_tag and ft_kernels):
        raise SystemExit("g5: нужны --ft-tag и --ft-kernels (кернелы скоринга нового GL)")
    if name == "g0" and (ft_tag or ft_kernels):
        raise SystemExit("g0: без --ft-tag / --ft-kernels")
    k0 = (name == "g0") if k0 is None else k0
    cmds = [["-c", pt.CALIB_WEIGHTS], ["prepare_kaggle_bcsim.py", "merge", "--bc-tag", BC_TAG]]
    base = GL_BASE
    if base_tag:
        if not base_kernels:
            raise SystemExit("--base-tag: нужны --base-kernels (кернелы скоринга базы нашим путём)")
        base = f"/tmp/art/bc/gl_scores_{base_tag}.parquet"
        cmds.append(["glft_eval.py", "merge", "--bc-tag", BC_TAG, "--src", f"bc/glft/{base_tag}", "--out", base])
    ev = ["glft_eval.py", "eval", "--bc-tag", BC_TAG, "--gl", base]
    run_name = name if not ft_tag else f"{name}_{ft_tag}"
    if ft_tag:
        new = f"/tmp/art/bc/gl_scores_{ft_tag}.parquet"
        cmds.append(["glft_eval.py", "merge", "--bc-tag", BC_TAG, "--src", f"bc/glft/{ft_tag}", "--out", new])
        ev += ["--gl-new", new]
    after_extra = []
    if name == "g5":
        after_extra.append("casmi-glft-data")
        ev += ["--manifest", "/tmp/art/glft/data/manifest.json"]
        if k0_kernel:
            after_extra.append(k0_kernel)
            ev += ["--k0-json", "/tmp/art/results/glft_g0.json"]
    if v2_kernels:
        if name != "g5":
            raise SystemExit("--v2-kernels — только для g5")
        cands = "/tmp/art/glft/data/v2_cands.parquet"
        vb, vn = (f"/tmp/art/glft/v2_scores_{t}.parquet" for t in (v2_base_tag, ft_tag))
        cmds += [["glft_eval.py", "merge", "--src", f"glft/v2/{v2_base_tag}", "--out", vb, "--cands", cands],
                 ["glft_eval.py", "merge", "--src", f"glft/v2/{ft_tag}", "--out", vn, "--cands", cands],
                 ["glft_eval.py", "v2", "--cands", cands, "--gl", vb, "--gl-new", vn, "--out",
                  f"/tmp/art/results/glft_v2_{ft_tag}.json"]]
        ev += ["--v2-json", f"/tmp/art/results/glft_v2_{ft_tag}.json"]
        after_extra += list(v2_kernels)
    if k0:
        ev.append("--k0")
    if pseudo_delta is not None:
        ev += ["--pseudo-delta", repr(float(pseudo_delta))]
    ev += ["--name", run_name] + (shlex.split(extra) if extra else [])
    cmds.append(ev)
    for c in cmds:
        check_cmd(c)
    return dict(cmds=cmds, products=["results"],
                after=AFTER + list(gl_kernels) + list(base_kernels) + list(ft_kernels) + after_extra,
                gpu=False,
                datasets=["casmi-msg-keys"], guard=True, slug=f"{SLUG}-{run_name.replace('_', '-').lower()}")


def check_cmd(c: list[str]) -> None:
    """Команды glft_eval.py разбираются его argparse при сборке (опечатка — ошибка сразу, а не на Kaggle)."""
    if c[0] == "glft_eval.py":
        import glft_eval
        try:
            glft_eval.build_parser().parse_args(c[1:])
        except SystemExit as e:
            raise SystemExit(f"команда этапа не разбирается: {shlex.join(c)}") from e
    else:
        pt.check_cmd(c)


def metadata(user: str, st: dict) -> dict:
    """kernel-metadata как у этапов prepare_kaggle_train.py (CPU-образ IMAGE, код — casmi-train-code)."""
    return {"id": f"{user}/{st['slug']}", "title": st["slug"], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": st["gpu"], "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [f"{user}/casmi-train-code"] + [f"{user}/{d}" for d in pt.DATASETS + st["datasets"]],
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            # этап prepare_kaggle_train.py — casmi-train-<имя>; «owner/slug» — кернел другого аккаунта; иначе — слаг
            # своего аккаунта (кернелы скоринга трека B)
            "kernel_sources": [a if "/" in a else f"{user}/casmi-train-{a}" if a in pt.STAGES else f"{user}/{a}"
                               for a in st["after"]],
            "model_sources": [], "docker_image": pt.IMAGE}


def build(user: str, st: dict, out: Path | None = None,
          what: str = "оценка GLACIER на валидации (scripts/prepare_kaggle_glft_eval.py)") -> Path:
    """Папка кернела <out>/glft_<суффикс слага>/{run.py, kernel-metadata.json} (шаблон run.py этапов
    prepare_kaggle_train.py)."""
    root = out or config.artifacts_dir() / "kaggle"
    d = root / st["slug"].replace(f"{SLUG}-", "glft_")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    run = pt.render(st["slug"], st).replace("обучения LTR на Kaggle (scripts/prepare_kaggle_train.py)",
                                            f"трека B: {what}", 1)
    compile(run, "run.py", "exec")
    (d / "run.py").write_text(run)
    (d / "kernel-metadata.json").write_text(json.dumps(metadata(user, st), indent=1))
    return d


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--stage", choices=["g0", "g5"], default="g0")
    ap.add_argument("--gl-kernels", nargs="+", default=GL_SHARDS,
                    help="кернелы шардов официального GL (owner/slug или slug своего аккаунта)")
    ap.add_argument("--ft-tag", default=None, help="g5: метка дообученного чекпойнта (папка bc/glft/<tag>)")
    ap.add_argument("--ft-kernels", nargs="+", default=[], help="g5: кернелы скоринга нового GL")
    ap.add_argument("--no-k0", action="store_true", help="g0 без K0")
    ap.add_argument("--k0", action="store_true", help="g5 с K0")
    ap.add_argument("--pseudo-delta", type=float, default=None)
    ap.add_argument("--v2-kernels", nargs="+", default=[], help="g5: кернелы скоринга бенча V2 (база и новый)")
    ap.add_argument("--v2-base-tag", default="official")
    ap.add_argument("--base-tag", default=None, help="база из своих шардов bc/glft/<tag> (если PARITY_PIPE = FAIL)")
    ap.add_argument("--base-kernels", nargs="+", default=[])
    ap.add_argument("--k0-kernel", default=f"{SLUG}-g0",
                    help="g5: кернел G0 (итог K0, ветка GO-NP); none — без него")
    ap.add_argument("--extra", default=None, help="доп. аргументы glft_eval.py eval")
    a = ap.parse_args(argv)
    k0 = False if a.no_k0 else (True if a.k0 else None)
    st = stage(a.stage, a.gl_kernels, a.ft_tag, a.ft_kernels, k0, a.pseudo_delta, a.extra, a.v2_kernels,
               a.v2_base_tag, a.base_tag, a.base_kernels,
               None if str(a.k0_kernel).lower() == "none" else a.k0_kernel)
    d = build(a.user, st)
    print(f"кернел {st['slug']}: {d}")
    return d


if __name__ == "__main__":
    main()
