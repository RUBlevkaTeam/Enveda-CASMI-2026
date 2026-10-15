"""Подпроцесс PubChem-канала на нашем FPNet (casmi.pubchem_channel; WP4 в docs/compliance-2026-10-15.md).

Замена pc_runner.py форков E006: выход тот же — json {molecule_id: {pc, pc_fz, pc_keys, fz_top, S, top_pop,
best_pool_fz, target}} (+ сырые значения и диагностика в <out>.diag.json), входы только допустимые: наш FPNet
(fpnet_f*.pt), хранилище PubChem и популярность (данные), пул v2 (данные). Отдельный процесс: в ноутбуке-форке имя
пакета `casmi` занято кодом ahmedberatozer, наш подключается здесь через --code.

  python pc_channel_runner.py --code <папка с пакетом casmi или сам пакет> --test test.parquet --out pc_lists.json \\
      [--models <папка fpnet_f*.pt>] [--pool-meta pool_meta.parquet] [--pc-dir <pc_*.npy>] [--pop-dir <pc_lsid.npy>] \\
      [--calib pc_calib.json [--strict-calib]] [--workers 4] [--max-mols N] [--deadline 7200] [--delta] [--instr other]
      [--k 25]
Пути, которые не заданы, ищутся в --input (/kaggle/input): сначала в ожидаемом датасете (модели — casmi-artifacts,
хранилище — зеркало рядом с популярностью; casmi.pubchem_channel.PREFER), затем самый короткий путь. В финальном
ноутбуке --models передавать явно. Плохие входы — падение до запуска процессов; калибровка, подобранная на прогоне
с другими настройками (fit_cfg), — громкое предупреждение (--strict-calib — падение).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time


def use_code(code: str | None, root: str) -> str:
    """Подключает наш пакет casmi: папка с casmi/ или сам пакет (pipeline.py + fpnet_model.py; тогда — симлинк в
    /tmp/pcchan_code/casmi). Без --code — поиск такой папки в root. → путь, добавленный в sys.path."""
    if code is None:
        hits = sorted((os.path.dirname(p) for p in glob.glob(f"{root}/**/pipeline.py", recursive=True)
                       if os.path.exists(os.path.join(os.path.dirname(p), "fpnet_model.py"))), key=len)
        assert hits, f"нет пакета casmi (pipeline.py + fpnet_model.py) в {root}"
        code = hits[0]
    code = os.path.abspath(code)
    if not os.path.isdir(os.path.join(code, "casmi")):
        assert os.path.exists(os.path.join(code, "pipeline.py")), f"не пакет casmi: {code}"
        link_dir = os.environ.get("PCCHAN_CODE_LINK_DIR", "/tmp/pcchan_code")
        os.makedirs(link_dir, exist_ok=True)
        link = os.path.join(link_dir, "casmi")
        if os.path.islink(link):
            os.unlink(link)
        os.symlink(code, link)
        code = link_dir
    sys.path.insert(0, code)
    return code


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code", default=None, help="папка с пакетом casmi (или сам пакет); по умолчанию — поиск в --input")
    ap.add_argument("--input", default=os.environ.get("PCCHAN_INPUT", "/kaggle/input"), help="корень поиска входов")
    ap.add_argument("--test", required=True, help="parquet со спектрами (формат test.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=None, help="папка с <name>_f*.pt")
    ap.add_argument("--name", default="fpnet", help="префикс моделей FPNet")
    ap.add_argument("--pool-meta", default=None)
    ap.add_argument("--pc-dir", default=None, help="папка pc_mass/pc_off/pc_smiles.npy")
    ap.add_argument("--pop-dir", default=None, help="папка pc_lsid/pc_lpmid.npy (и delta_pc_*)")
    ap.add_argument("--delta", action="store_true", help="добавить delta_pc_* (недавние структуры PubChem)")
    ap.add_argument("--calib", default=None, help="pc_calib.json (casmi.pubchem_channel calibrate); нет — сырые f·z")
    ap.add_argument("--strict-calib", action="store_true",
                    help="падать, если калибровка подобрана при других настройках")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-mols", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=None, help="секунд на списки; оставшиеся молекулы — без списка")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--instr", default=None, help="токен прибора FPNet для всех спектров (например other)")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--n1", type=int, default=5000)
    ap.add_argument("--pop-lam", type=float, default=0.25)
    ap.add_argument("--pop-union", type=int, default=200)
    ap.add_argument("--taut-top", type=int, default=0)
    ap.add_argument("--k", type=int, default=25, help="длина списка (JOIN E006: max(25, PC_JOIN_N))")
    ap.add_argument("--timstof-ppm", action="store_true", help="поправка прекурсора timsTOF в мишени")
    args = ap.parse_args()
    t0 = time.time()
    code = use_code(args.code, args.input)
    import pandas as pd
    from casmi import pubchem_channel as pcc
    paths = dict(models=args.models, pool_meta=args.pool_meta, pc_dir=args.pc_dir, pop_dir=args.pop_dir)
    given = {k for k, v in paths.items() if v}
    if not all(paths.values()):                     # недостающее — поиском по подключённым датасетам
        found = pcc.discover(args.input, args.name)
        paths = {k: v or found[k] for k, v in paths.items()}
    paths["delta"] = args.delta
    print("pc_channel: код", code, "| входы", paths, flush=True)
    missing = [k for k in ("models", "pool_meta", "pc_dir") if not paths[k]]
    assert not missing, f"нет входов: {missing}"
    if "models" not in given and pcc.PREFER["models"] not in paths["models"]:
        print(f"pc_channel: ВНИМАНИЕ — модели найдены не в {pcc.PREFER['models']}: {paths['models']}", flush=True)
    if not paths["pop_dir"]:
        print("pc_channel: ВНИМАНИЕ — нет pc_lsid.npy, список без популярности", flush=True)
    cfg = pcc.ChannelCfg(ppm=args.ppm, n1=args.n1, pop_lam=args.pop_lam, pop_union=args.pop_union, k=args.k,
                         taut_top=args.taut_top, timstof_ppm=args.timstof_ppm)
    calib = pcc.Calibration.load(args.calib) if args.calib else pcc.Calibration()
    test = pd.read_parquet(args.test)
    targets = pcc.molecule_targets(test, cfg.timstof_ppm)
    mids = [m for m in dict.fromkeys(test["molecule_id"].astype(str)) if m in targets]
    if args.max_mols:
        mids = mids[:args.max_mols]
    test = test[test["molecule_id"].astype(str).isin(set(mids))]
    logits, folds = pcc.fpnet_logits(test, paths["models"], args.device, args.name, args.instr)
    meta = dict(cfg={k: v for k, v in vars(cfg).items()}, paths=paths, models=folds, name=args.name,
                model_sha256=pcc.model_hashes(paths["models"], args.name, folds), instr=args.instr)
    print("pc_channel: модели", meta["model_sha256"], flush=True)
    if args.calib:                                  # калибровка подобрана при тех же настройках?
        fit = calib.info.get("fit_cfg")
        diff = pcc.signature_diff(fit, pcc.run_signature(meta)) if fit else ["в калибровке нет fit_cfg"]
        if diff:
            msg = "калибровка подобрана при других настройках:\n    " + "\n    ".join(diff)
            if args.strict_calib:
                raise SystemExit("pc_channel: ОШИБКА — " + msg)
            print("pc_channel: ВНИМАНИЕ — " + msg, flush=True)
        meta["calib_mismatch"] = diff
    tasks = [(m, targets[m], logits[m]) for m in mids if m in logits]
    print(f"pc_channel: логиты {len(logits)} молекул (модели {args.name}_f{folds}), задач {len(tasks)}, "
          f"{time.time() - t0:.0f}s", flush=True)
    inputs: dict = {}
    recs, diag = pcc.run_channel(tasks, paths, cfg, workers=args.workers, info=inputs,
                                 deadline_s=None if args.deadline is None else args.deadline - (time.time() - t0))
    meta.update(inputs=inputs, n_mols=len(mids), n_tasks=len(tasks), secs=round(time.time() - t0, 1))
    res = pcc.write_outputs(args.out, recs, diag, targets, calib, meta)
    nonempty = sum(bool(r["pc"]) for r in res.values())
    n_err = sum("error" in d for d in diag.values())
    n_skip = sum("skipped" in d for d in diag.values())
    print(f"pc_channel done {len(res)} (непустых {nonempty}, ошибок {n_err}, снято по сроку {n_skip}), "
          f"{time.time() - t0:.0f}s → {args.out}", flush=True)


if __name__ == "__main__":
    main()
