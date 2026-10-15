"""Прошлые прогоны → W&B задним числом: истории MSNet (history_f*.json, метрики по эпохам) и итоги LTR (results/<model>.json).

  python scripts/wandb_backfill.py --project casmi26 --msnet <папка_прогона> [...] --ltr <results/A4R.json> [...]
Папка MSNet — каталог задания с history_f*.json (имя каталога = имя группы, как у --wandb-name).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import tracking
from casmi.tracking import flatten_ltr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="casmi26")
    ap.add_argument("--msnet", nargs="*", default=[], help="каталоги заданий MSNet с history_f*.json")
    ap.add_argument("--ltr", nargs="*", default=[], help="results/<model>[_subset].json от ltr.py evaluate")
    ap.add_argument("--tag", nargs="*", default=[], help="доп. теги прогонов")
    args = ap.parse_args()
    for d in map(Path, args.msnet):
        for h in sorted(d.glob("history_f*.json")):
            hist = json.loads(h.read_text())
            fold = h.stem.split("_f")[-1]
            run = tracking.init(args.project, f"{d.name}_f{fold}", {"source": "backfill", "dir": d.name, "fold": int(fold)},
                                group=d.name, tags=["msnet", f"fold{fold}", "backfill", *args.tag])
            for e in hist:
                run.log({f"val/{k}": v for k, v in e.items()}, step=int(e.get("step", e.get("epoch", 0))))
            sel = "hard_iso_mrr_emb" if "hard_iso_mrr_emb" in hist[0] else "iso_mrr_emb"
            best = max(hist, key=lambda e: e.get(sel, 0))
            run.summary({f"best_{sel}": best[sel], "best_epoch": best["epoch"], "epochs": len(hist)})
            run.finish()
            print(f"MSNet {d.name} f{fold}: {len(hist)} эпох", flush=True)
    for p in map(Path, args.ltr):
        summary = json.loads(p.read_text())
        name = p.stem
        run = tracking.init(args.project, name, {"source": "backfill", "model": summary.get("name"), "tag": summary.get("tag"),
                                                  "base": (summary.get("vs_base") or {}).get("base")},
                            group="ltr", tags=["ltr", "backfill", *args.tag])
        run.summary(flatten_ltr(summary))
        run.finish()
        print(f"LTR {name}: {len(flatten_ltr(summary))} метрик", flush=True)


if __name__ == "__main__":
    main()
