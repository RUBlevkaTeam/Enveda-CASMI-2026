"""Приватные копии публичного ноутбука mathleteutd «CASMI26 0.492 | Network Rerank + Learned Reranker» (EXPERIMENTS §110).

  .venv/bin/python scripts/make_fork_ml492.py net    # artifacts/kaggle/fork_ml492_net_kernel   (kratosyan/casmi26-fork-ml492-net)
  .venv/bin/python scripts/make_fork_ml492.py full   # artifacts/kaggle/fork_ml492_full_kernel  (kratosyan/casmi26-fork-ml492-full)

Источник — artifacts/pubnb_1115/mathleteutd (kaggle kernels pull, 15.11). full: ноутбук без изменений. net: последняя кодовая
ячейка автора (обучаемый переранжировщик на 400 молекулах Enveda-180) выключена — остаётся конвейер alexchilton 0.488 с
сетью внутри теста N-1c при LAM 0.35, это вариант, для которого автор приводит счёт 0.492.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts/pubnb_1115/mathleteutd"
OUT = {"net": ("fork_ml492_net_kernel", "casmi26-fork-ml492-net"), "full": ("fork_ml492_full_kernel", "casmi26-fork-ml492-full")}


def main(kind):
    nbf = next(SRC.glob("*.ipynb"))
    nb = json.loads(nbf.read_text())
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    print("source sha256", hashlib.sha256(nbf.read_bytes()).hexdigest()[:16])
    if kind == "net":
        hit = [i for i, c in enumerate(nb["cells"]) if "".join(c["source"]).startswith("# ===== Ours: learned re-ranker")]
        assert len(hit) == 1, hit
        nb["cells"][hit[0]]["source"] = ["# kratosyan (EXPERIMENTS §110): the author's learned re-ranker cell is switched off in this copy; N-1c network rerank at LAM 0.35 stays\n",
                                         "print('[rerank] switched off in this copy')\n"]
    ddir_name, slug = OUT[kind]
    ddir = ROOT / "artifacts/kaggle" / ddir_name
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.pop("id_no", None)
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "private", meta["is_private"], "internet", meta["enable_internet"], "kernel_sources", meta["kernel_sources"])


if __name__ == "__main__":
    main(sys.argv[1])
