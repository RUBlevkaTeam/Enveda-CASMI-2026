"""Общий кернел: база 0.492 (casmi26-fork-ml492-net) + слой замены лидера по атласу (§120) + вставка FRIGID (§119) — EXPERIMENTS §126.

  .venv/bin/python scripts/make_fork_stack.py [порог отрыва=0.75] [вид вставки FRIGID=ins2g05]
  → artifacts/kaggle/fork_ml492_stack_kernel (kratosyan/casmi26-fork-ml492-stack)

Две ячейки сразу после ячейки ExtLib базы, в порядке «атлас → FRIGID»: слой атласа только переставляет лидера внутри списка, вставка FRIGID
лидера не трогает и ставит кандидата на 2-е место. Ячейки те же, что в make_fork_alead.py (layer) и make_fork_frigid.py; обе независимы:
сбой или непрошедшая проверка любой из них оставляет файл предыдущего шага.
"""
import base64
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_fork_alead as MA  # noqa: E402
import make_fork_frigid as MF  # noqa: E402

OUT = ("fork_ml492_stack_kernel", "casmi26-fork-ml492-stack")


def main(gap2="0.75", frigid="ins2g05"):
    assert MA.BASE == MF.BASE and MF.KIND[frigid][0] == "ins2"
    sdir, ddir = ROOT / "artifacts/kaggle" / MA.BASE, ROOT / "artifacts/kaggle" / OUT[0]
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, hit
    src = {"isdb.py": (ROOT / "src/casmi/isdb.py").read_text(), "alead.py": (ROOT / "src/casmi/alead.py").read_text()}
    acell = MA.CELL.replace("__MODE__", repr("layer")).replace("__GAP2__", repr(float(gap2))).replace("__SRC__", repr(src)).replace(
        "__RUNNER__", repr((ROOT / "scripts/kaggle_alead_runner.py").read_text()))
    drv = MF.driver()
    compile(drv, "frigid_drive.py", "exec")
    mode, order, topk, tan, heavy = MF.KIND[frigid]
    fcell = MF.CELL.replace("__MODE__", repr(mode)).replace("__ORDER__", repr(order)).replace("__TOPK__", repr(topk)).replace("__TAN__", repr(tan)).replace(
        "__HEAVY__", repr(heavy)).replace("__DRIVER__", repr(base64.b64encode(zlib.compress(drv.encode("utf-8"), 9)).decode("ascii")))
    for k, cell in enumerate((acell, fcell)):
        compile(cell, "cell", "exec")
        nb["cells"].insert(hit[0] + 1 + k, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{OUT[1]}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{OUT[1]}", title=OUT[1], code_file=out.name, is_private=True, enable_internet=False,
                dataset_sources=meta["dataset_sources"] + [MA.STORE, "kratosyan/casmi-e1fpnet-code", "ahmedberatozer/casmi26-v2-pool"],
                kernel_sources=meta.get("kernel_sources", []) + ["kratosyan/casmi-c3-assets", "kratosyan/casmi-e1fpnet-hs0"])
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "gap2", gap2, "frigid", frigid, MF.KIND[frigid])
    assert out.stat().st_size < 1_000_000, "ноутбук больше 1 МБ — push ответит 400"


if __name__ == "__main__":
    main(*sys.argv[1:3])
