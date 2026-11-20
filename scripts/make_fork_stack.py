"""Общий кернел: база 0.492 (casmi26-fork-ml492-net) + слой замены лидера по атласу (§120) + вставка FRIGID (§119) — EXPERIMENTS §127.

  .venv/bin/python scripts/make_fork_stack.py [порог отрыва=0.75] [вид вставки FRIGID=ins2g05] [база=net|t495]
  .venv/bin/python scripts/make_fork_stack.py 0.75 ins3g05 t495   # → casmi26-fork-ml492-t495af (§142)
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


def main(gap2="0.75", frigid="ins2g05", base="net"):
    assert MA.BASE == MF.BASE and MF.KIND[frigid][0] in ("ins2", "ins3")
    sbase, store, (odir, slug) = MA.BASE, MA.STORE, OUT
    if base == "t495":      # §142: база 0.495 + слой атласа на хранилище 33 тыс. (= t495a, 0.501) + вставка FRIGID в самом конце
        sbase, store, odir, slug = "fork_ml492_t495_kernel", MA.STORE_33K, "fork_ml492_t495af_kernel", "casmi26-fork-ml492-t495af"
    else:
        assert base == "net", base
    sdir, ddir = ROOT / "artifacts/kaggle" / sbase, ROOT / "artifacts/kaggle" / odir
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    if base == "t495":      # описания taeyangg4 (42 КБ) в приватной копии не нужны, а с ними ноутбук не проходит предел 1 МБ
        nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"]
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
    for cell in (acell, fcell):
        compile(cell, "cell", "exec")
    mk = lambda cell: dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True))  # noqa: E731
    nb["cells"].insert(hit[0] + 1, mk(acell))
    if base == "t495":      # после FR 3-25 и хвоста P5: они переставляют места 3–25, вставка должна остаться на 3-м
        nb["cells"].append(mk(fcell))
    else:
        nb["cells"].insert(hit[0] + 2, mk(fcell))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    ds = meta["dataset_sources"] + [d for d in (store, "kratosyan/casmi-e1fpnet-code", "ahmedberatozer/casmi26-v2-pool") if d not in meta["dataset_sources"]]
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False, dataset_sources=ds,
                kernel_sources=meta.get("kernel_sources", []) + ["kratosyan/casmi-c3-assets", "kratosyan/casmi-e1fpnet-hs0"])
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "gap2", gap2, "frigid", frigid, MF.KIND[frigid], "base", sbase, "store", store)
    assert out.stat().st_size < 1_000_000, "ноутбук больше 1 МБ — push ответит 400"


if __name__ == "__main__":
    main(*sys.argv[1:4])
