"""Копия публичного ноутбука taeyangg4/casmi26-lb-0-495-network-fr-p5-tail (публичный LB 0.495) как вторая база (EXPERIMENTS §140).

  .venv/bin/python scripts/make_fork_t495.py [t495|g499|o500]    # artifacts/kaggle/fork_ml492_<база>_kernel (kratosyan/casmi26-fork-ml492-<база>)

Источник — artifacts/pubnb_1119/casmi26-lb-0-495-network-fr-p5-tail (kaggle kernels pull -m, 19.11). Это та же линия, что наша база
0.492 (guhongbin v589 + N-1c LAM 0.35), плюс четыре слоя taeyangg4: внешняя библиотека casmi26-extlib-gnps-full вместо takumuhata,
переранжировщик фрагментов FR 3-25, хвост P5 (новые кандидаты Engine 1 на места 3-25) и сеть N-1c в варианте D-L1.

Единственная правка кода: из внешней библиотеки убираются строки, у которых в source_library есть «NIST» (117 строк
gnps2:GNPS-NIST14-MATCHES из 198 581 — спектры GNPS, но разметка получена сопоставлением с NIST14; хост: «NIST и всё производное
запрещено»). Имя кернела оставлено в схеме casmi26-fork-ml492-<суффикс>, чтобы работал submit_probes.sh.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

# Базы: t495 — taeyangg4 0.495 (19.11); g499 — goodpjw2008 «Stack + E180X + APRIOR + UNIQ» (страница 0.499, 22.11, §164);
# o500 — omerfarukmerey «APRIOR Stack + FR after P5 Tail» (страница 0.500, 22.11, §164). Правка везде одна — строки NIST.
BASES = {"t495": "artifacts/pubnb_1119/casmi26-lb-0-495-network-fr-p5-tail",
         "g499": "artifacts/pubnb_1122/goodpjw2008_enveda-casmi-stack-aprior-uniq-lb-0-498",
         "o500": "artifacts/pubnb_1122/omerfarukmerey_casmi26-0-500-aprior-stack-fr-after-p5-tail",
         # k505 — kozykappa «LB[0.505]» (23.11, §176): стек o500 + обучаемая «природность» кандидатов (его ячейка NPX) + E180X
         "k505": "artifacts/pubnb_1123/kozykappa_casmi26-lb-0-505",
         # vt509 — ishankarnick «LB 0.509 | 47.7M Virtual Natural Products» (24.11, §197): стек k505 + ярус виртуальных природных соединений (последняя ячейка)
         "vt509": "artifacts/pubnb_1124/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products"}
TAG = sys.argv[1] if len(sys.argv) > 1 else "t495"
SRC = ROOT / BASES[TAG]
DDIR, SLUG = ROOT / f"artifacts/kaggle/fork_ml492_{TAG}_kernel", f"casmi26-fork-ml492-{TAG}"

OLD = "            for idx, row in meta_df.iterrows():\n"
NEW = ("            if 'source_library' in meta_df.columns:      # kratosyan: no rows labelled through NIST (EXPERIMENTS §140)\n"
       "                _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False)\n"
       "                meta_df = meta_df[~_nist].copy()\n"
       "                print(f'[apex-extlib] kratosyan: dropped {int(_nist.sum())} rows with NIST in source_library, kept {len(meta_df)}')\n"
       + OLD)


def main():
    nb = json.loads(next(SRC.glob("*.ipynb")).read_text())
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, len(hit)
    src = "".join(hit[0]["source"])
    assert src.count(OLD) == 1, src.count(OLD)
    src = src.replace(OLD, NEW)
    compile(src, "apex_overlay", "exec")
    hit[0]["source"] = src.splitlines(keepends=True)
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    DDIR.mkdir(parents=True, exist_ok=True)
    out = DDIR / f"{SLUG}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.pop("id_no", None)
    meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=out.name, is_private=True, enable_internet=False, keywords=["chemistry"])
    (DDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, out.stat().st_size // 1024, "КБ; cells", len(nb["cells"]), "private", meta["is_private"], "internet", meta["enable_internet"],
          "datasets", len(meta["dataset_sources"]), "image", meta["docker_image"][-12:])


if __name__ == "__main__":
    main()
