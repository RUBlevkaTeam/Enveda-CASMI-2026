"""Набор kozykappa «local validation set» у нас на Kaggle (EXPERIMENTS §158): только сборка набора, без конвейера.

  .venv/bin/python scripts/make_kozy_valset.py <папка с его ноутбуком и kernel-metadata.json>   # → artifacts/kaggle/kozy_valset_kernel

Его ноутбук (kozykappa/enveda-casmi-2026-local-validation-set, 21.11) без изменений, кроме двух правок:
RUN_PIPELINE / RUN_NEURAL = False (нужны только val_test.parquet и val_labels.parquet; конвейер по этапам считает наш
casmi26-fork-pseudo-*), и ветка записи энергий столкновения — у автора она падает: `collision_energy_ev` в тесте — список double,
`collision_energy_orig` — строка. Чужой код запускается только на Kaggle, кернел приватный, без GPU.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUG = "casmi26-kozy-valset"

OLD = """        fill = fill_value(c)
        num = pd.api.types.is_numeric_dtype(rt[c]) if c in rt else False
        vals = []
        for v in sel.ce:
            x = pd.to_numeric(str(v).lower().replace('ev', '').replace('nce', '').replace('%', '').strip(), errors='coerce')
            vals.append((float(x) if num else (str(v) if v is not None else fill)) if pd.notna(x) else fill)
        cols[c] = vals
"""
NEW = """        is_list = pa.types.is_list(f.type) or pa.types.is_large_list(f.type)      # kratosyan: the test stores a list of eV here
        is_num = pa.types.is_floating(f.type) or pa.types.is_integer(f.type)
        vals = []
        for v in sel.ce:
            x = pd.to_numeric(str(v).lower().replace('ev', '').replace('nce', '').replace('%', '').strip(), errors='coerce')
            x = float(x) if pd.notna(x) and 0 < float(x) <= 200 else 40.0
            vals.append([x] if is_list else (x if is_num else ('eV' if 'unit' in c.lower() else f'{x:g}')))
        cols[c] = vals
"""


def main(src):
    src = Path(src)
    nb = json.loads(next(src.glob("*.ipynb")).read_text())
    meta = json.loads((src / "kernel-metadata.json").read_text())
    n = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        for a, b in ((OLD, NEW), ("RUN_PIPELINE = True ", "RUN_PIPELINE = False"), ("RUN_NEURAL = True ", "RUN_NEURAL = False")):
            if a in s:
                assert s.count(a) == 1, a[:40]
                s = s.replace(a, b)
                n += 1
        c["source"] = s.splitlines(keepends=True)
        c["outputs"], c["execution_count"] = [], None
    assert n == 3, n
    out = ROOT / "artifacts/kaggle/kozy_valset_kernel"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    keep = ("dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "language", "kernel_type")
    m = {k: meta[k] for k in keep if k in meta}
    m.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True, enable_gpu=False, enable_internet=False)
    (out / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
    print(out, "правок", n, "размер", (out / f"{SLUG}.ipynb").stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
