"""Обратная проба к ens25 (EXPERIMENTS §189): исходник — сам ноутбук casmi26-fork-ml492-ens25 (отправлен 19.11, счёт 0.014), две правки.

  .venv/bin/python scripts/make_fork_ens25r.py     # → artifacts/kaggle/fork_ml492_ens25r_kernel (kratosyan/casmi26-fork-ml492-ens25r)

(1) список из 25 изомеров разворачивается; (2) сторож: меньше половины молекул с претендентом → остаётся ответ базы (≈ 0.492), а не CCO.
Прежние версии (v1, v2; make_fork_ens.py probe25r) строились из кода после 20.11: другой ключ дублей и другой раннер изомеров.
"""
import json
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
OLD1 = "            rows.append(';'.join(new[:25]) if new else 'CCO')\n"
NEW1 = "            rows.append(';'.join(new[:25][::-1]) if new else 'CCO')      # kratosyan (§189): reversed order, nothing else changed\n"
NEW2 = ("    if len(ch) < 0.5 * len(lead):      # kratosyan (§189): a failed scoring must not look like a score of 0.000\n"
        "        print('ENS SENTINEL: challengers', len(ch), 'of', len(lead), '-> base submission kept', flush=True)\n        return\n")


def main():
    nb = json.loads((A / "fork_ml492_ens25_kernel/casmi26-fork-ml492-ens25.ipynb").read_text())
    meta = json.loads((A / "fork_ml492_ens25_kernel/kernel-metadata.json").read_text())
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and OLD1 in "".join(c["source"])]
    assert len(hit) == 1
    s = "".join(hit[0]["source"])
    call = [l for l in s.splitlines(keepends=True) if l.startswith("    ch, st = _en_score(lead")]
    assert s.count(OLD1) == 1 and len(call) == 1 and s.count(call[0]) == 1
    s = s.replace(OLD1, NEW1).replace(call[0], call[0] + NEW2)
    compile(s, "cell", "exec")
    hit[0]["source"] = s.splitlines(keepends=True)
    d = A / "fork_ml492_ens25r_kernel"
    slug = "casmi26-fork-ml492-ens25r"
    (d / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(d, "private", meta["is_private"], "internet", meta["enable_internet"])


if __name__ == "__main__":
    main()
