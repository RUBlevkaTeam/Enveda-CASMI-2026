"""Псевдотесты на текущей базе 0.495 (EXPERIMENTS §146): списки старых прогонов посчитаны форком zz3v2 и устарели.

  .venv/bin/python scripts/make_fork_pseudo2.py h     # casmi26-fork-pseudo-h2: R1h (датасет kratosyan/casmi-fork-pseudo-h, §113)
  .venv/bin/python scripts/make_fork_pseudo2.py tln   # casmi26-fork-pseudo-t2: R1t + R1l + R1n (датасет kratosyan/casmi-fork-pseudo, §95)

База — `casmi26-fork-ml492-t495` (копия taeyangg4 0.495 без строк GNPS-NIST14-MATCHES, §140), без наших слоёв: слой атласа, FRIGID и
прочее меряются локально поверх её списков. Тест подменяется так же, как в make_fork_pseudo.py (первая ячейка собирает папку
/kaggle/working/pcomp с train соревнования и нашим fpz_test.parquet; переменные окружения CASMI_COMP_DIR / CASMI_TEST_PATH).
Режим «скоринг» включается сам: база считает подпись теста по spectrum_id и при несовпадении с видимым тестом ставит IS_RERUN.
Правки: внешний COMP; в замороженном конвейере — COMP и проверка папки соревнования (хэш и base64 пересчитываются, хвост P5 сверяет
их через FROZEN_SHA256); сеть N-1c и оверлей ExtLib ищут test.parquet сами — им первым подставляется наш. FR 3-25 берёт COMP из globals.
"""
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_fork_pseudo as MP  # noqa: E402

BASE = ROOT / "artifacts/kaggle/fork_ml492_t495_kernel"
SETS = {"h": ("casmi26-fork-pseudo-h2", "kratosyan/casmi-fork-pseudo-h"), "tln": ("casmi26-fork-pseudo-t2", "kratosyan/casmi-fork-pseudo"),
        "k": ("casmi26-fork-pseudo-k2", "kratosyan/casmi-fork-pseudo-k"),   # k — набор kozykappa как есть (§158)
        "k4": ("casmi26-fork-pseudo-k3", "kratosyan/casmi-fork-pseudo-k4")}   # k4 — он же с рабочим потолком MULTIPLEX и энергиями в эВ


ENG_ASSERT = "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'\n"


def sub1(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old))
    return s.replace(old, new)


def main(which):
    slug, dataset = SETS[which]
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text())
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"]
    src = ["".join(c["source"]) for c in nb["cells"]]

    def cell(pred, what):
        hit = [i for i, s in enumerate(src) if pred(s)]
        assert len(hit) == 1, (what, hit)
        return hit[0]

    def put(i, s):
        compile(s, f"cell{i}", "exec")
        src[i] = s
        nb["cells"][i]["source"] = s.splitlines(keepends=True)

    # внешний COMP
    i = cell(lambda s: "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26" in s, "outer COMP")
    m = re.search(r"COMP = next\(\(p for p in \(.*?\), None\)\n", src[i], re.S)
    assert m, "outer COMP not found"
    put(i, src[i].replace(m.group(0), "COMP = Path(os.environ['CASMI_COMP_DIR'])   # FORK-PSEUDO: our pseudotest folder\n"))
    # замороженный конвейер
    i = cell(lambda s: "FROZEN_B64 = '" in s, "frozen")
    s = src[i]
    b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", s).group(1)
    old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", s).group(1)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw)
    guard = "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
    comp = "COMP = os.path.dirname(find('test.parquet'))"
    g = n = e = 0
    for c in fz["cells"]:
        t = "".join(c["source"])
        if guard in t:
            t = t.replace(guard, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}', "
                                 "os.path.realpath(os.environ.get('CASMI_COMP_DIR', '/nonexistent'))}")
            g += 1
        if which == "k4" and ENG_ASSERT in t:   # §158: одна молекула без списка Engine 2 останавливала прогон через 2.9 ч
            assert t.count(ENG_ASSERT) == 1
            t = t.replace(ENG_ASSERT, "for _m in sorted(_active - set(map(str, ENG))):\n    ENG[_m] = {'smiles': [], 'keys': []}\n"
                                      "    print('FORK-PSEUDO: no Engine 2 list for', _m, '- empty list substituted', flush=True)\n" + ENG_ASSERT)
            e += 1
        if comp in t:
            t = t.replace(comp, "COMP = os.environ.get('CASMI_COMP_DIR') or os.path.dirname(find('test.parquet'))")
            n += 1
        c["source"] = t.splitlines(keepends=True)
    assert g == 1 and n == 1, (g, n)
    assert e == (which == "k4"), e
    new_raw = json.dumps(fz, ensure_ascii=False).encode()
    new_sha = hashlib.sha256(new_raw).hexdigest()
    assert s.count(b64) == 1 and s.count(old_sha) == 1
    put(i, s.replace(b64, base64.b64encode(new_raw).decode()).replace(old_sha, new_sha))
    assert not any(old_sha in x for x in src), "старый хэш замороженного конвейера остался в другой ячейке"
    # оверлей ExtLib
    i = cell(lambda s: s.startswith("# ===== 0.500 APEX OVERLAY"), "extlib")
    put(i, sub1(src[i], "test_paths = sorted(glob.glob(inp + '/**/test.parquet', recursive=True),",
                "test_paths = ([os.environ['CASMI_TEST_PATH']] if os.environ.get('CASMI_TEST_PATH') else []) + sorted(glob.glob(inp + '/**/test.parquet', recursive=True),", "extlib test"))
    # сеть N-1c
    i = cell(lambda s: s.startswith("_NNET_NOTEBOOK = True"), "network")
    old = ('            files = sorted(Path(inp).rglob("test.parquet"),\n'
           '                           key=lambda path: ("mass-spectra" not in str(path).lower(), len(str(path))))\n')
    new = old + ('            import os as _fp_os      # FORK-PSEUDO: our pseudotest first\n'
                 '            if _fp_os.environ.get("CASMI_TEST_PATH"):\n'
                 '                files = [Path(_fp_os.environ["CASMI_TEST_PATH"])] + list(files)\n')
    put(i, sub1(src[i], old, new, "network test"))
    nb["cells"].insert(0, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=MP.FIRST.splitlines(keepends=True)))
    left = [k for k, s in enumerate(src) if "test.parquet" in s and "CASMI_" not in s and "COMP / 'test.parquet'" not in s and "_f3_comp / 'test.parquet'" not in s]
    print("ячейки с test.parquet без правки (проверить глазами):", [(k, src[k][:60]) for k in left])
    ddir = ROOT / "artifacts/kaggle" / f"fork_pseudo_{which}2_kernel"
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False,
                dataset_sources=[d for d in meta["dataset_sources"] if d != dataset] + [dataset])
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "frozen sha", old_sha[:12], "->", new_sha[:12], "dataset", dataset)


if __name__ == "__main__":
    main(sys.argv[1])
