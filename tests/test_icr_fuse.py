"""Модуль ноутбука ICEBERG (src/casmi/icr/fuse.py; docs/icr-spec.md §5, §9.3–9.5; docs/icr-design.md §2.7, §6).

- Модуль: один файл, импорты ровно os, sys, json, math, time, subprocess; без относительных импортов, casmi.*, __file__;
  __all__ из четырёх имён, loads_audit вне __all__; грузится по пути и исполняется текстом в пустом модуле.
- rerank: векторы R1–R11 (§9.3), TypeError / ValueError не ловятся (E4); равенство glr.fuse.rerank_multi с одним
  скорером на 10⁵ случайных случаев (seed).
- ice_candidates: векторы §9.4 и края среза. build_ice_input: вектор §9.5 (точный текст json.dumps), covered_only=False,
  нет колонок, векторы V1–V5 на TypeError от элемента (F-ice-4).
- Эталонные ice_in.json шести классов: json.dumps(json.load) побайтно равен файлу, run_ice пишет его так же.
- run_ice: поддельный раннер icr_runner.py во временном каталоге — argv без --wheels, удаление старых выходов, тайм-аут
  None / число, хвост вывода, «никогда не бросает», исключение самого log выходит наружу, ошибка декодирования → {},
  ветка тайм-аута без строгого декодирования.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import locale
import math
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from casmi.glr import fuse as GF
from casmi.icr import fuse as FU

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/casmi/icr/fuse.py"
SCRATCH = Path(os.environ.get("ICR_REF_DIR", "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                                             "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad"))
CLASSES = ("c16h", "c13", "c14", "m11", "m12", "m14")
rr = FU.rerank
nan = float("nan")


# ---------------------------------------------------------------------------------------------------- модуль ----
def test_stdlib_only_single_file():
    """§5.0: импорты — ровно os, sys, json, math, time, subprocess; ни ImportFrom (относительных и casmi.*), ни
    __file__; __all__ — четыре имени, loads_audit — публичное имя вне __all__."""
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = []
    for n in ast.walk(tree):
        assert not isinstance(n, ast.ImportFrom), ast.unparse(n)
        if isinstance(n, ast.Import):
            mods += [a.name for a in n.names]
    assert sorted(mods) == sorted(["os", "sys", "json", "math", "time", "subprocess"])
    assert not any(isinstance(n, ast.Name) and n.id == "__file__" for n in ast.walk(tree))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "path" and isinstance(n.value, ast.Name)
                   and n.value.id == "sys" for n in ast.walk(tree))           # sys.path не трогается
    assert FU.__all__ == ["build_ice_input", "ice_candidates", "run_ice", "rerank"]
    assert callable(FU.loads_audit) and "loads_audit" not in FU.__all__
    assert FU.RUNNER == "icr_runner.py" and FU.META_LOG_KEYS == GF.META_LOG_KEYS


def _r1(m):
    return m.rerank(list("abcd"), None, [3.0, 2.0, 1.0, 0.5], list("FFFG"), {"a": 0.1, "b": 0.9, "c": 0.5}, lam=1.0)


def test_loads_by_path_and_by_exec(tmp_path):
    """Ноутбук грузит модуль по пути (icr_fuse), inspect.getsource отдаёт исходник; псевдо-дамп исполняет текст в
    пустом модуле."""
    spec = importlib.util.spec_from_file_location("icr_fuse_test", SRC)
    m1 = importlib.util.module_from_spec(spec)
    sys.modules["icr_fuse_test"] = m1
    try:
        spec.loader.exec_module(m1)
        assert inspect.getsource(m1) == SRC.read_text(encoding="utf-8")
    finally:
        del sys.modules["icr_fuse_test"]
    m2 = types.ModuleType("icr_fuse_exec")
    exec(compile(SRC.read_text(encoding="utf-8"), "<icr_fuse>", "exec"), m2.__dict__)
    for m in (m1, m2):
        assert _r1(m) == [1, 0, 2, 3]
        assert m.ice_candidates(list("abc"), list("FFG")) == ["a", "b"]
        assert m.loads_audit(str(tmp_path)) == []
        assert m.__all__ == ["build_ice_input", "ice_candidates", "run_ice", "rerank"]
        assert sorted(k for k, v in vars(m).items() if isinstance(v, types.ModuleType) and k[:2] != "__") == [
            "json", "math", "os", "subprocess", "sys", "time"]


def test_module_import_does_not_pull_heavy_modules():
    code = ("import sys, importlib.util; s = importlib.util.spec_from_file_location('icr_fuse', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "print(sorted(k for k in ('numpy', 'torch', 'rdkit', 'pandas', 'casmi') if k in sys.modules))")
    r = subprocess.run([sys.executable, "-B", "-c", code, str(SRC)], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "[]"


# ------------------------------------------------------------------------------------------------------ rerank ----
def test_rerank_vectors_93():
    """§9.3 R1–R11."""
    assert _r1(FU) == [1, 0, 2, 3]                                                                       # R1
    assert rr(["a", "b"], None, [0.2, 0.1], list("FF"), {"a": 0.1, "b": 0.2}, lam=1.0) == [0, 1]           # R2
    assert FU._z([0.2, 0.1])[0] + FU._z([0.1, 0.2])[0] == pytest.approx(-4.44e-16, abs=1e-17)
    assert rr(list("abc"), None, [3, 2, 1], list("FFF"), {"c": 9.0}) == [0, 1, 2]                         # R3
    assert rr(list("abc"), None, [3, 2, 1], list("FFF"), {"b": 1, "c": 9}, min_covered=3) == [0, 1, 2]
    assert rr(["s0", "s1", "s2"], ["k0", "k1", "k2"], [1.0, 0.9, 0.8], list("FFF"),                       # R4
              {"s0": None, "k0": 0.0, "k1": 5.0, "s2": 1.0}, lam=1.0) == [1, 0, 2]
    assert rr(list("abcde"), None, [5, 4, 3, 2, 1], list("FGFGF"), {"a": 0, "b": 0, "c": 1, "d": 1, "e": 100},
              lam=2.0, top_n=4) == [2, 3, 0, 1, 4]                                                       # R5
    assert rr(list("abc"), None, [1.0, 0.9, 0.8], list("FFF"), [0.0, nan, 1.0], lam=3.0) == [2, 1, 0]      # R6
    assert rr(list("ab"), None, [1.0, 2.0], list("FF"), {}) == [0, 1] and rr([], None, [], [], {"a": 1}) == []  # R7
    assert rr(list("ab"), None, [1.0, 2.0], list("FF"), None) == [0, 1] == rr(list("ab"), None, [1, 2], "FF", [])
    assert rr(list("abc"), None, [np.float32(3.0), 2.0, 1.0], list("FFF"), {"a": 0.0, "b": 1.0, "c": 0.5},
              lam=1.0) == [1, 2, 0]                                                                       # R8
    assert rr(list("ab"), None, [1.0, 0.5], list("FF"), {"a": "1.5", "b": 2.0}, lam=1.0) == [0, 1]         # R9
    with pytest.raises(ValueError):                                                                       # R10
        rr(list("ab"), None, [1.0, 0.5], list("FF"), {"a": "abc", "b": 2.0})
    assert rr(list("abc"), None, [3.0, 2.0, 1.0], list("FFF"), {"a": 0.0, "b": 1.0, "c": 0.5},
              lam=1) == [1, 0, 2]                                                                         # R11


def test_rerank_rules():
    """E4 не ловит TypeError (элемент-список); значение вне групп и одиночных групп не очищается; E9 — позиции за
    top_n и вне обработанных групп не трогаются; E3 — последовательность короче n."""
    with pytest.raises(TypeError):
        rr(list("ab"), None, [1.0, 0.5], list("FF"), {"a": [1.0], "b": 2.0})
    assert rr(list("abc"), None, [1.0, 0.5, 9.0], list("FFG"), {"a": 1.0, "b": 5.0, "c": "abc"}, lam=2.0) == [1, 0, 2]
    assert rr(list("abcd"), None, [1.0, 0.5, 0.2, 0.1], list("FFFF"), {"a": 0.0, "b": 9.0, "c": 0.0, "d": 99.0},
              lam=2.0, top_n=2) == [1, 0, 2, 3]
    assert rr(list("abc"), None, [1.0, 0.5, 0.2], list("FFF"), [0.0, 9.0], lam=1.0) == [1, 0, 2]
    assert rr(list("ab"), None, [1.0, 0.5], list("FF"), {"a": 0.0, "b": 9.0}, lam=1.0, top_n=-1) == [0, 1]


def _val(rng):
    k = rng.random()
    if k < 0.08:
        return None
    if k < 0.12:
        return rng.choice([nan, math.inf, -math.inf])
    if k < 0.18:
        return rng.randrange(-3, 4)
    if k < 0.22:
        return np.float32(rng.uniform(-2, 2))
    if k < 0.25:
        return np.float64(rng.uniform(-2, 2))
    if k < 0.27:
        return rng.choice([True, False])
    if k < 0.32:
        return round(rng.uniform(-1, 1), 1)                       # частые равенства
    return rng.uniform(-5, 5)


def _case(rng):
    n = rng.randrange(0, 13)
    alphabet = ["F", "G", "H", None][:rng.randrange(1, 5)]
    smis = [f"s{i}" if rng.random() < 0.85 else f"s{rng.randrange(max(n, 1))}" for i in range(n)]
    keys = None if rng.random() < 0.4 else [f"k{rng.randrange(15)}" for _ in range(n)]
    formulas = [rng.choice(alphabet) for _ in range(n)]
    scores = [_val(rng) for _ in range(n)]
    kind = rng.random()
    if kind < 0.05:
        ice = rng.choice([{}, [], None])
    elif kind < 0.25:
        ice = [_val(rng) for _ in range(rng.randrange(0, n + 2))]
    else:
        names = smis + (keys or []) + ["zz"]
        ice = {rng.choice(names): _val(rng) for _ in range(rng.randrange(0, 2 * n + 2))}
    lam = rng.choice([0.0, 0.5, 1.0, 2.5, -1.0, 1e-3, 3.0])
    top_n = rng.choice([0, 1, 2, 3, 5, 25, 60, -2, n, 2.7])
    min_covered = rng.choice([0, 1, 2, 2, 3, 4])
    return smis, keys, scores, formulas, ice, lam, top_n, min_covered


def test_rerank_equals_glr_rerank_multi_single_scorer():
    """Оракул (дизайн §2.7): rerank(…, ice, lam, top_n, min_covered) == glr.fuse.rerank_multi(…, [ice], [lam], top_n,
    min_covered) на 10⁵ случайных случаях без строк в скорах (там, где E4 и R4 совпадают)."""
    rng = random.Random(20261026)
    n_moved = 0
    for _ in range(100_000):
        smis, keys, scores, formulas, ice, lam, top_n, mc = _case(rng)
        got = rr(smis, keys, scores, formulas, ice, lam=lam, top_n=top_n, min_covered=mc)
        assert got == GF.rerank_multi(smis, keys, scores, formulas, [ice], [lam], top_n, mc), (
            smis, keys, scores, formulas, ice, lam, top_n, mc)
        n_moved += got != list(range(len(smis)))
    assert n_moved > 10_000


# ---------------------------------------------------------------------------------------------- ice_candidates ----
def test_ice_candidates_vectors_94():
    ic = FU.ice_candidates
    assert ic(list("abcdef"), ["F", "G", "F", "H", "G", "F"], 4) == ["a", "c"]
    assert ic(["x", "x", "y"], ["F"] * 3, 40) == ["x", "y"]
    assert ic(["a", "b"], [None, None], 5) == ["a", "b"]


def test_ice_candidates_edges():
    """§5.1: top_n по умолчанию 40, int(top_n); отрицательное m — срез с конца; формул меньше — лишние SMILES не
    рассматриваются; частоты — только среди первых m."""
    ic = FU.ice_candidates
    smis = [f"s{i}" for i in range(50)]
    assert ic(smis, ["F"] * 50) == smis[:40] and ic(smis, ["F"] * 50, 3.9) == smis[:3]
    assert ic(list("abcd"), list("FFGG"), -1) == ["a", "b"]                 # m = −1: первые три, G один раз
    assert ic(list("abcd"), ["F", "F"], 10) == ["a", "b"]
    assert ic(list("abcd"), list("FGFG"), 3) == ["a", "c"]
    assert ic(list("abcd"), list("FGHG"), 3) == []
    assert ic([], [], 40) == [] and ic(list("ab"), list("FF"), 0) == []


# --------------------------------------------------------------------------------------------- build_ice_input ----
pd = pytest.importorskip("pandas")

EXP_95 = ('[{"mid": "m2", "spectra": [], "cands": ["CCO"]}, {"mid": "m1", "spectra": [{"mz": [100.0, 150.5], "it": '
          '[1.0, 0.5], "prec": 200.1, "adduct": "[M+H]+", "mode": "positive", "instrument": "timsTOF", "ce_ev": [20.0, '
          '40.0, 60.0], "ce_orig": "20,40,60", "ce_units": "eV"}, {"mz": [], "it": [], "prec": 200.1, "adduct": '
          '"[M+H]+", "mode": "positive", "instrument": "timsTOF", "ce_ev": [], "ce_orig": "", "ce_units": "eV"}], '
          '"cands": ["c1ccccc1", "CCO"]}, {"mid": "m9", "spectra": [], "cands": []}, {"mid": "m3", "spectra": [{"mz": '
          '[70.0], "it": [1.0], "prec": NaN, "adduct": "[M+H]+", "mode": "positive", "instrument": "timsTOF", "ce_ev": '
          '[60.0], "ce_orig": "60", "ce_units": "eV"}], "cands": ["1"]}]')
CANDS_95 = {"m2": ["CCO"], "m1": ["c1ccccc1", "CCO"], "m9": [], "m3": [1]}


def df_95():
    return pd.DataFrame({
        "molecule_id": ["m1", "m1", "m2", "m1", "m3"],
        "ms2_mzs": [[100, 150.5], [80], [90], None, [70]],
        "ms2_normalized_intensities": [[1, 0.5], [1], [1], None, [1]],
        "precursor_mz": [200.1, 200.1, 300.0, 200.1, nan],
        "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+H]+", "[M+H]+"],
        "ionization_mode": ["positive", "negative", "Positive", "positive", "positive"],
        "instrument_type": ["timsTOF", "timsTOF", None, "timsTOF", "timsTOF"],
        "collision_energy_ev": [[20, 40, 60], [40], None, [], [60]],
        "collision_energy_orig": ["20,40,60", "40", nan, "", "60"],
        "collision_energy_orig_units": ["eV", "eV", None, "eV", "eV"],
    })


def test_build_ice_input_vector_95():
    assert json.dumps(FU.build_ice_input(df_95(), CANDS_95)) == EXP_95
    assert json.dumps(FU.build_ice_input(df_95(), CANDS_95, covered_only=True)) == EXP_95


def test_build_ice_input_not_covered_only():
    items = FU.build_ice_input(df_95(), CANDS_95, covered_only=False)
    m2, m1 = items[0]["spectra"], items[1]["spectra"]
    assert m2 == [{"mz": [90.0], "it": [1.0], "prec": 300.0, "adduct": "[M+Na]+", "mode": "Positive",
                   "instrument": None, "ce_ev": None, "ce_orig": None, "ce_units": None}]
    assert [s["adduct"] for s in m1] == ["[M+H]+", "[M-H]-", "[M+H]+"] and m1[1]["mode"] == "negative"
    assert [list(it) for it in items] == [["mid", "spectra", "cands"]] * 4
    assert [list(s) for s in m1] == [["mz", "it", "prec", "adduct", "mode", "instrument", "ce_ev", "ce_orig",
                                      "ce_units"]] * 3


def test_build_ice_input_missing_columns_and_errors():
    """Без instrument_type и collision_energy_ev — null у всех спектров; без molecule_id — исключение из функции;
    cands None — исключение; без ms2_mzs — каждый спектр отброшен; ключ cands_by_mid — str(mid)."""
    items = FU.build_ice_input(df_95().drop(columns=["instrument_type", "collision_energy_ev"]), CANDS_95)
    assert all(s["instrument"] is None and s["ce_ev"] is None for it in items for s in it["spectra"])
    assert sum(len(it["spectra"]) for it in items) == 3
    with pytest.raises(AttributeError):
        FU.build_ice_input(df_95().drop(columns=["molecule_id"]), CANDS_95)
    with pytest.raises(TypeError):
        FU.build_ice_input(df_95(), {"m1": None})
    assert all(it["spectra"] == [] for it in FU.build_ice_input(df_95().drop(columns=["ms2_mzs"]), CANDS_95))
    df = df_95().assign(molecule_id=[5, 5, 6, 5, 7])
    got = FU.build_ice_input(df, {5: ["C"], "7": ["N"]})
    assert [(it["mid"], len(it["spectra"])) for it in got] == [("5", 2), ("7", 1)]


def base_row(mid, **kw):
    row = dict(molecule_id=mid, ms2_mzs=[100.0, 150.0], ms2_normalized_intensities=[1.0, 0.5], precursor_mz=300.0,
               adduct="[M+H]+", ionization_mode="positive", instrument_type="timsTOF", collision_energy_ev=[20.0],
               collision_energy_orig="20", collision_energy_orig_units="eV")
    row.update(kw)
    return row


def test_build_ice_input_element_type_errors():
    """F-ice-4 (V1–V5): TypeError от значения или элемента → поле None (mz / it → []), спектр остаётся; ValueError
    отбрасывает спектр; строка итерируется посимвольно."""
    rows = [base_row("V1", ms2_mzs=[100.0, None], collision_energy_ev=[20.0, None]),
            base_row("V2", ms2_normalized_intensities=[[1.0], 0.5], collision_energy_ev=[[20.0]]),
            base_row("V3", ms2_mzs=["abc"]),
            base_row("V4", ms2_mzs="12", collision_energy_ev=[20.0, nan]),
            base_row("V5", ms2_mzs=[100.0, pd.NA], collision_energy_ev=pd.NA)]
    items = FU.build_ice_input(pd.DataFrame(rows), {f"V{i}": ["C"] for i in range(1, 6)})
    rest = {"prec": 300.0, "adduct": "[M+H]+", "mode": "positive", "instrument": "timsTOF", "ce_orig": "20",
            "ce_units": "eV"}
    got = {it["mid"]: it["spectra"] for it in items}
    assert got["V3"] == []
    exp = {"V1": ([], [1.0, 0.5], None), "V2": ([100.0, 150.0], [], None), "V4": ([1.0, 2.0], [1.0, 0.5], [20.0, nan]),
           "V5": ([], [1.0, 0.5], None)}
    for mid, (mz, it, ce) in exp.items():
        (s,) = got[mid]
        assert (s["mz"], s["it"]) == (mz, it), mid
        assert (ce is None and s["ce_ev"] is None) or (s["ce_ev"][0] == 20.0 and math.isnan(s["ce_ev"][1])), mid
        assert {k: s[k] for k in rest} == rest, mid
    assert '"ce_ev": [20.0, NaN]' in json.dumps(items)


def test_build_ice_input_text_fields_and_prec():
    """«Строка»: None и python float NaN (и np.float64) → null, pd.NA → '<NA>', иное → str; prec None или не число —
    спектр отброшен, NaN → NaN."""
    rows = [base_row("a", adduct="[M+H]+", instrument_type=np.float64("nan"), collision_energy_orig=pd.NA,
                     collision_energy_orig_units=7),
            base_row("b", precursor_mz=None), base_row("c", precursor_mz="x"), base_row("d", precursor_mz="301.5")]

    class Frame:                                   # только itertuples(index=False): значения доходят как есть
        def itertuples(self, index=True):
            assert index is False
            return [types.SimpleNamespace(**r) for r in rows]
    got = {it["mid"]: it["spectra"] for it in FU.build_ice_input(Frame(), {k: ["C"] for k in "abcd"})}
    (a,) = got["a"]
    assert (a["instrument"], a["ce_orig"], a["ce_units"]) == (None, "<NA>", "7")
    assert got["b"] == [] and got["c"] == [] and got["d"][0]["prec"] == 301.5


# -------------------------------------------------------------------------------- эталонные ice_in, run_ice ----
def ref_inputs():
    paths = [SCRATCH / f"{k}_out" / "ice_work" / "ice_in.json" for k in CLASSES]
    if not all(p.exists() for p in paths):
        pytest.skip("нет эталонных ice_in.json")
    return paths


def test_reference_ice_in_roundtrip_bytes():
    """§5.3 п.2: json.dumps(json.load(ice_in)) побайтно равен файлу на всех шести эталонах; ключи — mid, spectra,
    cands и порядок полей спектра §5.2."""
    for p in ref_inputs():
        raw = p.read_bytes()
        items = json.loads(raw)
        assert json.dumps(items).encode() == raw, p
        assert all(list(it) == ["mid", "spectra", "cands"] for it in items)
        assert all(list(s) == ["mz", "it", "prec", "adduct", "mode", "instrument", "ce_ev", "ce_orig", "ce_units"]
                   for it in items for s in it["spectra"])


FAKE_RUNNER = r'''
import json, os, sys, time
pkg, fin, fout = sys.argv[1:4]
wd = os.path.dirname(fin)
mode = open(os.path.join(pkg, "mode.txt")).read().strip()
with open(os.path.join(wd, "seen.json"), "w") as f:
    json.dump(dict(argv=sys.argv[1:], pid=os.getpid(), stale_out=os.path.exists(fout),
                   stale_meta=os.path.exists(fout + ".meta.json")), f)
items = json.load(open(fin))
out = {str(it.get("mid")): {c: (None if i % 2 else 0.25 * (i + 1)) for i, c in enumerate(it.get("cands") or [])}
       for it in items}
meta = dict(status="ok", n_mols=len(out), n_mols_scored=len(out), n_mols_covered=len(out), n_cands=9, n_scored=4,
            errors=[], rdkit="2025.03.6", torch="2.x", device="cpu", seconds=1.5, pred_per_s=86.0)
def w(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, allow_nan=False)
print("fake runner start", mode, flush=True)
if mode == "ok":
    w(fout, out); w(fout + ".meta.json", meta)
elif mode == "nometa":
    w(fout, out)
elif mode == "badjson":
    open(fout, "w").write("{not json")
elif mode == "badmeta":
    w(fout, out); open(fout + ".meta.json", "w").write("garbage")
elif mode == "metalist":
    w(fout, out); w(fout + ".meta.json", [1, 2])
elif mode == "nothing":
    print("boom", file=sys.stderr, flush=True)
    sys.exit(3)
elif mode == "crash_after_write":
    w(fout, out)
    raise SystemExit(1)
elif mode == "sleep":
    w(fout, out)
    print("partial written", flush=True)
    sys.stdout.buffer.write(b"\xff\xfe raw bytes\n"); sys.stdout.buffer.flush()
    time.sleep(60)
elif mode == "nonutf8":
    w(fout, out); w(fout + ".meta.json", meta)
    sys.stdout.flush(); sys.stdout.buffer.write(b"\xff\xfe bad bytes\n"); sys.stdout.buffer.flush()
elif mode == "long":
    w(fout, out)
    sys.stdout.write("x" * 10000 + "END")
'''

ITEMS = [{"mid": "m1", "spectra": [{"mz": [50.0], "it": [1.0], "prec": 100.0, "adduct": "[M+H]+",
                                    "mode": "positive"}], "cands": ["CCO", "CCC", "CCN"]},
         {"mid": 5, "spectra": [], "cands": ["C"]}]
EXP_OUT = {"m1": {"CCO": 0.25, "CCC": None, "CCN": 0.75}, "5": {"C": 0.25}}


class _Pkg:
    """Каталог пакета с поддельным раннером icr_runner.py; режим — файл mode.txt рядом с ним."""

    def __init__(self, d: Path):
        self.d = d
        d.mkdir()
        (d / "icr_runner.py").write_text(FAKE_RUNNER, encoding="utf-8")
        self.setmode("ok")

    def __str__(self):
        return str(self.d)

    def setmode(self, m):
        (self.d / "mode.txt").write_text(m, encoding="utf-8")


@pytest.fixture
def pkg(tmp_path):
    return _Pkg(tmp_path / "pkg")


class _Log:
    def __init__(self):
        self.calls = []

    def __call__(self, *a):
        self.calls.append(a)


def _run(pkg, tmp_path, mode, **kw):
    pkg.setmode(mode)
    log = kw.pop("log", _Log())
    wd = tmp_path / "work"
    kw.setdefault("device", "cpu")
    kw.setdefault("budget_s", 60.0)
    kw.setdefault("site", str(tmp_path / "site"))
    out = FU.run_ice(str(pkg), ITEMS, workdir=str(wd), log=log, **kw)
    seen = wd / "seen.json"
    return out, log, (json.loads(seen.read_text()) if seen.exists() else None), wd


def test_run_ice_ok_command_line_and_meta_log(pkg, tmp_path):
    out, log, seen, wd = _run(pkg, tmp_path, "ok", extra_args=("--any-rdkit", "--bs", "8"), budget_s=300)
    assert out == EXP_OUT
    fin, fout = str(wd / "ice_in.json"), str(wd / "ice_out.json")
    assert seen["argv"] == [str(pkg), fin, fout, "--device", "cpu", "--budget", "300.0", "--site",
                            str(tmp_path / "site"), "--any-rdkit", "--bs", "8"]
    assert not seen["stale_out"] and not seen["stale_meta"]
    assert (wd / "ice_in.json").read_text() == json.dumps(ITEMS)
    assert len(log.calls) == 2 and all(len(c) == 1 for c in log.calls)
    assert "fake runner start ok" in log.calls[0][0]
    m = log.calls[1][0]
    assert list(m) == ["status", "n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored", "seconds",
                       "pred_per_s", "device", "rdkit", "max_mem_gb"]
    assert m["status"] == "ok" and m["n_scored"] == 4 and m["max_mem_gb"] is None


def test_run_ice_command_line_exact(monkeypatch, tmp_path):
    """argv (§5.3 п.3): интерпретатор (python или sys.executable), <pkg>/icr_runner.py, pkg, fin, fout, --device,
    --budget str(float), --site, extra_args; без --wheels; вывод одним потоком, text; тайм-аут budget + grace при
    budget > 0, иначе None (F-ice-6)."""
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="tail")
    monkeypatch.setattr(subprocess, "run", fake_run)
    wd = tmp_path / "w"
    kw = dict(workdir=str(wd), log=None)
    assert FU.run_ice("pk", [], **kw) == {}
    assert FU.run_ice("pk", [], device="cuda:1", budget_s=0, site="S", python="/py", extra_args=["-x"], **kw) == {}
    assert FU.run_ice("pk", [], budget_s=-3, grace_s=7, **kw) == {}
    assert FU.run_ice("pk", [], budget_s=100, grace_s=7, python="", **kw) == {}
    assert FU.run_ice("pk", [], budget_s=5400, extra_args=("--any-rdkit",), **kw) == {}
    fin, fout = str(wd / "ice_in.json"), str(wd / "ice_out.json")
    base = [os.path.join("pk", "icr_runner.py"), "pk", fin, fout]
    assert seen[0][0] == [sys.executable] + base + ["--device", "cuda", "--budget", "2700.0", "--site", "/tmp/ice_site"]
    assert seen[1][0] == ["/py"] + base + ["--device", "cuda:1", "--budget", "0.0", "--site", "S", "-x"]
    assert seen[2][0] == [sys.executable] + base + ["--device", "cuda", "--budget", "-3.0", "--site", "/tmp/ice_site"]
    assert seen[3][0] == [sys.executable] + base + ["--device", "cuda", "--budget", "100.0", "--site", "/tmp/ice_site"]
    assert seen[4][0][-3:] == ["--site", "/tmp/ice_site", "--any-rdkit"] and "--wheels" not in sum(
        (c for c, _ in seen), [])
    common = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert seen[0][1] == dict(common, timeout=3000.0)
    assert seen[1][1] == dict(common, timeout=None)
    assert seen[2][1] == dict(common, timeout=None)
    assert seen[3][1] == dict(common, timeout=107)
    assert seen[4][1] == dict(common, timeout=5700.0)
    assert FU.run_ice.__defaults__ == ("/tmp/ice_work", "cuda", 2700.0, "/tmp/ice_site", None, (), 300.0, print)
    assert list(inspect.signature(FU.run_ice).parameters) == [
        "pkg_dir", "items", "workdir", "device", "budget_s", "site", "python", "extra_args", "grace_s", "log"]


def test_run_ice_deletes_stale_outputs(pkg, tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    (wd / "ice_out.json").write_text(json.dumps({"old": {"X": 1.0}}))
    (wd / "ice_out.json.meta.json").write_text(json.dumps({"status": "ok"}))
    (wd / "ice_in.json").write_text("stale input")
    out, log, seen, _ = _run(pkg, tmp_path, "nothing")
    assert out == {} and not seen["stale_out"] and not seen["stale_meta"]
    assert not (wd / "ice_out.json").exists() and not (wd / "ice_out.json.meta.json").exists()
    assert json.loads((wd / "ice_in.json").read_text()) == ITEMS
    assert len(log.calls) == 1 and "boom" in log.calls[0][0]             # код возврата не проверяется, meta нет


@pytest.mark.parametrize("mode,exp,n_log", [("nometa", EXP_OUT, 1), ("crash_after_write", EXP_OUT, 1),
                                            ("badjson", {}, 2), ("badmeta", {}, 2), ("metalist", {}, 2)])
def test_run_ice_partial_and_invalid(pkg, tmp_path, mode, exp, n_log):
    out, log, _, _ = _run(pkg, tmp_path, mode)
    assert out == exp and len(log.calls) == n_log
    if not exp:
        assert "run_ice failed" in log.calls[-1][0]


def test_run_ice_meta_not_read_without_log(pkg, tmp_path):
    out, _, _, _ = _run(pkg, tmp_path, "badmeta", log=None)
    assert out == EXP_OUT


def test_run_ice_timeout_returns_last_out_without_strict_decoding(pkg, tmp_path):
    """Тайм-аут (F-ice-13): ребёнок убит, хвост — пометка и ≤ 2000 последних символов недекодированного вывода (байты
    не UTF-8 не роняют ветку), затем как обычно читается частичный out."""
    t0 = time.time()
    out, log, seen, _ = _run(pkg, tmp_path, "sleep", budget_s=1.0, grace_s=1.0)
    assert time.time() - t0 < 30
    assert out == EXP_OUT
    tail = log.calls[0][0]
    assert "timed out" in tail and "partial written" in tail and "raw bytes" in tail and len(tail) < 2200
    with pytest.raises(ProcessLookupError):
        os.kill(seen["pid"], 0)                                          # ребёнок убит и собран


def test_run_ice_long_output_tail(pkg, tmp_path):
    out, log, _, _ = _run(pkg, tmp_path, "long")
    assert out == EXP_OUT and len(log.calls[0][0]) == 3000 and log.calls[0][0].endswith("END")


@pytest.mark.skipif(locale.getpreferredencoding(False).lower().replace("-", "") != "utf8",
                    reason="кодировка по умолчанию не UTF-8")
def test_run_ice_strict_decoding_error_gives_empty(pkg, tmp_path):
    """Процесс завершился сам, вывод не декодируется строго → {} (даже если out записан)."""
    out, log, _, wd = _run(pkg, tmp_path, "nonutf8")
    assert out == {} and (wd / "ice_out.json").exists() and "UnicodeDecodeError" in log.calls[-1][0]


def test_run_ice_never_raises_but_log_exception_propagates(pkg, tmp_path):
    log = _Log()
    wd = str(tmp_path / "w2")
    assert FU.run_ice(str(pkg), [{"mid": np.int64(1)}], workdir=wd, log=log) == {}        # numpy-тип в items
    assert "TypeError" in log.calls[-1][0]
    assert FU.run_ice(str(pkg), ITEMS, workdir=wd, python="/nonexistent/python", log=log) == {}
    assert FU.run_ice(str(pkg), ITEMS, workdir=wd, site=None, log=log) == {}
    assert FU.run_ice(str(tmp_path / "nopkg"), ITEMS, workdir=wd, budget_s=30, log=log) == {}
    (tmp_path / "file").write_text("x")
    assert FU.run_ice(str(pkg), ITEMS, workdir=str(tmp_path / "file"), log=log) == {}      # workdir — файл
    assert FU.run_ice(str(pkg), ITEMS, workdir=wd, log=None, python="/nonexistent/python") == {}
    assert FU.run_ice(str(pkg), ITEMS, workdir=wd, log=None, budget_s="x") == {}           # str(float('x'))
    calls = []

    def bad_log(*a):
        calls.append(a)
        raise RuntimeError(f"log broken {len(calls)}")
    pkg.setmode("ok")
    with pytest.raises(RuntimeError, match="log broken 2"):
        FU.run_ice(str(pkg), ITEMS, workdir=wd, log=bad_log)
    assert len(calls) == 2 and "run_ice failed" in calls[1][0] and "log broken 1" in calls[1][0]
    with pytest.raises(KeyboardInterrupt):                                   # BaseException вне Exception не ловится
        FU.run_ice(str(pkg), ITEMS, workdir=wd, log=lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))


def test_run_ice_returns_out_as_is_and_items_bytes(pkg, tmp_path):
    """out — как есть (в том числе all-null); ice_in.json — json.dump по умолчанию (allow_nan): на эталонах побайтно
    равен файлу."""
    out = FU.run_ice(str(pkg), [{"mid": "m1", "cands": ["CCC"]}], workdir=str(tmp_path / "w3"), log=None)
    assert out == {"m1": {"CCC": 0.25}}
    pkg.setmode("nothing")
    items = [{"mid": "m", "cands": ["C"], "spectra": [{"mz": [nan], "it": [math.inf], "prec": 1.0}]}]
    FU.run_ice(str(pkg), items, workdir=str(tmp_path / "w5"), log=None)
    assert (tmp_path / "w5" / "ice_in.json").read_text() == json.dumps(items) and "NaN" in json.dumps(items)
    for i, p in enumerate(ref_inputs()):
        raw = p.read_bytes()
        FU.run_ice(str(pkg), json.loads(raw), workdir=str(tmp_path / f"r{i}"), log=None)
        assert (tmp_path / f"r{i}" / "ice_in.json").read_bytes() == raw, p


# ------------------------------------------------------------------------------------------------ loads_audit ----
def test_loads_audit(tmp_path):
    p = tmp_path / "icr_loads.jsonl"
    assert FU.loads_audit(str(tmp_path)) == []
    rows = [{"pid": 1, "gen_sha256": "ab", "inten_sha256": "cd", "ggc": "icr"}, {"pid": 2, "cpu": "x"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    assert FU.loads_audit(str(tmp_path)) == rows and FU.loads_audit(tmp_path) == rows
    (tmp_path / "glr_loads.jsonl").write_text(json.dumps({"pid": 9}) + "\n")      # журнал GLACIER — не наш
    assert FU.loads_audit(str(tmp_path)) == rows
    p.write_text(json.dumps(rows[0]) + "\n{torn", encoding="utf-8")
    assert FU.loads_audit(str(tmp_path)) == []
    p.write_text(json.dumps(rows[0]) + "\n[1, 2]\n", encoding="utf-8")
    assert FU.loads_audit(str(tmp_path)) == []
    p.write_bytes(b"\xff\xfe\n")
    assert FU.loads_audit(str(tmp_path)) == []
    p.unlink()
    p.mkdir()
    assert FU.loads_audit(str(tmp_path)) == [] and FU.loads_audit(None) == []
