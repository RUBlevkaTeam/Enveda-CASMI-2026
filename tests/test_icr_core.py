"""Ядро раннера ICEBERG (src/casmi/icr/core.py; docs/icr-spec.md §3.3–3.7, §9.1, §9.2, §9.6; docs/icr-design.md
§2.6, §6).

- accept_smiles: настоящий вендор ms-pred — в подпроцессе (пакет icr под приватным именем _icr_pkg, api.setup_env с
  --site none и заглушкой PL); круг InChI и сбой вендора — в этом процессе с подменённым core._vendor_common.
- post_ice: векторы Q1, Q2, Q4, Q5 (§9.2); cut_size на границах 60/61, 90/91, 140/141.
- IcePredictor с фейковой моделью, которая записывает вызовы, в связке с неизменённым _glr.core.score_all: таблица
  §9.1 на шести эталонных ice_in (размеры батчей по условиям, сумма = n_pred эталонной meta) и КАЖДЫЙ вектор §9.6 в
  канонической записи §9.6.0 (sha256 из спецификации): несколько чанков (200 / 500), синтетика со смешанными аддуктами,
  корзиной NaN-CE и NCE, пустой и короткий выход, внесённые OOM и не-OOM исключение, освобождение упавшего вызова до
  частей (c4, E6).
- Поведение: дедлайн и t_pred (подменённые часы), n = 1 → None, пустой выход не неудача, None не пересчитывается, кэш
  между чанками, P7 (короткий и длинный выход), IcrUnsupported → n_unsupported, аргументы predict_mol, E1 empty_cache,
  bs ≤ 0, BaseException не ловится.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from casmi.icr import core as C  # noqa: E402
from casmi.icr import dglsub  # noqa: E402
from casmi.icr._glr import core as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / "src/casmi/icr"
EINOPS_FIXTURE = ROOT / "tests/fixtures/icr_einops"
SCRATCH = Path(os.environ.get("ICR_REF_DIR", "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                                             "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad"))
CLASSES = {"K1": "c16h", "K2": "c13", "K3": "c14", "K4": "m11", "K5": "m12", "K6": "m14"}
COND = ("[M+H]+", "QTOF")


def ref_path(k, name):
    return SCRATCH / f"{CLASSES[k]}_out" / "ice_work" / name


def ref_in(k):
    p = ref_path(k, "ice_in.json")
    if not p.exists():
        pytest.skip(f"нет эталонного ice_in.json {k}")
    return json.loads(p.read_text())


def ref_meta(k):
    return json.loads(ref_path(k, "ice_out.json.meta.json").read_text())


# ------------------------------------------------------------------------------------------------ accept_smiles ----
ACCEPT_REAL = r'''
import argparse, importlib.util, json, sys
ICR = sys.argv[1]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.api as A
import _icr_pkg.core as C
A.setup_env(argparse.Namespace(pkg='.', site='none', any_rdkit=True, icr_stub_pl=True), lambda *a: None)
cases = json.loads(sys.argv[2])
res = [list(C.accept_smiles(c)) for c in cases]
res.append(list(C.accept_smiles(None)))
res.append(list(C.accept_smiles(5)))
import ms_pred.common as common
print(json.dumps(dict(res=res, valid=list(common.VALID_ELEMENTS))))
'''

ACCEPTED = ["[Na+].[Cl-]", "[K+].[Br-]", "Cl[Fe](Cl)Cl", "[CH-]1C=CC=C1.[CH-]1C=CC=C1.[Fe+2]", "CC(=O)O",
            "C[C@H](N)C(=O)O", "[2H]C([2H])([2H])O", "[13CH4]", "O=[As](O)(O)O", "B(O)(O)O", "C[Si](C)(C)OC",
            "C" * 150]                                                    # лимита атомов нет (§3.5)
REJECTED = {"": "parse", "C1CC": "parse", "C(C": "parse", "*": "elements", "C*": "elements",
            "[Li+]": "elements", "C[Hg]C": "elements", "c1ccccc1.[U]": "elements"}


def test_accept_smiles_real_vendor(tmp_path):
    """§3.5 на настоящем вендоре (подпроцесс): Na / K / Fe и прочие элементы VALID_ELEMENTS приняты, длинные SMILES
    без лимита; пустая строка и неразбираемый SMILES — «разбор»; '*', Li, Hg, U — «элементы»; не-строка —
    «исключение»."""
    cases = ACCEPTED + list(REJECTED)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(EINOPS_FIXTURE))
    r = subprocess.run([sys.executable, "-B", "-c", ACCEPT_REAL, str(ICR), json.dumps(cases)], capture_output=True,
                       text=True, env=env, cwd=tmp_path, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["valid"] == ["C", "N", "P", "O", "S", "Si", "I", "H", "Cl", "F", "Br", "B", "Se", "Fe", "Co", "As",
                            "Na", "K"]
    res = dict(zip(cases + ["<None>", "<5>"], got["res"]))
    for s in ACCEPTED:
        assert res[s] == [True, ""], (s, res[s])
    for s, why in REJECTED.items():
        assert res[s][0] is False and res[s][1].startswith(why), (s, res[s])
    for s in ("<None>", "<5>"):
        assert res[s][0] is False and res[s][1].startswith("exception") and len(res[s][1]) <= C.REASON_CHARS


_PASS = object()


def _fake_common(back=_PASS, boom=None, valid=("C", "N", "O", "H", "Na")):
    calls = []

    def rm_stereo(s):
        calls.append(("rm_stereo", s))
        return s

    def inchi_from_smiles(s):
        calls.append(("inchi", s))
        if boom:
            raise boom
        return "InChI=" + s

    def smiles_from_inchi(i):
        calls.append(("smiles", i))
        return i[len("InChI="):] if back is _PASS else back
    return types.SimpleNamespace(VALID_ELEMENTS=list(valid), rm_stereo=rm_stereo, inchi_from_smiles=inchi_from_smiles,
                                 smiles_from_inchi=smiles_from_inchi, calls=calls)


def test_accept_smiles_inchi_round_trip(monkeypatch):
    """Шаг 3 §3.5: результат круга InChI пустой, None или неразбираемый → отказ «круг InChI»; круг идёт по исходной
    строке (rm_stereo → inchi → smiles); исключение вендора или его импорта → «исключение» (причина ≤ 200)."""
    fake = _fake_common()
    monkeypatch.setattr(C, "_vendor_common", lambda: fake)
    assert C.accept_smiles("C[C@H](N)O") == (True, "")
    assert fake.calls == [("rm_stereo", "C[C@H](N)O"), ("inchi", "C[C@H](N)O"), ("smiles", "InChI=C[C@H](N)O")]
    for back in ("", None, "C1CC"):
        monkeypatch.setattr(C, "_vendor_common", lambda b=back: _fake_common(back=b))
        ok, why = C.accept_smiles("CCO")
        assert not ok and why.startswith("inchi"), (back, why)
    monkeypatch.setattr(C, "_vendor_common", lambda: _fake_common(boom=RuntimeError("x" * 1000)))
    ok, why = C.accept_smiles("CCO")
    assert not ok and why.startswith("exception: RuntimeError") and len(why) == C.REASON_CHARS
    monkeypatch.setattr(C, "_vendor_common", lambda: _fake_common(valid=("C", "O")))
    assert C.accept_smiles("CCN") == (False, "elements: ['N'] outside the ICEBERG element set")

    def no_vendor():
        raise ModuleNotFoundError("No module named 'ms_pred'")
    monkeypatch.setattr(C, "_vendor_common", no_vendor)
    ok, why = C.accept_smiles("CCO")
    assert not ok and why.startswith("exception: ModuleNotFoundError")


def test_core_import_is_torch_free():
    code = ("import sys; from casmi.icr import core; "
            "print(int('torch' in sys.modules), int('rdkit' in sys.modules), int('casmi.icr.dglsub' in sys.modules), "
            "int(any(k.startswith('ms_pred') for k in sys.modules)), core.OOM_MIN_KEYS, core.SPLIT_PARTS, "
            "core.K_POST, core.MAX_NODES, core.THRESHOLD, core.PREC_MZ, core.REASON_CHARS)")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert r.stdout.split() == ["0", "0", "0", "0", "4", "4", "100", "100", "0.0", "0.0", "200"]


# ---------------------------------------------------------------------------------------- post_ice, cut_size ----
def f32(rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 2)


def test_post_ice_vectors():
    """§9.2: Q1 (нули и NaN по интенсивности выброшены, m/z 0 и −1 остались, ключ 100.0 — сумма 0.5 + 0.8), Q2 (top-k
    по сумме, затем по ключу), Q4 (float32 склеивает m/z), Q5 (пустой вход → два пустых float32)."""
    mz, it = C.post_ice(f32([[150, 0], [100.00001, 0.5], [100.00003, 0.8], [0, 1], [75.5, 0.2], [-1, 0.9],
                             [200, np.nan]]), 100)
    assert mz.dtype == it.dtype == np.float32
    assert mz.tolist() == [-1.0, 0.0, 75.5, 100.0]
    assert it.tolist() == [0.6923076510429382, 0.7692307829856873, 0.1538461595773697, 1.0]
    mz, it = C.post_ice(f32([[300, 0.4], [100, 0.2], [200, 0.4], [50, 0.3]]), 2)
    assert (mz.tolist(), it.tolist()) == ([200.0, 300.0], [1.0, 1.0])
    mz, it = C.post_ice(f32([[1024.00005, 1.0], [1024.0, 0.5]]), 100)
    assert (mz.tolist(), it.tolist()) == ([1024.0], [1.0])
    for empty in (np.zeros((0, 2), np.float32), f32([[10.0, 0.0]])):
        mz, it = C.post_ice(empty, 100)
        assert mz.dtype == it.dtype == np.float32 and mz.size == it.size == 0
    mz, it = C.post_ice(f32([[5.0, 1.0]]))                          # k по умолчанию — K_POST
    assert (mz.tolist(), it.tolist()) == ([5.0], [1.0])


def test_post_ice_rules():
    """Сумма (а не максимум) в float64 от float32, без фильтра m/z: NaN-ключи сливаются в один, последний; деление в
    float64; m/z выхода — округлённые ключи; при числе ключей ≤ k — все."""
    mz, it = C.post_ice(f32([[np.nan, 1.0], [10.00004, 1.0], [np.nan, 2.0], [10.00006, 0.5], [-5, 0.25]]), 100)
    assert mz[:-1].tolist() == [-5.0, np.float32(10.0), np.float32(10.0001)] and math.isnan(mz[-1])
    assert it.tolist() == pytest.approx([0.25 / 3, 1 / 3, 0.5 / 3, 1.0])
    rows = [[100.0 + i, float(i + 1)] for i in range(150)]
    mz, it = C.post_ice(f32(rows), 100)
    assert mz.tolist() == [100.0 + i for i in range(50, 150)] and it[-1] == 1.0
    exp = np.float32(np.float64(np.float32(0.3)) / np.float64(np.float32(0.7)))
    assert C.post_ice(f32([[1.0, 0.3], [2.0, 0.7]]))[1][0] == exp


@pytest.mark.parametrize("L,d", [(0, 1), (60, 1), (61, 2), (90, 2), (91, 4), (140, 4), (141, 8), (10_000, 8)])
def test_cut_size_boundaries(L, d):
    assert C.cut_size(96, L) == 96 // d
    assert C.cut_size(8, L) == 8 // d
    assert C.cut_size(5, L) == max(1, 5 // d)


def test_cut_size_small_and_nonpositive_bs():
    assert C.cut_size(3, 200) == 1 and C.cut_size(1, 10) == 1
    assert C.cut_size(0, 10) == 1 and C.cut_size(-7, 200) == 1


# ------------------------------------------------------------------------------- фейковая модель и запись §9.6.0 ----
OOM = "CUDA out of memory. Tried to allocate 2.00 GiB"


class FakeModel:
    """predict_mol, как у JointModel (§3.3): записывает каждый вызов (номер с 1 по всему прогону, включая упавшие и
    части E4) в текущий чанк записи §9.6.0. fail(номер, условие, smis) → исключение или None; short(номер) — вернуть
    n − 1 выходов; extra(номер) — вернуть n + 1; empty — SMILES с пустым спектром; mz_of(smiles) — m/z первого пика
    (по умолчанию 100 + длина)."""

    def __init__(self, fail=None, short=None, extra=None, empty=(), mz_of=lambda s: 100.0 + len(s)):
        self.fail, self.short, self.extra, self.empty, self.mz_of = fail, short, extra, set(empty), mz_of
        self.n_calls = 0
        self.chunk = {"conds": []}
        self.kwargs = []

    def note(self, kw, size):
        """Вызов модели в запись чанка: номер вызова, аргументы, размер (−n — упавший вызов) в своём условии."""
        self.n_calls += 1
        self.kwargs.append(kw)
        cond = [kw["adduct"][0], kw["instrument"][0], kw["collision_eng"][0]]
        conds = self.chunk["conds"]
        if not conds or conds[-1][:3] != cond:
            conds.append(cond + [[]])
        conds[-1][3].append(size)
        return cond

    def predict_mol(self, **kw):
        smis = kw["smi"]
        n = len(smis)
        cond = [kw["adduct"][0], kw["instrument"][0], kw["collision_eng"][0]]
        exc = self.fail(self.n_calls + 1, cond, smis) if self.fail else None
        self.note(kw, -n if exc is not None else n)
        if exc is not None:
            raise exc
        spec = [torch.zeros((0, 2)) if s in self.empty else
                torch.tensor([[self.mz_of(s), 1.0], [150.0, 0.5], [50.0, 0.0]]) for s in smis]
        if self.short and self.short(self.n_calls):
            spec = spec[:-1]
        if self.extra and self.extra(self.n_calls):
            spec = spec + [torch.tensor([[1.0, 1.0]])]
        return {"spec": spec, "frag": [None] * len(spec)}


def accept_all(smi):
    return True, ""


def reject(*bad):
    def check(smi):
        return (False, "elements") if smi in bad else (True, "")
    return check


def run_score_all(mols, bs, chunk_jobs, check=accept_all, deadline=math.inf, dev="cpu", model=None, **model_kw):
    """_glr.core.score_all + IcePredictor + FakeModel (или готовая model) → (запись §9.6.0, sha256, предсказатель,
    модель, meta, out)."""
    model = model if model is not None else FakeModel(**model_kw)
    pred = C.IcePredictor(model, dev, bs, lambda *a: None)
    chunks = []
    meta = dict(n_mols_scored=0, n_scored=0, errors=[])
    predict = pred.predict

    def recording_predict(jobs, dl):
        ch = {"mols": None, "jobs": len(jobs), "new": sum(j not in pred.cache for j in jobs), "conds": []}
        chunks.append(ch)
        model.chunk = ch
        return predict(jobs, dl)
    pred.predict = recording_predict
    seen = {"prev": 0, "i": 0}

    def save():                                         # flush завершённого чанка: число оценённых молекул чанка
        chunks[seen["i"]]["mols"] = meta["n_mols_scored"] - seen["prev"]
        seen["prev"], seen["i"] = meta["n_mols_scored"], seen["i"] + 1
    plans = G.build_plans(mols, meta["errors"])
    out = {str(m.get("mid")): dict.fromkeys(m.get("cands") or []) for m in mols}
    finished, n_bad = G.score_all(mols, plans, pred, out, meta, chunk_jobs=chunk_jobs, deadline=deadline, save=save,
                                  check=check)
    rec = {"bs": bs, "chunk_jobs": chunk_jobs, "chunks": chunks, "n_pred": pred.n_pred,
           "n_pred_fail": pred.n_pred_fail, "bs_end": pred.bs}
    text = json.dumps(rec, separators=(",", ":"))
    meta.update(finished=finished, n_bad=n_bad)
    return rec, hashlib.sha256(text.encode("utf-8")).hexdigest(), pred, model, meta, out


def calls(rec, ce, chunk=0, adduct="[M+H]+", instr="QTOF"):
    for a, i, c, sizes in rec["chunks"][chunk]["conds"]:
        if (a, i, c) == (adduct, instr, ce):
            return sizes
    return None


def x(n, k):
    return [n] * k


# ---------------------------------------------------------------------------------------------- §9.1, §9.6 (a) ----
TABLE_91 = {   # класс: (ce 20, ce 40, ce 60) — размеры вызовов модели
    "K1": ([96, 96, 30], x(96, 7) + [48, 28], x(96, 5) + [48, 9]),
    "K2": ([96, 96, 30], x(96, 7) + [48, 27], x(96, 5) + [48, 8]),
    "K3": ([96, 96, 33], x(96, 7) + [48, 33], x(96, 5) + [48, 13]),
    "K4": ([96, 96, 30], x(96, 7) + [48, 33], x(96, 5) + [48, 15]),
    "K5": ([96, 96, 44], x(96, 8) + [8], x(96, 5) + [48, 29]),
    "K6": ([96, 96, 44], x(96, 8) + [10], x(96, 5) + [48, 31]),
}
SHA_91 = {"K1": "a5c6a2daac15cd54bcb1dc1aa1d39e5dc26981b7f00d36b73f6681cc0271f94f",
          "K2": "f748b6435c5e5d3a02509a219cfe8e446b32364e85d6c0cf74818e0474edf621",
          "K3": "7c0873eb99a876b396dfce756238c595c852843a2244d0369672c353b3ccc8ef",
          "K4": "beb3b8b0f5f2b9bd6e7de453f8a331d04c0894ebc080b5056c9318eb8755222a",
          "K5": "fbeda2732ebbb24790579ac1fb4f5eabb8a92ab2a19b07e36758f92b7a8352c8",
          "K6": "dd7afb209bfb9ad673862b6292829d7927aa243241daa47e1ece9c0459077489"}
N_PRED = {"K1": 1507, "K2": 1505, "K3": 1519, "K4": 1518, "K5": 1569, "K6": 1573}


@pytest.mark.parametrize("k", list(CLASSES))
def test_batch_table_91(k):
    """§9.1: --bs 96, один чанк; размеры батчей по условиям ('[M+H]+', 'QTOF', ce) равны таблице, их сумма — n_pred
    эталонной meta; каноническая запись совпадает с sha256 спецификации."""
    rec, sha, pred, model, meta, _ = run_score_all(ref_in(k), 96, 3000)
    assert [c[:3] for c in rec["chunks"][0]["conds"]] == [list(COND) + [ce] for ce in (20.0, 40.0, 60.0)]
    assert tuple(calls(rec, ce) for ce in (20.0, 40.0, 60.0)) == TABLE_91[k]
    assert pred.n_pred == sum(map(sum, TABLE_91[k])) == N_PRED[k] == ref_meta(k)["n_pred"]
    assert (pred.n_pred_fail, pred.n_unsupported, pred.bs) == (0, 0, 96)
    assert rec["chunks"][0]["mols"] == 11 and rec["chunks"][0]["jobs"] == rec["chunks"][0]["new"] == N_PRED[k]
    assert (meta["n_mols_scored"], meta["n_scored"]) == (ref_meta(k)["n_mols_scored"], ref_meta(k)["n_scored"])
    assert sha == SHA_91[k]
    if k == "K1":
        assert json.dumps(rec, separators=(",", ":")) == (
            '{"bs":96,"chunk_jobs":3000,"chunks":[{"mols":11,"jobs":1507,"new":1507,"conds":[["[M+H]+","QTOF",20.0,'
            '[96,96,30]],["[M+H]+","QTOF",40.0,[96,96,96,96,96,96,96,48,28]],["[M+H]+","QTOF",60.0,'
            '[96,96,96,96,96,48,9]]]}],"n_pred":1507,"n_pred_fail":0,"bs_end":96}')


def test_batch_window_example_k1():
    """Пример §9.1: K1, ce 20, позиция 192 — окно [192, 288) обрезано до 222, длина последней строки 66 > 60 → 48,
    взято 30. Окно P6 — по ПОСЛЕДНЕМУ SMILES окна (порядок P4: длина, строка)."""
    mols = ref_in("K1")
    plans = G.build_plans(mols, [])
    jobs = set()
    for m in mols:
        jobs |= G.molecule_jobs(plans[str(m["mid"])], list(dict.fromkeys(m["cands"])))
    smis = sorted({j[0] for j in jobs if j[3] == 20.0}, key=lambda s: (len(s), s))
    assert len(smis) == 222 and len(smis[221]) == 66 and C.cut_size(96, len(smis[221])) == 48
    assert len(smis[95]) <= 60 and len(smis[191]) <= 60


MULTI = {   # §9.6.1: (класс, chunk_jobs) → (sha256, число вызовов, [(mols, jobs, ce20, ce40, ce60)])
    ("K1", 200): ("f2d2fa478312c15749f18b33290956d22eb5ff7b56426de5fb3d0210b3e2ad8a", 24, [
        (2, 260, [48, 24], [96, 34], [58]), (2, 294, None, [96, 51], [96, 51]), (1, 225, [75], [75], [75]),
        (2, 260, [75], [96, 34], [48, 7]), (2, 238, None, [96, 23], [96, 23]), (2, 230, None, [96, 51], [83])]),
    ("K1", 500): ("38b0f4034aef9a4f3b34f9d8444be29ea388f66b85b8a3f89cc6c9b96f695ac1", 23, [
        (4, 554, [48, 24], [96, 96, 48, 37], [96, 96, 13]), (4, 595, [96, 54], [96, 96, 48, 20], [96, 48, 41]),
        (3, 358, None, [96, 96, 19], [96, 51])]),
    ("K5", 200): ("e4f55fd1c337f155b51e39fc8142c7edb19b8fb519e14d73c934c89a63a8dd81", 23, [
        (2, 264, [74], [96, 36], [58]), (2, 298, None, [96, 53], [96, 53]), (1, 249, [83], [83], [83]),
        (2, 268, [79], [96, 38], [48, 7]), (2, 246, None, [96, 27], [96, 27]), (2, 244, None, [96, 59], [89])]),
    ("K5", 500): ("51bb149f29f6d6806d9871ca05a84b2dc99b3d53d5d87d2a2c8d3d09c9ab101e", 20, [
        (4, 562, [74], [96, 96, 89], [96, 96, 15]), (3, 517, [96, 66], [96, 96, 25], [96, 42]),
        (4, 490, None, [96, 96, 86], [96, 96, 20])]),
}


@pytest.mark.parametrize("key", list(MULTI))
def test_multi_chunk_vectors_961(key):
    """§9.6.1: несколько чанков на эталонах K1 / K5 (--chunk-jobs 200 / 500): порог |J| ≥ chunk_jobs после добавления
    молекулы, jobs = new (задания молекул не пересекаются), батчи каждого чанка — по своему составу."""
    k, chunk_jobs = key
    sha, n_calls, rows = MULTI[key]
    rec, got_sha, pred, model, meta, _ = run_score_all(ref_in(k), 96, chunk_jobs)
    assert model.n_calls == n_calls and pred.n_pred == N_PRED[k] and pred.n_pred_fail == 0 and pred.bs == 96
    assert len(rec["chunks"]) == len(rows)
    for i, (mols, jobs, c20, c40, c60) in enumerate(rows):
        ch = rec["chunks"][i]
        assert (ch["mols"], ch["jobs"], ch["new"]) == (mols, jobs, jobs), i
        assert (calls(rec, 20.0, i), calls(rec, 40.0, i), calls(rec, 60.0, i)) == (c20, c40, c60), i
    assert got_sha == sha


# ------------------------------------------------------------------------------------------- §9.6 (b) синтетика ----
A61, A95, A150 = "C" * 61, "C" * 95, "C" * 150


def sp(**kw):
    d = dict(mz=[100.0, 150.0, 199.5], it=[1.0, 0.5, 0.25], prec=250.0, adduct="[M+H]+", mode="positive",
             instrument="timsTOF", ce_ev=[20.0], ce_orig="20", ce_units="eV")
    d.update(kw)
    return d


def syn():
    """Вход SYN §9.6.2 (ключи молекулы — mid, spectra, cands, как у build_ice_input)."""
    return [
        dict(mid="sA", spectra=[sp(), sp(adduct="[M+Na]+", ce_ev=[40.0], ce_orig="40")],
             cands=["CCO", "CC(=O)O", "c1ccccc1O", A61, "CCO", "OCC(O)CO"]),
        dict(mid="sB", spectra=[sp(ce_ev=[], ce_orig="")], cands=["CCO", "CCN", "[Li+]", A95, "NCC(=O)O"]),
        dict(mid="sC", spectra=[sp(ce_ev=None, ce_orig="NCE 25,40", ce_units="NCE"),
                                sp(adduct="[M+Na]+", ce_ev=None, ce_orig="35 %", ce_units="NCE")],
             cands=["CCN", "CCCC", A150, "OC1CCCCC1"]),
        dict(mid="sD", spectra=[sp(adduct="[M-H]-", mode="negative"),
                                sp(instrument="Q Exactive Plus", ce_ev=[60.0], ce_orig="60"),
                                sp(ce_ev=[60.0], ce_orig="60")], cands=["CCO", "CCCCO", A61]),
        dict(mid="sE", spectra=[sp(adduct="[M+K]+")], cands=["CCO"]),
        dict(mid="sF", spectra=[sp()], cands=["[Li+]"]),
    ]


B1 = ('{"bs":8,"chunk_jobs":3000,"chunks":[{"mols":4,"jobs":34,"new":34,"conds":[["[M+H]+","Orbitrap",60.0,[3]],'
      '["[M+H]+","QTOF",20.0,[2,2,2,2]],["[M+H]+","QTOF",30.0,[1,1,1,1]],["[M+H]+","QTOF",40.0,[2,2]],'
      '["[M+H]+","QTOF",60.0,[2,2,2]],["[M+Na]+","QTOF",35.0,[1,1,1,1]],["[M+Na]+","QTOF",40.0,[4,1]]]}],'
      '"n_pred":34,"n_pred_fail":0,"bs_end":8}')
SHA_B2 = "149e41fb662899d12a42f76323f4bd4be3ebe1e4ae89df51e823264665b611b7"


def test_syn_input_is_the_spec_one():
    text = json.dumps(syn())
    assert len(text) == 2643
    sha = hashlib.sha256(text.encode()).hexdigest()
    assert sha == "6aec0a7d010016ee0bfb7ea2a41a581764027a3ab91d72b7d5a976b83aae36c6"


def test_syn_b1_single_chunk():
    """(b1): порядок условий ('[M+H]+' < '[M+Na]+', 'Orbitrap' < 'QTOF', ce по возрастанию); окно P6 по последнему
    SMILES (QTOF 30: окно с A150 → делитель 8 → вызовы по 1); корзина NaN — три задания; NCE 25,40 → 30; NCE 35 % →
    35; дедупликация CCO в sA; [Li+] отклонён, sE (не покрыт) и sF (все отклонены) пропущены."""
    rec, sha, pred, model, meta, out = run_score_all(syn(), 8, 3000, check=reject("[Li+]"))
    assert json.dumps(rec, separators=(",", ":")) == B1
    assert sha == "b74d05c13676d6678d22d04ac3138bccc2109251a2aa219408bce73986ab43ad" and model.n_calls == 20
    assert meta["n_bad"] == 1 and meta["n_mols_scored"] == 4
    assert out["sE"] == {"CCO": None} and out["sF"] == {"[Li+]": None} and out["sB"]["[Li+]"] is None
    assert all(isinstance(v, float) for v in out["sA"].values())


def test_syn_b2_cache_across_chunks():
    """(b2) --chunk-jobs 12: два чанка; (CCO, [M+H]+, QTOF, 60.0) посчитано в чанке 0 (корзина NaN у sB) и в чанке 1 не
    повторяется: |J| = 14, к расчёту 13, QTOF 60 чанка 1 — только CCCCO и A61."""
    rec, sha, pred, model, meta, _ = run_score_all(syn(), 8, 12, check=reject("[Li+]"))
    assert sha == SHA_B2 and model.n_calls == 20 and pred.n_pred == 34
    assert [(c["mols"], c["jobs"], c["new"]) for c in rec["chunks"]] == [(2, 21, 21), (2, 14, 13)]
    assert calls(rec, 20.0, 0) == [2, 2, 2, 2] and calls(rec, 40.0, 0) == [2, 2] and calls(rec, 60.0, 0) == [2, 2]
    assert calls(rec, 40.0, 0, adduct="[M+Na]+") == [4, 1]
    assert calls(rec, 60.0, 1, instr="Orbitrap") == [3] and calls(rec, 30.0, 1) == [1, 1, 1, 1]
    assert calls(rec, 60.0, 1) == [2] and calls(rec, 35.0, 1, adduct="[M+Na]+") == [1, 1, 1, 1]
    qtof60 = [kw["smi"] for kw in model.kwargs if kw["collision_eng"][0] == 60.0 and kw["instrument"][0] == "QTOF"]
    assert qtof60[-1] == ["CCCCO", A61]


def test_syn_b3_empty_spectrum_is_cached_none():
    """(b3) пустой спектр CCO при любом условии: запись None (не неудача), CCO в чанке 1 не пересчитывается — запись
    побайтно равна (b2)."""
    rec, sha, pred, model, meta, out = run_score_all(syn(), 8, 12, check=reject("[Li+]"), empty={"CCO"})
    assert sha == SHA_B2 and pred.n_pred_fail == 0 and pred.n_pred == 34
    assert all(v is None for j, v in pred.cache.items() if j[0] == "CCO")
    assert all(v is not None for j, v in pred.cache.items() if j[0] != "CCO")
    assert out["sA"]["CCO"] is None and out["sD"]["CCO"] is None and isinstance(out["sD"]["CCCCO"], float)


def test_syn_b4_short_output():
    """(b4) вызов № 7 (первый QTOF 60 чанка 0: CCN, CCO) возвращает n − 1 выходов: по P7 задание CCO не записано и не
    посчитано; в чанке 1 new = 14, QTOF 60 — один вызов из 3 (CCO, CCCCO, A61); итог n_pred 34."""
    rec, sha, pred, model, meta, _ = run_score_all(syn(), 8, 12, check=reject("[Li+]"), short=lambda i: i == 7)
    assert model.kwargs[6]["smi"] == ["CCN", "CCO"] and model.kwargs[6]["collision_eng"][0] == 60.0
    assert [(c["mols"], c["jobs"], c["new"]) for c in rec["chunks"]] == [(2, 21, 21), (2, 14, 14)]
    assert calls(rec, 60.0, 1) == [3] and pred.n_pred == 34 and pred.n_pred_fail == 0
    assert sha == "1b0f56ebbe7ee427e3a21496c32fff2aaba9fcd399b39020d918e097dc505131"


# --------------------------------------------------------------------------------------- §9.6 (c) исключения ----
X192 = "O=C(NCc1ccc(Cl)cc1)C1CCCc2[nH]ncc21"


def test_c1_single_oom():
    """(c1) OOM на вызове № 6 (третий батч ce 40, n = 96): E2 — bs = min(96, max(4, 48)) = 48 до конца прогона; E4 —
    части по 24; окно после OOM считается от 48."""
    rec, sha, pred, model, meta, _ = run_score_all(
        ref_in("K1"), 96, 3000, fail=lambda i, c, s: RuntimeError(OOM) if i == 6 else None)
    assert calls(rec, 20.0) == [96, 96, 30]
    assert calls(rec, 40.0) == [96, 96, -96] + x(24, 4) + x(48, 9) + [24, 4]
    assert calls(rec, 60.0) == x(48, 11) + [9]
    assert (pred.n_pred, pred.n_pred_fail, pred.bs, model.n_calls) == (1507, 0, 48, 33)
    assert sha == "c9bcedfa930d0102677777a92538c5bcb606e34a3e7711f1203a5e591c618b47"


def test_c2_repeated_oom():
    """(c2) OOM на каждом вызове ce 40 с n > 30: 96 падает → bs 48, части 24; следующий 48 падает → bs 24, части 12."""
    rec, sha, pred, model, meta, _ = run_score_all(
        ref_in("K1"), 96, 3000, fail=lambda i, c, s: RuntimeError(OOM) if c[2] == 40.0 and len(s) > 30 else None)
    assert calls(rec, 40.0) == [-96] + x(24, 4) + [-48] + x(12, 4) + x(24, 24) + [12, 12, 4]
    assert calls(rec, 60.0) == x(24, 22) + [9]
    assert (pred.n_pred, pred.n_pred_fail, pred.bs, model.n_calls) == (1507, 0, 24, 63)
    assert sha == "680bd076b41d9efd4a18b5ac371e781507a57603a9a7433e59ea989be8d26010"


def test_c3_non_oom_exception_single_smiles():
    """(c3) ValueError на любом вызове ce 40 с SMILES № 192 условия: bs не меняется, дробление 96 → 24 → 6 → 1,
    одиночка → None (n_pred_fail 1), статус прогона не страдает."""
    rec, sha, pred, model, meta, out = run_score_all(
        ref_in("K1"), 96, 3000, fail=lambda i, c, s: ValueError("bad") if c[2] == 40.0 and X192 in s else None)
    assert calls(rec, 40.0) == [96, 96, -96, -24, -6, -1] + x(1, 5) + x(6, 3) + x(24, 3) + x(96, 4) + [48, 28]
    assert (pred.n_pred, pred.n_pred_fail, pred.bs, model.n_calls) == (1507, 1, 96, 33)
    assert pred.cache[(X192,) + COND + (40.0,)] is None and meta["finished"]
    assert sha == "7ca6069f0bad9a14ccf271e809e09962cf3a726869b6ae647b4a58ecae25aba0"


class Mark:
    """Метка в кадре упавшего вызова модели: на неё можно взять слабую ссылку."""


class MarkerModel(FakeModel):
    """(c4) §9.6.3: вызов с n > 1 создаёт в своём кадре метку (снаружи — только слабая ссылка) и бросает RuntimeError
    с 'out of memory'; n = 1 — непустой спектр. На старте каждого вызова пишет число ещё живых меток прошлых упавших
    вызовов и пуст ли sys.exc_info(); у каждого своего исключения — нет ли __context__. Исключение не держится
    локальной переменной кадра, который сам попадёт в traceback (иначе цикл ссылок, и освободит его только gc)."""

    def __init__(self):
        super().__init__()
        self.marks, self.alive, self.exc_clean, self.no_context = [], [], [], []

    def predict_mol(self, **kw):
        self.alive.append(sum(r() is not None for r in self.marks))
        self.exc_clean.append(sys.exc_info() == (None, None, None))
        n = len(kw["smi"])
        if n == 1:
            return super().predict_mol(**kw)
        self.note(kw, -n)
        mark = Mark()
        self.marks.append(weakref.ref(mark))
        try:
            raise RuntimeError(f"CUDA out of memory: batch of {n} SMILES")
        except RuntimeError as err:
            self.no_context.append(err.__context__ is None)
            raise


C4 = ('{"bs":8,"chunk_jobs":3000,"chunks":[{"mols":1,"jobs":8,"new":8,"conds":[["[M+H]+","QTOF",20.0,'
      '[-8,-2,1,1,-2,1,1,-2,1,1,-2,1,1]]]}],"n_pred":8,"n_pred_fail":0,"bs_end":4}')


def test_c4_failed_call_released_before_parts():
    """(c4) E6 (F-ice-19): одна молекула, спектр по умолчанию ([M+H]+ QTOF 20), кандидаты C … CCCCCCCC, --bs 8. Вызов 8
    падает с OOM → bs = min(8, max(4, 4)) = 4, части по 2 падают (n ≤ 4: bs не меняется) → одиночки. Состав вызовов и
    sha256 — из спецификации. На старте КАЖДОГО вызова модели метки всех прежних упавших вызовов мертвы без gc
    (кадры упавшего вызова освобождены до частей), sys.exc_info() пуст, исключения частей без __context__. Если
    считать части внутри обработчика, на вызовах частей живы одна (глубина 1) или две (глубина 2) метки."""
    mols = [dict(mid="m", spectra=[sp()], cands=["C" * k for k in range(1, 9)])]
    model = MarkerModel()
    gc_was_on = gc.isenabled()
    gc.disable()                                        # только счётчик ссылок: сборщик циклов меткам не поможет
    try:
        rec, sha, pred, model, meta, _ = run_score_all(mols, 8, 3000, model=model)
    finally:
        if gc_was_on:
            gc.enable()
    assert json.dumps(rec, separators=(",", ":")) == C4
    assert sha == "55b2233a2bf0f305065492db3673a12a55cb49f98ebf6ec8368974bd4b0a1def"
    assert (pred.n_pred, pred.n_pred_fail, pred.bs, model.n_calls) == (8, 0, 4, 13)
    assert model.alive == [0] * 13 and model.exc_clean == [True] * 13
    assert len(model.marks) == 5 and all(r() is None for r in model.marks) and model.no_context == [True] * 5
    assert all(v is not None for v in pred.cache.values()) and len(pred.cache) == 8 and meta["finished"]


# ------------------------------------------------------------------------------------------- поведение P / E ----
def jobs_of(smis, ce=40.0, adduct="[M+H]+", instr="QTOF"):
    return {(s, adduct, instr, ce) for s in smis}


def make(bs=96, dev="cpu", **kw):
    model = FakeModel(**kw)
    logs = []
    return C.IcePredictor(model, dev, bs, logs.append), model, logs


def test_predict_mol_arguments():
    """§3.3: smi — всегда список (и при n = 1), collision_eng — n значений float(ce), precursor_mz — n значений 0.0,
    adduct / instrument — списки одинаковых значений условия, threshold 0.0, max_nodes 100, binned_out False, device —
    строка устройства; модель зовётся под torch.no_grad()."""
    grad = []

    class M(FakeModel):
        def predict_mol(self, **kw):
            grad.append(torch.is_grad_enabled())
            return super().predict_mol(**kw)
    pred = C.IcePredictor(M(), "cpu", 96, lambda *a: None)
    assert pred.predict({("CCO", "[M+Na]+", "Orbitrap", 35)} | jobs_of(["CC", "CCC"], ce=20.0), math.inf)
    kw1, kw2 = pred.model.kwargs
    assert kw1 == dict(smi=["CC", "CCC"], collision_eng=[20.0, 20.0], precursor_mz=[0.0, 0.0],
                       adduct=["[M+H]+", "[M+H]+"], threshold=0.0, device="cpu", max_nodes=100,
                       instrument=["QTOF", "QTOF"], binned_out=False)
    assert kw2["smi"] == ["CCO"] and type(kw2["collision_eng"][0]) is float and kw2["collision_eng"] == [35.0]
    assert kw2["adduct"] == ["[M+Na]+"] and kw2["instrument"] == ["Orbitrap"] and grad == [False, False]
    v = pred.cache[("CCO", "[M+Na]+", "Orbitrap", 35)]
    assert v[0].dtype == v[1].dtype == np.float64 and v[0].tolist() == [103.0, 150.0] and v[1].tolist() == [1.0, 0.5]


def test_sorting_p1_p3_p4():
    """P1 — только задания вне кэша; P3 — условия по возрастанию кортежей; P4 — SMILES по (длина, строка), от RDKit
    не зависит."""
    pred, model, _ = make(bs=2)
    jobs = jobs_of(["CCCC", "N", "CC", "O", "CCO", "C"], ce=60.0) | jobs_of(["Z"], ce=20.0) | \
        jobs_of(["Y"], ce=20.0, adduct="[M+Na]+") | jobs_of(["W"], ce=20.0, instr="Orbitrap")
    assert pred.predict(jobs, math.inf)
    assert [(kw["adduct"][0], kw["instrument"][0], kw["collision_eng"][0], kw["smi"]) for kw in model.kwargs] == [
        ("[M+H]+", "Orbitrap", 20.0, ["W"]), ("[M+H]+", "QTOF", 20.0, ["Z"]),
        ("[M+H]+", "QTOF", 60.0, ["C", "N"]), ("[M+H]+", "QTOF", 60.0, ["O", "CC"]),
        ("[M+H]+", "QTOF", 60.0, ["CCO", "CCCC"]), ("[M+Na]+", "QTOF", 20.0, ["Y"])]
    n = model.n_calls
    assert pred.predict(jobs | jobs_of(["CN"], ce=60.0), math.inf) and model.n_calls == n + 1
    assert model.kwargs[-1]["smi"] == ["CN"] and pred.n_pred == 10


def test_p6_window_uses_last_smiles_of_window():
    """P6: окно из bs элементов от текущей позиции, L — длина последнего SMILES окна; батч — первые cut_size(bs, L)."""
    smis = [f"{'C' * 50}{i:02d}" for i in range(6)] + ["C" * 95]     # 6 строк длины 52, затем 95
    pred, model, _ = make(bs=4)
    assert pred.predict(jobs_of(smis), math.inf)
    assert [len(kw["smi"]) for kw in model.kwargs] == [4, 1, 1, 1]   # окно 0–3: L 52 → 4; окна до конца: L 95 → 4 // 4
    pred, model, _ = make(bs=8)
    assert pred.predict(jobs_of(smis), math.inf)
    assert [len(kw["smi"]) for kw in model.kwargs] == [2, 2, 2, 1]   # окно до конца условия: L 95 → 8 // 4


def test_p2_empty_set_true_without_deadline_check():
    pred, model, _ = make()
    assert pred.predict(set(), -math.inf) is True and model.n_calls == 0
    pred.cache[("C", "[M+H]+", "QTOF", 40.0)] = None
    assert pred.predict(jobs_of(["C"]), -math.inf) is True and model.n_calls == 0
    assert 0.0 <= pred.t_pred < 0.1


class Clock:
    """Подменённые часы core.time: модель продвигает их на 1 с за вызов."""

    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t


def test_deadline_and_t_pred(monkeypatch):
    """P5: дедлайн проверяется перед каждым батчем верхнего уровня, при истечении — False, t_pred растёт на время с
    начала отсчёта, сделанное остаётся в кэше; P3: при True — тоже прибавка; отсчёт стартует после распределения по
    условиям."""
    clock = Clock()
    monkeypatch.setattr(C, "time", clock)

    class Slow(FakeModel):
        def predict_mol(self, **kw):
            clock.t += 1.0
            return super().predict_mol(**kw)
    pred = C.IcePredictor(Slow(), "cpu", 1, lambda *a: None)
    assert pred.predict(jobs_of(["A", "B", "C", "D", "E"]), 1002.5) is False
    assert pred.model.n_calls == 3 and pred.t_pred == 3.0 and pred.n_pred == 3
    assert sorted(j[0] for j in pred.cache) == ["A", "B", "C"]
    assert pred.predict(jobs_of(["A", "B", "C", "D", "E"]), math.inf) is True       # только D и E
    assert pred.model.n_calls == 5 and pred.t_pred == 5.0 and pred.n_pred == 5
    clock.t = 5000.0
    assert pred.predict(jobs_of(["F"]), 4999.0) is False and pred.model.n_calls == 5 and pred.t_pred == 5.0


def test_exception_out_of_predict_does_not_add_t_pred(monkeypatch):
    """BaseException вне Exception в модели не ловится E-правилами и выходит из predict; t_pred не растёт."""
    clock = Clock()
    monkeypatch.setattr(C, "time", clock)

    class Bad(FakeModel):
        def predict_mol(self, **kw):
            clock.t += 7.0
            raise KeyboardInterrupt
    pred = C.IcePredictor(Bad(), "cpu", 96, lambda *a: None)
    with pytest.raises(KeyboardInterrupt):
        pred.predict(jobs_of(["CC", "CCC"]), math.inf)
    assert pred.t_pred == 0.0 and pred.n_pred == 0 and pred.cache == {}


def test_e3_single_failure_is_none_and_not_retried():
    """E3: одиночка с исключением → None, n_pred +1, n_pred_fail +1; None в кэше — «есть», не пересчитывается."""
    pred, model, logs = make(fail=lambda i, c, s: ValueError("no") if "CCO" in s else None)
    assert pred.predict(jobs_of(["CCO"]), math.inf)
    assert pred.cache == {("CCO", "[M+H]+", "QTOF", 40.0): None}
    assert (pred.n_pred, pred.n_pred_fail, model.n_calls) == (1, 1, 1) and "ValueError" in logs[0]
    assert pred.predict(jobs_of(["CCO", "CC"]), math.inf) and model.n_calls == 2 and model.kwargs[-1]["smi"] == ["CC"]


def test_e4_split_quarters_and_none_positions():
    """E4: батч из 10 делится на части по ⌊10/4⌋ = 2 (последняя короче не бывает: 5 частей), рекурсивно; результат —
    склейка по порядку; не-OOM исключение bs не меняет."""
    bad = "CCCN"
    pred, model, _ = make(fail=lambda i, c, s: ValueError("x") if bad in s else None)
    smis = ["C" * k + "N" for k in range(1, 11)]
    assert pred.predict(jobs_of(smis), math.inf)
    assert [len(kw["smi"]) for kw in model.kwargs] == [10, 2, 2, 1, 1, 2, 2, 2]
    assert pred.n_pred == 10 and pred.n_pred_fail == 1 and pred.bs == 96
    assert [pred.cache[(s, "[M+H]+", "QTOF", 40.0)] is None for s in smis] == [s == bad for s in smis]


def test_e2_oom_only_above_min_keys():
    """E2: подстрока 'out of memory' (в нижнем регистре) и n > 4 → bs = min(bs, max(4, ⌊n/2⌋)); n ≤ 4 — bs не
    меняется; bs не растёт."""
    pred, _, logs = make(bs=96, fail=lambda i, c, s: RuntimeError("CUDA Out Of Memory") if i == 1 else None)
    assert pred.predict(jobs_of([f"C{i}" for i in range(10)]), math.inf) and pred.bs == 5
    assert any("bs 5" in s for s in logs)
    pred, _, _ = make(bs=96, fail=lambda i, c, s: RuntimeError(OOM) if i == 1 else None)
    assert pred.predict(jobs_of([f"C{i}" for i in range(4)]), math.inf) and pred.bs == 96
    pred, _, _ = make(bs=5, fail=lambda i, c, s: RuntimeError(OOM) if i in (1, 2) else None)
    assert pred.predict(jobs_of([f"C{i}" for i in range(5)]), math.inf) and pred.bs == 4   # min(5, max(4, 2)); n 1 ≤ 4


def test_e1_empty_cache_unless_device_is_cpu(monkeypatch):
    """E1: torch.cuda.empty_cache() — если строка устройства не равна 'cpu' (и 'cpu:0' — не равна)."""
    n = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: n.append(1))
    for dev, want in (("cpu", 0), ("cpu:0", 1), ("cuda", 1)):
        n.clear()
        pred, _, _ = make(dev=dev, fail=lambda i, c, s: ValueError("x") if i == 1 else None)
        assert pred.predict(jobs_of(["C"]), math.inf)
        assert len(n) == want, dev
        assert pred.model.kwargs[0]["device"] == dev


def test_postprocessing_exception_follows_e_rules():
    """Исключение в постобработке (не в вызове модели) — те же правила E1–E6."""
    class BadSpec(FakeModel):
        def predict_mol(self, **kw):
            r = super().predict_mol(**kw)
            if "X" in kw["smi"]:
                r["spec"][kw["smi"].index("X")] = torch.zeros(3)          # одна ось: post_ice падает на [:, 1]
            return r
    pred = C.IcePredictor(BadSpec(), "cpu", 96, lambda *a: None)
    assert pred.predict(jobs_of(["A", "X", "B"]), math.inf)
    assert [len(kw["smi"]) for kw in pred.model.kwargs] == [3, 1, 1, 1]
    assert pred.cache[("X", "[M+H]+", "QTOF", 40.0)] is None and pred.n_pred_fail == 1 and pred.n_pred == 3


def test_empty_output_not_failure():
    """P8: пустой спектр (или только нулевые интенсивности) → None в кэше, n_pred растёт, неудачей не считается."""
    pred, _, _ = make(empty={"CC"})
    assert pred.predict(jobs_of(["CC", "CCC"]), math.inf)
    assert pred.cache[("CC", "[M+H]+", "QTOF", 40.0)] is None and pred.cache[("CCC", "[M+H]+", "QTOF", 40.0)]
    assert (pred.n_pred, pred.n_pred_fail) == (2, 0)


def test_p7_short_and_long_outputs():
    """P7: пары по позиции до более короткой последовательности. Короткий выход — хвост не записан и не посчитан
    (пойдёт к расчёту снова); лишние выходы игнорируются; короткий выход части E4 сдвигает сопоставление следующих
    частей."""
    pred, model, _ = make(short=lambda i: i == 1)
    assert pred.predict(jobs_of(["A", "B", "C"]), math.inf)
    assert sorted(j[0] for j in pred.cache) == ["A", "B"] and pred.n_pred == 2
    assert pred.predict(jobs_of(["A", "B", "C"]), math.inf) and model.kwargs[-1]["smi"] == ["C"] and pred.n_pred == 3
    pred, _, _ = make(extra=lambda i: True)
    assert pred.predict(jobs_of(["A", "B"]), math.inf) and pred.n_pred == 2 and len(pred.cache) == 2
    # E4: вызов 1 (все 8) падает → части по 2; часть 2 (вызов 3: C, D) отдаёт 1 выход → дальше всё сдвинуто на 1
    pred, model, _ = make(fail=lambda i, c, s: ValueError("x") if i == 1 else None, short=lambda i: i == 3,
                          mz_of=lambda s: float(ord(s[0])))
    smis = list("ABCDEFGH")
    assert pred.predict(jobs_of(smis), math.inf)
    assert [kw["smi"] for kw in model.kwargs][1:] == [["A", "B"], ["C", "D"], ["E", "F"], ["G", "H"]]
    assert pred.n_pred == 7 and ("H", "[M+H]+", "QTOF", 40.0) not in pred.cache
    got = {j[0]: chr(int(v[0][0])) for j, v in pred.cache.items()}
    assert got == {"A": "A", "B": "B", "C": "C", "D": "E", "E": "F", "F": "G", "G": "H"}


def test_icr_unsupported_counted():
    """E5: IcrUnsupported (и наследники) обрабатывается как любое исключение батча и считается в n_unsupported на
    каждый пойманный случай."""
    pred, model, _ = make(fail=lambda i, c, s: dglsub.IcrUnsupported("graph.foo") if "U" in s else None)
    assert pred.predict(jobs_of(["U", "V", "W", "X", "Y"]), math.inf)
    assert [len(kw["smi"]) for kw in model.kwargs] == [5, 1, 1, 1, 1, 1]
    assert (pred.n_unsupported, pred.n_pred_fail, pred.n_pred) == (2, 1, 5)
    pred, _, _ = make(fail=lambda i, c, s: dglsub.IcrUnsupportedAttribute("x") if i == 1 else None)
    assert pred.predict(jobs_of(["U"]), math.inf) and pred.n_unsupported == 1
    pred, _, _ = make(fail=lambda i, c, s: ValueError("x") if i == 1 else None)
    assert pred.predict(jobs_of(["U"]), math.inf) and pred.n_unsupported == 0


def test_nonpositive_bs():
    """P6 при --bs ≤ 0: батчи по одному; L при i = 0 — элемент bs − 1 (bs = 0 — последний), индекс < −n →
    IndexError вне вызова модели (выходит из predict: status error)."""
    pred, model, _ = make(bs=0)
    assert pred.predict(jobs_of(["A", "BB", "CCC"]), math.inf) and [len(k["smi"]) for k in model.kwargs] == [1, 1, 1]
    pred, model, _ = make(bs=-2)
    assert pred.predict(jobs_of(["A", "BB", "CCC"]), math.inf) and model.n_calls == 3
    pred, model, _ = make(bs=-5)
    with pytest.raises(IndexError):
        pred.predict(jobs_of(["A", "BB", "CCC"]), math.inf)
    assert model.n_calls == 0


def test_score_all_uses_only_cache_and_predict():
    """Связка со score_all (§4.6): скоры из кэша предсказателя (None-предсказания пропускаются), check — тот, что
    передан; повторный mid — свои кандидаты каждого вхождения."""
    mols = [dict(mid="m", cands=["CC", "CCC", "CC"], spectra=[sp()]),
            dict(mid=7, cands=["CCN"], spectra=[sp(mode="negative")])]
    rec, sha, pred, model, meta, out = run_score_all(mols, 96, 3000, empty={"CCC"})
    assert list(out) == ["m", "7"] and out["7"] == {"CCN": None}
    assert isinstance(out["m"]["CC"], float) and out["m"]["CCC"] is None
    assert (meta["n_mols_scored"], meta["n_scored"], pred.n_pred) == (1, 1, 2)
