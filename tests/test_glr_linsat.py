"""LinSAT раннера GLACIER (casmi.glr.linsat): варианты порядка операций Алгоритма 1 статьи, вендорные 'official' и 'v1',
установка варианта в загруженный joint_model (set_linsat).

Какой вариант совпадает с эталоном, здесь не проверяется (это спайк на GPU, docs/glr-spec.md §7). Здесь — свойства
математики, семейства вариантов и интерфейс. Семейства на входах GLACIER (τ = 0.01, max_iter = 1):
  - Алгоритм 1 без начальной нормировки столбцов — все свои варианты, кроме colfirst, и вендорный v1;
  - с начальной нормировкой (dense v2 пакета) — official и colfirst.
Между семействами разница не округлений, а математики: max |Δ| = 1.0 (у official положительные логиты насыщаются в
точную 1.0, у Алгоритма 1 всё, кроме максимума строки, — точный 0.0).
"""
from __future__ import annotations

import inspect
import itertools
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from casmi.glft import msp  # noqa: E402

msp.load()
import LinSATNet  # noqa: E402
from ms_pred.glacier import joint_model as jm  # noqa: E402

from casmi.glr import linsat as LS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ("official", "v1")
OWN = [k for k in LS.VARIANTS if k not in VENDOR]
FAMILY_OFFICIAL = ["official", "colfirst"]
FAMILY_PAPER = [k for k in LS.VARIANTS if k not in FAMILY_OFFICIAL]
# Внутри семейства варианты расходятся только округлениями. Порог 1e-5 из постановки ниже разрешения float32 на этих
# входах: |x/τ| ~ 10³ (ulp 6e-5…1.2e-4), выход — сигмоида разности строк, |Δp| ≤ p(1 − p)·|ΔL| ≤ ulp/4 (до 3e-5).
FAMILY_ATOL = 5e-5


def glacier_batch(seed, n, rows=128):
    """Вход как у node_ranking: логиты N(0, 3), у каждой строки своё число атомов, остальное — −1e9."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, n, generator=g) * 3
    na = torch.randint(1, n + 1, (rows,), generator=g)
    return x.masked_fill(torch.arange(n)[None] >= na[:, None], -1e9), na


def call(name, x, k, tau=0.01, max_iter=1):
    n = x.shape[-1]
    return LS.VARIANTS[name](x, E=torch.ones(1, n), f=torch.full((1,), float(k)), no_warning=True, max_iter=max_iter,
                             tau=tau)


def glacier_outputs(name, seeds=range(3)):
    return [call(name, glacier_batch(s, n)[0], k) for s in seeds for n in (5, 20, 60) for k in (1, 2, 3)]


@pytest.fixture
def restore_jm(monkeypatch):
    """set_linsat меняет глобальный атрибут вендора: после теста — исходная функция (вендор общий для процесса pytest)."""
    monkeypatch.setattr(jm, "linsat_layer", jm.linsat_layer)
    return jm


# ---------------- интерфейс ----------------

def test_registry_and_default():
    assert LS.DEFAULT_LINSAT in LS.VARIANTS and LS.DEFAULT_LINSAT == "paper"
    assert set(VENDOR) <= set(LS.VARIANTS)
    for name, fn in LS.VARIANTS.items():
        assert callable(fn) and fn.__doc__ and fn.__doc__.strip(), name  # обоснование варианта


@pytest.mark.parametrize("name", list(LS.VARIANTS))
def test_signature_is_vendor_signature(name):
    ref = inspect.signature(LinSATNet.linsat.linsat_layer)
    assert inspect.signature(LS.VARIANTS[name]) == ref


@pytest.mark.parametrize("name", list(LS.VARIANTS))
def test_shape_range_and_padding(name):
    x, na = glacier_batch(0, 20, rows=64)
    for k in (1, 2, 3):
        y = call(name, x, k)
        assert y.shape == x.shape and y.dtype == torch.float32
        assert torch.isfinite(y).all() and (y >= 0).all() and (y <= 1).all()
        pad = torch.arange(20)[None] >= na[:, None]
        assert float(y[pad].abs().max()) < 1e-12
    v = call(name, x[3], 2)  # вектор → вектор, та же строка, что в батче
    assert v.shape == (20,)
    assert torch.allclose(v, call(name, x, 2)[3], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", OWN)
def test_row_sums_converge_to_f(name):
    """τ = 1, много итераций: E x → f (последний шаг — столбцы, поэтому строки сходятся, а не точны)."""
    g = torch.Generator().manual_seed(1)
    na = torch.randint(4, 13, (32,), generator=g)
    pad = torch.arange(12)[None] >= na[:, None]
    x = torch.randn(32, 12, generator=g).masked_fill(pad, -1e9)
    for k in (1, 2, 3):
        y = call(name, x, k, tau=1.0, max_iter=300)
        assert torch.allclose(y.sum(dim=1), torch.full((32,), float(k)), atol=1e-3), (name, k)
        assert float(y[pad].max()) < 1e-12


@pytest.mark.parametrize("name", OWN)
def test_general_constraints(name):
    """Несколько ограничений с нулями и неединичные веса: Σ_j E_cj·x_j → f_c, переменные вне ограничения не трогаются."""
    g = torch.Generator().manual_seed(2)
    x = torch.randn(8, 6, generator=g)
    E = torch.tensor([[1., 1., 1., 0., 0., 0.], [0., 0., 0., 1., 1., 1.]])
    f = torch.tensor([1., 2.])
    y = LS.VARIANTS[name](x, E=E, f=f, tau=1.0, max_iter=200)
    assert torch.allclose(y @ E.t(), f.expand(8, 2), atol=1e-3)
    Ew = torch.tensor([[1., 2., 3., 1., 2.]])
    y = LS.VARIANTS[name](x[:, :5], E=Ew, f=torch.tensor([3.]), tau=1.0, max_iter=300)
    assert torch.allclose(y @ Ew.t(), torch.full((8, 1), 3.), atol=1e-3)
    assert (y >= 0).all() and (y <= 1).all()


@pytest.mark.parametrize("name", OWN)
def test_zero_target_is_finite(name):
    """n = f: цель второй строки 0 (после обрезки) — все переменные 1.0, без NaN и при нескольких итерациях."""
    x = torch.tensor([[0.3, -1.0, 2.0], [1.0, -1e9, -1e9]])
    for it in (1, 3):
        y = call(name, x, 3, max_iter=it)
        assert torch.equal(y, torch.ones_like(y)), (name, it)


# ---------------- семейства и различимость ----------------

def test_families_on_glacier_inputs():
    """Вход GLACIER: x ~ N(0, 3), n ∈ {5, 20, 60}, f ∈ {1, 2, 3}, τ = 0.01, max_iter = 1."""
    out = {k: glacier_outputs(k) for k in LS.VARIANTS}

    def dmax(a, b):
        return max(float((p - q).abs().max()) for p, q in zip(out[a], out[b]))

    for k in FAMILY_OFFICIAL:
        assert dmax(k, "official") < FAMILY_ATOL, k
    for k in FAMILY_PAPER:
        assert dmax(k, "paper") < FAMILY_ATOL, k
    # Алгоритм 1 и dense v2 — разная математика (начальная нормировка столбцов), не округления.
    assert dmax("paper", "official") > 0.5
    ones_paper = sum(int((y == 1.0).sum()) for y in out["paper"])
    ones_official = sum(int((y == 1.0).sum()) for y in out["official"])
    assert ones_paper == 0 and ones_official > 1000


def test_variants_pairwise_distinguishable():
    """Побитовых дублей в реестре нет: на пробе GLACIER (CPU) любые два варианта где-то расходятся."""
    out = {k: torch.cat([y.flatten() for y in glacier_outputs(k, seeds=(0,))]) for k in LS.VARIANTS}
    same = [(a, b) for a, b in itertools.combinations(out, 2) if torch.equal(out[a], out[b])]
    assert not same


def test_vendor_variants_are_passthrough():
    x, _ = glacier_batch(4, 20, rows=16)
    E, f = torch.ones(1, 20), torch.tensor([2.])
    ref = LinSATNet.linsat_layer(x, E=E, f=f, no_warning=True, max_iter=1, tau=0.01)
    assert torch.equal(LS.VARIANTS["official"](x, E=E, f=f, no_warning=True, max_iter=1, tau=0.01), ref)
    ref1 = LinSATNet.linsat_layer(x, E=E, f=f, no_warning=True, max_iter=1, tau=0.01, mode="v1", grouped=False)
    assert torch.equal(LS.VARIANTS["v1"](x, E=E, f=f, no_warning=True, max_iter=1, tau=0.01), ref1)


# ---------------- set_linsat ----------------

def test_set_linsat_replaces_vendor_attribute(restore_jm):
    for name in LS.VARIANTS:
        fn = LS.set_linsat(name)
        assert fn is LS.VARIANTS[name] and restore_jm.linsat_layer is fn
        assert LS.set_linsat(name) is fn and restore_jm.linsat_layer is LS.VARIANTS[name]
        assert LS.active_linsat() == name
    # безусловно: поверх чужой функции тоже
    restore_jm.linsat_layer = lambda *a, **k: None
    assert LS.active_linsat() is None
    assert LS.set_linsat("paper") is LS.VARIANTS["paper"] and restore_jm.linsat_layer is LS.VARIANTS["paper"]


@pytest.mark.parametrize("name", ["paper", "official"])
def test_node_ranking_uses_installed_variant(restore_jm, name):
    """GLACIER берёт linsat_layer из глобалов joint_model: после set_linsat node_ranking считает выбранным вариантом."""
    LS.set_linsat(name)
    g = torch.Generator().manual_seed(5)
    logit = torch.randn(2, 3, 7, generator=g) * 3
    num_atoms = torch.tensor([7, 4])
    out = jm.JointModel.node_ranking(SimpleNamespace(linsat_tau=0.01), logit, num_atoms)
    assert out.shape == (2, 3, 7, 4) and torch.equal(out[..., 0], torch.zeros(2, 3, 7))
    x = logit.masked_fill((torch.arange(7)[None] >= num_atoms[:, None])[:, None], -1e9).reshape(6, 7)
    for k in (1, 2, 3):
        assert torch.equal(out[..., k], call(name, x, k).reshape(2, 3, 7))


def test_set_linsat_errors(restore_jm, monkeypatch):
    for bad in ("nope", "", None, "PAPER"):
        with pytest.raises(KeyError):
            LS.set_linsat(bad)
    monkeypatch.delitem(sys.modules, LS.JOINT_MODEL)
    with pytest.raises(RuntimeError):
        LS.set_linsat("paper")
    assert LS.active_linsat() is None


# ---------------- ошибки входа ----------------

@pytest.mark.parametrize("name", OWN)
def test_input_errors(name):
    fn = LS.VARIANTS[name]
    x = torch.randn(4, 5)
    E, f = torch.ones(1, 5), torch.tensor([2.])
    with pytest.raises(NotImplementedError):
        fn(x, A=torch.ones(1, 5), b=torch.tensor([2.]), E=E, f=f)
    with pytest.raises(NotImplementedError):
        fn(x, C=torch.ones(1, 5), d=torch.tensor([1.]))
    with pytest.raises(NotImplementedError):
        fn(x, E=E, f=f, constr_dict={})
    with pytest.raises(ValueError):
        fn(x, E=-E, f=f)
    with pytest.raises(ValueError):
        fn(x, E=E, f=-f)
    with pytest.raises(ValueError):
        fn(x)
    with pytest.raises(ValueError):
        fn(x, E=torch.ones(1, 4), f=f)
    with pytest.raises(ValueError):
        fn(x, E=torch.tensor([[1., 1., 0., 0., 0.]]), f=f)  # переменные 2–4 вне ограничений
    with pytest.raises(ValueError):
        fn(torch.randn(2, 3, 5), E=E, f=f)


def test_package_import_stays_torch_free():
    """Фасад пакета без torch: import casmi.glr не тянет ни linsat, ни torch."""
    code = "import sys, casmi.glr; print(int('casmi.glr.linsat' in sys.modules), int('torch' in sys.modules))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert r.stdout.split() == ["0", "0"]
