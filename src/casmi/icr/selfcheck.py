"""Самопроверка пакета icr на устройстве — уровень L4 лестницы проверок (docs/icr-design.md §3.5; docs/icr-spec.md
§3.2, §6.1–6.8). Код обёртки нигде не исполняется: оракулы — функции вендора ms-pred 708148c2 (icr/vendor), исполненные
на наших dglsub / tscatter, и эталоны float64.

Проверки (каждая отдельно: её исключение ловится и пишется в detail):

- device — torch импортируется, строка устройства разбирается, на нём создаётся тензор (cuda* без CUDA — не ok, и
  остальные проверки не выполняются);
- vendor — вендор ICEBERG загружен поверх наших dgl / torch_scatter; если ещё не загружен — loader.load_iceberg
  (icr/vendor первым в sys.path, за ним site, если задан; stub_pl — заглушка PL, как --icr-stub-pl);
- ggc_oracle — L1, патч 1 (дизайн §2.5 (а)): forward GatedGraphConv вендора на нашем dglsub против
  patches.ggc_forward, побитно: случайные графы, 1–5 типов рёбер, пустой тип, 2–3 шага, батч с членом без рёбер,
  etypes=None при одном типе;
- ggc_edgeless — C1 §6.8 (дизайн §2.5 (б)): граф без рёбер — вендор падает, замена = GRU от нулевых агрегатов, побитно;
- pack_oracle — L1, патч 2: pack_padded_tensor вендора против patches.pack_padded_tensor, побитно: длины 0…L (в том
  числе все нули), float32 / bool / int64, хвостовые оси, два вызова подряд, как в joint_model.predict_mol;
- scatter_ref — L1: tscatter scatter_add / scatter_mean / scatter_softmax / scatter_max / scatter_min (значения и arg),
  scatter(reduce=…) и long-вызовы вендора против эталонов float64 (sum / mean / softmax — с допуском float32;
  max / min / arg и целые — точно);
- dgl_ref — L1: update_all(u_mul_e, sum / mean), sum_nodes / mean_nodes, SumPooling / AvgPooling против float64;
- device_rules — устройство (§6.1, §6.2, дизайн §3.1): граф — на устройстве источников (приёмники переносятся к ним),
  граф без рёбер сохраняет устройство входа, to() переносит поля и BN / BE, batch — устройство первого графа,
  node_subgraph на устройстве, S7 (маска на устройстве у CPU-графа → результат на CPU), B7 (графы на разных
  устройствах → RuntimeError);
- determinism — в детерминированном режиме (§2.9) повтор update_all / sum_nodes / scatter_add / scatter_softmax /
  scatter_max / patches.ggc_forward даёт те же биты, а результат на устройстве близок к CPU;
- raise_rows — строки таблицы исключений §6.8 на устройстве (класс исключения или его отсутствие). На CUDA индекс за
  границей в ядре даёт асинхронный device-side assert и портит контекст (§6.8, вступление), поэтому строки с таким
  индексом (G4, G6, A2, A9, S2, R3, T4, N3) и строка T8 (NaN в слоте: атомики устройства, вне пути) выполняются
  только на CPU; на другом устройстве они перечислены в detail как пропущенные.

Состояние процесса. На время проверки — torch.use_deterministic_algorithms(True, warn_only=True), no_grad и
подавленные предупреждения; потом прежние значения и прежнее состояние CPU-генератора torch. CUBLAS_WORKSPACE_CONFIG
ставится через setdefault, если torch ещё не импортирован. Загрузка вендора меняет sys.path и sys.modules процесса
(dgl*, torch_scatter, ms_pred*, при stub_pl — pytorch_lightning*), как в раннере: в ноутбуке сабмита не звать —
только в replay-кернеле или в подпроцессе.

Вызов в replay-кернеле: пакет грузится по пути под приватным именем _icr_pkg, как в фасаде icr_runner.py (дизайн
§1.3, §1.4); ICR_DIR — каталог icr из датасета casmi-icr (в раскладке ноутбука — <ICE_PKG>/icr):

    import importlib.util, json, sys
    ICR_DIR = '/tmp/icr_pkg/icr'
    spec = importlib.util.spec_from_file_location('_icr_pkg', ICR_DIR + '/__init__.py',
                                                  submodule_search_locations=[ICR_DIR])
    sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules['_icr_pkg'])
    from _icr_pkg.selfcheck import selfcheck
    res = selfcheck('cuda')
    print(json.dumps(res, ensure_ascii=False, indent=1))
    assert res['ok'], sorted(k for k, v in res['checks'].items() if not v['ok'])

Если вендору в окружении кернела не хватает einops / RDKit, явно передаётся site колёс раннера — каталог, который
подготовил icr_runner.py (api.prepare_site): selfcheck('cuda', site='/tmp/ice_site').

Результат — {'ok': bool, 'device': str, 'checks': {имя: {'ok': bool, 'detail': str}}}; ok — все проверки ok.
Исключения класса Exception наружу не выходят (KeyboardInterrupt и прочие BaseException — выходят).

Уровень модуля — только stdlib и модули пакета без torch: torch импортируется внутри selfcheck.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import warnings

from . import dglsub, loader, patches, tscatter

CHECKS = ('device', 'vendor', 'ggc_oracle', 'ggc_edgeless', 'pack_oracle', 'scatter_ref', 'dgl_ref', 'device_rules',
          'determinism', 'raise_rows')
NEED_VENDOR = ('ggc_oracle', 'ggc_edgeless', 'pack_oracle')   # проверки на функциях вендора
DETAIL_CHARS = 800            # предел строки detail
GGC_CASES = 48                # случайных графов оракула GGC
PACK_CASES = 150              # случайных входов оракула pack
F32_TOL = dict(rtol=1e-5, atol=1e-4)   # float32 против эталона float64 (sum / mean)
SOFT_TOL = dict(rtol=1e-5, atol=1e-6)  # softmax против float64
DEV_TOL = dict(rtol=1e-4, atol=1e-5)   # устройство против CPU (порядок float-сумм у ядер разный)
VENDOR_ROOT_DIR = 'vendor'    # каталог вендора внутри пакета


class _Ctx:
    """Общее для проверок: torch, устройство, свежие модули замен, функции вендора."""

    def __init__(self, device):
        self.device = device
        self.torch = self.dev = None
        self.dgl = self.fn = self.ts = None
        self.ggc_cls = self.ggc_vendor = self.pack_vendor = None


def selfcheck(device='cuda', *, site=None, stub_pl=True):
    """Проверки L4 пакета icr на устройстве device (см. докстринг модуля) → {'ok', 'device', 'checks'}. Никогда не
    бросает Exception: сбой каждой проверки — её 'ok': False с причиной в 'detail'. site — каталог site колёс
    раннера для загрузки вендора (None — без него); stub_pl — заглушка pytorch_lightning при загрузке вендора."""
    checks = {}
    ctx = _Ctx(device)
    restore = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if _guard(checks, 'device', _check_device, ctx):
                restore.append(_quiet_torch(ctx.torch))
                if not _guard(checks, 'vendor', _check_vendor, ctx, site, stub_pl):
                    _skip(checks, NEED_VENDOR, 'не выполнялась: вендор не загружен')
                for name, check in _PLAN:
                    if name not in checks:
                        _guard(checks, name, check, ctx)
            else:
                _skip(checks, CHECKS[1:], 'не выполнялась: устройство недоступно')
    except Exception as e:                 # страховка: сбой вне отдельных проверок
        checks['selfcheck'] = {'ok': False, 'detail': _cut(f'исключение вне проверок: {e!r}')}
    finally:
        for undo in restore:
            try:
                undo()
            except Exception as e:
                checks['restore'] = {'ok': False, 'detail': _cut(f'состояние torch не восстановлено: {e!r}')}
    return {'ok': bool(checks) and all(c['ok'] for c in checks.values()), 'device': str(device), 'checks': checks}


# --------------------------------------------------------------------------------------------- служебное ----
def _cut(text):
    return str(text)[:DETAIL_CHARS]


def _guard(checks, name, check, *args):
    """Одна проверка: check(*args) → (ok, detail); исключение → не ok с repr исключения."""
    try:
        ok, detail = check(*args)
        checks[name] = {'ok': bool(ok), 'detail': _cut(detail)}
    except Exception as e:
        checks[name] = {'ok': False, 'detail': _cut(f'исключение: {e!r}')}
    return checks[name]['ok']


def _skip(checks, names, why):
    for name in names:
        checks.setdefault(name, {'ok': False, 'detail': why})


def _quiet_torch(torch):
    """Детерминизм (§2.9), no_grad, сохранённый CPU-генератор → функция, возвращающая прежнее состояние."""
    det, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    grad, rng = torch.is_grad_enabled(), torch.get_rng_state()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_grad_enabled(False)

    def undo():
        torch.use_deterministic_algorithms(det, warn_only=warn_only)
        torch.set_grad_enabled(grad)
        torch.set_rng_state(rng)
    return undo


def _attempt(fn, *args, **kwargs):
    """→ (результат, None) или (None, имя класса исключения)."""
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, type(e).__name__


def _bits_equal(torch, a, b):
    """Побитное равенство (float — как целые той же ширины: различаются −0.0 / +0.0 и разные NaN)."""
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    if a.dtype != b.dtype or a.shape != b.shape or a.device != b.device:
        return False
    if a.is_floating_point():
        width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return bool(torch.equal(a.contiguous().view(width), b.contiguous().view(width)))
    return bool(torch.equal(a, b))


def _host64(t):
    return t.detach().cpu().double()


def _vendor_fn(key, owner, current):
    """Исходная функция вендора: записанная patches.install (если замена уже стоит у этого владельца) или текущая."""
    if patches._OWNERS.get(key) is owner:
        return patches.VENDOR[key]
    if getattr(current, patches.PATCH_MARK, False):
        raise RuntimeError(f'{key}: у вендора стоит замена icr, а исходная функция не записана')
    return current


def _stand_in(torch, gen, out_feats, steps, n_etypes, dev):
    """Модуль с атрибутами GatedGraphConv, которые читает patches.ggc_forward (_out_feats, _n_steps, _n_etypes,
    linears, gru), — без вендора; веса из gen."""
    m = torch.nn.Module()
    m._out_feats, m._n_steps, m._n_etypes = out_feats, steps, n_etypes
    m.linears = torch.nn.ModuleList([torch.nn.Linear(out_feats, out_feats) for _ in range(n_etypes)])
    m.gru = torch.nn.GRUCell(out_feats, out_feats)
    for p in m.parameters():
        p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    return m.to(dev).eval()


def _vendor_conv(ctx, gen, in_feats, out_feats, steps, n_etypes):
    conv = ctx.ggc_cls(in_feats, out_feats, steps, n_etypes)
    for p in conv.parameters():
        p.copy_(ctx.torch.randn(p.shape, generator=gen) * 0.5)
    return conv.to(ctx.dev).eval()


def _random_graph(ctx, gen, n, e, kinds=None, dev=None):
    """Случайный граф (n вершин, e рёбер) на dev (по умолчанию — устройство проверки) и типы рёбер из kinds."""
    torch = ctx.torch
    dev = ctx.dev if dev is None else dev
    src = torch.randint(0, n, (e,), generator=gen)
    dst = torch.randint(0, n, (e,), generator=gen)
    g = ctx.dgl.graph((src, dst), num_nodes=n).to(dev)
    if kinds is None:
        return g, None
    pool = torch.tensor(kinds, dtype=torch.long)
    return g, pool[torch.randint(0, len(kinds), (e,), generator=gen)].to(dev)


# ---------------------------------------------------------------------------------------------- проверки ----
def _check_device(ctx):
    if 'torch' not in sys.modules:
        from ._glr.api import CUBLAS_CFG
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', CUBLAS_CFG)   # до первого импорта torch (§1.5 п.1)
    import torch
    ctx.torch = torch
    dev = torch.device(ctx.device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        return False, f'CUDA недоступна (torch {torch.__version__})'
    probe = int(torch.arange(4, device=dev).sum())
    # каноничное устройство — то, что сообщают реальные тензоры: 'cuda' → cuda:0, 'cpu:0' → cpu. Иначе
    # torch.device('cuda') != torch.device('cuda:0'), и все сравнения t.device == ctx.dev ниже ложны на GPU
    dev = torch.empty(0, device=dev).device
    mods = dglsub.build()
    ctx.dev, ctx.dgl, ctx.fn, ctx.ts = dev, mods['dgl'], mods['dgl.function'], tscatter.build()
    name = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else dev.type
    return probe == 6, f'torch {torch.__version__}, {dev} ({name})'


def _check_vendor(ctx, site, stub_pl):
    how = 'уже загружен'
    if 'ms_pred.nn_utils.dgl_modules' not in sys.modules:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), VENDOR_ROOT_DIR)
        head = [root] + ([os.fspath(site)] if site else [])
        sys.path[:] = head + [p for p in sys.path if p not in head]
        importlib.invalidate_caches()
        stubbed = loader.load_iceberg(root, stub_pl=stub_pl)
        how = f'загружен из {root} (absent: {stubbed}, stub_pl={stub_pl})'
    if getattr(sys.modules.get('dgl'), 'DGLGraph', None) is not dglsub.DGLGraph:
        return False, f'{how}; dgl в sys.modules — не этот icr.dglsub: вендор исполнялся бы не на наших заменах'
    import ms_pred.nn_utils.dgl_modules as dgl_modules
    import ms_pred.nn_utils.nn_utils as nn_mod
    ctx.ggc_cls = dgl_modules.GatedGraphConv
    ctx.ggc_vendor = _vendor_fn('ggc_forward', ctx.ggc_cls, ctx.ggc_cls.__dict__['forward'])
    ctx.pack_vendor = _vendor_fn('pack_padded_tensor', nn_mod, nn_mod.pack_padded_tensor)
    state = patches.installed() if patches.VENDOR else 'patches.install не вызывался'
    return True, f'{how}; замены в вендоре: {state}'


def _check_ggc_oracle(ctx):
    torch = ctx.torch
    ours = patches.ggc_forward
    gen = torch.Generator().manual_seed(0)
    total = same = 0
    bad = []
    for case in range(GGC_CASES):
        n_etypes = (1, 3, 4, 5)[case % 4]
        steps = (2, 3)[(case // 4) % 2]
        out_feats = (8, 16)[(case // 8) % 2]
        in_feats = out_feats - case % 3
        conv = _vendor_conv(ctx, gen, in_feats, out_feats, steps, n_etypes)
        kinds = [k for k in range(n_etypes) if n_etypes == 1 or k != case % n_etypes]     # пустой тип
        if case % 5 == 0:                 # батч: член без рёбер посередине
            parts = [_random_graph(ctx, gen, int(torch.randint(1, 9, (1,), generator=gen)),
                                   int(torch.randint(1, 20, (1,), generator=gen)), kinds) for _ in range(2)]
            none = torch.zeros(0, dtype=torch.long)
            lonely = ctx.dgl.graph((none, none), num_nodes=3).to(ctx.dev)
            g = ctx.dgl.batch([parts[0][0], lonely, parts[1][0]])
            types = torch.cat([parts[0][1], parts[1][1]])
        else:
            g, types = _random_graph(ctx, gen, int(torch.randint(1, 15, (1,), generator=gen)),
                                     int(torch.randint(1, 40, (1,), generator=gen)), kinds)
        feat = torch.randn(g.num_nodes(), in_feats, generator=gen).to(ctx.dev)
        for etypes in ([types, None] if n_etypes == 1 else [types]):   # etypes=None — быстрая ветка вендора
            want, e_want = _attempt(ctx.ggc_vendor, conv, g, feat, etypes)
            got, e_got = _attempt(ours, conv, g, feat, etypes)
            total += 1
            if e_want is None and e_got is None and _bits_equal(torch, want, got):
                same += 1
            else:
                bad.append(f'#{case} etypes={"None" if etypes is None else "tensor"}: {e_want} / {e_got}')
    detail = f'{same}/{total} побитно (вендор на dglsub против patches.ggc_forward)'
    return same == total, detail + (f'; расхождения: {bad[:6]}' if bad else '')


def _check_ggc_edgeless(ctx):
    torch = ctx.torch
    gen = torch.Generator().manual_seed(1)
    none = torch.zeros(0, dtype=torch.long)
    rows, good = [], True
    for n_etypes in (1, 3):
        for steps in (0, 2, 3):
            conv = _vendor_conv(ctx, gen, 5, 8, steps, n_etypes)
            g = ctx.dgl.graph((none, none), num_nodes=4).to(ctx.dev)
            feat = torch.randn(4, 5, generator=gen).to(ctx.dev)
            _, e_vendor = _attempt(ctx.ggc_vendor, conv, g, feat, none.to(ctx.dev))
            got, e_ours = _attempt(patches.ggc_forward, conv, g, feat, none.to(ctx.dev))
            want = torch.cat([feat, feat.new_zeros((4, 3))], -1)      # GRU от нулевых агрегатов (§6.8 C1)
            for _ in range(steps):
                want = conv.gru(torch.zeros_like(want), want)
            vendor_fails = ('KeyError' if steps else None) if n_etypes == 1 else 'RuntimeError'
            ok = e_vendor == vendor_fails and e_ours is None and _bits_equal(torch, got, want)
            good = good and ok
            rows.append(f'n_etypes={n_etypes} steps={steps}: вендор {e_vendor}, замена {e_ours}'
                        + ('' if ok else ' — НЕ СОВПАЛО'))
    return good, '; '.join(rows)


def _check_pack_oracle(ctx):
    torch = ctx.torch
    ours = patches.pack_padded_tensor
    gen = torch.Generator().manual_seed(3)
    total = same = zero_rows = 0
    for case in range(PACK_CASES):
        b = int(torch.randint(1, 9, (1,), generator=gen))
        width = int(torch.randint(1, 13, (1,), generator=gen))
        x = torch.randn((b, width) + ((), (3,), (2, 5))[case % 3], generator=gen)
        kind = (case // 3) % 3
        x = x > 0 if kind == 1 else (x * 100).long() if kind == 2 else x
        lengths = torch.randint(0, width + 1, (b,), generator=gen)
        if case % 7 == 0:
            lengths.zero_()
        zero_rows += int((lengths == 0).sum())
        x, lengths = x.to(ctx.dev), lengths.to(ctx.dev)
        want, e_want = _attempt(ctx.pack_vendor, x, lengths)
        got, e_got = _attempt(ours, x, lengths)
        total += 1
        same += e_want is None and e_got is None and _bits_equal(torch, want, got)
    # два вызова подряд, как в joint_model.predict_mol: маска фрагментов, затем атомы фрагментов
    frags = (torch.rand((3, 100, 17), generator=gen) > 0.5).to(ctx.dev)
    n_frags = torch.tensor([5, 0, 100])
    atoms = torch.tensor([17, 4, 9]).repeat_interleave(n_frags).to(ctx.dev)
    m_vendor, m_ours = ctx.pack_vendor(frags, n_frags.to(ctx.dev)), ours(frags, n_frags.to(ctx.dev))
    joint = _bits_equal(torch, m_vendor, m_ours) and _bits_equal(torch, ctx.pack_vendor(m_vendor, atoms),
                                                                 ours(m_ours, atoms))
    return same == total and joint, (f'{same}/{total} побитно (пустых строк {zero_rows}); '
                                     f'вызовы joint_model: {"совпали" if joint else "НЕ СОВПАЛИ"}')


def _segments64(torch, x, idx, k):
    """Эталоны float64 сегментных свёрток по последней оси: x (R, n) float64, слоты idx (R, n) в [0, k) →
    {'sum', 'mean', 'max', 'min', 'argmax', 'argmin', 'softmax'}; пустой слот — 0 и arg = n."""
    n = x.shape[-1]
    hot = idx.unsqueeze(-1) == torch.arange(k)                              # (R, n, k)
    vals = x.unsqueeze(-1).expand(hot.shape)
    count = hot.sum(1)
    empty = count == 0
    zero = x.new_zeros(())
    total = torch.where(hot, vals, zero).sum(1)
    top = torch.where(empty, zero, torch.where(hot, vals, x.new_full((), -math.inf)).amax(1))
    low = torch.where(empty, zero, torch.where(hot, vals, x.new_full((), math.inf)).amin(1))
    pos = torch.arange(n).view(1, n, 1).expand(hot.shape)

    def first(best):
        return torch.where(hot & (vals == best.unsqueeze(1)), pos, n).amin(1)
    num = torch.exp(x - top.gather(1, idx))
    den = torch.where(hot, num.unsqueeze(-1).expand(hot.shape), zero).sum(1)
    return {'sum': total, 'mean': total / count.clamp(min=1).to(x.dtype), 'max': top, 'min': low,
            'argmax': first(top), 'argmin': first(low), 'softmax': num / den.gather(1, idx)}


def _check_scatter_ref(ctx):
    torch, ts, dev = ctx.torch, ctx.ts, ctx.dev
    gen = torch.Generator().manual_seed(4)
    src = torch.randn(2, 3, 64, generator=gen) * 4          # как у inten_model: последняя ось трёхмерного тензора
    idx = torch.randint(0, 12, (2, 3, 64), generator=gen)
    k = 15                                                  # слоты 12..14 пусты
    ref = _segments64(torch, src.double().reshape(-1, 64), idx.reshape(-1, 64), k)
    s, i = src.to(dev), idx.to(dev)
    bad = []

    def flat(t):
        return _host64(t).reshape(-1, t.shape[-1])

    def close(name, got, want, tol):
        if got.device != dev or not torch.allclose(flat(got), want, **tol):
            bad.append(name)

    def exact(name, got, want):
        if got.device != dev or not torch.equal(flat(got), want.to(torch.float64)):
            bad.append(name)
    total = ts.scatter_add(s, i, dim=-1, dim_size=k)
    close('scatter_add', total, ref['sum'], F32_TOL)
    close('scatter_mean', ts.scatter_mean(s, i, dim=-1, dim_size=k), ref['mean'], F32_TOL)
    close('scatter_softmax', ts.scatter_softmax(s, i, dim=-1), ref['softmax'], SOFT_TOL)
    for name, call in (('max', ts.scatter_max), ('min', ts.scatter_min)):
        vals, arg = call(s, i, dim=-1, dim_size=k)
        exact(f'scatter_{name}', vals, ref[name])
        exact(f'scatter_{name}.arg', arg, ref['arg' + name])
        if not _bits_equal(torch, ts.scatter(s, i, dim=-1, dim_size=k, reduce=name), vals):
            bad.append(f'scatter(reduce={name})')
    for name in ('sum', 'add'):
        if not _bits_equal(torch, ts.scatter(s, i, dim=-1, dim_size=k, reduce=name), total):
            bad.append(f'scatter(reduce={name})')
    if not _bits_equal(torch, ts.scatter(s, i, dim=-1, dim_size=k, reduce='mean'),
                       ts.scatter_mean(s, i, dim=-1, dim_size=k)):
        bad.append('scatter(reduce=mean)')
    # целочисленные вызовы вендора: scatter_min по long-меткам (connected_components), scatter(sum) по long
    labels = torch.randint(0, 50, (1, 40), generator=gen)
    slots = torch.randint(0, 9, (1, 40), generator=gen)
    ref_long = _segments64(torch, labels.double(), slots, 11)
    low = ts.scatter_min(labels.reshape(-1).to(dev), slots.reshape(-1).to(dev), dim=0, dim_size=11)[0]
    if low.dtype != torch.long:
        bad.append('scatter_min(long).dtype')
    exact('scatter_min(long)', low.view(1, -1), ref_long['min'])
    walk = ts.scatter(labels.reshape(-1).to(dev), slots.reshape(-1).to(dev), dim_size=11, reduce='sum')
    exact('scatter(long, sum)', walk.view(1, -1), ref_long['sum'])
    ok_text = 'sum / mean / softmax в допуске float32, max / min / arg / long — точно; scatter(reduce) = функции'
    return not bad, f'не совпали: {bad}' if bad else ok_text


def _check_dgl_ref(ctx):
    torch, dgl, fn, dev = ctx.torch, ctx.dgl, ctx.fn, ctx.dev
    gen = torch.Generator().manual_seed(5)
    n, e, f = 40, 300, 5
    src = torch.randint(0, n, (e,), generator=gen)
    dst = torch.randint(0, n, (e,), generator=gen)
    h, w = torch.randn(n, f, generator=gen), torch.randn(e, generator=gen)
    g = dgl.graph((src, dst), num_nodes=n).to(dev)
    g.ndata['h'], g.edata['w'] = h.to(dev), w.to(dev)
    g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.sum('m', 's'))
    g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.mean('m', 'a'))
    to_dst = (dst.unsqueeze(1) == torch.arange(n)).double()                # (E, N)
    ref_sum = to_dst.t() @ (h.double()[src] * w.double().unsqueeze(1))
    ref_mean = ref_sum / to_dst.sum(0).clamp(min=1).unsqueeze(1)
    sizes = [7, 0, 13, 20]
    g.set_batch_num_nodes(sizes)
    member = (torch.repeat_interleave(torch.arange(4), torch.tensor(sizes)).unsqueeze(1) == torch.arange(4)).double()
    ref_nodes = member.t() @ h.double()
    ref_avg = ref_nodes / torch.tensor(sizes).clamp(min=1).double().unsqueeze(1)
    got = {'update_all(u_mul_e, sum)': (g.ndata['s'], ref_sum), 'update_all(u_mul_e, mean)': (g.ndata['a'], ref_mean),
           'sum_nodes': (dgl.sum_nodes(g, 'h'), ref_nodes), 'mean_nodes': (dgl.mean_nodes(g, 'h'), ref_avg),
           'SumPooling': (dgl.nn.SumPooling()(g, g.ndata['h']), ref_nodes),
           'AvgPooling': (dgl.nn.AvgPooling()(g, g.ndata['h']), ref_avg)}
    bad = [name for name, (t, ref) in got.items()
           if t.device != dev or t.dtype != torch.float32 or not torch.allclose(_host64(t), ref, **F32_TOL)]
    return not bad, f'не совпали: {bad}' if bad else f'{len(got)} свёрток в допуске float32 против float64'


def _check_device_rules(ctx):
    torch, dgl, dev = ctx.torch, ctx.dgl, ctx.dev
    cpu, L = torch.device('cpu'), torch.long
    other = torch.device('meta') if dev.type == 'cpu' else cpu
    bad, seen = [], []

    def need(cond, what):
        seen.append(what)
        if not cond:
            bad.append(what)
    g = dgl.graph((torch.tensor([0, 1], device=dev), torch.tensor([1, 2])))
    need(g.device == dev and all(t.device == dev for t in (*g.edges(), g.batch_num_nodes(), g.batch_num_edges())),
         'graph: концы и BN / BE — на устройстве источников')
    none = torch.zeros(0, dtype=L, device=dev)
    blank = dgl.graph((none, none))
    need(blank.device == dev and blank.num_nodes() == 0 and blank.num_edges() == 0,
         'graph без рёбер сохраняет устройство входа')
    host = dgl.graph((torch.tensor([0, 1]), torch.tensor([1, 2])))
    host.ndata['h'], host.edata['w'] = torch.ones(3, 2), torch.ones(2)
    moved = host.to(dev)
    need(host.device == cpu and moved.num_nodes() == 3 and all(
        t.device == dev for t in (moved.ndata['h'], moved.edata['w'], moved.batch_num_nodes(),
                                  moved.batch_num_edges(), *moved.edges())), 'to(): концы, поля, BN / BE')
    both = dgl.batch([moved, moved])
    need(both.device == dev and both.ndata['h'].device == dev and both.batch_num_nodes().tolist() == [3, 3],
         'batch: устройство первого графа')
    sub = dgl.node_subgraph(both, torch.tensor([True, False, True, True, True, False], device=dev))
    need(sub.device == dev and sub.batch_num_nodes().tolist() == [2, 2] and sub.batch_num_edges().tolist() == [0, 1]
         and sub.ndata['_ID'].device == dev, 'node_subgraph на устройстве: BN / BE по членам, _ID')
    s7 = host.subgraph(torch.tensor([True, True, False], device=dev))
    need(s7.device == cpu and s7.ndata['h'].device == cpu and s7.edges()[0].tolist() == [0]
         and s7.edges()[1].tolist() == [1], 'S7: маска на устройстве у CPU-графа → граф на CPU')
    far = dgl.graph((torch.tensor([0], device=other), torch.tensor([1], device=other)), num_nodes=2)
    _, err = _attempt(dgl.batch, [moved, far])
    need(err == 'RuntimeError', f'B7: графы на {dev} и {other} → RuntimeError (получено {err})')
    perm = dgl.reorder_graph(moved, 'custom', permute_config={'nodes_perm': torch.tensor([2, 0, 1], device=dev)})
    need(perm.device == dev and perm.ndata['_ID'].device == dev, 'reorder_graph на устройстве')
    return not bad, f'нарушены: {bad}' if bad else f'устройство {dev}: {len(seen)} правил (B7 против {other})'


def _check_determinism(ctx):
    torch, dgl, fn, ts = ctx.torch, ctx.dgl, ctx.fn, ctx.ts

    def run(dev):
        gen = torch.Generator().manual_seed(6)
        g, _ = _random_graph(ctx, gen, 300, 5000, dev=dev)
        g.ndata['h'] = torch.randn(300, 64, generator=gen).to(dev)
        g.edata['w'] = torch.randn(5000, generator=gen).to(dev)
        g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.sum('m', 'o'))
        g.set_batch_num_nodes([100, 150, 50])
        x = torch.randn(4, 6, 256, generator=gen).to(dev)
        ix = torch.randint(0, 40, (4, 6, 256), generator=gen).to(dev)
        conv = _stand_in(torch, gen, 32, 3, 4, dev)
        gg, kinds = _random_graph(ctx, gen, 60, 400, [0, 1, 3], dev=dev)
        feat = torch.randn(60, 24, generator=gen).to(dev)
        out = {'update_all': g.ndata['o'], 'sum_nodes': dgl.sum_nodes(g, 'o'),
               'scatter_add': ts.scatter_add(x, ix, dim=-1, dim_size=45),
               'scatter_softmax': ts.scatter_softmax(x, ix, dim=-1),
               'scatter_max.arg': ts.scatter_max(x, ix, dim=-1, dim_size=45)[1],
               'ggc_forward': patches.ggc_forward(conv, gg, feat, kinds)}
        return {name: t.cpu() for name, t in out.items()}
    first, again, host = run(ctx.dev), run(ctx.dev), run(torch.device('cpu'))
    unstable = [name for name in first if not _bits_equal(torch, first[name], again[name])]
    far = [name for name in first if not (torch.equal(first[name], host[name]) if not first[name].is_floating_point()
                                          else torch.allclose(first[name], host[name], **DEV_TOL))]
    detail = (f'повтор на {ctx.dev}: ' + (f'биты разошлись {unstable}' if unstable else 'те же биты') +
              '; против CPU: ' + (f'далеко {far}' if far else 'в допуске'))
    return not unstable and not far, detail


def _check_raise_rows(ctx):
    torch, dgl, fn, ts, dev = ctx.torch, ctx.dgl, ctx.fn, ctx.ts, ctx.dev
    L, pack = torch.long, patches.pack_padded_tensor
    nan = float('nan')

    def T(data, **kw):
        return torch.tensor(data, device=dev, **kw)

    def ones(*shape, **kw):
        return torch.ones(shape, device=dev, **kw)

    def mk(src, dst, n=None, **ndata):
        g = dgl.graph((T(src, dtype=L), T(dst, dtype=L)), num_nodes=n)
        g.ndata.update(ndata)
        return g

    def with_edata(g, **edata):
        g.edata.update(edata)
        return g

    def g9():
        g = mk([0], [1], h=torch.zeros(2, device=dev))
        kept = g.ndata
        try:
            with g.local_scope():
                g.ndata['tmp'] = ones(2)
                raise ZeroDivisionError('внутри local_scope')
        except ZeroDivisionError:
            return g.ndata is kept and 'tmp' not in kept
        return False

    def a8():
        g = mk([0, 1], [1, 2], h=ones(3, 2))
        try:
            g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'o'), lambda nodes: nodes)
        except dglsub.IcrNotImplemented:
            if 'o' not in g.ndata:                                             # результат пишется до исключения
                raise RuntimeError('A8: результат свёртки не записан') from None
            raise

    def a10():
        g = mk([], [], 3, h=ones(3, 2))
        g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 's'))
        return tuple(g.ndata['s'].shape) == (3, 2) and float(g.ndata['s'].abs().sum()) == 0.0

    def n5():
        g = mk([], [], 0)
        g.set_batch_num_nodes([])
        return tuple(dgl.mean_nodes(g, torch.zeros(0, 2, device=dev)).shape) == (0, 2)

    def t8():
        for call, last in ((ts.scatter_max, 3), (ts.scatter_min, 2)):
            v, a = call(T([nan, 1.0, 2.0, 5.0]), T([1, 1, 3, 3]), dim_size=4)
            v, a = v.cpu(), a.cpu().tolist()
            if not (v[0] == 0 and math.isnan(v[1]) and v[2] == 0 and a == [4, 4, 4, last]):
                return False
        return True
    oob, cpu_only = 'индекс за границей в ядре', 'семантика CPU'
    rows = [   # (строка §6.8, ожидаемый класс или None — без исключения и с верным результатом, только CPU: причина)
        ('G1', ValueError, lambda: dgl.graph((T([0]), T([1]), T([2]))), None),
        ('G3', None, lambda: dgl.graph((T([0, 5]), T([1, 2]))).num_nodes() == 6, None),
        ('G4', RuntimeError, lambda: mk([0, 1], [1, 4], 3, h=ones(3, 2)).update_all(fn.copy_u('h', 'm'),
                                                                                      fn.sum('m', 'o')), oob),
        ('G4/1d', IndexError, lambda: mk([0, 1], [1, 4], 3, h=ones(3)).update_all(fn.copy_u('h', 'm'),
                                                                                   fn.sum('m', 'o')), oob),
        ('G5', RuntimeError, lambda: mk([0, 1, 2], [1, 2], 3, h=ones(3, 2)).update_all(fn.copy_u('h', 'm'),
                                                                                        fn.sum('m', 'o')), None),
        ('G5/1d', RuntimeError, lambda: mk([0, 1, 2], [1, 2], 3, h=ones(3)).update_all(fn.copy_u('h', 'm'),
                                                                                        fn.sum('m', 'o')), None),
        ('G6', RuntimeError, lambda: mk([-1, 0], [1, 2]).out_degrees(), oob),
        ('G7', None, lambda: dgl.graph((T([0.7, 1.9]), T([1.2, 0.1]))).edges()[0].tolist() == [0, 1], None),
        ('G8', None, lambda: _g8(mk([0], [1]), dev), None),
        ('G9', None, g9, None),
        ('G10', dglsub.IcrUnsupportedAttribute, lambda: mk([0], [1]).srcdata, None),
        ('B1', IndexError, lambda: dgl.batch([]), None),
        ('B4', RuntimeError, lambda: dgl.batch([mk([0], [1], h=ones(2, 3)), mk([0], [1], h=ones(2, 4))]), None),
        ('B6', None, lambda: dgl.batch([mk([0], [1]), mk([], [], 0), mk([], [], 2)]).batch_num_nodes().tolist()
         == [2, 0, 2], None),
        ('S1', None, lambda: dgl.node_subgraph(mk([0, 1], [1, 2], h=ones(3, 2)),
                                               torch.zeros(3, dtype=torch.bool, device=dev)).num_nodes() == 0, None),
        ('S2', IndexError, lambda: dgl.node_subgraph(mk([0, 1], [1, 2]), T([3])), oob),
        ('R1', dglsub.IcrNotImplemented, lambda: dgl.reorder_graph(mk([0], [1]), 'rcmk'), None),
        ('R2', TypeError, lambda: dgl.reorder_graph(mk([0], [1]), 'custom'), None),
        ('R3', IndexError, lambda: dgl.reorder_graph(mk([0, 1], [1, 2], 4), 'custom',
                                                     permute_config={'nodes_perm': [3, 0, 1]}), oob),
        ('R5', dglsub.IcrNotImplemented, lambda: dgl.reorder_graph(mk([0], [1]), 'custom', 'bogus',
                                                                   permute_config={'nodes_perm': [1, 0]}), None),
        ('R6', None, lambda: dgl.reorder_graph(mk([], [], 0)).num_nodes() == 0, None),
        ('A1', AttributeError, lambda: mk([0, 1], [1, 2]).apply_edges(lambda e: [('x', 1)]), None),
        ('A2', IndexError, lambda: mk([0, 1], [1, 2]).apply_edges(lambda e: {'x': ones(1, 2)}, T([5])), oob),
        ('A3', RuntimeError, lambda: mk([0, 1, 2], [1, 2, 0]).apply_edges(lambda e: {'x': ones(3, 2)}, T([0, 1])),
         None),
        ('A4', RuntimeError, lambda: with_edata(mk([0, 1], [1, 2]), x=torch.zeros(2, 2, device=dev)).apply_edges(
            lambda e: {'x': ones(1, 3)}, T([0])), None),
        ('A5', KeyError, lambda: mk([0, 1], [1, 2], h=ones(3, 2)).update_all(fn.copy_u('nope', 'm'),
                                                                              fn.sum('m', 'o')), None),
        ('A6', RuntimeError, lambda: mk([0, 1], [1, 2], h=ones(3, 3), v=ones(3, 2)).update_all(
            fn.u_mul_v('h', 'v', 'm'), fn.sum('m', 'o')), None),
        ('A7', dglsub.IcrNotImplemented, lambda: mk([0, 1], [1, 2], h=ones(3, 2)).update_all(
            fn.copy_u('h', 'm'), fn.max('m', 'o')), None),
        ('A8', dglsub.IcrNotImplemented, a8, None),
        ('A9', RuntimeError, lambda: with_edata(mk([0, 1], [1, 3], 3), w=ones(2, 2)).update_all(
            fn.copy_e('w', 'm'), fn.sum('m', 'o')), oob),
        ('A9/1d', IndexError, lambda: with_edata(mk([0, 1], [1, 3], 3), w=ones(2)).update_all(
            fn.copy_e('w', 'm'), fn.sum('m', 'o')), oob),
        ('A10', None, a10, None),
        ('A11', RuntimeError, lambda: with_edata(mk([0, 1], [1, 2]), x=ones(3, 2)).update_all(
            fn.copy_e('x', 'm'), fn.sum('m', 'o')), None),
        ('A11/1d', RuntimeError, lambda: with_edata(mk([0, 1], [1, 2]), x=ones(3)).update_all(
            fn.copy_e('x', 'm'), fn.sum('m', 'o')), None),
        ('N1', None, lambda: tuple(dgl.sum_nodes(mk([], [], 0, h=torch.zeros(0, 3, device=dev)), 'h').shape)
         == (1, 3), None),
        ('N2', RuntimeError, lambda: dgl.sum_nodes(mk([0], [1]), ones(3, 2)), None),
        ('N2/1d', RuntimeError, lambda: dgl.mean_nodes(mk([0], [1]), ones(3)), None),
        ('N3', RuntimeError, lambda: _n3(mk([0], [1], h=ones(2, 2)), dgl), oob),
        ('N4', KeyError, lambda: dgl.sum_nodes(mk([0], [1]), 'h'), None),
        ('N5', None, n5, None),
        ('P1', IndexError, lambda: pack(torch.randn(3, 4).to(dev), T([1, 2])), None),
        ('P2', None, lambda: tuple(pack(torch.zeros(0, 4, 2, device=dev), T([], dtype=L)).shape) == (0, 2), None),
        ('P3', None, lambda: pack(torch.arange(12.0, device=dev).view(3, 4), T([2, -1, 1])).tolist()
         == [0.0, 1.0, 8.0], None),
        ('P4', None, lambda: pack(torch.arange(8.0, device=dev).view(2, 4), T([9, 1])).tolist()
         == [0.0, 1.0, 2.0, 3.0, 4.0], None),
        ('P5', IndexError, lambda: pack(torch.randn(4).to(dev), T([1, 1, 1, 1])), None),
        ('P6', None, lambda: pack(torch.arange(8.0, device=dev).view(2, 4), [3, 2]).tolist()
         == [0.0, 1.0, 2.0, 4.0, 5.0], None),
        ('C4', RuntimeError, lambda: patches.ggc_forward(
            _stand_in(torch, torch.Generator().manual_seed(7), 4, 2, 2, dev), mk([0, 1], [1, 0]),
            torch.randn(2, 6).to(dev), T([0, 1])), None),
        ('T1', ZeroDivisionError, lambda: ts.scatter_add(T(1.0), T(0)), None),
        ('T2', RuntimeError, lambda: ts.scatter_add(ones(2, 3), T([0, 1]), dim=1), None),
        ('T3', RuntimeError, lambda: ts.scatter_add(ones(2, 3), torch.zeros(3, 2, dtype=L, device=dev), dim=1),
         None),
        ('T4', RuntimeError, lambda: ts.scatter_add(T([1.0, 2.0, 3.0]), T([0, 4, 1]), dim_size=3), oob),
        ('T4/2d', RuntimeError, lambda: ts.scatter_max(ones(2, 3), T([[0, 4, 1], [1, 0, 2]]), dim=1,
                                                       dim_size=3), oob),
        ('T5', None, lambda: tuple(ts.scatter_add(torch.zeros(0, device=dev), T([], dtype=L)).shape) == (0,), None),
        ('T6', RuntimeError, lambda: ts.scatter_add(T([1.0, 2.0]), T([0, 1]),
                                                    out=torch.zeros(2, dtype=torch.float64, device=dev)), None),
        ('T7', None, lambda: ts.scatter_mean(T([1, 2, 4]), T([0, 0, 2])).tolist() == [1.5, 0.0, 4.0], None),
        ('T8', None, t8, cpu_only),
        ('T9', dglsub.IcrNotImplemented, lambda: ts.scatter(T([1.0]), T([0]), reduce='mul'), None),
        ('T10', RuntimeError, lambda: ts.scatter_softmax(T([1, 2]), T([0, 0])), None),
        ('T11', TypeError, lambda: ts.scatter_softmax(T([1.0, 2.0]), T([0, 0]), out=torch.zeros(1)), None),
    ]
    passed, bad, skipped = 0, [], []
    for rid, want, call, only_cpu in rows:
        if only_cpu and dev.type != 'cpu':
            skipped.append(rid)
            continue
        try:
            res, got = call(), None
        except Exception as e:
            res, got = None, e
        if want is None:
            ok = got is None and res is True
        else:   # класс эталона; наш IcrUnsupported — только там, где эталон бросает NotImplementedError / G10
            ok = isinstance(got, want) and (issubclass(want, dglsub.IcrUnsupported)
                                            or not isinstance(got, dglsub.IcrUnsupported))
        if ok:
            passed += 1
        else:
            bad.append(f'{rid}: ждали {getattr(want, "__name__", "без исключения")}, '
                       f'получили {type(got).__name__ if got is not None else repr(res)[:40]}')
    ran = len(rows) - len(skipped)
    detail = f'{passed}/{ran} строк на {dev}'
    if skipped:
        detail += f'; только на CPU, пропущены: {skipped} ({oob} — device-side assert; T8 — {cpu_only})'
    return not bad, detail + (f'; не совпали: {bad}' if bad else '')


def _g8(g, dev):
    g.set_batch_num_nodes([5, -3, 0.5])
    bn = g.batch_num_nodes()
    return bn.device == dev and bn.tolist() == [5, -3, 0]


def _n3(g, dgl):
    g.set_batch_num_nodes([3, -1])
    return dgl.sum_nodes(g, 'h')


_PLAN = (('ggc_oracle', _check_ggc_oracle), ('ggc_edgeless', _check_ggc_edgeless),
         ('pack_oracle', _check_pack_oracle), ('scatter_ref', _check_scatter_ref), ('dgl_ref', _check_dgl_ref),
         ('device_rules', _check_device_rules), ('determinism', _check_determinism),
         ('raise_rows', _check_raise_rows))
