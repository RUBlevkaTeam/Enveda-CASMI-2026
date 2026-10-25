"""Замены функций ms-pred на пути ICEBERG (docs/icr-spec.md §3.2, §2.8, §6.8 группы P и C; docs/icr-design.md §2.5).

Чистая комната: каждая замена задана требованием, а не чужим кодом, — «побитно равна функции вендора там, где та не
падает» плюс своя функциональная необходимость (дизайн §2.5). Оракулы L1 — сами функции вендора на нашем dglsub
(tests/test_icr_patches.py); install сохраняет их в VENDOR, чтобы самопроверка могла сравнить и после установки.

- install(vendor_ggc=False): forward GatedGraphConv (патч 1, кроме vendor_ggc=True — диагностика --icr-vendor-ggc) и
  векторный pack_padded_tensor в оба имени ms-pred (патч 2). Вызывать после загрузки вендора (loader.load_iceberg) и
  сборки модели (api.load_models).
- redirect_cache(base=None): перенаправление кэша таутомерных правил вендора (патч 3). Вызывает loader.load_iceberg
  сразу после import ms_pred.common, до любой проверки SMILES.

torch и ms_pred импортируются лениво, внутри функций: модуль импортирует api раннера, а фасад не должен тянуть torch до
настройки окружения (дизайн §2.2).
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

PATCH_MARK = '__icr_patch__'          # метка наших замен (повторный install не принимает их за функции вендора)
CACHE_BASE = '/tmp'                   # корень кэша правил: временный каталог системы, вне /kaggle/working (§2.8)
CACHE_PREFIX = 'icr_ms_pred_cache_'   # префикс каталога кэша процесса
FORBIDDEN_CACHE_ROOT = '/kaggle/working'   # выход кернела: кэш туда класть нельзя
GGC_ICR, GGC_VENDOR = 'icr', 'vendor'     # значение meta['ggc'] (дизайн §2.3 п.8)

VENDOR: dict = {}            # исходные функции вендора: 'ggc_forward', 'pack_padded_tensor' (заполняет install)
_OWNERS: dict = {}           # ключ VENDOR → класс / модуль вендора, у которого функция записана
_CACHE_ROOT = None           # каталог кэша правил процесса (redirect_cache)

torch = None                 # модуль torch: ставит _need_torch()


def _need_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


def _mark(fn):
    setattr(fn, PATCH_MARK, True)
    return fn


# -------------------------------------------------------------------------------------------- патч 1: GGC ----
# Зачем (дизайн §2.5, патч 1; спец. §3.2 п.2, §6.8 C1). Forward вендора (dgl_modules.GatedGraphConv.forward) падает на
# графе без рёбер: минимум типов рёбер берётся у пустого тензора (при _n_etypes = 1 — KeyError: поля сообщений нет).
# Такой граф на пути — батч, в котором все молекулы без связей (C, O, [Na+].[Cl-], соль металла после круга InChI):
# одиночка после дробления E4, хвост условия, у inten — единственный фрагмент-корень (tests/test_icr_torture.py).
# Исключение внутри predict_mol делит батч (правило E4) и меняет состав соседних батчей, а значит, и их биты. Замена не
# падает: сообщения нулевые, каждый шаг — GRU от нулевого агрегата. На любом графе, где вендор (на нашем dglsub) не
# падает, результат побитно равен ему: те же примитивы в том же порядке — сборка строк источников, один Linear на
# рёбра каждого типа (форма GEMM E_i × _out_feats, §7 п.9), индексная запись в нули (E, _out_feats), index_add_ по
# приёмникам в нули (строки признаков, _out_feats), GRUCell. В ndata / edata ничего не пишется.
def ggc_forward(self, graph, feat, etypes=None):
    """GatedGraphConv.forward (спец. §3.2 п.2, шаги 1–7; §6.8 C1–C6). Атрибуты вендора: _out_feats, _n_steps,
    _n_etypes, linears, gru.

    etypes=None (на пути не встречается: GGNN всегда передаёт edata['e_ind']) — все рёбра типа 0 (дизайн §2.5 (г)).
    При _n_etypes = 1 это ровно быстрая ветка вендора: Linear на всех строках признаков, затем сборка по источникам —
    вендор там не падает, и требование побитного равенства действует; при _n_etypes > 1 — общее правило (Linear на
    собранных строках рёбер типа 0); при _n_etypes = 0 типов нет, сообщения нулевые."""
    _need_torch()
    out_feats = self._out_feats
    # шаг 1: дополнение нулями того же dtype до ширины _out_feats (ширина больше — ошибка torch, как у вендора, C4)
    feat = torch.cat([feat, feat.new_zeros((feat.shape[0], out_feats - feat.shape[1]))], -1)
    # шаг 2: концы рёбер в порядке eid, long
    src, dst = graph.edges()
    src, dst = src.long(), dst.long()
    n_edges, n_rows = int(src.shape[0]), int(feat.shape[0])
    dense = etypes is None and self._n_etypes == 1          # быстрая ветка вендора (только вне пути)
    # шаг 3: позиции рёбер каждого типа (nonzero по возрастанию eid) — один раз; пустые типы и типы вне
    # [0, _n_etypes) в набор не попадают (C2)
    groups = []
    if etypes is None:
        if self._n_etypes >= 1 and n_edges > 0 and not dense:
            groups.append((0, torch.arange(n_edges, device=src.device)))
    else:
        for i in range(self._n_etypes):
            pos = torch.nonzero(etypes == i, as_tuple=False).view(-1)
            if pos.numel() > 0:
                groups.append((i, pos))
    for _ in range(self._n_steps):
        if dense:
            msg = self.linears[0](feat)[src]
        else:
            # шаг 4: сообщения — нули dtype признаков (E × _out_feats); для каждого непустого типа один Linear на
            # собранные строки источников и индексная запись в строки его рёбер
            msg = feat.new_zeros((n_edges, out_feats))
            for i, pos in groups:
                msg[pos] = self.linears[i](feat[src[pos]])
        # шаг 5: агрегат — нули (строки признаков × _out_feats), index_add_ по оси 0 с индексом-приёмником (§6.7 M1)
        agg = feat.new_zeros((n_rows, out_feats))
        agg.index_add_(0, dst, msg)
        # шаг 6
        feat = self.gru(agg, feat)
    return feat     # шаг 7: признаки после последнего шага; граф не меняется


_mark(ggc_forward)


# ------------------------------------------------------------------------------------------- патч 2: pack ----
# Зачем (дизайн §2.5, патч 2; спец. §3.2 п.1, §7 п.14) — скорость. Функция вендора (nn_utils.pack_padded_tensor)
# синхронизирует хост на каждой строке (.item() длины) и склеивает срезы в цикле Python; во втором вызове
# joint_model.predict_mol строк столько, сколько фрагментов в батче (сотни). Бюджет ICE на скрытом прогоне — 5400 с при
# ожидаемых ~4100 с: замедление грозит статусом budget и падением ноутбука. Замена — одна булева маска (B, L)
# «позиция < длина своей строки»: те же элементы в том же порядке (побитно равна вендору при числе длин = B ≥ 1 и
# 0 ≤ длина ≤ L), одна синхронизация на весь вызов (выборка по маске) вместо B + 1.
def pack_padded_tensor(input, lengths):
    """Строки input[b, :lengths[b]], склеенные по b (спец. §3.2 п.1; §6.8 P1–P6). input — (B, L, …); lengths — список
    или тензор, приводится к long на устройстве input. Вне области пути — по маске: число длин ≠ B и вход с одной осью
    → IndexError; B = 0 без длин — пустой результат; длина < 0 — пустая строка; длина > L — вся строка."""
    _need_torch()
    lengths = torch.as_tensor(lengths, dtype=torch.int64, device=input.device)
    mask = torch.arange(input.shape[1], device=input.device)[None, :] < lengths[:, None]
    return input[mask]


_mark(pack_padded_tensor)


# ----------------------------------------------------------------------------------------------- install ----
def _is_ours(fn):
    return getattr(fn, PATCH_MARK, False)


def _remember(key, owner, fn):
    """VENDOR[key] ← fn, если для этого владельца (класс GGC / модуль nn_utils) функция вендора ещё не записана. Наша
    замена у незаписанного владельца — значит, функция вендора потеряна: ошибка, а не тихая подмена."""
    if _OWNERS.get(key) is owner:
        return
    if _is_ours(fn):
        raise RuntimeError(f'patches.install: у {owner!r} уже стоит замена icr, функция вендора {key} неизвестна')
    _OWNERS[key] = owner
    VENDOR[key] = fn


def install(vendor_ggc=False):
    """Ставит замены в загруженный вендор (дизайн §2.5) → значение meta['ggc']: 'icr' или 'vendor'.

    - патч 1: ms_pred.nn_utils.dgl_modules.GatedGraphConv.forward ← ggc_forward (атрибут класса: действует и на уже
      построенные модели); vendor_ggc=True — остаётся (или возвращается) forward вендора;
    - патч 2: ms_pred.nn_utils.pack_padded_tensor и ms_pred.nn_utils.nn_utils.pack_padded_tensor ← pack_padded_tensor
      (joint_model.predict_mol ищет функцию через пространство имён ms_pred.nn_utils в момент вызова).
    Исходные функции вендора сохраняются в VENDOR при первой установке для данного класса / модуля (после перезагрузки
    вендора — заново) и дальше не перезаписываются: обёртка, поставленная поверх замены, не будет принята за функцию
    вендора. Повторный вызов безопасен."""
    import ms_pred.nn_utils as nn_pkg
    import ms_pred.nn_utils.dgl_modules as dgl_modules
    import ms_pred.nn_utils.nn_utils as nn_mod
    ggc = dgl_modules.GatedGraphConv
    _remember('ggc_forward', ggc, ggc.__dict__['forward'])
    _remember('pack_padded_tensor', nn_mod, nn_mod.pack_padded_tensor)
    if vendor_ggc:
        ggc.forward = VENDOR['ggc_forward']
    else:
        ggc.forward = ggc_forward
    nn_mod.pack_padded_tensor = pack_padded_tensor
    nn_pkg.pack_padded_tensor = pack_padded_tensor
    return GGC_VENDOR if vendor_ggc else GGC_ICR


def _which(fns, key):
    if all(_is_ours(f) for f in fns):
        return GGC_ICR
    return GGC_VENDOR if key in VENDOR and all(f is VENDOR[key] for f in fns) else 'other'


def installed():
    """Что стоит в загруженном вендоре сейчас: {'ggc': …, 'pack': …}, значения 'icr' (замена), 'vendor' (функция
    вендора, записанная install) или 'other' (что-то третье, например обёртка; pack — если два имени расходятся). Для
    самопроверки и тестов."""
    import ms_pred.nn_utils as nn_pkg
    import ms_pred.nn_utils.dgl_modules as dgl_modules
    import ms_pred.nn_utils.nn_utils as nn_mod
    return {'ggc': _which([dgl_modules.GatedGraphConv.__dict__['forward']], 'ggc_forward'),
            'pack': _which([nn_pkg.pack_padded_tensor, nn_mod.pack_padded_tensor], 'pack_padded_tensor')}


# ------------------------------------------------------------------------------------ патч 3: кэш правил ----
# Зачем (дизайн §2.5, патч 3; спец. §2.8). Вендор при первом использовании таутомерных правил
# (chem_utils._get_tautomer_enumerator) пишет файл правил в platformdirs.user_cache_dir — ~/.cache или, на Kaggle, путь,
# который может оказаться в выходе кернела (мусор в /kaggle/working). Кроме того, с absent-заглушкой platformdirs
# (§2.3) функция вендора не работает вовсе: Path(заглушка) → TypeError, и каждая проверка SMILES отказывает. Замена
# кладёт файл в свежий каталог процесса под /tmp: в нём нет чужого файла правил (файл создаётся, только если его нет,
# поэтому старый файл другой версии подменил бы правила), каталог записываемый, platformdirs не нужен.
def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _cache_dir(base):
    global _CACHE_ROOT
    if _CACHE_ROOT is not None and os.path.isdir(_CACHE_ROOT) and os.access(_CACHE_ROOT, os.W_OK):
        return _CACHE_ROOT
    if base is None:
        base = CACHE_BASE if os.path.isdir(CACHE_BASE) else tempfile.gettempdir()
    if _inside(base, FORBIDDEN_CACHE_ROOT):
        raise ValueError(f'redirect_cache: каталог кэша под {FORBIDDEN_CACHE_ROOT} запрещён: {base}')
    root = tempfile.mkdtemp(prefix=f'{CACHE_PREFIX}{os.getpid()}_', dir=base)
    atexit.register(shutil.rmtree, root, True)
    _CACHE_ROOT = root
    return root


def user_cache_dir(appname=None, *args, **kwargs):
    """Замена platformdirs.user_cache_dir для вендора: <каталог процесса>/<appname> (прочие аргументы не нужны вендору
    и игнорируются). Каталог создаёт redirect_cache."""
    root = _CACHE_ROOT if _CACHE_ROOT is not None else _cache_dir(None)
    return os.path.join(root, appname) if appname else root


_mark(user_cache_dir)


def redirect_cache(base=None):
    """ms_pred.common.chem_utils.user_cache_dir ← user_cache_dir (патч 3) → каталог кэша процесса.

    Каталог — tempfile.mkdtemp под base (по умолчанию /tmp; под /kaggle/working — ValueError), свежий и записываемый,
    один на процесс (повторный вызов возвращает тот же), удаляется при выходе. Кэш функции правил вендора сбрасывается:
    если её успели вызвать до перенаправления, следующий вызов возьмёт файл из нового каталога."""
    root = _cache_dir(base)
    import ms_pred.common.chem_utils as chem_utils
    chem_utils.user_cache_dir = user_cache_dir
    enumerator = getattr(chem_utils, '_get_tautomer_enumerator', None)
    if enumerator is not None and hasattr(enumerator, 'cache_clear'):
        enumerator.cache_clear()
    return root


def cache_root():
    """Каталог кэша правил процесса или None, если redirect_cache не вызывался (для строки лога раннера)."""
    return _CACHE_ROOT
