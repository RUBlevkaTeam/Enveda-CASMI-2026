"""CLI и модульный API раннера GLACIER (docs/glr-spec.md §1, §3): окружение (site колёс, вендор, RDKit), загрузка модели
с пином чекпойнта, main() — in.json → out.json + out.json.meta.json.

Фасад gl_runner.py (facade.py) отдаёт имена этого модуля: CLI `python gl_runner.py PKG INP OUT [опции]` и API для
встроенного драйвера N1 (кортеж NEED, §1.8). Уровень модуля — только stdlib, numpy и модули пакета без torch (.kernels,
.conds, .peaks, .core, .pins): фасад грузится в процессе ноутбука, где torch и RDKit не трогаются, а имя casmi занято
чужим пакетом (§1.9). torch, RDKit, вендор и linsat подключаются внутри setup_env, load_model, set_linsat и main.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import warnings

from .conds import SUM_CE, ce_bucket, instr_token, is_covered, spectrum_ce
from .core import (_CANON, Featurizer, Predictor, build_plans, canon, molecule_jobs, molecule_plan, score_all,
                   score_molecule, smiles_ok)
from .kernels import HAVE_NUMBA, entropy_sim, prep_query
from .peaks import ENTW, FLOOR, POWER, PPM, TOL, TOPK, merge, post, prep_spectrum
from .pins import DEFAULT_LINSAT, GLR_CKPT_SHA256

__all__ = [
    # кортеж NEED драйвера N1 (§1.8)
    'setup_env', 'load_model', 'Predictor', 'smiles_ok', '_CANON', 'molecule_jobs', 'score_molecule', 'prep_spectrum',
    'prep_query', 'entropy_sim', 'merge', 'post', 'ce_bucket', 'spectrum_ce', 'is_covered', 'instr_token', 'SUM_CE',
    'FLOOR', 'TOPK', 'POWER', 'ENTW', 'TOL', 'PPM', 'write_json', 'Log',
    # прочее
    'HAVE_NUMBA', 'DEFAULT_LINSAT', 'GLR_CKPT_SHA256', 'set_linsat', 'canon', 'Featurizer', 'molecule_plan',
    'build_plans', 'score_all', 'find_wheels', 'install_site', 'parse', 'main',
]

RUNNER = 'casmi-glr'
RDKIT_REQ = '2025.03'                      # префикс требуемой версии RDKit (без --any-rdkit)
SITE_MARKER = '.ice_site_ok'               # маркер готового site: имена колёс каталога через '\n'
WHEEL_PATTERNS = ('*.whl.ice', '*.whl')
KAGGLE_WHEELS = '/kaggle/input/**/casmi26-iceberg/**/wheels'
STAGE_DIR = '.wheels'                      # <site>/.wheels: колёса без суффикса .ice на время установки
# pip: офлайн, без зависимостей и компиляции, с обновлением — флаги _claw_preseed_site ноутбука c16 без -q
PIP_INSTALL = ('install', '--no-index', '--no-deps', '--no-compile', '--disable-pip-version-check', '--upgrade')
PIP_TAIL = 2000                            # хвост вывода pip в тексте исключения
RELOAD_ROOTS = ('rdkit', 'ms_pred', 'LinSATNet', 'dgl', 'torch_scatter')    # setup_env выгружает их до импорта
REPLACED = ('dgl', 'pygmtools', 'pytorch_lightning', 'torch_scatter')       # свои замены пакетов из msp (для лога)
GIB = float(1 << 30)                       # max_mem_gb: байты → ГиБ
LOADS_NAME = 'glr_loads.jsonl'             # журнал загрузок модели рядом с фасадом (читает fuse.loads_audit)
CUBLAS_CFG = ':4096:8'
ERR_TAIL = 3000                            # хвост traceback в errors при status error
BAD_INPUT_CHARS = 500
LOG_TAIL = 40
LOAD_INFO: dict = {}                       # последняя загрузка модели в процессе: ckpt, ckpt_sha256, linsat (для meta)


# ------------------------------------------------------------------------------------------------- лог, JSON ----
class Log:
    """Лог прогона: log(*args) — строка с временем от создания в .lines и (если не quiet) в stderr; .t0 — time.time()
    в момент создания."""

    def __init__(self, quiet=False):
        self.t0 = time.time()
        self.lines = []
        self.quiet = quiet

    def __call__(self, *args):
        text = ' '.join(map(str, args))
        self.lines.append('[glr %7.1fs] %s' % (time.time() - self.t0, text))
        if self.quiet:
            return
        sys.stderr.write(self.lines[-1] + '\n')
        sys.stderr.flush()


def write_json(path, obj):
    """Атомарная запись (§1.5): json.dump (allow_nan=False, прочие умолчания) во временный файл того же каталога с pid в
    имени, затем os.replace на path."""
    path = os.fspath(path)
    tmp = f'{path}.tmp{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(obj, f, allow_nan=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- окружение ----
def wheel_files(d):
    """*.whl.ice и *.whl каталога, по возрастанию полного пути."""
    return sorted(p for pat in WHEEL_PATTERNS for p in glob.glob(os.path.join(d, pat)))


def _wheel_dirs(a):
    yield a.wheels
    yield os.path.join(os.path.abspath(a.pkg), 'wheels')
    yield os.environ.get('GL_WHEELS')
    yield from sorted(glob.glob(KAGGLE_WHEELS, recursive=True), key=len)


def find_wheels(a):
    """Каталог колёс (§3.2): первый существующий с хотя бы одним *.whl.ice / *.whl среди a.wheels, <pkg>/wheels,
    $GL_WHEELS, каталогов casmi26-iceberg/**/wheels в /kaggle/input (по длине пути) → путь или None."""
    for d in _wheel_dirs(a):
        if d and os.path.isdir(d) and wheel_files(d):
            return d
    return None


def _staged_name(path):
    """Имя колеса в каталоге установки: завершающее .ice отрезается (pip ставит только *.whl)."""
    base = os.path.basename(path)
    return base[:-4] if base.endswith('.ice') else base


def _read_marker(path):
    """Текст маркера site целиком (текстовое чтение) или None, если файла нет."""
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def install_site(a, site, log):
    """Готовит site колёс (§3.2). Маркер <site>/.ice_site_ok = базовые имена колёс (суффикс .ice сохраняется) через
    '\\n' без завершающего перевода строки. Нет колёс: маркер есть → site как есть, нет → исключение. Колёса есть:
    маркер совпал → pip не вызывается; иначе офлайн-установка pip в site и новый маркер."""
    marker = os.path.join(site, SITE_MARKER)
    src_dir = find_wheels(a)
    if src_dir is None:
        if not os.path.exists(marker):
            raise RuntimeError(f'no wheels (--wheels, <pkg>/wheels, $GL_WHEELS, casmi26-iceberg) and no ready site '
                               f'{site}')
        log(f'no wheels; reusing site with a marker: {site}')
        return
    listing = wheel_files(src_dir)
    want = '\n'.join(map(os.path.basename, listing))
    if _read_marker(marker) == want:
        log(f'site ready (marker matches): {site}')
        return
    staging = os.path.join(site, STAGE_DIR)
    os.makedirs(staging, exist_ok=True)
    targets = [os.path.join(staging, _staged_name(w)) for w in listing]
    for src, dst in zip(listing, targets):
        shutil.copyfile(src, dst)
    log(f'installing {len(targets)} wheels from {src_dir} into {site}')
    proc = subprocess.run([sys.executable, '-m', 'pip', *PIP_INSTALL, '--target', site, *targets],
                          text=True, stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
    if proc.returncode:
        tail = (proc.stdout or '')[-PIP_TAIL:]
        raise RuntimeError(f'pip install into {site} failed (rc {proc.returncode}): {tail}')
    shutil.rmtree(staging, ignore_errors=True)
    with open(marker, 'w', encoding='utf-8') as fh:
        fh.write(want)
    log(f'site installed: {site}')


def _site_dir(site):
    """abspath site колёс или None — значение 'none' в любом регистре (текущее окружение). Не строка (в том числе None)
    — исключение, то есть status error, как у эталона."""
    return None if site.lower() == 'none' else os.path.abspath(site)


def _unload(roots):
    """Выгрузить из sys.modules модули с корнями roots (сами корни и подмодули)."""
    for name in [n for n in sys.modules if n.partition('.')[0] in roots]:
        del sys.modules[name]


def setup_env(a, log):
    """Окружение раннера (§3.1) → версия RDKit. Читает только a.pkg, a.site, a.wheels, a.any_rdkit; log — callable.

    site (не 'none'): install_site, abspath(site) — в начало sys.path (повторные вхождения убираются). Затем всегда
    (и без site) выгружаются уже загруженные rdkit, ms_pred, LinSATNet, dgl, torch_scatter — RDKit приходит из site,
    вендор и замены загружаются заново. Вендор ms-pred / LinSATNet с заменами отсутствующих зависимостей
    (msp.load(inference=True): модули графиков и тюнинга ms-pred — пустые), фильтры SyntaxWarning / DeprecationWarning,
    import rdkit и проверка версии 2025.03 (кроме any_rdkit)."""
    site = _site_dir(a.site)
    if site is not None:
        install_site(a, site, log)
        sys.path[:] = [site, *(p for p in sys.path if p != site)]
    _unload(RELOAD_ROOTS)
    importlib.invalidate_caches()
    warnings.filterwarnings('ignore', category=SyntaxWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    from . import msp
    msp.load(inference=True)
    absent = sorted(k for k, m in sys.modules.items()           # метка в __dict__: не ловить модули с __getattr__
                    if '.' not in k and getattr(m, '__dict__', {}).get('__casmi_absent__', False))
    ours = [k for k in REPLACED if getattr(sys.modules.get(k), '__file__', None) is None]
    log(f'stubbed (absent) modules: {absent}; own replacements: {ours}')
    import rdkit
    if not a.any_rdkit and not rdkit.__version__.startswith(RDKIT_REQ):
        raise RuntimeError(f'RDKit {rdkit.__version__} loaded from {rdkit.__file__}; need {RDKIT_REQ}.* '
                           f'(or --any-rdkit)')
    return rdkit.__version__


# ---------------------------------------------------------------------------------------------------- модель ----
def set_linsat(name):
    """Ставит вариант LinSAT в загруженный joint_model вендора (glr/linsat.py; torch импортируется только здесь)
    → функция."""
    from .linsat import set_linsat as _set
    return _set(name)


def _numba_version():
    if not HAVE_NUMBA:
        return None
    return _dist_version('numba')


def _dist_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def cpu_model():
    try:
        with open('/proc/cpuinfo', encoding='utf-8', errors='replace') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine() or None


def align_onehot(common, sd):
    """Выравнивание таблиц one-hot вендора под чекпойнт (§3.6 п.5) — до создания модели, глобально для процесса:
    instrument_embedder из 2 строк при большей таблице → в instrument2onehot_pos остаются {Orbitrap: 0, QTOF: 1};
    иное расхождение числа строк с числом различных индексов таблицы (прибор, аддукт) — исключение."""
    tab = common.instrument2onehot_pos
    emb = sd.get('instrument_embedder')
    if emb is not None and emb.shape[0] != len(set(tab.values())):
        if emb.shape[0] != 2:
            raise ValueError(f'instrument_embedder has {emb.shape[0]} rows, vendor table {tab}')
        for k in [k for k, v in tab.items() if v >= 2]:
            del tab[k]
    emb = sd.get('adduct_embedder')
    if emb is not None and emb.shape[0] != len(set(common.ion2onehot_pos.values())):
        raise ValueError(f'adduct_embedder has {emb.shape[0]} rows, vendor table has '
                         f'{len(set(common.ion2onehot_pos.values()))} adduct indices')


def _record_load(pkg, info, log):
    """Строка журнала загрузок <pkg>/glr_loads.jsonl (аудит процессов, в том числе N1); ошибки записи игнорируются."""
    row = {'pid': os.getpid(), 'linsat': info.get('linsat'), 'ckpt_sha256': info.get('ckpt_sha256'),
           'numba': _numba_version(), 'cpu': cpu_model()}
    try:
        with open(os.path.join(pkg, LOADS_NAME), 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
    except Exception as e:
        log(f'load journal not written: {e!r}')


def load_model(pkg, dev, log, ckpt=None, linsat=None, expect_sha=None):
    """GLACIER из чекпойнта (§3.6) → модель на dev (eval, параметры заморожены, _predict_prepared).

    ckpt по умолчанию <pkg>/ckpt/glacier.pt; sha256 файла обязан равняться expect_sha (по умолчанию пин
    GLR_CKPT_SHA256; другое значение — только для тестов на крошечном чекпойнте). torch.load(map_location='cpu',
    weights_only=True); гиперпараметры без ключей на '_'; выравнивание таблиц one-hot; JointModel(**hp), строгий
    load_state_dict. Вариант LinSAT (linsat or DEFAULT_LINSAT) ставится всегда и сверяется по идентичности функции;
    неизвестное имя — исключение до загрузки весов. Загрузка дописывается в <pkg>/glr_loads.jsonl."""
    ckpt = ckpt or os.path.join(pkg, 'ckpt', 'glacier.pt')
    name = linsat or DEFAULT_LINSAT
    LOAD_INFO.clear()
    LOAD_INFO['ckpt'] = os.path.abspath(ckpt)
    sha = sha256_file(ckpt)
    LOAD_INFO['ckpt_sha256'] = sha
    want = expect_sha or GLR_CKPT_SHA256
    if sha != want:
        raise RuntimeError(f'checkpoint {ckpt}: sha256 {sha} != pinned {want}')
    import torch
    from . import linsat as lin
    if name not in lin.VARIANTS:
        raise KeyError(f'unknown LinSAT variant {name!r}; known: {", ".join(lin.VARIANTS)}')
    common = importlib.import_module('ms_pred.common')
    jm = importlib.import_module('ms_pred.glacier.joint_model')
    obj = torch.load(ckpt, map_location='cpu', weights_only=True)
    hp = {k: v for k, v in obj['hyper_parameters'].items() if not str(k).startswith('_')}
    sd = obj['state_dict']
    align_onehot(common, sd)
    model = jm.JointModel(**hp)
    model.load_state_dict(sd, strict=True)
    model = model.to(dev)
    model.eval()
    model.freeze()
    model._predict_prepared = True
    fn = set_linsat(name)
    if sys.modules[lin.JOINT_MODEL].linsat_layer is not fn or fn is not lin.VARIANTS[name]:
        raise RuntimeError(f'LinSAT variant {name!r} is not installed in {lin.JOINT_MODEL}')
    LOAD_INFO['linsat'] = name
    n_par = sum(p.numel() for p in model.parameters())
    log(f'GLACIER loaded: {n_par:,} params, linsat={name}, ckpt sha256 {sha[:12]}')
    _record_load(pkg, LOAD_INFO, log)
    return model


# ------------------------------------------------------------------------------------------------------- CLI ----
def _own_options():
    """Наши опции сверх эталона: только полное имя (allow_abbrev=False) — их префиксы (--l, --ckpt-) не становятся
    допустимыми сокращениями, и разбор опций эталона, включая его сокращения, не меняется."""
    own = argparse.ArgumentParser(prog='gl_runner.py', add_help=False, allow_abbrev=False)
    own.add_argument('--linsat', default=None)
    own.add_argument('--ckpt-sha', default=None)   # только тесты: пин крошечного чекпойнта
    return own


def parse(argv=None):
    """Аргументы CLI (§1.1). Сначала отделяются наши --linsat / --ckpt-sha (точное имя), остальное разбирает парсер с
    набором опций эталона; ошибка разбора — SystemExit(2)."""
    mine, rest = _own_options().parse_known_args(sys.argv[1:] if argv is None else argv)
    a = _reference_parser().parse_args(rest)
    a.linsat, a.ckpt_sha = mine.linsat, mine.ckpt_sha
    return a


def _reference_parser():
    ap = argparse.ArgumentParser(prog='gl_runner.py', description='GLACIER candidate scoring (casmi-glr runner)',
                                 epilog=f'--linsat NAME: LinSAT variant (default {DEFAULT_LINSAT}); full name only')
    ap.add_argument('pkg', help='package dir (ckpt/glacier.pt, wheels/)')
    ap.add_argument('inp', help='in.json: [{mid, cands, spectra}]')
    ap.add_argument('out', help='out.json (+ out.json.meta.json)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--budget', type=float, default=0.0, help='wall-clock budget of the whole run, s (<= 0: none)')
    ap.add_argument('--site', default=os.environ.get('ICE_SITE', '/tmp/ice_site'),
                    help="offline wheel site ('none': current environment)")
    ap.add_argument('--wheels', default=None)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--chunk-jobs', type=int, default=3000)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--memfrac', type=float, default=0.0)
    ap.add_argument('--nondeterministic', action='store_true')
    ap.add_argument('--any-rdkit', action='store_true')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--quiet', action='store_true')
    return ap


def _read_input(path):
    """in.json → (молекулы, all-null out). Не список словарей — ошибка входа (строже эталона, §1.2 / §8)."""
    with open(path, 'rb') as f:
        mols = json.load(f)
    if not isinstance(mols, list) or not all(isinstance(m, dict) for m in mols):
        raise ValueError(f'in.json must be a list of molecule objects, got {type(mols).__name__}')
    out = {}
    for m in mols:
        out[str(m.get('mid'))] = dict.fromkeys(m.get('cands') or [])
    return mols, out


def _provenance(meta):
    """Наши ключи meta (после log_tail): раннер, вариант LinSAT, sha чекпойнта, numba / llvmlite, CPU, PL."""
    torch = sys.modules.get('torch')
    cap = None
    if torch is not None:
        try:
            cap = torch.backends.cpu.get_cpu_capability()
        except Exception:
            cap = None
    pl = sys.modules.get('pytorch_lightning')
    meta.update(runner=RUNNER, linsat=LOAD_INFO.get('linsat'), ckpt_sha256=LOAD_INFO.get('ckpt_sha256'),
                numba=_numba_version(), llvmlite=_dist_version('llvmlite') if HAVE_NUMBA else None,
                cpu_model=cpu_model(), torch_cpu_capability=cap,
                pl=None if pl is None else (getattr(pl, '__version__', None) or 'casmi.glft.msp stub'))


def _torch_runtime(a, meta, log):
    """torch после setup_env (§1.5 п.5, §3.8) → (torch, устройство). В meta — версия torch и фактическое устройство
    (cuda* без CUDA → cpu); затем --threads, --memfrac (только cuda*) и, без --nondeterministic, детерминизм."""
    import torch
    meta['torch'] = torch.__version__
    wanted = a.device
    usable = torch.cuda.is_available() if wanted.startswith('cuda') else True
    dev = wanted if usable else 'cpu'
    if dev != wanted:
        log(f'{wanted} unavailable -> cpu')
    meta['device'] = dev
    n_threads = a.threads
    if n_threads > 0:
        torch.set_num_threads(n_threads)
    if a.memfrac > 0 and dev.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.memfrac)
    if not a.nondeterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch, dev


def _pred_stats(pred, n_bad):
    """Статистика конца прогона (§2.13) — ключи meta 13–19 в порядке §1.4; pred_per_s — по неокруглённому t_pred."""
    secs = pred.t_pred
    rate = pred.n_pred / max(secs, 1e-9)
    return {'n_pred': pred.n_pred, 'n_pred_fail': pred.n_fail, 'n_feat_fail': pred.n_feat_fail,
            't_pred': round(secs, 2), 'n_bad_smiles': n_bad, 'pred_per_s': round(rate, 2), 'bs_final': pred.bs}


def main(argv=None):
    """Прогон раннера (§1.5) → код выхода: 0 (ok / budget / error / bad_input), 2 — не удалась финальная запись при
    error. Ошибка разбора аргументов — SystemExit(2) argparse, файлы не пишутся; не удалась запись при bad_input —
    исключение (в CLI код 1 с traceback, как у эталона)."""
    a = parse(argv)
    deterministic = not a.nondeterministic
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', CUBLAS_CFG)   # до любого импорта torch
    log = Log(a.quiet)
    t_start = time.time()
    deadline = t_start + a.budget if a.budget > 0 else math.inf     # budget NaN / ≤ 0 — без дедлайна
    meta_path = a.out + '.meta.json'
    meta = dict(model='glacier', status='error', n_mols=0, n_mols_scored=0, n_mols_covered=0, n_cands=0, n_scored=0,
                errors=[])
    LOAD_INFO.clear()
    try:
        mols, out = _read_input(a.inp)
    except Exception as e:
        meta.update(status='bad_input', errors=[f'bad input {a.inp}: {e!r}'[:BAD_INPUT_CHARS]])
        log('bad input:', repr(e)[:300])
        write_json(a.out, {})
        write_json(meta_path, meta)
        return 0
    meta['n_mols'] = len(out)
    meta['n_cands'] = sum(len(v) for v in out.values())
    write_json(a.out, out)                                        # запись 1: all-null до настройки окружения
    try:
        meta['rdkit'] = setup_env(a, log)
        torch, dev = _torch_runtime(a, meta, log)
        model = load_model(os.path.abspath(a.pkg), dev, log, ckpt=a.ckpt, linsat=a.linsat, expect_sha=a.ckpt_sha)
        meta['t_load'] = round(time.time() - t_start, 2)
        pred = Predictor(model, dev, a.bs, log)
        log(f'model loaded on {dev} (rdkit {meta["rdkit"]}, torch {torch.__version__}, numba {HAVE_NUMBA}, '
            f'threads {torch.get_num_threads()})')
        plans = build_plans(mols, meta['errors'])
        meta['n_mols_covered'] = sum(1 for p in plans.values() if p)
        finished, n_bad = score_all(mols, plans, pred, out, meta, chunk_jobs=a.chunk_jobs, deadline=deadline,
                                    save=lambda: write_json(a.out, out), log=log)
        meta.update(_pred_stats(pred, n_bad))
        if dev.startswith('cuda'):
            peak = torch.cuda.max_memory_allocated()
            meta['max_mem_gb'] = round(peak / GIB, 2)
        meta['status'] = 'ok' if finished else 'budget'
    except BaseException as e:                                    # и KeyboardInterrupt / SystemExit: статус error
        meta['status'] = 'error'
        meta['errors'].append(traceback.format_exc()[-ERR_TAIL:])
        log('ERROR', repr(e)[:300])
    meta['seconds'] = round(time.time() - t_start, 2)
    meta['log_tail'] = log.lines[-LOG_TAIL:]
    _provenance(meta)
    try:
        write_json(a.out, out)
        write_json(meta_path, meta)
    except Exception as e:
        log('cannot write output:', repr(e))
        return 2
    log('status', meta['status'], {k: meta[k] for k in ('n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands',
                                                        'n_scored')})
    return 0


if __name__ == '__main__':
    sys.exit(main())
