"""CLI и модульный API раннера ICEBERG (docs/icr-spec.md §1, §2.1–2.4, §2.9, §3.1; docs/icr-design.md §2.3): site колёс,
окружение (вендор ms-pred 708148c2, замены DGL / torch_scatter, RDKit), загрузка моделей с пинами чекпойнтов, main() —
in.json → out.json + out.json.meta.json.

Фасад icr_runner.py (facade.py) отдаёт имена этого модуля; CLI: python icr_runner.py PKG INP OUT [опции]. Уровень
модуля — только stdlib, numpy и модули пакета без torch (.core, .pins, _glr): фасад грузится до настройки окружения, и
CUBLAS_WORKSPACE_CONFIG должен встать раньше импорта torch. torch, RDKit, loader / dglsub / tscatter / patches и вендор
подключаются внутри setup_env, load_models и main.

Переиспользуется без изменений (дизайн §2.1): атомарная запись, список колёс и маркер site, выгрузка модулей,
_torch_runtime, провенанс (_glr.api), план и цикл чанков (_glr.core.build_plans / score_all). Своё: чтение входа и
построение all-null out (§1.2: код 1 без файлов на неподходящем верхнем уровне), финал внутри защищённой области с
повтором при сбое записи (§1.5 п.7–8), ключи meta без model / n_feat_fail / bs_final.
"""
from __future__ import annotations

import argparse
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

from . import core, pins
from ._glr.api import (BAD_INPUT_CHARS, CUBLAS_CFG, ERR_TAIL, GIB, LOG_TAIL, PIP_INSTALL, PIP_TAIL, SITE_MARKER,
                       STAGE_DIR, _dist_version, _numba_version, _read_marker, _site_dir, _staged_name, _torch_runtime,
                       _unload, cpu_model, sha256_file, wheel_files, write_json)
from ._glr.core import build_plans, score_all
from ._glr.kernels import HAVE_NUMBA

__all__ = ['parse', 'prepare_site', 'setup_env', 'load_models', 'main', 'write_json', 'Log', 'HAVE_NUMBA']

RUNNER = 'casmi-icr'
PROG = 'icr_runner.py'
RDKIT_REQ = '2025.03'                      # префикс требуемой версии RDKit (без --any-rdkit)
WHEELS_DIR = 'wheels'                      # колёса — только <abspath(PKG)>/wheels (§2.1)
CKPT_DIR = 'ckpt'                          # <PKG>/ckpt/gen.pt, <PKG>/ckpt/inten.pt (§3.1)
VENDOR_DIR = 'vendor'                      # icr/vendor: корень ms_pred 708148c2 (дизайн §1.1)
# setup_env выгружает эти корни до загрузки вендора (дизайн §2.3 п.3): RDKit приходит из site, вендор и замены — заново
RELOAD_ROOTS = ('rdkit', 'dgl', 'torch_scatter', 'ms_pred', 'pytorch_lightning', 'pygmtools')
LOADS_NAME = 'icr_loads.jsonl'             # журнал загрузок моделей рядом с фасадом (читает fuse.loads_audit)
# защитные проверки по атрибутам построенных моделей (наше расширение, §3.1; дизайн §2.3 п.5)
MODEL_ATTRS = (('mpnn_type', 'GGNN'), ('root_encode', 'gnn'), ('pool_op', 'avg'), ('set_layers', 0))
DGL_NAME, SCATTER_NAME = 'icr.dglsub', 'icr.tscatter'      # meta: чьи замены DGL / torch_scatter стоят
LOG_LINE_CHARS = 300
LOAD_INFO: dict = {}                       # последняя загрузка моделей в процессе: sha чекпойнтов, ggc (для meta)


# ------------------------------------------------------------------------------------------------------- лог ----
class Log:
    """Лог прогона: log(*args) — строка с временем от создания в .lines и (если не quiet) в stderr; .t0 — time.time()
    в момент создания."""

    def __init__(self, quiet=False):
        self.t0 = time.time()
        self.lines = []
        self.quiet = quiet

    def __call__(self, *args):
        text = ' '.join(map(str, args))
        self.lines.append('[icr %7.1fs] %s' % (time.time() - self.t0, text))
        if self.quiet:
            return
        sys.stderr.write(self.lines[-1] + '\n')
        sys.stderr.flush()


# ------------------------------------------------------------------------------------------------- окружение ----
def prepare_site(pkg_dir, site_dir, log):
    """Site колёс (§2.1). Колёса — только <abspath(pkg_dir)>/wheels (*.whl.ice и *.whl по полному пути); маркер
    <site>/.ice_site_ok = базовые имена колёс (суффикс .ice сохраняется) через '\\n' без завершающего перевода строки.

    Маркер есть и равен want → site готов, pip не вызывается (и при пустом списке, если маркер — пустая строка). Колёс
    нет, а маркер не совпал или отсутствует → исключение. Иначе колёса копируются в <site>/.wheels без суффикса .ice,
    строка лога, pip текущим интерпретатором (PIP_INSTALL, --target site, колёса по порядку; вывод одним потоком);
    ненулевой код → исключение с хвостом вывода PIP_TAIL; затем .wheels удаляется (ошибки игнорируются) и пишется
    маркер."""
    src_dir = os.path.join(os.path.abspath(pkg_dir), WHEELS_DIR)
    listing = wheel_files(src_dir)
    marker = os.path.join(site_dir, SITE_MARKER)
    want = '\n'.join(map(os.path.basename, listing))
    if _read_marker(marker) == want:
        log(f'site ready (marker matches): {site_dir}')
        return
    if not listing:
        raise RuntimeError(f'no wheels in {src_dir} and the site marker of {site_dir} does not match')
    staging = os.path.join(site_dir, STAGE_DIR)
    os.makedirs(staging, exist_ok=True)
    targets = [os.path.join(staging, _staged_name(w)) for w in listing]
    for src, dst in zip(listing, targets):
        shutil.copyfile(src, dst)
    log(f'installing {len(targets)} wheels from {src_dir} into {site_dir}')
    proc = subprocess.run([sys.executable, '-m', 'pip', *PIP_INSTALL, '--target', site_dir, *targets],
                          text=True, stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
    if proc.returncode:
        tail = (proc.stdout or '')[-PIP_TAIL:]
        raise RuntimeError(f'pip install into {site_dir} failed (rc {proc.returncode}): {tail}')
    shutil.rmtree(staging, ignore_errors=True)
    with open(marker, 'w', encoding='utf-8') as fh:
        fh.write(want)
    log(f'site installed: {site_dir}')


def vendor_root():
    """Каталог icr/vendor рядом с этим модулем (abspath без раскрытия симлинков, как его видит импорт)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), VENDOR_DIR)


def setup_env(a, log):
    """Окружение раннера (§2.2–2.4; дизайн §2.3) → версия RDKit. Читает a.pkg, a.site, a.any_rdkit, a.icr_stub_pl.

    1. site (не 'none' в любом регистре) — prepare_site;
    2. sys.path = [icr/vendor, site, остальное…] без повторов;
    3. выгрузка корней RELOAD_ROOTS, invalidate_caches;
    4. предупреждения SyntaxWarning / DeprecationWarning игнорируются;
    5. loader.load_iceberg: наши dgl / torch_scatter, absent-заглушки ровно четырёх корней, плейсхолдеры, путь ICEBERG
       вендора, перенаправление кэша правил таутомеров (при --icr-stub-pl — ещё заглушка PL); строка лога со списком
       заглушённых корней (всегда, и с пустым списком);
    6. import rdkit; без --any-rdkit версия обязана начинаться с 2025.03."""
    site = _site_dir(a.site)
    if site is not None:
        prepare_site(a.pkg, site, log)
    root = vendor_root()
    head = [root] + ([site] if site is not None else [])
    sys.path[:] = head + [p for p in sys.path if p not in head]
    _unload(RELOAD_ROOTS)
    importlib.invalidate_caches()
    warnings.filterwarnings('ignore', category=SyntaxWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    from . import loader, patches
    stubbed = loader.load_iceberg(root, stub_pl=a.icr_stub_pl)
    log(f'stubbed (absent) modules: {stubbed}')
    log(f'tautomer rules cache dir: {patches.cache_root()}')
    import rdkit
    if not a.any_rdkit and not rdkit.__version__.startswith(RDKIT_REQ):
        raise RuntimeError(f'RDKit {rdkit.__version__} loaded from {rdkit.__file__}; need {RDKIT_REQ}.* '
                           f'(or --any-rdkit)')
    return rdkit.__version__


# ---------------------------------------------------------------------------------------------------- модели ----
def _check_built(name, model):
    """Проверки по атрибутам построенной модели (а не по hp: так ловятся подставленные умолчания, например
    mpnn_type='PNA' у IntenGNN) → исключение при расхождении."""
    bad = {attr: getattr(model, attr, None) for attr, want in MODEL_ATTRS if getattr(model, attr, None) != want}
    if bad:
        raise ValueError(f'{name}: built model {bad} != required {dict(MODEL_ATTRS)}')


def _record_load(pkg, row, log):
    """Строка журнала загрузок <pkg>/icr_loads.jsonl (аудит процессов); ошибки записи только логируются."""
    try:
        with open(os.path.join(pkg, LOADS_NAME), 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
    except Exception as e:
        log(f'load journal not written: {e!r}')


def load_models(pkg, dev, log, gen_sha=None, inten_sha=None, vendor_ggc=False):
    """ICEBERG из двух чекпойнтов (§3.1; дизайн §2.3) → JointModel на dev в режиме eval.

    Для (gen, FragGNN) и (inten, IntenGNN): sha256 файла <pkg>/ckpt/<name>.pt равен пину pins.ICR_*_SHA256 (gen_sha /
    inten_sha подменяют пин — только для тестов); torch.load(map_location='cpu', weights_only=True) →
    {hyper_parameters, state_dict}; ключи hp на '_' — исключение (не фильтр); класс(**hp), load_state_dict(strict=True);
    проверки атрибутов построенной модели (MODEL_ATTRS). Затем JointModel(gen, inten).to(dev).eval(),
    patches.install(vendor_ggc) (замены GGC и pack; vendor_ggc — диагностика --icr-vendor-ggc) и строка в
    <pkg>/icr_loads.jsonl."""
    import torch
    from . import patches
    gen_model = importlib.import_module('ms_pred.iceberg.gen_model')
    inten_model = importlib.import_module('ms_pred.iceberg.inten_model')
    joint_model = importlib.import_module('ms_pred.iceberg.joint_model')
    LOAD_INFO.clear()
    built = {}
    for name, cls, pin in (('gen', gen_model.FragGNN, gen_sha or pins.ICR_GEN_SHA256),
                           ('inten', inten_model.IntenGNN, inten_sha or pins.ICR_INTEN_SHA256)):
        path = os.path.join(pkg, CKPT_DIR, f'{name}.pt')
        sha = sha256_file(path)
        LOAD_INFO[f'{name}_sha256'] = sha
        if sha != pin:
            raise RuntimeError(f'checkpoint {path}: sha256 {sha} != pinned {pin}')
        obj = torch.load(path, map_location='cpu', weights_only=True)
        hp, sd = obj['hyper_parameters'], obj['state_dict']
        private = sorted(str(k) for k in hp if str(k).startswith('_'))
        if private:
            raise ValueError(f'checkpoint {path}: hyper_parameters keys starting with "_": {private}')
        model = cls(**hp)
        model.load_state_dict(sd, strict=True)
        _check_built(name, model)
        built[name] = model
    model = joint_model.JointModel(built['gen'], built['inten']).to(dev).eval()
    ggc = patches.install(vendor_ggc)
    LOAD_INFO['ggc'] = ggc
    n_par = {k: sum(p.numel() for p in m.parameters()) for k, m in built.items()}
    log(f'ICEBERG loaded: gen {n_par["gen"]:,} / inten {n_par["inten"]:,} params, ggc={ggc}, '
        f'sha256 gen {LOAD_INFO["gen_sha256"][:12]} inten {LOAD_INFO["inten_sha256"][:12]}')
    _record_load(pkg, {'pid': os.getpid(), 'gen_sha256': LOAD_INFO['gen_sha256'],
                       'inten_sha256': LOAD_INFO['inten_sha256'], 'ggc': ggc, 'pl': _pl_version(),
                       'numba': _numba_version(), 'cpu': cpu_model()}, log)
    return model


# ------------------------------------------------------------------------------------------------------- CLI ----
def _own_options():
    """Наши опции сверх эталона: только полное имя (allow_abbrev=False). Ни одна не делит префикс с опцией эталона,
    поэтому сокращения эталона (--chunk, --any, --dev; неоднозначное --b) не меняются."""
    own = argparse.ArgumentParser(prog=PROG, add_help=False, allow_abbrev=False)
    own.add_argument('--gen-sha', default=None)          # только тесты: пин крошечного чекпойнта gen
    own.add_argument('--inten-sha', default=None)        # только тесты: пин крошечного чекпойнта inten
    own.add_argument('--icr-stub-pl', action='store_true')       # диагностика: заглушка PL вместо настоящего
    own.add_argument('--icr-vendor-ggc', action='store_true')    # диагностика: forward GGC вендора
    return own


def _reference_parser():
    ap = argparse.ArgumentParser(prog=PROG, description='ICEBERG candidate scoring (casmi-icr runner)',
                                 epilog='own options (full name only): --gen-sha, --inten-sha (tests), --icr-stub-pl, '
                                        '--icr-vendor-ggc (diagnostics)')
    ap.add_argument('pkg', help='package dir (ckpt/gen.pt, ckpt/inten.pt, wheels/)')
    ap.add_argument('inp', help='in.json: [{mid, cands, spectra}]')
    ap.add_argument('out', help='out.json (+ out.json.meta.json)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--budget', type=float, default=0.0, help='wall-clock budget of the whole run, s (<= 0: none)')
    ap.add_argument('--site', default=os.environ.get('ICE_SITE', '/tmp/ice_site'),
                    help="offline wheel site ('none': current environment)")
    ap.add_argument('--bs', type=int, default=96)
    ap.add_argument('--chunk-jobs', type=int, default=3000)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--memfrac', type=float, default=0.0)
    ap.add_argument('--nondeterministic', action='store_true')
    ap.add_argument('--any-rdkit', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    return ap


def parse(argv=None):
    """Аргументы CLI (§1.1). Сначала отделяются наши опции (точное имя), остальное разбирает парсер с набором опций
    эталона (allow_abbrev по умолчанию); ошибка разбора — SystemExit(2), -h — SystemExit(0). Результат несёт и атрибуты,
    которые читает _glr.api._torch_runtime: device, threads, memfrac, nondeterministic (F-ice-2)."""
    mine, rest = _own_options().parse_known_args(sys.argv[1:] if argv is None else argv)
    a = _reference_parser().parse_args(rest)
    a.gen_sha, a.inten_sha = mine.gen_sha, mine.inten_sha
    a.icr_stub_pl, a.icr_vendor_ggc = mine.icr_stub_pl, mine.icr_vendor_ggc
    return a


# ------------------------------------------------------------------------------------------------------ main ----
def _read_input(path):
    """in.json (§1.2): текстовый режим в кодировке по умолчанию, строгое декодирование, json с умолчаниями (NaN,
    Infinity допустимы). BOM, UTF-16/32, недекодируемые байты — исключение (→ bad_input). Не байтами: байтовый путь json
    сам распознал бы BOM и UTF-16/32."""
    with open(path) as f:
        return json.load(f)


def _all_null(mols):
    """out со всеми null (§1.2, §1.3): ключ str(mid) в порядке первого появления, значения — dict.fromkeys(cands) по
    последнему вхождению. Обход итерацией, элементы — через .get: неподходящий верхний уровень или нехешируемый
    кандидат — исключение (в main оно не ловится: код 1 без файлов)."""
    out = {}
    for m in mols:
        out[str(m.get('mid'))] = dict.fromkeys(m.get('cands') or [])
    return out


def _pred_stats(pred, n_bad):
    """Статистика конца прогона — ключи meta 12–16 в порядке §1.4; pred_per_s — по неокруглённому t_pred."""
    secs = pred.t_pred
    return {'n_pred': pred.n_pred, 'n_pred_fail': pred.n_pred_fail, 't_pred': round(secs, 2), 'n_bad_smiles': n_bad,
            'pred_per_s': round(pred.n_pred / max(secs, 1e-9), 2)}


def _pl_version():
    """Версия загруженного pytorch_lightning, 'icr stub' под заглушкой, None — не загружен."""
    from . import stubs
    pl = sys.modules.get(stubs.PL_ROOT)
    if pl is None:
        return None
    if getattr(pl, stubs.STUB_MARK, False):
        return stubs.PL_STUB
    return getattr(pl, '__version__', None)


def _provenance(meta, pred):
    """Наши ключи meta после log_tail (дизайн §2.3 п.8): раннер, sha чекпойнтов, numba / llvmlite, CPU, PL, GGC, замены
    DGL / torch_scatter, n_unsupported (None — предсказатель не создан)."""
    torch = sys.modules.get('torch')
    cap = None
    if torch is not None:
        try:
            cap = torch.backends.cpu.get_cpu_capability()
        except Exception:
            cap = None
    meta.update(runner=RUNNER, gen_sha256=LOAD_INFO.get('gen_sha256'), inten_sha256=LOAD_INFO.get('inten_sha256'),
                numba=_numba_version(), llvmlite=_dist_version('llvmlite') if HAVE_NUMBA else None,
                cpu_model=cpu_model(), torch_cpu_capability=cap, pl=_pl_version(), ggc=LOAD_INFO.get('ggc'),
                dgl=DGL_NAME, torch_scatter=SCATTER_NAME,
                n_unsupported=None if pred is None else pred.n_unsupported)


def main(argv=None):
    """Прогон раннера (§1.5) → код выхода (§1.6): 0 — bad_input / ok / budget / error с завершённым финалом; 2 — финал
    error бросил Exception. Ошибка argparse — SystemExit(2), -h — SystemExit(0), файлы не пишутся. Неперехваченный
    выход (код задаёт интерпретатор): неподходящий верхний уровень входа (до записи 1), сбой записи 1, сбой записи при
    bad_input, сбой строки лога об ошибке; BaseException вне Exception при чтении входа и в финале error."""
    a = parse(argv)
    if not a.nondeterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', CUBLAS_CFG)   # до любого импорта torch
    log = Log(a.quiet)
    t_start = time.time()
    deadline = t_start + a.budget if a.budget > 0 else math.inf     # budget NaN / ≤ 0 — без дедлайна
    meta_path = a.out + '.meta.json'
    meta = dict(status='error', n_mols=0, n_mols_scored=0, n_mols_covered=0, n_cands=0, n_scored=0, errors=[])
    LOAD_INFO.clear()
    try:
        mols = _read_input(a.inp)
    except Exception as e:
        meta.update(status='bad_input', errors=[repr(e)[:BAD_INPUT_CHARS]])
        log('bad input:', repr(e)[:LOG_LINE_CHARS])
        write_json(a.out, {})
        write_json(meta_path, meta)
        return 0
    out = _all_null(mols)                                          # вне защищённой области (§1.5 п.4)
    meta['n_mols'] = len(out)
    meta['n_cands'] = sum(len(v) for v in out.values())
    write_json(a.out, out)                                         # запись 1: all-null до настройки окружения
    pred = None

    def finish(status):
        """Финал (§1.5 п.7): status, seconds, log_tail (новый ключ — в конец, существующий — на своём месте), наш
        провенанс; запись out.json, затем meta, затем строка лога о статусе."""
        meta['status'] = status
        meta['seconds'] = round(time.time() - t_start, 2)
        meta['log_tail'] = log.lines[-LOG_TAIL:]
        _provenance(meta, pred)
        write_json(a.out, out)
        write_json(meta_path, meta)
        log('status', status, {k: meta[k] for k in ('n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands',
                                                    'n_scored')})

    try:                                                           # защищённая область (§1.5 п.5)
        meta['rdkit'] = setup_env(a, log)
        torch, dev = _torch_runtime(a, meta, log)
        model = load_models(os.path.abspath(a.pkg), dev, log, gen_sha=a.gen_sha, inten_sha=a.inten_sha,
                            vendor_ggc=a.icr_vendor_ggc)
        meta['t_load'] = round(time.time() - t_start, 2)
        pred = core.IcePredictor(model, dev, a.bs, log)
        log(f'model loaded on {dev} (rdkit {meta["rdkit"]}, torch {torch.__version__}, numba {HAVE_NUMBA}, '
            f'threads {torch.get_num_threads()}, bs {a.bs})')
        plans = build_plans(mols, meta['errors'])
        meta['n_mols_covered'] = sum(1 for p in plans.values() if p)
        finished, n_bad = score_all(mols, plans, pred, out, meta, chunk_jobs=a.chunk_jobs, deadline=deadline,
                                    save=lambda: write_json(a.out, out), log=log, check=core.accept_smiles)
        meta.update(_pred_stats(pred, n_bad))
        if dev.startswith('cuda'):
            meta['max_mem_gb'] = round(torch.cuda.max_memory_allocated() / GIB, 2)
        finish('ok' if finished else 'budget')
    except BaseException as e:                                     # и KeyboardInterrupt / SystemExit: статус error
        meta['errors'].append(traceback.format_exc()[-ERR_TAIL:])  # §1.5 п.8: эти два шага вне всякой защиты
        log('ERROR', repr(e)[:LOG_LINE_CHARS])
        try:
            finish('error')                                        # повтор после сбоя финала ok / budget — тоже здесь
        except Exception as e2:
            try:
                log('cannot write output:', repr(e2)[:LOG_LINE_CHARS])
            except Exception:
                pass
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
