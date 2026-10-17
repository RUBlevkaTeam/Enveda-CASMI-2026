"""Обучение LTR (A4P и её развитие) на Kaggle: датасет кода и этапы-кернелы (публикация — по согласию пользователя).

Код — приватный датасет <user>/casmi-train-code: пакет casmi + scripts/ как casmi_scripts (рабочий casmi-code,
который подключают сабмиты, не трогается). Этап — script-кернел: собирает дерево artifacts в /tmp/art
(casmi.kaggle_art.assemble: датасеты + выходы прошлых этапов), выполняет команды скриптов репозитория с
CASMI_ARTIFACTS=/tmp/art и CASMI_DATA=<данные соревнования>, продукты переносит в /kaggle/working/art.
Следующий этап подключает выход предыдущего (kernel_sources).

  python scripts/prepare_kaggle_train.py --user kratosyan --code     # → kaggle datasets create/version -p … --dir-mode zip
  python scripts/prepare_kaggle_train.py --user kratosyan --stage base
  kaggle kernels push -p artifacts/kaggle/train_base

Комбинатор изомеров BlockGate+ (docs/isomer-combiner-plan.md §5, §7), порядок этапов:
  evalbb     — чистый режим bb сплита enveda + fp/frag/prior → ltr/rec2bbfpFP (CPU, ~1–1.5 ч);
  bccore     — после evalbb: строки BC (OOF A4R; популяции воспроизводятся с row_id), BC-core BCC (+ BCC_prov), M1 на
               валидации, входы GL для BC-sim (prepare_kaggle_bcsim.py inputs) → bc/bc1, models, results (CPU, 2–3 ч;
               нужен датасет casmi-msg-keys). Первой командой — проверка наборов весов CALIB
               (results/lb_calibration_weights_sets.json, ≥ 7 наборов, §6.4: иначе M1 только INCOMPLETE): файл с Mac
               положить в датасет casmi-msg-keys или casmi-artifacts (правило kaggle_art.RULES есть); собрать без
               проверки — --allow-point-weights;
  bcsim<k>   — GPU-кернелы GLACIER по шардам (scripts/prepare_kaggle_bcsim.py --user …, не этот скрипт);
  bcsimtrain — шарды GL → bc/gl_scores.parquet, BC-sim BCS (CPU, ~0.5 ч); --bcsim-after — какие кернелы GL
               подключить (по умолчанию bcsim0 bcsim1), --sim-args — доп. аргументы bc-train --kind sim
               (--sim-args="--member-dropout 0.12" по дампу Ч-мин --pseudo, --sim-args=--allow-msg-libs без S0b),
               --min-cov — порог покрытия GL пар обучения в merge. Изменённые команды проверяются argparse
               своего скрипта при сборке папки;
  bcsimeval  — после bccore, шардов GL и bcsimtrain (+ a4pfeat / evalbb: SMILES строк окон валидации): те же шарды →
               bc/gl_scores.parquet (merge с теми же сверками), M2-lite на окнах A4R валидации после финальной
               перестановки GL covered-only (ltr.py bc-eval --sim BCS: L2 = BCC + вето GL, L3 = BCS; ΔCALIB против окна
               GL и L3 против L2 с IN-SPEC на уровне базы, страты, вердикт §6.4 L2/L3) → results/bc_m2_BCS.json и
               НОВЫЕ models/BCC_l23.json (пороги L2/L3 по OOF, опора предохранителя L2) / BCS_l23.json (опора L3) —
               BCC.json / BCS.json не переписываются (CPU, ~20–40 мин). --bcsim-after и --min-cov — как у bcsimtrain
               (кернелы шардов «owner/slug», например --bcsim-after kartu72/casmi-train-bcsim0
               kartu72/casmi-train-bcsim1); --m2-args — доп. аргументы bc-eval --sim (--m2-args="--member-dropout 0.12").
У этапов BlockGate+ (guard) в run.py ещё: CASMI_DATA — только папка данных соревнования (рядом test.parquet, не art/:
кадры признаков ltr/<tag>/train.parquet из выходов этапов короче пути), и продукты переносятся и при упавшей команде
(этап всё равно завершается ошибкой). run.py прежних этапов побайтно тот же.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys

from casmi import config

DATASETS = ["casmi-static", "casmi-artifacts", "casmi-gen-data", "rdkit-wheel"]
# CPU-образ на Python 3.12: колесо RDKit 2026.3.3 из rdkit-wheel — cp312 (в образе по умолчанию 3.13 и нет RDKit)
IMAGE = "gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9"
ANALOG_INDEX = ("from casmi import analogs, config, library; a = config.artifacts_dir(); "
                "analogs.SpectralIndex.build(library.RowCache.load(a / 'baseline_cache').store).save(a / 'analog_index')")

# веса калибровки CALIB по 7 точкам LB (EXPERIMENTS.md §7: известные ~13% — npx_a 3.6%, pcl_a 9.3%; новые NP ~24% —
# nph_c 12.8%, npo_c 11.1%); исходный results/ остался на Mac
# (файл мог прийти ссылкой из выхода прошлого этапа — только для чтения: ссылка удаляется)
CALIB_WEIGHTS = ("import json; from casmi import config; r = config.artifacts_dir() / 'results'; r.mkdir(exist_ok=True); "
                 "p = r / 'lb_calibration_weights.json'; p.unlink(missing_ok=True); p.write_text(json.dumps("
                 "{'npx_a': 0.036, 'pcl_a': 0.093, 'nph_c': 0.128, 'npo_c': 0.111}))")

# BlockGate+: строки BC → artifacts/bc/<BC_TAG>; режим bb → ltr/<BC_BB_TAG> (база признаков BC_BB_BASE, как rec2);
# кернелы GLACIER по шардам (prepare_kaggle_bcsim.py: casmi-train-bcsim<k>), их подключает bcsimtrain
BC_TAG, BC_BB_BASE, BC_BB_TAG = "bc1", "rec2bb", "rec2bbfpFP"
BCSIM_STAGES = ("bcsim0", "bcsim1")
# модели bcsimeval (ltr.py bc-eval --sim: <core>_l23.json — пороги L2/L3 и опора L2, <sim>_l23.json — опора L3;
# суффикс = ltr.L23_SUFFIX)
BCM2_MODELS = ["models/BCC_l23.json", "models/BCS_l23.json"]
# M1 (§6.4): Δ ≥ 0 на всех наборах весов CALIB (= ltr.N_WEIGHT_SETS); файл пишет scripts/calibrate_lb.py (point + LOO),
# на Kaggle он приходит из датасета по правилу kaggle_art.RULES. Без него bc-eval даёт только INCOMPLETE — этап bccore
# падает сразу, а не через 3 ч (--allow-point-weights — собрать без проверки)
N_WEIGHT_SETS = 7
WEIGHT_SETS_CHECK = (
    "import json; from casmi import config; p = config.artifacts_dir() / 'results' / 'lb_calibration_weights_sets.json'; "
    "s = json.loads(p.read_text()) if p.exists() else {}; print('наборы весов CALIB:', len(s), sorted(s), flush=True); "
    f"assert len(s) >= {N_WEIGHT_SETS} and 'point' in s, "
    "f'{p}: наборов весов {len(s)} (нужно 7, с point; §6.4) — M1 будет только INCOMPLETE. Файл с Mac (scripts/calibrate_lb.py) "
    "— в датасет casmi-msg-keys или casmi-artifacts; без него — prepare_kaggle_train.py --stage bccore --allow-point-weights'")
# bc-build берёт найденный train_queries.parquet; от add-fp (casmi-gen-data: ltr__rec2fp__train_queries.parquet) он без
# row_id, и тогда входы GL (prepare_kaggle_bcsim.py inputs) не найдут спектры. Ссылки-входы без row_id снимаются —
# bc-build воспроизводит популяции с row_id (~10 мин, §2.1) и пишет bc/<tag>/train_queries.parquet
QUERIES_UNLINK = (
    "import pyarrow.parquet as pq; from casmi import config; a = config.artifacts_dir(); "
    "ps = [p for p in sorted(a.glob('ltr/*/train_queries.parquet')) if p.is_symlink() and "
    "'row_id' not in pq.read_schema(p).names]; [p.unlink() for p in ps]; "
    "print('train_queries без row_id (входы) сняты — bc-build воспроизведёт популяции:', "
    "[str(p.relative_to(a)) for p in ps], flush=True)")

STAGES = {
    # база: полная таблица структур, кэш train, сплит enveda (остальные — из casmi-gen-data), индекс аналогов
    "base": dict(cmds=[["kaggle_structures.py"], ["build_cache.py", "--jobs", "4"],
                       ["make_splits.py", "--only", "enveda"], ["-c", ANALOG_INDEX]],
                 products=["structures.parquet", "baseline_cache", "splits", "analog_index"], after=[], gpu=False),
    # признаки rec2 (как у A3/A4P): обучающие популяции E/N/P/O и 5 сплитов × 4 режима
    "feat": dict(cmds=[["ltr.py", "build-train", "--n-env", "4000", "--n-np", "4000", "--n-pub", "2000", "--n-obs", "4000",
                        "--seed", "1", "--analogs", "--tag", "rec2", "--jobs", "4"],
                       ["ltr.py", "build-eval", "--splits", "enveda", "npx", "nph", "pcl", "npo", "--analogs",
                        "--tag", "rec2", "--jobs", "4"]],
                 products=["ltr/rec2"], after=["base"], gpu=False),
    # A4P заново (копия A4R), признаки: FPNet (логиты старых сплитов и train — переиспользуются, enveda — заново),
    # фрагментация топ-50 по A3, NP-приоры
    # TODO (BlockGate+, §2.1): в следующем прогоне добавить в products "ltr/rec2fp/train_queries.parquet" (правило
    # ltr__rec2fp__train_queries.parquet в kaggle_art.RULES уже есть). Сейчас не добавлено: другой PRODUCTS меняет run.py
    # уже прогнанного этапа. Без файла bc-build воспроизводит популяции сам (~10 мин); add-fp пишет его без row_id,
    # так что при S0b (msg_spec_rows.parquet) bc-build всё равно воспроизводит их заново.
    "a4pfeat": dict(cmds=[["ltr.py", "add-fp", "--tag", "rec2", "--out-tag", "rec2fp", "--fpnet", "/tmp/art/fpnet/models",
                           "--reuse-logits"],
                          ["ltr.py", "add-frag", "--tag", "rec2fp", "--out-tag", "rec2fpF", "--base", "A3", "--jobs", "4"],
                          ["ltr.py", "add-prior", "--tag", "rec2fpF", "--out-tag", "rec2fpFP"]],
                    products=["ltr/rec2fpFP"], after=["base", "feat"], gpu=False),
    # обучение по рецепту A4P и сравнение с исходной A4P на тех же признаках
    "a4ptrain": dict(cmds=[["-c", CALIB_WEIGHTS],
                           ["ltr.py", "train", "--name", "A4R", "--tag", "rec2fpFP", "--pops", "E", "N", "P", "O", "--rec",
                            "--seeds", "0", "1", "2", "--drop", "has_enveda", "has_public", "n_libs"],
                           ["ltr.py", "evaluate", "--name", "A4R", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                            "--base", "A4P"]],
                     products=["models", "results"], after=["base", "feat", "a4pfeat"], gpu=False),
    # A4G: A4P с повышенным весом запросов без [M+H]+ (где A4P работает в сабмите c3/c4); оценка на разрезе nomh
    **{f"a4g{w}": dict(cmds=[["-c", CALIB_WEIGHTS],
                             ["ltr.py", "train", "--name", f"A4G{w}", "--tag", "rec2fpFP", "--pops", "E", "N", "P", "O",
                              "--rec", "--seeds", "0", "1", "2", "--drop", "has_enveda", "has_public", "n_libs",
                              "--gap-weight", str(w)],
                             ["ltr.py", "evaluate", "--name", "A4R", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                              "--subset", "nomh", "--base", "A4P"],
                             ["ltr.py", "evaluate", "--name", f"A4G{w}", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                              "--subset", "nomh", "--base", "A4R"],
                             ["ltr.py", "evaluate", "--name", f"A4G{w}", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                              "--base", "A4R"]],
                       products=["models", "results"], after=["base", "feat", "a4pfeat", "a4ptrain"], gpu=False)
       for w in (3, 10)},
    # разложение ошибки A4R (scripts/error_decomp.py): R1/ISO/FORM/DEEP/ABSENT по сплитам × режимам a/b/c,
    # оракулы изомеров/формулы/полноты, сводка CALIB и разрез nomh → results/error_decomp_A4R.json
    "diag": dict(cmds=[["-c", CALIB_WEIGHTS],
                       ["error_decomp.py", "--name", "A4R", "--tag", "rec2fpFP", "--splits", "enveda", "npx", "nph", "pcl",
                        "npo", "--modes", "a", "b", "c"]],
                 products=["results"], after=["base", "feat", "a4pfeat", "a4ptrain"], gpu=False),
    # ---- BlockGate+ (docs/isomer-combiner-plan.md §2, §5, §7); guard — см. render ----
    # чистый режим bb сплита enveda (только оценка, §2.3): из библиотеки и индекса аналогов убраны спектры ответа и
    # всех структур train с его формулой, все они внедрены в пул; признаки — как у набора A4R (rec2 → fp → frag по A3
    # → приоры). Логиты FPNet enveda считаются на CPU, как в a4pfeat
    "evalbb": dict(cmds=[["ltr.py", "build-eval", "--splits", "enveda", "--modes", "bb", "--analogs", "--tag", BC_BB_BASE,
                          "--jobs", "4"],
                         ["ltr.py", "add-fp", "--tag", BC_BB_BASE, "--out-tag", f"{BC_BB_BASE}fp", "--fpnet",
                          "/tmp/art/fpnet/models", "--splits", "enveda", "--modes", "bb", "--skip-train"],
                         ["ltr.py", "add-frag", "--tag", f"{BC_BB_BASE}fp", "--out-tag", f"{BC_BB_BASE}fpF", "--base", "A3",
                          "--splits", "enveda", "--modes", "bb", "--skip-train", "--jobs", "4"],
                         ["ltr.py", "add-prior", "--tag", f"{BC_BB_BASE}fpF", "--out-tag", BC_BB_TAG]],
                   products=[f"ltr/{BC_BB_TAG}"], after=["base"], gpu=False, guard=True),
    # строки BC (OOF A4R по 5.25 млн строк, воспроизведение популяций с row_id, explain_mask), BC-core (12 бустеров ×
    # наборы признаков/весов + clogit + «только провенанс»), M1 на валидации (с enveda_bb — поэтому после evalbb, а не
    # параллельно: иначе вердикт M1 неполон), входы GLACIER для этапа bcsim. Страты MSG — датасет casmi-msg-keys.
    # feat не подключается: ltr/rec2 никто не читает (его train.parquet только путал поиск данных соревнования)
    "bccore": dict(cmds=[["-c", WEIGHT_SETS_CHECK],
                         ["-c", CALIB_WEIGHTS],
                         ["-c", QUERIES_UNLINK],
                         ["ltr.py", "bc-build", "--tag", "rec2fpFP", "--base", "A4R", "--out-tag", BC_TAG, "--bb-tag",
                          BC_BB_TAG, "--jobs", "4"],
                         ["ltr.py", "bc-train", "--kind", "core", "--bc-tag", BC_TAG, "--name", "BCC"],
                         ["ltr.py", "bc-eval", "--bc-tag", BC_TAG, "--core", "BCC"],
                         ["prepare_kaggle_bcsim.py", "inputs", "--bc-tag", BC_TAG]],
                   products=[f"bc/{BC_TAG}", "models", "results"],
                   after=["base", "a4pfeat", "a4ptrain", "evalbb"], gpu=False, datasets=["casmi-msg-keys"], guard=True),
    # BC-sim (L3): шарды скоров GL (GPU-кернелы casmi-train-bcsim<k>, prepare_kaggle_bcsim.py) → bc/gl_scores.parquet
    # (сверка сборки и покрытия), стекинг поверх OOF p_core. Эмуляция финала M2 (§5, §7 «bcsimtrain + M2 → L2 или L3») —
    # отдельным этапом bcsimeval (команды bcsimtrain уже прогнанного кернела не меняются)
    "bcsimtrain": dict(cmds=[["prepare_kaggle_bcsim.py", "merge", "--bc-tag", BC_TAG],
                             ["ltr.py", "bc-train", "--kind", "sim", "--bc-tag", BC_TAG, "--core", "BCC", "--gl",
                              "/tmp/art/bc/gl_scores.parquet", "--name", "BCS"]],
                       products=["bc/gl_scores.parquet", "bc/gl_scores.json", f"bc/{BC_TAG}", "models", "results"],
                       after=["bccore", *BCSIM_STAGES], gpu=False, guard=True),
    # M2-lite (§6.1, §6.4 L2/L3): скоры GL пар валидации — из тех же шардов (merge с прежними сверками сборки bc,
    # подписей спектров и покрытия), BCS — из bcsimtrain, строки, окна и OOF BC-core — из bccore, SMILES строк окон —
    # из кадров признаков a4pfeat (ltr/rec2fpFP) и evalbb (ltr/rec2bbfpFP); база — окно A4R после финальной перестановки
    # GL covered-only, L2 / L3 поверх неё. Продукты: results/bc_m2_BCS.json (+ _mol.parquet, журнал конфигураций) и
    # НОВЫЕ модели BCM2_MODELS (пути, которых нет в выходах прошлых этапов: kaggle_art.assemble выбирал бы дубль
    # произвольно). casmi-msg-keys — наборы весов CALIB (если файл положен туда)
    "bcsimeval": dict(cmds=[["-c", CALIB_WEIGHTS],
                            ["prepare_kaggle_bcsim.py", "merge", "--bc-tag", BC_TAG],
                            ["ltr.py", "bc-eval", "--bc-tag", BC_TAG, "--core", "BCC", "--sim", "BCS", "--gl",
                             "/tmp/art/bc/gl_scores.parquet"]],
                      products=[*BCM2_MODELS, "results"],
                      after=["a4pfeat", "evalbb", "bccore", *BCSIM_STAGES, "bcsimtrain"], gpu=False,
                      datasets=["casmi-msg-keys"], guard=True),
}
# этапы, подключающие кернелы шардов GL (--bcsim-after заменяет BCSIM_STAGES в after, --min-cov — порог merge)
GL_STAGES = ("bcsimtrain", "bcsimeval")

RUN = '''"""Этап {name} обучения LTR на Kaggle (scripts/prepare_kaggle_train.py)."""
import glob, os, subprocess, sys, time
from pathlib import Path

CMDS = {cmds}
PRODUCTS = {products}
T0 = time.time()
pkg = sorted({{os.path.dirname(p) for p in glob.glob("/kaggle/input/**/kaggle_art.py", recursive=True)}}, key=len)
scripts = sorted(glob.glob("/kaggle/input/**/casmi_scripts", recursive=True), key=len)
train = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len){data_guard}
assert pkg and scripts and train, (pkg, scripts, train)
try:
    import rdkit
except ImportError:                           # фрагментация и ключи метрики — RDKit 2026.3.3 (колесо из rdkit-wheel)
    tag = f"cp{{sys.version_info.major}}{{sys.version_info.minor}}"
    whl = [w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, f"нет колеса RDKit под {{tag}}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
code = "/tmp/casmi_code"
os.makedirs(code, exist_ok=True)
if not os.path.islink(f"{{code}}/casmi"):
    os.symlink(pkg[0], f"{{code}}/casmi")
sys.path.insert(0, code)
from casmi import kaggle_art
ART = Path("/tmp/art")
env = dict(os.environ, PYTHONPATH=code, CASMI_ARTIFACTS=str(ART), CASMI_DATA=os.path.dirname(train[0]),
           CASMI_WANDB="casmi26", WANDB_MODE="offline", WANDB_DIR="/kaggle/working", WANDB_SILENT="true")
print("входы:", kaggle_art.assemble(ART), flush=True)
for c in CMDS:
    argv = [sys.executable, *c] if c[0] == "-c" else [sys.executable, os.path.join(scripts[0], c[0]), *c[1:]]
    print(f"[{{time.time() - T0:.0f}}s] $", " ".join(argv[:6]), flush=True)
    r = subprocess.run(argv, env=env, cwd="/tmp")
    {on_fail}
done = kaggle_art.export(ART, PRODUCTS)
print(f"[{{time.time() - T0:.0f}}s] продукты: {{len(done)}} файлов", sorted({{d.split('/')[0] for d in done}}), flush=True)
{tail}'''
# поля RUN: прежние этапы — пустые / прежний assert (run.py побайтно тот же); этапы с guard — данные соревнования не из
# выходов этапов (art/, рядом test.parquet) и перенос продуктов до упавшей команды (этап всё равно с ошибкой)
ON_FAIL_ASSERT = 'assert r.returncode == 0, f"команда упала: {c}"'
DATA_GUARD = ('\n# только данные соревнования: кадры признаков ltr/<tag>/train.parquet из выходов этапов (art/) короче пути\n'
              'train = [t for t in train if "/art/" not in t and os.path.exists(os.path.join(os.path.dirname(t), '
              '"test.parquet"))]')
ON_FAIL_EXPORT = ('if r.returncode != 0:      # продукты до упавшей команды переносятся (ниже), этап — с ошибкой\n'
                  '        break\nelse:\n    c = None')
TAIL_FAIL = 'assert c is None, f"команда упала: {c} (продукты до неё перенесены)"\n'


def render(name: str, st: dict) -> str:
    """run.py этапа (guard — этапы BlockGate+, см. поля RUN; без guard — как до них, побайтно)."""
    g = bool(st.get("guard"))
    return RUN.format(name=name, cmds=st["cmds"], products=st["products"], data_guard=DATA_GUARD if g else "",
                      on_fail=ON_FAIL_EXPORT if g else ON_FAIL_ASSERT, tail=TAIL_FAIL if g else "")


def check_cmd(c: list[str]) -> None:
    """Команда этапа разбирается argparse своего скрипта (bc-* из ltr.py, prepare_kaggle_bcsim.py): опечатка в
    --sim-args / --min-cov — ошибка при сборке папки, а не на Kaggle после merge."""
    if c[0] == "ltr.py" and c[1].startswith("bc-"):
        import ltr                                          # scripts/ltr.py (рядом)
        ap = argparse.ArgumentParser(prog="ltr.py")
        ltr.add_bc_parsers(ap.add_subparsers(dest="cmd", required=True))
    elif c[0] == "prepare_kaggle_bcsim.py":
        import prepare_kaggle_bcsim
        ap = prepare_kaggle_bcsim.build_parser()
    else:
        return
    try:
        ap.parse_args(c[1:])
    except SystemExit as e:
        raise SystemExit(f"команда этапа не разбирается: {shlex.join(c)}") from e


def stage_spec(name: str, bcsim_after: list[str] | None = None, sim_args: str | None = None,
               min_cov: float | None = None, allow_point_weights: bool = False, m2_args: str | None = None) -> dict:
    """Этап STAGES[name]; для bcsimtrain и bcsimeval — свои кернелы GL (--bcsim-after: этапы casmi-train-<имя>,
    например bcsim0 bcsim1r после перезапуска шарда, или «owner/slug» кернела другого аккаунта команды) и порог покрытия
    merge (--min-cov); для bcsimtrain — доп. аргументы bc-train --kind sim (--sim-args); для bcsimeval — доп. аргументы
    bc-eval --sim (--m2-args); для bccore — без проверки наборов весов CALIB (--allow-point-weights: M1 будет
    INCOMPLETE). Изменённые команды проверяются argparse своего скрипта. Без флагов — как в STAGES."""
    st = dict(STAGES[name])
    if name not in GL_STAGES and (bcsim_after or min_cov is not None):
        raise SystemExit(f"--bcsim-after / --min-cov — только для --stage {' / '.join(GL_STAGES)}")
    if name != "bcsimtrain" and sim_args:
        raise SystemExit("--sim-args — только для --stage bcsimtrain")
    if name != "bcsimeval" and m2_args:
        raise SystemExit("--m2-args — только для --stage bcsimeval")
    if name != "bccore" and allow_point_weights:
        raise SystemExit("--allow-point-weights — только для --stage bccore")
    if allow_point_weights:
        st["cmds"] = [c for c in st["cmds"] if c != ["-c", WEIGHT_SETS_CHECK]]
    if bcsim_after:   # шарды GL встают на место BCSIM_STAGES, остальные этапы after — как были (bcsimeval: bcsimtrain)
        st["after"] = [x for a in st["after"]
                       for x in (bcsim_after if a == BCSIM_STAGES[0] else [] if a in BCSIM_STAGES else [a])]

    def extend(head: list[str], extra: list[str]) -> None:
        hit = [c for c in st["cmds"] if c[:len(head)] == head]
        assert len(hit) == 1, f"{name}: команда {' '.join(head)} не найдена"
        st["cmds"] = [c + extra if c is hit[0] else c for c in st["cmds"]]
        check_cmd(hit[0] + extra)

    if sim_args:
        extend(["ltr.py", "bc-train", "--kind", "sim"], shlex.split(sim_args))
    if m2_args:
        extend(["ltr.py", "bc-eval"], shlex.split(m2_args))
    if min_cov is not None:
        extend(["prepare_kaggle_bcsim.py", "merge"], ["--min-cov", repr(float(min_cov))])
    return st


def glue_sim_args(argv: list[str]) -> list[str]:
    """--sim-args --allow-msg-libs (значение с «--» без пробела argparse считает флагом) → --sim-args=--allow-msg-libs;
    так же --m2-args."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in ("--sim-args", "--m2-args") and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code", action="store_true", help="папка датасета кода artifacts/kaggle/train_code")
    ap.add_argument("--stage", choices=sorted(STAGES), default=None)
    ap.add_argument("--bcsim-after", nargs="+", default=None,
                    help=f"bcsimtrain / bcsimeval: кернелы GL casmi-train-<имя> или owner/slug (по умолчанию "
                         f"{' '.join(BCSIM_STAGES)})")
    ap.add_argument("--sim-args", default=None,
                    help="bcsimtrain: доп. аргументы bc-train --kind sim, например --sim-args=\"--member-dropout 0.12\" "
                         "или --sim-args=--allow-msg-libs")
    ap.add_argument("--min-cov", type=float, default=None,
                    help="bcsimtrain / bcsimeval: порог покрытия GL пар обучения в merge (по умолчанию MIN_COV "
                         "prepare_kaggle_bcsim)")
    ap.add_argument("--m2-args", default=None,
                    help="bcsimeval: доп. аргументы bc-eval --sim, например --m2-args=\"--member-dropout 0.12\"")
    ap.add_argument("--allow-point-weights", action="store_true",
                    help="bccore: без проверки наборов весов CALIB (lb_calibration_weights_sets.json) — M1 будет INCOMPLETE")
    args = ap.parse_args(glue_sim_args(sys.argv[1:] if argv is None else list(argv)))
    root = config.artifacts_dir() / "kaggle"
    if args.code:
        code = root / "train_code"
        shutil.rmtree(code, ignore_errors=True)
        ign = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi", ignore=ign)
        shutil.copytree(config.PROJECT_ROOT / "scripts", code / "casmi_scripts", ignore=ign)
        (code / "dataset-metadata.json").write_text(json.dumps(
            {"title": "casmi-train-code", "id": f"{args.user}/casmi-train-code", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
        print(f"код: {code}")
    if args.stage:
        st = stage_spec(args.stage, args.bcsim_after, args.sim_args, args.min_cov, args.allow_point_weights,
                        args.m2_args)
        k = root / f"train_{args.stage}"
        shutil.rmtree(k, ignore_errors=True)
        k.mkdir(parents=True)
        (k / "run.py").write_text(render(args.stage, st))
        slug = f"casmi-train-{args.stage}"
        (k / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": st["gpu"], "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [f"{args.user}/casmi-train-code"]
                               + [f"{args.user}/{d}" for d in DATASETS + st.get("datasets", [])],
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            # «owner/slug» — кернел другого аккаунта команды (например, шард GL на квоте сокомандника)
            "kernel_sources": [a if "/" in a else f"{args.user}/casmi-train-{a}" for a in st["after"]], "model_sources": [],
            "docker_image": IMAGE}, indent=1))
        print(f"этап {args.stage}: {k}")


if __name__ == "__main__":
    main()
