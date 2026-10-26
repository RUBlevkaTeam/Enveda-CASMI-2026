<!-- Документ «грязной стороны» clean-room: написан агентами, читавшими обёртку ahmedberatozer/casmi26-glacier как текст.
     Агентам чистой стороны (код src/casmi/glr/) этот файл НЕ читать — их источник только docs/glr-spec.md.
     Сохранён 2026-10-25 после фазы 1 (пакет glr написан, n-gram аудит PASS по всем файлам glr). -->

# Свой раннер GLACIER (`--own-gl`): итоговый дизайн, ред. 2 после двух критик

**Статус фазы.** Фаза только для чтения: в репозитории ничего не изменено, push не делался. Файлы ahmed я читал только как текст, через `tokenize` для аудита n-грамм, ничего из них не импортировал и не исполнял. Свои проверки этой ревизии:

- `glft/runner.py` против `gl_runner.py`: покрытие общими цепочками 41.3% / 23.1% / 10.6% для 20-, 40- и 60-токенных n-грамм. Ни одна строка из 40-грамм не объясняется кодом e1 (MIT) или вендором (MIT).
- `glft/spectra.py` против `gl_runner.py`: вне кода под MIT 15 строк (74, 108, 137-138, 224-231, 234-235, 238).
- `glft/msp.py` против `gl_runner.py`: 7 строк (80-88, `_AbsentFinder`). С шимами общих 30-грамм нет.
- `c16_out` не содержит `submission.csv`. В `run_manifest.json` стоит `gl_health: "GL NOT RUN"`, хотя GL отработал.
- Все 9 записанных прогонов однократные: n_pred < `--chunk-jobs 3000`. Ни одного многочанкового эталона нет.
- Ячейки c16 вызывают из `gl_fuse` только `run_gl` (яч.25:123, :1028) и `rerank_multi` (яч.25:1389, 29:43, 33:39).
- Драйвер N1 обращается к 24 атрибутам `G.*` и к `Predictor(model, dev, bs, log)`, `.predict(jobs, deadline)`, `.cache/.n_pred/.n_fail/.n_feat_fail/.t_pred/.bs` (glb_driver_extracted.py:24, 246, 257, 316-317).

## 0. Ключевые решения

**D1. Clean-room обязателен, и старый код для него не годится.**
- Наш `src/casmi/glft/runner.py` (WP11, 10-17) производен от `gl_runner.py`. Чистые участки 40-грамм — 123 строки: Featurizer, `batch_to_device`, Predictor, цикл flush, `done`.
- Поэтому отгружаемый код — **новый пакет `src/casmi/glr/`**. Его пишет «чистая сторона» по поведенческому SPEC (§1).
- `glft/runner.py` и `glft/spectra.py` остаются треку B как есть. Их миграция на `glr` — отдельная задача после этого шага.

**D2. Спектральные ядра — MIT-копия, а не своя реализация.**
- `_weights`, `prep_query`, `entropy_sim` (src/casmi/e1/search.py:25-140) и `clean_peaks` (e1/spectra.py:21-66) копируются дословно, вместе с декораторами. Это код движка ahmed под MIT, с уведомлением на e1/search.py:1-2 и файлом `e1/LICENSE-MIT-ahmedberatozer.txt`.
- Единственная правка — токен `0.0` → `SIM_EPS` на search.py:135. Это константа модуля, `SIM_EPS = 1e-9`.
- Побитовое совпадение получаем по построению. Весь бывший §2.1 снимается: обёртка njit, баг spectra.py:165, mergesort, fastmath.

**D3. LinSAT — из статьи и MIT LinSATNet, вариант выбирает спайк, затем он зашит в код.**
- `linsat.py` выводится из Wang et al., ICML 2023 (Algorithm 1) и вендорного LinSATNet v0.1.3 (MIT). Шим ahmed и транскрипция его порядка операций не используются (бывший `s1` удалён).
- `glr.DEFAULT_LINSAT` фиксируется в коде под sha манифеста. Переменной окружения нет.

**D4. Шум эталона равен 0, поэтому A/A означает точное равенство.**
- `gl_out.json` побайтно совпадает между сессиями: c12≡c16, c14≡c15, m12≡m13.
- Любое Δ≠0 означает другой путь кода, а не шум.
- Есть 6 разных эталонов GL (c12/16, c13, c14/15, m11, m12/13, m14) и 4 эталона N1 (c13, c15, c16, m13).

**D5. Коммит для GL инертен, это слабая проверка.**
- Лог c16:147 «GL rerank stats molecules 0»: rerank не тронул ни одной молекулы.
- 11 строк glacier с `changed=False`, 0 прокси N1 (лог c16:144).
- Один чанк, нет NCE, нет SUM_CE, 0 ничьих на границах top-k.
- Отсюда ворота:
  - основные — точное равенство разобранных `gl_out.json` / `n1_out.json` (с порядком ключей) плюс ожидаемое равенство sha;
  - многочанковый путь — юнит-тесты правила чанков и **обязательный** A/A на LB;
  - сабмит — вторичная проверка.

**D6. Чекпойнт — недоверенный pickle.**
- Сейчас загрузка идёт с `weights_only=False` (runner.py:170), это исполнение данных ahmed.
- В `glr`: `torch.load(weights_only=True)` и sha-пин `9192e4c2…a12` внутри пакета. Его видят и основной GL, и подпроцесс N1. Несовпадение даёт `status: error`.
- WP2 (сверка с официальным `GLACIER_checkpoint.zip`, `5a47cecc…db11`, compliance-2026-10-15.md:118, :343-351) и свой экспорт идут параллельно (T6).

**D7. Вендор ms_pred совпадает с MANIFEST ahmed:** 25 из 25 файлов после LF→CRLF.

**D8. Хеши.**
- `c3a8e2df…` — контроль E004 (лог c16:177, `hashes.submission.csv` в момент верификации).
- `64e657bd…` — выход оверлея.
- sha финального `submission.csv` берём из скачанного выхода c16, в `c16_out` его нет.

## 1. Процесс clean-room

**Роли.**
- **Грязная сторона (Г)** — контексты, которые читали `scratchpad/glr/ahmed_glacier/**`, включая этот workflow. Задачи: SPEC, спайк, аудит n-грамм, обратная связь.
- **Чистая сторона (Ч)** — свежий контекст агента, файлов ahmed не видел. Задачи: `linsat.py` и весь `glr/` кроме `kernels.py`.

**Что Ч разрешено:**
- `docs/glr-spec.md`;
- `glr/kernels.py`;
- вендор (ms_pred, LinSATNet, MIT) и статья LinSAT;
- `_gc_z` / `_rerank_covered` (prepare_kaggle_e006.py:2105-2143, наш код);
- ячейки-потребители c16 (25, 27, 29, 32, 33, 34, 36) и драйвер N1 — только как потребители интерфейса;
- этот раздел и §2–§3 этого документа.

**Что Ч запрещено:**
- `ahmed_glacier/**`;
- `src/casmi/glft/runner.py` и `src/casmi/glft/spectra.py`;
- прежние версии дизайна и обе критики;
- `docs/compliance*`, кроме §SIM.

**Канал обратной связи Г→Ч.** Только поведенческие факты: где расхождение (молекула, k, N_atom), величина Δ, картина null. Нельзя передавать код, порядок операций или имена из шима.

**`docs/glr-spec.md` (пишет Г).** Без псевдокода, без приватных имён ahmed (кроме имён интерфейса), без текстов ошибок. Содержание:

1. Интерфейс:
   - CLI `pkg inp out` и опции: `--device --budget --site --wheels --bs --chunk-jobs --threads --memfrac --nondeterministic --any-rdkit --ckpt --quiet`, плюс наш `--linsat`;
   - имена NEED (яч.25:671-673) и `HAVE_NUMBA` (яч.25:894) с сигнатурами в той форме, в какой их вызывает драйвер;
   - атрибуты Predictor, которые читает драйвер;
   - JSON-схемы `gl_in` / `gl_out`;
   - поля meta, которые читают потребители: `status`, `n_scored`, `n_pred`, `n_pred_fail`, `n_feat_fail`, `errors`, `rdkit` (яч.25:126, 27:160, 32:13-20, 34:30-40).
2. Поведенческие таблицы «вход → выход»:
   - условия спектра (§3.3);
   - `prep_spectrum` / `post` / `merge`, включая правило ничьих;
   - план молекулы и заданий, включая SUM_CE и корзины CE;
   - правило чанков и состава батчей как наблюдаемое правило (от этого зависит ширина паддинга LinSAT);
   - дедлайн от старта процесса;
   - семантика отказов: all-null до setup_env, `bad_input`, страж «≥50 отклонено и все проверенные отклонены», `n_bad_smiles` по уникальным SMILES;
   - контракт маркера site (`.ice_site_ok` == склейка имён колёс; его же пишет `_claw_preseed_site`, яч.25:26-55);
   - требование RDKit 2025.03 без `--any-rdkit`.
3. Типовые требования из критики 2 (d):
   - `ce_bucket` возвращает python `float`;
   - `score_molecule` возвращает None, а не NaN;
   - `log` — просто вызываемый объект, без атрибутов;
   - в `glr` нет импортов `casmi.*`;
   - `_CANON` — тот же объект, который видит драйвер;
   - Predictor предсказывает только SMILES, принятые `smiles_ok`, остальные дают None без канонизации (M4).
4. Семантика `rerank_multi` (§3.8) и тестовые векторы.

**Ворота перед выпуском датасета.** Аудит Г (скрипт в scratchpad, не в репо): ни одной общей цепочки ≥40 токенов между `src/casmi/glr/**` + `glft/msp.py` и файлами ahmed вне allowlist. Allowlist: имена интерфейса, `kernels.py` против e1 и цепочки вызовов API, присутствующие в вендоре. Покрытие 20-граммами печатается для справки.

## 2. Раскладка

**Репозиторий.** Отгружаемый код живёт отдельно от трека B (O7):

```
src/casmi/glr/
  __init__.py   docstring, без импортов
  kernels.py    MIT ahmedberatozer: дословно из e1/search.py:25-140 и e1/spectra.py:21-66; правка — SIM_EPS
  peaks.py      prep_spectrum / post / merge по SPEC (свои)
  conds.py      условия спектра по SPEC
  linsat.py     LinSAT (статья + MIT), VARIANTS, set_linsat()
  core.py       canon/smiles_ok, Featurizer, Predictor, план, score_all, правило чанков и батчей
  api.py        NEED + HAVE_NUMBA, setup_env, find_wheels/install_site, load_model, parse, main
  fuse.py       run_gl, rerank_multi, loads_audit (stdlib)
  facade.py     точка входа (§3.7)
src/casmi/glft/msp.py     загрузчик вендора (наш); переписать :80-88 под ворота n-грамм; логика без изменений
src/casmi/glft/vendor/**  без изменений
scripts/prepare_kaggle_glr.py           сборка датасета + glr_manifest()
artifacts/kaggle/glr_dataset/glr_manifest.json   закоммиченный снимок выпущенной версии
```

- Изменения `train.py`, `glft/runner.py`, `data.py` не трогают c16g.
- Изменение отгружаемого файла роняет только `test_glr_snapshot_current` с сообщением «перевыпустить casmi-glr».

**Датасет `kratosyan/casmi-glr`.**
- Приватный, меньше 1 МБ, `--dir-mode zip` (как в prepare_kaggle_e1fpnet.py:31).
- Лицензия `[{"name":"other"}]` и файл `LICENSE` с MIT, как в `artifacts/kaggle/e1fpnet_code/dataset-metadata.json`.

```
glr_manifest.json   {"format":1,"files":{rel:{"sha256","bytes"}}}, sort_keys, без дат
glr_facade.py  LICENSE (MIT, наш код)  LICENSE-MIT-ahmedberatozer.txt (для kernels.py)
NOTICE.md      ms-pred 708148c2 MIT; LinSATNet 0.1.3 MIT; kernels.py — MIT ahmedberatozer; linsat.py — по статье
glr/{__init__,kernels,peaks,conds,linsat,core,api,fuse}.py  glr/msp.py (= glft/msp.py)  glr/vendor/** (= glft/vendor)
```

- `msp.py:30` берёт `VENDOR` относительно своего файла, поэтому копия рядом с `glr/vendor` работает.
- Сборщик запрещает имена: `gl_runner.py`, `ice_runner.py`, `MANIFEST.json`, `*.whl*`, имена `E2_NOFP_OURS_FIND_NAMES` / `E2_BANKS_FIND_NAMES` (яч.13:10, 14:14) и все цели `find()` ноутбука.

**Рантайм c16g** (O12: не в `/kaggle/working`, чтобы не засорять выход):

```
/tmp/glr_pkg/              ← GL_PKG для run_gl и для N1 (load_gl / glb_driver)
  gl_runner.py             копия glr_facade.py (sha → N1_GL_RUNNER_SHA256)
  glr  -> <casmi-glr>/glr
  ckpt/glacier.pt -> casmi26-glacier/**/ckpt/glacier.pt (или свой датасет после T6)
  glr_loads.jsonl          пишет load_model: {pid, linsat, ckpt_sha256, numba, cpu} — аудит, в том числе процесса N1
```

## 3. Модули: контракт

**3.1 `kernels.py`.**
- Шапка: MIT ahmedberatozer с источником и sha, как на e1/search.py:1-2. Тела и декораторы дословно: `cache=True, fastmath=True`; у `clean_peaks` — `cache=True` без fastmath.
- Отказ от numba остаётся как в e1, но тесты требуют numba (§5). Meta пишет `numba`.

**3.2 `peaks.py`** — по таблицам SPEC: вход f32→f64, двойная чистка, `post` (округление m/z до 4 знаков, слияние по max, top-k с правилом ничьих, нормировка по max), `merge`. Реализация своя.

**3.3 `conds.py`** — таблица SPEC:
- `is_covered`: режим положительный (1 / True / 1.0 / строки positive, pos, +, 1 после `lower()`, без strip) и аддукт ровно `[M+H]+`;
- `spectrum_ce`:
  - если есть ключ `ce_units` или `ce_ev`: при `'NCE'` — значение из `ce_orig`;
  - иначе среднее `ce_ev`, NaN внутри даёт NaN, пустой список или null — NaN, скаляр или нечисловое значение — исключение;
  - иначе `float(ce)` при конечном значении, нечисловое `ce` — исключение (L1);
  - исключение означает ошибку плана молекулы;
- `ce_bucket`: `max(5, round(ce/5)*5)`, NaN/inf → NaN; None специально не обрабатывается (L2);
- `instr_token`: override `instr`, иначе семейство 1 → Orbitrap, всё остальное → QTOF.

**3.4 `linsat.py`.**
- Сигнатура такая, как её вызывает вендор (joint_model.py:503-518): x `[B·N, N_atom]`, паддинг −1e9, `E=ones`, f ∈ {1,2,3}, `max_iter=1`. Поддерживаются только равенства.
- `VARIANTS`: варианты порядка вычислений, выведенные Ч из Algorithm 1 (каждый с обоснованием), плюс вендорные `v1` и `official` (v2).
- `set_linsat(v)` безусловно (в обход идемпотентности `msp.load`, msp.py:355-356) переназначает `joint_model.linsat_layer`. Перед каждым Predictor выполняется `assert joint_model.linsat_layer is VARIANTS[v]`.
- Неизвестный `v` даёт `status: error`.
- `load_model` печатает `linsat=` и пишет его в meta и `glr_loads.jsonl`.

**3.5 `core.py`.**
- `canon` / `smiles_ok` (`_CANON` — общий объект модуля).
- Featurizer, Predictor (атрибуты из SPEC, предсказания только из `_CANON`).
- `score_all(...)`: мемо по уникальным SMILES, `n_bad_smiles` по уникальным, страж-50, правило чанков и батчей по SPEC.
- Replay вызывает этот же `score_all`, отдельного харнесса нет (L6).
- Своя декомпозиция, без оглядки на `glft/runner.py`.

**3.6 `api.py`.**
- На уровне модуля только stdlib, numpy, `.kernels` (numba), `.conds`, `.peaks`, `.core`. Без torch, rdkit и правок `sys.path`.
- Экспорт: NEED плюс `HAVE_NUMBA`, `DEFAULT_LINSAT`, `GLR_CKPT_SHA256`, `set_linsat`. `RDKIT_REQ`, `LOG4`, `FAILFAST_N`, `ATOM_BUDGET_PER_BS` убраны (O11).
- `load_model(pkg, dev, log, ckpt=None, linsat=None)`:
  - `ckpt = ckpt or pkg/ckpt/glacier.pt`, `linsat = linsat or DEFAULT_LINSAT`;
  - проверка sha пина, затем `weights_only=True`, затем strict `load_state_dict`, затем `eval().freeze()`;
  - запись в `glr_loads.jsonl`.
- Порядок `main`:
  1. `CUBLAS_WORKSPACE_CONFIG`;
  2. дедлайн от старта процесса;
  3. чтение входа, при ошибке — `bad_input` и exit 0;
  4. all-null `out` до setup_env;
  5. setup_env → torch → устройство, threads, memfrac, детерминизм → load_model → план → `score_all` → `ok` | `budget`;
  6. `except BaseException` → `error`.
- Порядок ключей meta и тексты ошибок свободные. В хвост meta добавляются `runner`, `linsat`, `ckpt_sha256`, `numba`, `llvmlite`, `cpu_model`, `llvm_host_cpu`, `torch_cpu_capability`, `pl` (настоящий или заглушка; M6, M7, O10).

**3.7 `facade.py`** (наш, около 15 строк).
- Грузит `os.path.join(dirname(abspath(__file__)), 'glr')` как пакет под приватным именем `_glr_pkg` (не зависит от `casmi` = V4CODE, яч.20:2, 20:11).
- Затем `from _glr_pkg.api import *` и `_CANON`; при `__main__` вызывает `sys.exit(main())`.
- `GLR_GLFT_DIR` и `sys.dont_write_bytecode` не нужны: они ненаблюдаемы.

**3.8 `fuse.py`** (stdlib, `__all__ = ['run_gl', 'rerank_multi', 'loads_audit']`).
- `run_gl(pkg_dir, items, workdir, device, budget_s, site, wheels, python, extra_args, grace_s, log)`:
  - удалить старые `out` и `meta`, записать вход;
  - вызвать подпроцесс по CLI SPEC с `text=True` и `timeout=budget+grace`;
  - никогда не бросать исключение; вернуть разобранный `out` или `{}`.
- `rerank_multi` строится от нашего `_gc_z` / `_rerank_covered`:
  - z — встроенный `sum(xs)/n` и `sum((x-mu)**2 for x in xs)/(n-1)`, как в prepare_kaggle_e006.py:2112-2113. В Python 3.12 это компенсированная сумма (M3);
  - ValueError при `len(score_dicts) != len(lams)`;
  - группы формул внутри `top_n`;
  - ворота покрытия `≥ max(2, min_covered)`;
  - сетка `tie_eps` при n_act ≥ 2;
  - слоты группы сохраняются.
- `loads_audit(pkg)` — чтение `glr_loads.jsonl`, никогда не бросает.

## 4. Сборщик `scripts/prepare_kaggle_e006.py --own-gl`

**Подключение.** Флаг рядом с :4412, `notes += patch_own_gl(nb, args)` после `patch_n1` (:4765). Требуется ровно одно вхождение `OWN_GL_OLD` (яч.25:116-118). Совместимость с `--n1a/--n1-joint/--n1-budget/--gl-budget/--gl-covered-only/--msnet-lam/--robust/--pc-cand-gate/--clean/--pseudo` — как в ред. 1. `n1a_source` сверяет исходную ячейку (:3866).

**`OWN_GL_NEW`** (внутри существующего `try:` на яч.25:115; после `run_gl` в `try` ничего не добавляется, H3/O3):

```python
    # OWN-GL (kratosyan, --own-gl): свой раннер GLACIER (kratosyan/casmi-glr, MIT) вместо обёртки casmi26-glacier;
    # из casmi26-glacier читается только чекпойнт ckpt/glacier.pt (ms-pred MassSpecGym GLACIER, MIT)
    import shutil as _glr_sh, importlib.util as _glr_iu
    GLR_MANIFEST_SHA256 = '<из artifacts/kaggle/glr_dataset/glr_manifest.json>'
    _glr_man = find('casmi-glr/**/glr_manifest.json')
    assert sha256(_glr_man) == GLR_MANIFEST_SHA256, ('OWN-GL: casmi-glr не той версии', _glr_man)
    GLR_DIR = os.path.dirname(_glr_man)
    for _glr_r, _glr_h in json.load(open(_glr_man))['files'].items():
        assert sha256(os.path.join(GLR_DIR, _glr_r)) == _glr_h['sha256'], ('OWN-GL: файл casmi-glr', _glr_r)
    GL_PKG = '/tmp/glr_pkg'
    os.makedirs(os.path.join(GL_PKG, 'ckpt'), exist_ok=True)
    _glr_sh.copyfile(os.path.join(GLR_DIR, 'glr_facade.py'), os.path.join(GL_PKG, 'gl_runner.py'))
    for _glr_s, _glr_d in ((os.path.join(GLR_DIR, 'glr'), os.path.join(GL_PKG, 'glr')),
                           (find('<OWN_GL_CKPT_GLOB>'), os.path.join(GL_PKG, 'ckpt', 'glacier.pt'))):
        if not os.path.lexists(_glr_d): os.symlink(_glr_s, _glr_d)
    _glr_spec = _glr_iu.spec_from_file_location('glr_fuse', os.path.join(GLR_DIR, 'glr', 'fuse.py'))
    gl_fuse = _glr_iu.module_from_spec(_glr_spec); sys.modules['glr_fuse'] = gl_fuse; _glr_spec.loader.exec_module(gl_fuse)
    GLR_INFO = dict(kind='own', manifest_sha256=GLR_MANIFEST_SHA256, facade_sha256=sha256(os.path.join(GL_PKG, 'gl_runner.py')))
```

- Проверки sha стоят до `run_gl`. Если они падают, meta нет, и яч.32:19-20 падает громко.
- Расхождение sha чекпойнта или `linsat` раннер ловит сам и пишет `status: error`. Тогда тоже срабатывает яч.32:20.
- `<OWN_GL_CKPT_GLOB>` = `casmi26-glacier/**/ckpt/glacier.pt`, а после T6 — свой датасет.
- Строки яч.25:119-130 остаются побайтно.

**Прочие правки.**
- N1: в `n1a_edits` (:3879-3899) пара для яч.25:185 → `N1_GL_RUNNER_SHA256 = '<sha glr_facade.py из снимка>'`.
- run_manifest (якорь :1142): `gl_runner=(dict(GLR_INFO, loads=gl_fuse.loads_audit(GL_PKG)) if 'GLR_INFO' in globals() else None),`.
- kernel-metadata (:4907): `+ {user}/casmi-glr`; в `CLEAN_ALLOWED` (:1004-1019) — так же.
- Тексты только под флагом (O15):
  - ATTRIBUTION :2549-2552 — абзац GLACIER: свой раннер; `kernels.py` — MIT ahmedberatozer; ICEBERG остаётся на `casmi26-iceberg`;
  - `n1_attr` :3924;
  - заметка в первой ячейке;
  - `N1A_HEADER` :2286-2291.
- Пины: манифест и facade sha берутся из закоммиченного снимка, а не из src.
- `check_own_gl(nb)` по AST (M5/O8), без поиска подстрок:
  - аргументы-константы `find()` / `glob()`;
  - `sys.path.append/insert(GL_PKG)`;
  - `import gl_fuse`;
  - `casmi26-glacier` допустим только в шаблоне ckpt;
  - docstring и строковые литералы, в том числе `N1_DRIVER_SRC` с закреплённым sha `e919a154…`, игнорируются.

## 5. Тесты (локально, 0 GPU)

**Окружение.** В `.venv` нет numba, numpy 2.5.4.
- Нужен numba той же версии, что в образе. Если она несовместима с numpy 2.5.4 — отдельное `.venv-glr` с numpy и numba образа.
- Тесты ядер помечены `numba` и **падают** без него, а не пропускаются (M2).
- Ни одно ожидание ничьих не строится на numpy argsort: он неустойчив уже при n=4 (F5).

**Наборы.**
1. `test_glr_kernels.py`:
   - AST `kernels.py` ≡ e1 с точностью до токена `SIM_EPS`;
   - побитовое равенство с `casmi.e1.*` на случайных входах и входах с массовыми ничьими (n=600);
   - `entropy_sim` равен e1, кроме s ∈ [0, 1e-9) → 0;
   - ручные векторы: 0.5 точно; жадность ≈ 0.688722; включённая граница; асимметрия ppm; пустой вход → 0.
   - Утверждение test_glft_model.py:142-147 («25/25 — берётся более поздний») переводится на numba-эталон.
2. `test_glr_conds.py` — таблица SPEC, включая L1 и известные расхождения с `glft/data.py:102-142`.
3. `test_glr_peaks.py` — векторы `post` / `merge` / `prep_spectrum` с ничьими.
4. `test_glr_linsat.py`:
   - форма; паддинг → 0; значения в [0,1]; при τ=1 сумма строки ≈ f;
   - варианты против вендорного v1 ≤ 1e-5;
   - варианты попарно различимы на пробном тензоре (дубликаты удаляются);
   - `set_linsat` переназначает функцию и проходит identity-assert при повторном вызове.
5. `test_glr_fuse.py`:
   - ручной пример → `[1,0,2,3]`;
   - сетка `tie_eps`: без неё `[1,0]`, с ней `[0,1]`;
   - ворота покрытия;
   - z на векторах F6 (`[1e16,1,-1e16,3]`, `[0.1]*10`);
   - эквивалентность `_gc_z` / `_rerank_covered` (exec `GL_COVERED_CELL`, :2096) при полном покрытии;
   - `run_gl` с поддельным раннером: командная строка, удаление старых выходов, timeout, никогда не бросает;
   - `json.dump(json.load(c16 gl_in))` побайтно равен файлу.
6. `test_glr_api.py` (крошечный чекпойнт из фикстуры test_glft_model.py:28-35, CPU, `--site none --any-rdkit`):
   - все опции CLI;
   - all-null `out` при падении setup_env; `bad_input`; `budget`;
   - `errors == []` и `n_*_fail == 0` на нормальном входе;
   - **правило чанков** на синтетике > `chunk_jobs` (границы и состав батчей по SPEC; O5.4);
   - M4; `n_bad` по уникальным; страж-50;
   - маркер site (pip замокан);
   - неверный sha ckpt → `error`; неизвестный `linsat` → `error`; pickle с чужим классом отвергается `weights_only`.
7. `test_glr_facade.py` (подпроцесс):
   - первым в `sys.path` поддельный `casmi`;
   - есть NEED и `HAVE_NUMBA`; после импорта нет torch и rdkit; `sys.path` не изменён;
   - драйвер N1 из `N1_DRIVER_SRC` собранного c16: `load_gl` + `selftest`;
   - `--fake` на c16 `n1_in` (пропуск без `$CASMI_C16_OUT`).
8. `test_prepare_glr.py`: состав, запрещённые имена, детерминизм манифеста, `test_glr_snapshot_current`.
9. `test_prepare_e006.py`:
   - в `E006_LINE` (:5637-5644) добавить `"c16g": (C12A + N1 + ["--pc-cand-gate", "--own-gl"], "e006_c16g_kernel", "casmi26-e006-c16g")`;
   - дифф с c16 только в яч.0, яч.25 (116-118 и :185), яч.27 (1 строка) и метаданных;
   - c16 без флага побайтно прежний;
   - исполнение пропатченного блока с поддельным `/kaggle/input`;
   - `check_own_gl` на положительном и отрицательном примере.
10. Офлайн-replay финала (после скачивания выхода c16): `_factorial_entry` с нашим `gl_fuse` против c16 `submission.csv`.

## 6. Kaggle (каждый push — по согласию)

**K0. Приватный датасет `kratosyan/casmi-glr-ref`.**
- Состав: `gl_in` / `gl_out` для c12, c13, c14, m11, m12, m14; `n1_in` / `n1_out` для c13, c15, c16, m13; `refs.json` с sha.
- Это производные видимого теста, поэтому датасет только приватный.

**K1. Спайк G0-c** (`scripts/prepare_kaggle_glft_score.py --mode replay`; `GOOD_IMAGE` :355; T4; ≈0.3 T4-ч на попытку). Это измерительный инструмент Г, в датасет он не идёт.
- Харнесс использует старый `casmi.glft.runner`, подменив ядра на `glr.kernels` и LinSAT через `set_linsat`.
- Шаги:
  1. окружение: site из колёс ICE (cp312, F4); `rdkit.__file__`; версии numba, llvmlite, numpy; CPU и ISA; PL — настоящий или заглушка;
  2. sha ckpt и проба `weights_only=True` (типы в hp);
  3. по каждому варианту × 6 эталонов GL: точные совпадения, max|Δ|, картина null; диагностика O14 — наборы индексов top-k LinSAT и число точных 1.0;
  4. лучший вариант — двумя отдельными процессами (проверка детерминизма) и с `--bs 16` (диагностика);
  5. дамп `post` в npz;
  6. строка `GLR SPIKE: PASS|FAIL variant=… exact=…/…`.
- **PASS** — вариант с точным равенством на всех 6 эталонах, его значение идёт в `DEFAULT_LINSAT`.
- **FAIL** — сначала повтор в другой сессии (M7), затем обратная связь Ч по каналу §1, затем правило §7.

**K2. Датасет `casmi-glr`** после T7/T8.
- `kaggle datasets create -p artifacts/kaggle/glr_dataset --dir-mode zip`.
- Сверка через `kaggle datasets files … --page-size 200` против манифеста.

**K3. Финальный replay** на отгружаемом пакете (≈0.2 T4-ч):
- 6 GL через CLI `run_gl` с точным равенством (разобранное с порядком, плюс sha);
- 4 N1 через драйвер (glb_core / glb_driver из c16 ipynb с проверкой sha `f7a3b8cd…` / `e919a154…`) и наш `GL_PKG`;
- скорость: `pred_per_s` ≥ 0.9·86 (GL) и ≥ 0.9·98.9 (N1).

**K4. A/A коммит `casmi26-e006-c16g`** (≈0.5 T4-ч). Ворота:
- `gl_in` равен эталону; `gl_out` и `n1_out` точно равны (разобранные и sha);
- meta GL: `ok`, `n_pred` 1507, `n_pred_fail` 0, `n_feat_fail` 0, `n_scored` 748, `errors []`, rdkit 2025.03.6, numba есть, `linsat == DEFAULT`, sha ckpt;
- `run_manifest.gl_runner.loads`: все записи с тем же linsat и ckpt, включая процесс N1;
- строки лога: `N1A … verdict OK`, `matches … True`, `CLAW STAGE SCORED | ice=11 gl=11`;
- вторично: control `c3a8e2df…`, оверлей `64e657bd…`, финальный sha = c16, `experiment_audit_factorial.json` идентичен.

**K5. A/A на LB — обязателен** (c-line-plan-2026-10-25.md:19).
- Счёт c16g должен точно совпасть с c16. Если у c16 ещё нет счёта на LB — нужен и его сабмит (2 из 5 в день).

## 7. Риски и правило решения

| Риск | Мера | Если не вышло |
|---|---|---|
| R1. Ни один вариант LinSAT не даёт Δ=0 | реестр Ч, дамп `post`, диагностика O14, канал обратной связи | правило C/D |
| R2. Версия RDKit | site из колёс ICE; строгая проверка в N1; ворота K4 | 2026.03 — только A/B |
| R3. Многочанковый путь и ничьи на скрытом прогоне не проверяются коммитом | юнит-тесты правила чанков; K5 обязателен | по желанию: эталон через c16 `--pseudo` (вопрос 1) |
| R4. ISA, кодоген numba, MKL между сессиями | поля CPU в meta | Δ≠0 → повтор в другой сессии до вывода |
| R5. `casmi` = V4CODE в ноутбуке | алиас `_glr_pkg`, тест 7 | — |
| R6. Залежалый датасет | sha манифеста в ячейке и снимок | громкое падение (яч.32:20) |
| R7. Тихий сбой N1 (яч.25:1328-1337) | ворота K4 по строкам лога и `loads` | — |
| R8. Скорость (бюджет 4000 с) | ворота K3 | медленнее на 10% и больше — не выпускать |
| R9. Чистота clean-room | §1 и ворота n-грамм | в репо остаются испорченные `glft/runner.py` и `glft/spectra.py` (трек B) → последующая задача |
| R10. Смонтирован casmi26-glacier с кодом без лицензии | T6: свой экспорт ckpt | — |
| R11. `weights_only=True` не грузит настоящий ckpt | проба в K1 | свой экспорт (T6) или `add_safe_globals` только для перечисленных примитивных типов |
| R12. numba локально не совпадает с образом | `.venv-glr` с версиями образа | — |

**Правило решения.**
- **A.** K3 точно на 6 GL и 4 N1, K4 точно и сабмит совпал, K5 счёт равен → принять, SIM-4 для GL закрыт.
- Уровня «B с допуском» нет. Δ ∈ (0, 1e-5] формально укладывается в исходную цель задачи, но по F1 это другой путь кода. На скрытом прогоне он может бить по ничьим, поэтому идёт по правилу C.
- **C.** Δ ≤ 1e-3, не меньше 99% точных совпадений, top-1 GL совпадает по всем молекулам → это изменение поведения: 1 сабмит, вето при ΔLB ≤ −0.020 (c-line-plan-2026-10-25.md:34).
- **D.** Хуже → не выпускать. Если к 08.11 (c-line-plan:61) не решено:
  1. вариант `official` по правилу C;
  2. оставить обёртку ahmed с задокументированным SIM-4, либо WP1.

## 8. Вопросы к пользователю

1. Прогнать c16 без изменений с `--pseudo` как многочанковый эталон? Это исполняет обёртку ahmed на Kaggle, как и сейчас в продакшене. По умолчанию — нет, полагаемся на тесты и K5.
2. WP1 (compliance-2026-10-23.md §3 п.4): писать ahmed с просьбой объявить MIT? Это параллельно и ничего не блокирует.
3. T6: согласие на скачивание официального `GLACIER_checkpoint.zip` (Dropbox `ta99j0mp1w7qzek5zvy3w`) в CPU-кернеле с интернетом.
4. Можно ли залить приватный `casmi-glr-ref` (K0)?
5. Лицензия нашего кода в casmi-glr — MIT? Обе критики считают это допустимым.
6. LB: 1–2 сабмита на A/A.

## 9. План работ

1. **T1. Поведенческий SPEC** (Г).
   - Файлы: `docs/glr-spec.md`.
   - Приёмка: покрывает §1 п.1–4; нет кода кроме сигнатур и JSON-схем; нет текстов ошибок и приватных имён вне интерфейса.
   - Оценка: 0.5 дня.
2. **T2. Ядра из MIT и окружение numba** (Г, копия под MIT).
   - Файлы: `src/casmi/glr/__init__.py`, `glr/kernels.py`, `glr/LICENSE-MIT-ahmedberatozer.txt`, `tests/test_glr_kernels.py`, маркер `numba` в conftest; MIT-шапка в `src/casmi/glft/spectra.py` (атрибуция, O2).
   - Приёмка: тест 1 зелёный с numba; без numba — красный.
   - Оценка: 0.5 дня.
3. **T3. LinSAT** (Ч).
   - Файлы: `glr/linsat.py`, `tests/test_glr_linsat.py`.
   - Приёмка: тест 4; каждый вариант с выводом из статьи; варианты различимы.
   - Оценка: 0.5 дня.
4. **T4. Спайк: сборка** (Г).
   - Файлы: `scripts/prepare_kaggle_glft_score.py` (`--mode replay`), сборщик K0 в scratchpad.
   - Приёмка: кернел собирается; локальный прогон харнесса на CPU с крошечным ckpt.
   - Оценка: 0.5 дня.
5. **T5. Спайк: прогон K0 + K1** (Г, по согласию).
   - Файлы: выход в scratchpad.
   - Приёмка: `GLR SPIKE: PASS` и выбран `DEFAULT_LINSAT`; известны версии numba и numpy образа (пин `.venv-glr`) и результат `weights_only`.
   - Оценка: 0.5–1 день, 0.3–0.6 T4-ч.
6. **T6. WP2 и свой экспорт ckpt** (параллельно, по согласию).
   - Файлы: кернел сверки; датасет `kratosyan/casmi-glr-ckpt`; запись в `docs/compliance-2026-10-15.md` (SIM-2).
   - Приёмка: `torch.equal` по 264 тензорам; hp = MSG; sha источника `5a47cecc…db11`; экспорт грузится с `weights_only=True`.
   - Если готово до T9 — `OWN_GL_CKPT_GLOB` переключается, и casmi26-glacier уходит из метаданных.
   - Оценка: 0.5 дня, CPU.
7. **T7. Чистый пакет** (Ч).
   - Файлы: `glr/{conds,peaks,core,api,fuse,facade}.py`, правка `glft/msp.py:80-88`, `tests/test_glr_{conds,peaks,fuse,api,facade}.py`.
   - Приёмка: тесты 2, 3, 5–7 зелёные.
   - Оценка: 2.5 дня.
8. **T8. Ворота n-грамм** (Г, затем правки Ч).
   - Файлы: скрипт в scratchpad.
   - Приёмка: 0 цепочек ≥40 токенов вне allowlist; отчёт по 20-граммам.
   - Оценка: 0.25 дня.
9. **T9. Датасет casmi-glr** (по согласию).
   - Файлы: `scripts/prepare_kaggle_glr.py`, `artifacts/kaggle/glr_dataset/**` (снимок манифеста), `tests/test_prepare_glr.py`.
   - Приёмка: тест 8; K2 — файлы и размеры совпадают с манифестом.
   - Оценка: 0.25 дня.
10. **T10. Финальный replay K3.**
    - Файлы: режим replay с источником `casmi-glr`.
    - Приёмка: точное равенство на 6 GL и 4 N1; скорость в норме.
    - Оценка: 0.25 дня, 0.2 T4-ч.
11. **T11. `--own-gl` в сборщике.**
    - Файлы: `scripts/prepare_kaggle_e006.py`, `tests/test_prepare_e006.py`, `artifacts/kaggle/e006_c16g_kernel/**`.
    - Приёмка: тест 9; все `test_e006_line_artifacts_match_build` зелёные, c13 / c15 / c16 побайтно прежние.
    - Оценка: 0.75 дня.
12. **T12. A/A коммит K4** (по согласию).
    - Действия: скачать полный выход c16 и выход c16g.
    - Приёмка: ворота K4, плюс офлайн-тест 10.
    - Оценка: 0.25 дня, 0.5 T4-ч.
13. **T13. A/A на LB K5** (по согласию).
    - Приёмка: счёт c16g = счёт c16.
    - Оценка: 1–2 сабмита.
14. **T14. Документы compliance.**
    - Файлы: `docs/compliance-2026-10-23.md` (SIM-4 для GL закрыт по уровню A; sha колёс casmi26-iceberg против PyPI, O10; отличие PL настоящий / заглушка, M6), `docs/glacier-ft-plan.md` §6.
    - Приёмка: ссылки на `replay.json` и логи K3, K4, K5.
    - Оценка: 0.25 дня.

**Итого:** около 7 дней (6–8), 1.0–1.3 T4-ч, 1–2 сабмита. Вне этого шага: перевести трек B на `glr` и удалить испорченные участки `glft/runner.py` / `glft/spectra.py`; затем обёртка ICEBERG.

---

## Изменения после критики

**Принято (что изменилось)**
- **C2 O1 (блокер):** раздел §1 (роли Г и Ч, SPEC в `docs/`, запреты на чтение, канал обратной связи, ворота n-грамм ≥40). Новый пакет `src/casmi/glr/` вместо рефактора `glft/runner.py`. Замер подтверждён: 41.3 / 23.1 / 10.6%, 123 строки.
- **C2 O2 и C1 Q1:** ядра — MIT-копия e1 с одной правкой `SIM_EPS`. Бывший §2.1 и его тесты сняты. MIT-шапка в `glft/spectra.py`.
- **C1 H1:** основные ворота — точное равенство `gl_out` / `n1_out` (разобранные с порядком плюс sha) и счётчики meta. Сабмит вторичен.
- **C1 H2 и C2 O5.1:** уровень B и R3 (шумовой пол) удалены. A/A означает только Δ=0, любое Δ>0 идёт по правилу C.
- **C1 H3 и C2 O3:** проверка `assert linsat` в `try` удалена. Расхождение linsat или ckpt раннер сам переводит в `status: error`, и срабатывает яч.32:20.
- **C1 H4 и C2 O9:** `DEFAULT_LINSAT` в коде, без env. `set_linsat` безусловный, с identity-assert. Лог и `glr_loads.jsonl` (в том числе для N1). В спайке проверяется, что варианты различимы.
- **C1 M1 и C2 O5.2–4:** replay на 6 GL и 4 N1 эталонах (K0). Правило чанков проверяют юнит-тесты. K5 (LB) обязателен. Ничьи на скрытом прогоне — R3 с явной оговоркой.
- **C1 M2 и C2 O13:** numba той версии, что в образе (при необходимости `.venv-glr`). Тесты ядер падают без numba. Ожидания ничьих не строятся на numpy.
- **C1 M3:** встроенный `sum` буквально, `fuse` строится от `_gc_z`. Тест на векторах F6.
- **C1 M4:** Predictor предсказывает только SMILES из `_CANON`.
- **C1 M5 и C2 O8:** `check_own_gl` по AST.
- **C1 M6 и C2 O10:** PL настоящий / заглушка записывается в meta и compliance. sha колёс сверяются с PyPI (T14).
- **C1 M7:** поля CPU и ISA в meta; при Δ≠0 — повтор в другой сессии.
- **C1, риск плана `s1`:** транскрипция LinSAT удалена, вывод из статьи и MIT делает Ч.
- **C1 L1, L2:** нечисловое `ce` даёт исключение; None в `ce_bucket` отдельно не обрабатывается.
- **C1 L5:** у переменных ячейки префикс `_glr_*`.
- **C1 L6:** replay вызывает пакетный `score_all`.
- **C2 O4 (частично):** `weights_only=True` и sha-пин в пакете стали P0. WP2 и свой экспорт — T6, параллельно.
- **C2 O6:** спайк идёт до упаковки; оценка 6–8 дней.
- **C2 O7:** отдельный пакет `glr` плюс закоммиченный снимок манифеста.
- **C2 O11 (частично):** порядок ключей meta, тексты ошибок и неиспользуемые экспорты убраны. `errors == []` и `n_*_fail == 0` сохранены.
- **C2 O12:** `GL_PKG = /tmp/glr_pkg`; `GLR_GLFT_DIR` удалён.
- **C2 O14:** обоснование D1 исправлено (монотонность при E=1). Диагностика сравнивает наборы top-k и число точных 1.0.
- **C2 O15:** правка `N1A_HEADER` — только под флагом.
- **C2 (d), список отказов N1:** вошёл в SPEC как типовые требования.
- **Сопутствующее:** `_z`, `_getter`, `_clean` не экспортируются — потребители вызывают только `run_gl` и `rerank_multi`.

**Отклонено (одна строка, причина)**
- C1 H3, вариант «assert `CLAW_GL_HEALTH` в яч.32»: переменная ненадёжна — в `run_manifest.json` c16 стоит `gl_health: "GL NOT RUN"`, хотя GL отработал.
- C1 H3, вариант «`os.remove(meta_f)` в `except`»: не нужен, после `run_gl` в `try` проверок нет, а это превратило бы мягкий сбой c16 в громкий, то есть изменило бы поведение.
- C1 L3, «повторить `str(bytes)` при TimeoutExpired»: влияет только на текст лога, возвращаемое значение и файлы не меняются. `text=True` без `encoding` оставлен.
- C1 L4, порядок причин отказа SMILES: меняет только текст в `errors`, потребители проверяют пустоту списка и счётчик (яч.34:36-40).
- C2 O11, «убрать причуды conds»: условия скрытого теста не наблюдались. Таблица поведения — не копирование выражения, стоит около нуля, а расхождение тихо меняло бы GL на скрытом прогоне.
- C2 O4, «WP2 как блокер»: SIM-2 уже условно допущен, а риск исполнения закрывают `weights_only` и sha. Свой экспорт подключается, если готов до T9.
- C1 H1, «только sha как гейт» (уточнено, а не отклонено целиком): первичен разобранный JSON с порядком ключей, sha — подтверждение. sha зависит ещё и от форматирования, которое не является поведением GL.
- C2 O5.5 и C1 M1, «прогон обёртки ahmed / c16 `--pseudo` как эталон»: не принято без решения пользователя, потому что исполняет код ahmed. Вынесено в вопрос 1.

---

# Приложение: исходная записка по интеграции в ноутбук (integ.md; где расходится с §4 выше — действует §4)

## TASK C: где c16 зависит от обёртки GLACIER ahmed и как её заменить (план прогонов)

### 0. Итог
- **Узкое место — N1.** Встроенный драйвер seyit (Apache-2.0) запускает `gl_runner.py` ahmed по пути, а `GL_PKG` нужен ему как каталог. Поэтому `--own-gl` должен дать N1 свой фасад `gl_runner.py`: тонкий слой над `casmi.glft.runner` с API из списка `NEED` драйвера. Интерфейс задаёт сам драйвер (код seyit), а не реализация ahmed. Больше половины имён уже есть в `src/casmi/glft/runner.py` (строки 40–138, 198, 278).
- **Ограничение на импорт.** В процессе ноутбука `casmi` — это пакет ahmed из V4CODE (яч. 20:2, 20:11; яч. 21:3–6). Значит, всё, что грузится в сам ноутбук (glue: `run_gl` / `rerank_multi`, фасад для `load_gl` и `selftest`), не должно импортировать `casmi.*`. Мешает `glft/data.py:42` (`from casmi.adducts …`), а он нужен для `ce_bucket` / `instr_token`.
- **Минимальный патч.** Меняются только строки яч. 25:116–118 и 123–124. Имя `GL_PKG` переназначается на каталог фасада, имя `gl_fuse` — на наш glue. Тогда блок N1 (строки 1037, 1193, 1195) и яч. 29, 33, 36 не меняются ни на байт.
- **Упаковка.** Новый маленький приватный датасет `kratosyan/casmi-glr` (<1 МБ), по прецеденту `casmi-e1fpnet-code` (CLEAN_ALLOWED: 1016). Пересобирать `casmi-code` нельзя, подробности в §2.
- **sha c3a8e2df… — это не финальный файл.** Это sha хвоста V1.1 и контроля E004. Финальный `submission.csv` идёт после оверлея E006 (64e657bd…) и rank2, и его sha в логе нет: его надо взять из выхода c16.
- **Самая дешёвая и точная проверка — replay.** Свой раннер прогоняется на точных входах c16 (`gl_work/gl_in.json`, `n1_work/n1_in.json`, копии есть локально в `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/c16_out/`). Код ahmed при этом не исполняется. Цена около 10 T4-мин.

Нумерация ячеек с 0, как в задаче. Тексты ячеек я выгрузил в `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/taskc/cells/`.

### 1. Карта точек касания

#### 1a. Ноутбук c16 (`artifacts/kaggle/e006_c16_kernel/casmi26-e006-c16.ipynb`)

| ячейка:строка | что | что делает `--own-gl` |
|---|---|---|
| kernel-metadata.json | `dataset_sources`: casmi26-glacier, casmi26-iceberg, casmi-code (без версий) | добавить `kratosyan/casmi-glr`; casmi26-glacier оставить ради `ckpt/glacier.pt` |
| 0 (md) 23–29, 47–53 | титры: «licence of wrapper … not stated»; N1 «scored by the attached casmi26-glacier package» | текст про свой раннер и sha чекпойнта (сборщик: 2550–2559, 3922–3925) |
| 8:59–75 | `simulator_rdkit_wheel`, `_simulator_pkg = find('casmi26-iceberg/**/ice_runner.py')` | без изменений (сторона ICE и сайт) |
| 13:10, 14:14 | в `*_FIND_NAMES` есть `'gl_runner.py'`; проверки на коллизию в выходах кернелов: 13:26–28, 14:~58 | без изменений. Ограничение: в `casmi-glr` нет файлов с именами из этих списков (`gl_runner.py`, `ice_runner.py`, `MANIFEST.json`, `*.whl` и т.д.) |
| 16 (OURS_SRC) | внутри: стр. 14–16 `ICE = False`; стр. 181–214 мёртвая ветка `find('gl_runner.py')`, `gl_fuse.run_gl/rerank_multi` | не исполняется. Можно не трогать; вычистить — отдельно, в `notebooks/casmi26_submission.ipynb`. 16:8–13 линкует только casmi-code/-artifacts/-static/rdkit-wheel, так что новый датасет OURS не видит |
| **25:104** | `_claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')` внутри try ICE (функция ноутбука 25:26–55, не обёртка ahmed) | без изменений (§3) |
| **25:114** | `GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = …, 1.0, 4000` | не трогать: это якорь BENCH_GL_AT (сборщик 2913) и `--gl-budget` (4830–4832) |
| **25:116–118** | `GL_PKG = …find('casmi26-glacier/**/gl_runner.py')`, `sys.path.append(GL_PKG)`, `import gl_fuse` | **заменить**: найти `casmi-glr` по своему маркеру; assert sha файлов (пины сборщика); `GL_CKPT = find('casmi26-glacier/**/ckpt/glacier.pt')` + assert sha; собрать `/kaggle/working/glr_pkg/{gl_runner.py ← наш фасад, ckpt/glacier.pt → symlink}`; `GL_PKG = этот каталог`; `gl_fuse = <наш glue, загрузка по пути под приватным именем>`. Ничего ahmed в `sys.path` |
| 25:120–122 | фильтр только [M+H]+ | без изменений |
| **25:123–124** | `gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', …, site=ice_site, wheels=ICE_PKG/wheels, extra_args=['--any-rdkit'])` | наш `run_gl(code, gl_items, тот же workdir, site, ckpt=GL_CKPT)`. **`--any-rdkit` наш CLI отвергнет** (runner.py:523–536), поэтому вызов надо переписать. Те же файлы `gl_in.json`, `gl_out.json`, `gl_out.json.meta.json` |
| 25:125–130 | печать GL meta; `except` → `GL_SCORES = {}`, `CLAW_GL_HEALTH` | строку 130 сохранить побайтно: это якорь вставки N1 (`N1A_AT_GLFAIL`, сборщик 2281) |
| 25:158 | `N1_SITE = '/kaggle/working/ice_site'` | без изменений |
| 25:185 | `N1_GL_RUNNER_SHA256 = '5c4f7431…'` | правка n1a_edits: sha нашего фасада |
| 25:646–985 | `N1_DRIVER_SRC` (seyit): `NEED` 671–673, `load_gl` 684–693 (`os.path.join(pkg,'gl_runner.py')`), `setup_env(ns(any_rdkit=False))` 882–883, `load_model(abspath(pkg), dev, log)` 892, `Predictor` 893, **`G.HAVE_NUMBA` 894 (в NEED его нет)**, meta `gl_runner_sha256` 875 | без изменений (sha закреплён). Всё закрывает фасад |
| 25:1037–1038 | `n1_run`: `[python, glb_driver.py, GL_PKG, …, '--site', N1_SITE, '--wheels', ICE_PKG/wheels]` | текст тот же, `GL_PKG` уже указывает на фасад |
| 25:1186–1187 | **assert** sha встроенных `glb_core.py` / `glb_driver.py` | без изменений |
| 25:1193–1194 | `N1DR.load_gl(GL_PKG)`, `N1DR.selftest(_n1_G)` **в процессе ноутбука** | фасад обязан импортироваться без `casmi.*` |
| 25:1195–1197 | sha `gl_runner.py` против `N1_GL_RUNNER_SHA256` | **только печать** (см. 1c) |
| 25:1199, 1208, 1219 | `ice_fuse.build_ice_input` | ICE, остаётся |
| 25:1328–1337 | N1-SOFT: при сбое N1 только лог | без изменений |
| 25:1389, 1414 | `gl_rerank` → `gl_fuse.rerank_multi(…, [ice, gl], [ICE_LAM, GL_LAM])`; список PubChem | текст тот же, функция наша |
| 27:157–172 | `CLAW STAGE SCORED`, `run_manifest.json`: `gl_n_scored` из `gl_work/gl_out.json.meta.json` (`n_mols_scored`) | наш meta с тем же полем; добавить `gl_runner={kind, code_sha, facade_sha, ckpt_sha}` |
| 29:41–43 | `gl_of(mid)` + `gl_fuse.rerank_multi(fsm, …, [{}, _g])` (слияние яч. 19) | без изменений текста |
| 32:12–20 | **жёсткий assert** `glacier.status == 'ok'`, если в тесте есть [M+H]+ | наш meta пишет `status` в тот же путь |
| 33:37–40 | `gl_fuse.rerank_multi(…, [{}, _gl], …)` | без изменений текста |
| 36:68, 93–107 | `scope["gl_of"]`, `scope["gl_fuse"].rerank_multi(…, [ice if N1 else {}, gl])`; 36:242 provenance только записывается | без изменений текста |

#### 1b. Сборщик `scripts/prepare_kaggle_e006.py`

| строки | что | изменение |
|---|---|---|
| 1004–1019 (1007 glacier) | `CLEAN_ALLOWED` | + `"{user}/casmi-glr"` (нужно для m12) |
| 3233–3251, 3282–3285 | `clean_allowed` и проверка датасетов в `check_clean` | ничего, кроме записи в allowlist |
| 1509–1511, 2492 | `E1_OWN_FIND_EXTRA` (с `gl_runner.py`), `BIO_FIND_NAMES` | новый assert при сборке: имена файлов `casmi-glr` не пересекаются со всеми `*_FIND_NAMES` |
| 4907 | сборка `datasets` | + `casmi-glr` при `--own-gl` |
| 2913–2915, 4830–4832 | якорь бюджета GL | строку 25:114 сохранить |
| 2259–2300, 3838–3877 | пины N1A: `N1A_BLOCK_SHA256` (2277), `N1A_PCLOG_SHA256` (2278), `N1A_LITERAL_SHA256` (2279–2280); сверка `n1a_source` с исходной ячейкой E006 из `args.src` | без изменений: пины на источник, до правок; от порядка патчей не зависят |
| 3879–3894 | `n1a_edits` | + правка строки 25:185 (и при желании assert вместо печати) |
| 3958–3970 | `patch_n1`, якоря `N1A_AT_GLFAIL` / `N1A_AT_GLOF` | должны пережить наш патч |
| 2095–2186 | GL-COVERED: `GL_COVERED_CELL` (`_gc_z`, `_gc_sim`, `_rerank_covered`), `GLC_CELL_OLD_SHA256` | образцом не служит: T14 (docs/icr-design.md) выполнена — прежний блок заменён ячейкой, написанной заново чистой стороной по поведенческой спецификации (арифметика — `casmi.glr.fuse`: `_z`, `_value`, `_clean`; тесты — векторы `tests/fixtures/t14` и оракулы `glr.fuse` / `icr.fuse`); прежний текст остаётся только как sha256 для старых сборок |
| 546, 572 | псевдо-дамп: `inspect.getsource(gl_fuse)`, meta GL | с `--own-gl` в дамп попадёт наш модуль |
| 2550–2559, 3904–3908, 3922–3925 | титры, `n1_doc`, `n1_attr` | текст |
| 4412 | место для аргумента `--own-gl` | новый флаг |
| tests/test_prepare_e006.py:5637–5644 | `E006_LINE` | + c16g / m12g; без флага сборки побайтно прежние |

#### 1c. sha в N1: только печать
- `N1_GL_RUNNER_SHA256` сравнивается и печатается в 25:1195–1197; драйвер пишет его в meta (25:875 → `n1_out.json.meta.json` `"gl_runner_sha256": "5c4f7431…"`). Assert нет ни в ноутбуке, ни в сборщике.
- Реально решает только `NEED`: при нехватке имён `RuntimeError` (25:690–692) → `N1 FAILED`, но мягко (25:1328–1337) → `N1_REPORT.verdict = FAILED` (25:1359) → `run_manifest.n1` (27:168).
- Если фасад неполон, N1 на скрытом тесте тихо пропадёт, а ноутбук не упадёт.
- Чего не хватает в нашем runner для `NEED`:
  - `setup_env(ns, log)` — site в `sys.path`, `msp.load()`, при `any_rdkit=False` проверка RDKit 2025.03, вернуть версию;
  - `smiles_ok` → `(ok, why)` поверх `canon()`, общий `_CANON`;
  - `prep_spectrum(sp)` в форме со словарём;
  - на уровне модуля: `prep_query`, `entropy_sim`, `merge`, `post`, `ce_bucket`, `HAVE_NUMBA`;
  - `load_model(pkg, dev, log)` с чекпойнтом `<pkg>/ckpt/glacier.pt`.
- Уже есть: `Predictor`, `_CANON`, `molecule_jobs`, `score_molecule`, `is_covered`, `spectrum_ce`, `instr_token`, `SUM_CE`, `FLOOR`/`TOPK`/`POWER`/`ENTW`/`TOL`/`PPM`, `write_json`, `Log`.
- Самотест драйвера (25:795–827) задаёт ожидания: `timsTOF` → `QTOF`; `ce_bucket(0.0) == 5.0`; без CE — `SUM_CE`.

### 2. Как доставить пакет в кернел

| вариант | вердикт |
|---|---|
| A. Новая версия `casmi-code` | **нет.** На Kaggle лежит снимок 2026-10-15 (сверено через `datasets files`: fragments.py 10 567 Б, _official_metric.py 14 208 Б). С тех пор в `src/casmi` изменились `_official_metric.py` (снятие стерео, 16 140 Б) и `fragments.py` (12 304 Б), добавлены модули. Датасет подключён без версии к c12/c16/m12, и через него работают OURS (яч. 16) и PC-OURS (сборщик 1192): A/A сломается, и любая пересборка c12 тоже |
| B. `casmi-train-code` | запасной. Glft там от 2026-10-17, размеры совпадают с локальными (runner 25 824, spectra 9 650, msp 16 889). Но это 168 файлов вместе со скриптами, его нет в allowlist, под фасад его всё равно надо перевыпускать, аудит коллизий `find()` больше |
| C. **Новый `kratosyan/casmi-glr`** | **рекомендую.** Изолирован от OURS, проверка `--clean` — одна строка, прецедент — `casmi-e1fpnet-code`, закрепляется по sha |
| D. Встроить в ноутбук строками | возможно, но вендор ~650 КБ раздувает ноутбук; только как запасной |

**Состав `casmi-glr`:**
- `casmi/__init__.py`;
- `casmi/glft/{__init__,runner,spectra,msp,conds}.py` — `conds.py` новый, без импортов `casmi`: `is_positive`, `instr_family`, `instr_token`, `spectrum_ce`, `ce_bucket` из `data.py:76–143`, а `data.py` их реэкспортирует;
- `casmi/glft/vendor/**` (ms_pred, LinSATNet, `LICENSE-*`, `NOTICE.md`);
- `glr_glue.py` — `run_gl`, свой `rerank_multi` / `_z`, без `casmi`;
- `glr_facade.py` — копируется в рантайме в `glr_pkg/gl_runner.py`;
- `LICENSE` (MIT для нашего кода);
- `glr_manifest.json` с sha256 каждого файла.

Сборщик вшивает sha из локальных файлов; ячейка сверяет их с подключёнными (как E2-BANKS). Это заодно ловит залежалую версию датасета (ловушка из CLAUDE.md про «ready»). Лицензия в `dataset-metadata`: у `casmi-code` стоит CC0 (prepare_kaggle.py:61) — для MIT-кода выбрать согласованную и проверить, какие имена принимает Kaggle.

**Чекпойнт:**
- Остаётся `casmi26-glacier/ckpt/glacier.pt`, пин `9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12`, 60 531 887 Б. Значение взято из MANIFEST.json ahmed как данные; в прогоне G0 подтвердить своим sha в логе.
- Assert стоит в ячейке GL до запуска. При несовпадении → GL FAILED → assert 32:20 роняет и коммит, и скрытый прогон (громко).
- Своя проверка: строгий `load_state_dict` (runner.py:184) и число параметров 15 108 154 в логе. sha пишется в `run_manifest`.
- Позже чекпойнт (MIT) можно переложить в свой датасет и отвязаться от casmi26-glacier.
- Мелкая нестыковка: `vendor/NOTICE.md` называет `5a47cecc…` sha архива `GLACIER_checkpoint.zip`, а LICENSE-NOTICE ahmed — sha `best.ckpt`.

### 3. Сайт колёс
- Сайт собирает функция ноутбука `_claw_preseed_site` (25:26–55, из линии CLAW, не `install_site` ahmed) вместе с `simulator_rdkit_wheel` (8:59–72) из `casmi26-iceberg/wheels`. В c16 там: rdkit 2025.3.6, pytorch_lightning 2.6.6, torchmetrics 1.9.0, lightning_utilities 0.15.3, einops 0.8.2.
- Нашему раннеру нужен только **RDKit 2025.03** (Kekulize в 2026.03 другой, 25:18–21) и einops, если есть. PL заменяет `msp`.
- **Опираться на этот сайт.** Те же байты дают тот же RDKit; второй pip — лишний путь кода и ~1 мин.
- Защита в ячейке GL: нет `<site>/.ice_site_ok` → вызвать `_claw_preseed_site(ICE_PKG, site)` (функцию ноутбука); assert `meta['rdkit'].startswith('2025.03')` на коммите, на скрытом прогоне — лог.
- Фасад N1 с `any_rdkit=False` должен требовать 2025.03.
- Колёса — сторонние под своими лицензиями, допустимы. Когда будем менять ICE, их стоит перенести в свой датасет.

### 4. Проверка и цена

**(a) Локально на CPU, 0 GPU:**
1. Фасад: загрузить встроенный `N1_DRIVER_SRC` (код seyit, не ahmed). Проверить `load_gl(facade)` по `NEED`, `selftest(G)`, режим `--fake` на `n1_in.json` из c16 и реальный прогон с крошечным чекпойнтом (tests/test_glft_model.py:28–35).
2. Изоляция: подложить поддельный `casmi` в `sys.modules` и убедиться, что glue и фасад грузятся и самотест проходит.
3. Контракт `run_gl`: возвращает `{}` при сбое и никогда не бросает исключение; пишет три файла; статусы `ok` / `budget` / `error`; есть `n_mols_scored`.
4. `rerank_multi`: со одним словарём — как один ре-скорер; при полном покрытии ≡ `_rerank_covered` (2105–2143); NaN → 0; группы по формуле внутри `top_n`; слоты сохраняются; `min_covered = 2`; `tie_eps`. Плюс replay финального слияния на данных c16 (`e004_candidate_inputs.json`: prefusion/engine2, `ice_out.json`, `gl_out.json`; в `experiment_audit_factorial.json` 11 строк glacier) до sha c3a8e2df / 64e657bd. Нужны скачанные CSV и `chem.score_key`.
5. Сборщик: каждый якорь ровно один раз; `E006_LINE` без флага побайтно прежний; m12 + `--own-gl` проходит `check_clean`; в собранном ноутбуке нет `casmi26-glacier/**/gl_runner.py` и `import gl_fuse`.
6. По желанию: CPU-replay `gl_in.json` с настоящим чекпойнтом (60 МБ, скачивание — по согласию). Ждём совпадения top-1; ≤1e-5 на CPU против CUDA не гарантировано.

**(b) G0-b** (`artifacts/kaggle/glft_score_parity`, собран 2026-10-17; `run.py` совпадает с текущим шаблоном — проверено):
- Входы:
  - датасеты: `casmi-train-code` (glft актуален: последний коммит glft 57ff4cb от 2026-10-17 11:54 UTC совпадает с датой файлов на Kaggle), `rdkit-wheel`, `casmi26-glacier` (чекпойнт и эталон `gl_runner`, :168–179), `casmi26-iceberg` (колёса, :108–143);
  - кернелы: `casmi-train-bccore` (bc1 `gl_cands` / `gl_queries`, :186–196), `kartu72/casmi-train-bcsim0/1` (официальные шарды, :206) — все COMPLETE, статус проверил;
  - образ: `GOOD_IMAGE` = образ c16.
- Сравнивает: свой раннер в основном окружении; свой раннер с site; `gl_runner` ahmed на тех же items (исполняет его код на Kaggle, только для диагностики).
- Вердикт: `/kaggle/working/glft/parity/parity.json`, поля `verdict.PARITY_RUNNER` / `PARITY_PIPE` (:254–258) и `cmp`; в логе строка `GLFT PARITY: runner …, pipe …` (:265).
- **Встроенное правило слабее цели A/A** (q95 ≤ 1e-5, но max ≤ 1e-3). Нам нужно `cmp['ours_site-gl_runner'].max ≤ 1e-5` и `only_* == 0` (:243–247); вердикт ужесточить.
- CLI совпадает с runner.parse (:161–162 и 523–536).
- Не покрывает: glue, фасад N1 / merged CE, `rerank_multi`.
- Если раннер поменяется, нужно перевыпустить `casmi-train-code` или переключить кернел на `casmi-glr`.
- Цена 15–30 T4-мин (glacier-ft-plan.md:363); с `--hours 1` потолок — 3 прогона × 900 с (:213).

**(b′) Новый режим G0-c replay (рекомендую):**
- Тот же сборщик, `kernel_sources` + `kratosyan/casmi26-e006-c16`.
- Наш `run_gl` на `gl_in.json` сравнить с `gl_out.json`: 748 скоров, 1507 предсказаний.
- Встроенный драйвер с нашим фасадом на `n1_in.json` сравнить с `n1_out.json`: mean/merged по каждому спектру, 39 спектров, 8 merged-CE, 1817 предсказаний.
- Код ahmed не исполняется. Цена 5–10 T4-мин, можно в одной сессии с G0-b.

**(c) A/A на коммите** (c16 + `--own-gl`, slug например `casmi26-e006-c16g`). Скачать оба выхода (`kaggle kernels output`) и сравнить:
- `gl_in.json` равен после разбора JSON;
- `gl_out.json`: те же ключи и та же картина null, max|Δ| ≤ 1e-5 (цель — 0);
- meta GL: `ok`, 11/11/11, 748/748, `n_bad_smiles 0`, rdkit 2025.03.6 (лог c16:122);
- `n1_in.json` равен; `n1_out.json` |Δ| ≤ 1e-5; driver ok, 39 / 8 / 1817 (лог :138); `N1A … verdict OK` (:144); `CLAW STAGE SCORED | ice=11 gl=11` (:153);
- хвост V1.1 = c3a8e2df (:171); reference = submission = c3a8e2df (:175); FACTORIAL control c3a8e2df / submission 64e657bd (:178);
- `experiment_audit_factorial.json` идентичен: glacier 11, ours_gap 1, placeholder 388;
- финальный `submission.csv` после rank2: его sha брать из выхода c16 (в `c16_out` нет ни `submission.csv`, ни `run_manifest.json`);
- поля `run_manifest`: `gl_health`, `gl_n_scored`, `ice_n_scored`, `n1`, новое `gl_runner`.

Активных молекул на коммите 12 (11 с GL), так что побайтное совпадение необходимо, но не достаточно. Цена: c16 шёл 1745 с, то есть ~30–35 T4-мин, одна сессия.

**(d) A/A на LB (по желанию):** ждём счёт, точно равный c16. Тратит 1 из 5 сабмитов в день; смысл есть, только когда известен счёт c16. Скрытый прогон занимает часы (бюджеты ICE 5400 / GL 4000 / N1 1200 с). Списывается ли он с квоты 30 ч — не проверено.

### 5. m12
- Да, GL там есть: в `clean_m12_kernel/kernel-metadata.json` те же casmi26-glacier и casmi26-iceberg.
- Яч. 27:116–123 **побайтно совпадает** с c16 25:113–130 (проверено). `rerank_multi` вызывается в 27:139 и в яч. 31. Финальное слияние — свой `_rerank_covered` (яч. 35, 36). N1 нет.
- Флаг применим с теми же якорями, плюс запись в CLEAN_ALLOWED. Ограничение на импорт `casmi` в процессе такое же.
- A/A m12g против m12 — ~30 мин. m-линия заморожена, но SIM-4 m12 не закрывает (c-line-plan:51).

### 6. Порядок прогонов
1. Код локально: `conds.py`, API фасада в runner, `glr_glue`, `prepare_kaggle_glr.py` + манифест, `--own-gl` в сборщике e006, режим replay в glft_score, тесты. 0 GPU.
2. Прогнать тесты (a).
3. По согласию: создать `kratosyan/casmi-glr`, сверить файлы (`datasets files --page-size 200`) и sha.
4. GPU, до 2 сессий параллельно: G0-c replay + G0-b, ≈0.5 T4-ч. Ворота: max|Δ| ≤ 1e-5 и одинаковое покрытие.
5. A/A коммит c16g, ≈0.55 T4-ч. Ворота — список из (c).
6. По желанию: A/A на LB, затем m12g (≈0.5 T4-ч).

Итого ≈1.1 T4-ч (+0.5 с m12) из 30 в неделю.

**Главные риски паритета:**
- LinSATNet: у ahmed своя переписанная версия (его LICENSE-NOTICE), у нас оригинал 0.1.3. Выбор точек разрыва может считаться чуть иначе.
- Его `src/ms_pred` по размеру отличается от upstream (chem_utils 26 034 против 25 156 Б) — CRLF или правки.
- Порядок и состав батчей (runner.py:339–347): если батчи не совпадут, шум ~1e-7.
- Ничьи в топ-100 у `post` и топ-k (spectra.py:13–16).
- Семантику `rerank_multi` (`min_covered`, `tie_eps`) восстанавливаем по описанию и своему коду; проверять replay-ем.