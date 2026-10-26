<!-- Дизайн для чистой стороны WP11: читать можно (вместе с docs/icr-spec.md). Инструменты грязной стороны (скраб, инвентарь) лежат вне репозитория и чистой стороне не нужны. -->
# WP11 / SIM-4: свой раннер ICEBERG `icr` (`--own-ice`) — итоговый дизайн, ред. 2 (25.10)

Файлы грязной стороны (скраб `scrub.py`, инвентарь DGL/scatter `inv.py`) хранятся вне репозитория; чистой стороне они не нужны: поверхность из инвентаря приведена в §3.2.

**Цель.** c16i = c16h + `--own-ice`. Сюда же входят правки атрибуции ячейки 0 из плана c-линии §4 и, если готово, пины sha оставшихся входов ahmed (§4.4).
- **Коммит.** c16i побайтно равен c16h:
  - `ice_in.json` `7821a295…2b3bb1`, `ice_out.json` `8120233f…bb83324`;
  - `gl_in.json` `cc0d37dc…b2ed63`, `gl_out.json` `d0d5d6a5…417fd5`;
  - `n1_in.json` `81308f3d…df6f8`, `n1_out.json` `2c9f6d5d…2ed2ae`;
  - `eng_lists` `59a6b5ed…`, factorial `665aa777…` (final `64e657bd…`);
  - сабмит.
- **Скрытый прогон.** Тот же путь кода. Пути, которых нет в коммите (несколько чанков, `[M+Na]+`, корзина NaN-CE, OOM, исключения модели), закрываются отдельными доказательствами: §3.4, §6 и S5–S7 в §7.

**Статус чистоты.**
- **Источники.** Документ ссылается только на спецификацию A (в репозитории — `docs/icr-spec.md` без тегов), наш код, официальный ms-pred 708148c2 и ячейки c16h как потребителей.
- **Чего нет.** Нет кода обёртки, её строк и её внутренних имён. Правила записаны прозой, таблицами и векторами, а не кодом.
- **Скраб ред. 2** (`scrub.py`, §5.3):
  - общих с обёрткой идентификаторов вне белого корпуса — 14; все они — публичные имена API DGL/torch_scatter (`_ID`, `in_degrees`, `copy_src`, `scatter_mean`, …) и имя контракта среднего скора ICE (§4.5);
  - серий из ≥ 10 токенов — 2; обе — контракт §5 (`__all__` и сигнатура `run_ice`).
- **Спецификация A** проходит тот же скраб в T1. После этого документ можно отдать чистой стороне вместе с `docs/icr-spec.md`.

**Обозначения.**
- `cN:L` — ячейка c16h номер N, строка L (дамп ячеек c16h).
- `B:L` — `scripts/prepare_kaggle_e006.py`.
- `VEN` — `src/casmi/glft/vendor/ms_pred`.
- `OFF` — `…/scratchpad/ice/mspred_708148c2/src/ms_pred`.
- «К1-x» / «К2-x» — замечания критик 1 и 2.

---

## 0. Решения (сводка)

1. **Новый пакет `src/casmi/icr`, glr не меняется.**
   - Любой изменённый байт под `src/casmi/glr` меняет манифест casmi-glr `4e0199a8…`. Это касается и симлинков `glr/vendor` → `glft/vendor`, `glr/msp.py` → `glft/msp.py`.
   - Такое изменение ломает `tests/test_prepare_glr.py:58-66` и пересборку c16h.
   - icr переиспользует неизменённые модули glr через симлинки `icr/_glr/*`.
   - icr **не зависит от `glft/msp.py`**: свои заглушки лежат в `icr/stubs.py` (К2-M5).
2. **casmi26-iceberg заменяется тремя входами:**
   - `kratosyan/casmi-icr` — датасет с кодом и вендором (MIT);
   - `kratosyan/casmi-iceberg-ckpt` — кернел; готов: PASS, EXPERIMENTS §42;
   - `kratosyan/casmi-sim-wheels` — CPU-кернел, берёт 5 колёс с PyPI под теми же именами; нужно согласие (вопрос 1).
   - Запасной вариант B, если скачивание с PyPI не разрешено: casmi26-iceberg остаётся смонтированным **только ради `wheels/*.whl.ice`**. Это сторонние колёса со своими лицензиями, sha запинены. Код оттуда не импортируется и не запускается.
3. **Ноутбук: перепривязка имён.**
   - Правки: c25:59-61, c8:74, одна строка `run_manifest` в c27, тексты c0.
   - `ICE_PKG` и симлинк `wheels` связываются **до** проверок (К1-L4 = К2-M6).
   - Все потребители работают без изменений.
4. **DGL и torch_scatter для ICE — свои модули** `icr/dglsub.py` и `icr/tscatter.py`.
   - Реализуется и проверяется на паритет только поверхность, которая есть на пути (§3.2).
   - Всё остальное громко падает с `IcrUnsupported` и считается в meta.
5. **Патчи GGC и pack заданы требованиями, а не чужим кодом:** «побитно равно функции вендора на нашем dglsub» плюс функциональная необходимость (§2.5).
6. **PyTorch Lightning.**
   - По умолчанию — настоящий PL 2.6.6 из site, как у эталона. В логе c16h среди отсутствующих модулей заглушён только `pygmtools`.
   - Заглушка PL — диагностика `--icr-stub-pl`.
   - S1 гоняет оба режима (К1-L2, К2-M3).
7. **Предсказание.**
   - Новый `IcePredictor` с правилами P1–P8 и E1–E5 (§2.6).
   - План, задания, скор и цикл чанков берутся из `glr.core` без изменений.
8. **Цель — побитное равенство.** Если оно недостижимо — §8: стандартное вето Δ ≥ −0.004 или остаёмся на c16h (К1-L6, К2-M4).
9. **Пути только скрытого прогона:**
   - паритет исключений — таблица условий raise (§3.4);
   - векторы состава батчей для нескольких чанков, смешанных аддуктов, NaN-CE и OOM — спецификация §9.6;
   - S5 обязателен, если есть данные;
   - S6 — масштаб и скорость;
   - S7 — только с согласия пользователя (К1-M4, К2-H3).

---

## 1. Пакет и поставка

### 1.1 Дерево репозитория (новое)

```
src/casmi/icr/
  __init__.py      docstring (MIT; clean room по docs/icr-spec.md)
  facade.py        → датасет icr_facade.py → <ICE_PKG>/icr_runner.py
  api.py           CLI, site, окружение, загрузка моделей, main/meta     спец. §1, §2.1–2.4, §2.9, §3.1
  stubs.py         свои заглушки: absent (семантика §2.3 п.3), плейсхолдеры, блок ray, PL-заглушка (диагностика)
  loader.py        загрузчик вендора ICEBERG                            §2.2, §2.3, §2.6, §2.8
  dglsub.py        подмножество DGL                                      §6.1–6.5, §6.7, таблица raise §6.8
  tscatter.py      подмножество torch_scatter                            §6.6, §6.7, §6.8
  patches.py       forward GGC, векторный pack, перенаправление кэша     §3.2, §2.8
  core.py          accept_smiles, post_ice, cut_size, IcePredictor        §3.3–3.7
  fuse.py          модуль ноутбука (только stdlib)                       §5
  pins.py          только литералы: sha256 и байты gen/inten
  _glr/            симлинки на неизменённые файлы: __init__.py, conds.py, kernels.py, peaks.py, core.py, api.py, pins.py,
                   LICENSE-MIT-ahmedberatozer.txt → ../../glr/*   (msp.py НЕ подключается)
  vendor/          NOTICE.md (своя, таблица sha на 22 строки), LICENSE-ms-pred → ../../glft/vendor/LICENSE-ms-pred
    ms_pred/**     17 пофайловых симлинков в ../../glft/vendor/ms_pred
                   + 4 настоящих файла: iceberg/{gen_model,inten_model,joint_model}.py, magma/run_magma.py
scripts/prepare_kaggle_icr.py        датасет [--release → scripts/icr_release.json], replay-кернел
scripts/prepare_kaggle_simwheels.py  CPU-кернел casmi-sim-wheels [--release → scripts/simwheels_release.json]
docs/icr-spec.md                     спецификация A после скраба (T1), без тегов
tests/test_icr_{vendor,stubs,dgl,scatter,patches,core,api,fuse,torture,cleanroom}.py,
tests/test_prepare_icr.py, tests/test_prepare_simwheels.py
```

**Почему `_glr` работает без `msp.py`.**
- При загрузке `_glr/api.py` импортирует только `.conds`, `.core`, `.kernels`, `.peaks`, `.pins` (glr/api.py:25-30).
- msp и linsat подгружаются лениво внутри `setup_env`, `load_model` и `set_linsat`, а icr эти функции не вызывает.

**Замыкание вендора ICE — 21 `.py` и LICENSE** (спец. §2.6):
- `__init__.py`;
- `common/{__init__,chem_utils,denoising_utils,fingerprint,misc_utils,parallel_utils,splitter}.py`;
- `iceberg/{dag_data,gen_model,inten_model,joint_model}.py`;
- `magma/{fragmentation,run_magma}.py`;
- `nn_utils/{__init__,dgl_graph_ops,dgl_modules,form_embedder,mol_graph,nn_utils,transformer_layer}.py`.

`common/plot_utils.py`, `nn_utils/tune_utils.py` и `nn_utils/base_hyperopt.py` не поставляются: вместо них плейсхолдеры (§2.4). В `iceberg/` и `magma/` нет `__init__.py`, как в официальном коде: это пакеты-пространства имён.

**4 новых файла** — побайтные копии официальных (LF):

| файл | sha256 | байт |
|---|---|---|
| `iceberg/gen_model.py` | `f2091cd6757139e1f38b3183cd691c8b6aad8c62f9b0a904b15a55b6ba59f4b6` | 34130 |
| `iceberg/inten_model.py` | `75d3d0534d213518a35d0cd9d4ee4d3f398f0b1518e2f5083491eba1a6cd572d` | 33766 |
| `iceberg/joint_model.py` | `6db7008dcd16dd545a19a80350f3de925b3e8bab614c387810924cc5fd601034` | 7769 |
| `magma/run_magma.py` | `a2d3b71b17aa9eb781b35f06532c55cbff9327e628cb4114bec8d92913c34222` | 22485 |

### 1.2 Входы Kaggle

| вход | вид | содержимое | заменяет |
|---|---|---|---|
| `kratosyan/casmi-icr` | приватный датасет, `--dir-mode zip`, одна папка `casmi_icr/` | `icr_facade.py`, `icr/**` (симлинки разыменованы), `LICENSE` (MIT, команда), `NOTICE.md`, `icr_manifest.json` (`{"format":1,"files":{rel:{sha256,bytes}}}`, sort_keys, без дат) | `ice_runner.py`, `fuse.py`, `shim/**` |
| `kratosyan/casmi-iceberg-ckpt` | выход кернела (готов) | `ckpt/gen.pt`, `ckpt/inten.pt`, `iceberg_ckpt_export.json` | `ckpt/*.pt` |
| `kratosyan/casmi-sim-wheels` | выход кернела (CPU + интернет; нужно согласие) | ровно 5 `wheels/<имя>.whl.ice`, `simwheels_manifest.json`, `NOTICE.md`, `licenses/**` | `wheels/*.whl.ice` |

**Чекпойнт.** V0 выполнен: EXPERIMENTS §42, коммит 4ebcc92; отчёт — `…/scratchpad/iceckpt_v1/iceberg_ckpt_export.json`.

| файл | sha256 | байт |
|---|---|---|
| `ckpt/gen.pt` | `96aa974b6521e759863e134fa515197788ceed4fdce32c1c6c65f23c4b55c823` | 14 561 116 |
| `ckpt/inten.pt` | `a9bd8c8905b2857dd6f64a9918b70698ba36cdc871b4a71f63977869fbdba838` | 13 792 909 |

- Тензоры (у gen их 39) побитно равны официальным, порядок тот же, `_metadata` сохранён.
- hp равны официальным, ключей на `_` нет.
- С файлами эталона (`deef0451…`, `c49e330e…`) побайтно не совпадают: у эталона лишний ключ `source` (+128 Б), поэтому отличаются `data.pkl` и `.data/serialization_id`.

**hp (К1-M7, К2-M2):**

| модель | `mpnn_type` | `pool_op` | `root_encode` | `set_layers` | `frag_set_layers` | `pe_embed_k` | `include_unshifted_mz` | `embed_instrument` | `hidden_size` |
|---|---|---|---|---|---|---|---|---|---|
| gen | GGNN | avg | gnn | 0 | — | 14 | — | true | 512 |
| inten | GGNN | avg | gnn | 0 | 3 | 0 | true | true | 256 |

**Колёса.** Пины взяты из **нашего** выхода `c16h_out/ice_site/*.dist-info/direct_url.json` (К1-L3):

| файл (в датасете — с суффиксом `.ice`) | sha256 |
|---|---|
| `rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl` | `ed5565d4d6423def7c52eb20a6263afcd979383757086dec92f57e77d7c7f856` |
| `pytorch_lightning-2.6.6-py3-none-any.whl` | `71f95c7b22f25c4f91cc659e1734bcdc6c69c8b66543f2ed2d78dbe29ce2f167` |
| `torchmetrics-1.9.0-py3-none-any.whl` | `bfdcbff3dd1d96b3374bb2496eb39f23c4b28b8a845b6a18c313688e0d2d9ca1` |
| `lightning_utilities-0.15.3-py3-none-any.whl` | `6c55f1bee70084a1cbeaa41ada96e4b3a0fea5909e844dd335bd80f5a73c5f91` |
| `einops-0.8.2-py3-none-any.whl` | `54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193` |

**Правила имён для всех трёх входов.** Проверяет `check_names` (образец `prepare_kaggle_glr.py:128-131`); выходы кернелов дополнительно сверяются в S0.
- Никаких имён из `FORBIDDEN` (`prepare_kaggle_glr.py:58`).
- В casmi-icr нет `.whl`.
- В casmi-sim-wheels нет голых `*.whl`. Причина:
  - c8:32 и c8:64 ищут `rdkit-*.whl` по всем входам;
  - `OURS_SRC` (c16) ставит первый найденный `rdkit-*.whl`;
  - c14:50-56 ищет и сверяет файлы по именам.
- **Ни одного базового имени, которое ноутбук ищет через `find()`** (К1-L3).
  - Список строится AST-сканом литералов `find`, `find_all` и `glob` во всех ячейках.
  - Сюда входят `E2_*_FIND_NAMES` (c13:10, c14:14: `MANIFEST.json`, `ice_runner.py`, …), `test.parquet`, `pc_*` и `pool_*`.
  - Служебные файлы выхода кернела (`__notebook__.ipynb`, `*.log`, `__results__.html`) тоже сверяются со списком.

### 1.3 Раскладка в ноутбуке

`ICE_PKG = '/tmp/icr_pkg'`:
- `icr_runner.py` — копия `icr_facade.py`;
- `icr` → `<casmi-icr>/icr`;
- `ckpt/gen.pt` и `ckpt/inten.pt` → casmi-iceberg-ckpt;
- `wheels` → `SIM_WHEELS_DIR` (связывается в c8).

Это повторяет блок OWN-GL (B:3823-3847). Файла `ice_runner.py` нет нигде: имя раннера свободно (спец. §5.3 п.3).

### 1.4 Гигиена имён

**Процесс ноутбука:**
- добавляется только `sys.modules['icr_fuse']`, привязанный к глобальному `ice_fuse`;
- `sys.path` не трогается;
- `fuse`, `casmi.*` и `ice_runner` не импортируются;
- `scope["ice_fuse"]` (c36:118) и `inspect.getsource(ice_fuse)` (B:546) работают с модулем, загруженным по пути, как уже работают с `glr_fuse`.

**Подпроцесс раннера:**
- приватное имя пакета `_icr_pkg`; загрузка через `spec_from_file_location(..., submodule_search_locations=[dir])`, как в `src/casmi/glr/facade.py:22-33`;
- записи в `sys.modules` этого процесса: `dgl`, `dgl.function`, `dgl.nn`, `dgl.nn.pytorch`, `dgl.backend`, `dgl.backend.pytorch`, `torch_scatter`; при `--icr-stub-pl` ещё `pytorch_lightning*`;
- `ms_pred` берётся из `icr/vendor`;
- имя `casmi` не нужно.

---

## 2. Модули

### 2.1 Переиспользуется без изменений (через `icr/_glr`)

| что нужно (спец.) | наш код |
|---|---|
| §4.1 `is_covered`, `instr_token`, `spectrum_ce` (включая NCE), `ce_bucket` | `glr/conds.py:34-97` |
| §2.5 ядра `clean_peaks`, `prep_query`, `entropy_sim`, `SIM_EPS`, `cache=False`, запасной путь без numba | `glr/kernels.py` (MIT-копия casmi.e1) |
| §4.2 `prep_spectrum`; §4.4 `merge`; FLOOR/TOPK/POWER/ENTW/TOL/PPM | `glr/peaks.py:15-32, 57-68` |
| §4.3 план и задания | `glr/core.py:116-142`, `build_plans` `:368-379` |
| §4.5 средний скор ICE ноутбука (среднее конечных сходств плана) | `glr/core.py:145-188` |
| §4.6 цикл чанков: дедупликация, memo проверки, первые 5 отказов, страж 50, порог после добавления, flush | `glr/core.py:396-458`: `score_all(..., check=core.accept_smiles)`; у предиктора использует только `.cache` и `.predict(jobs, deadline)` |
| константы | `glr/core.py:28-32` (`OOM_MIN_KEYS`, `SPLIT_PARTS`, `GUARD_REJECTS`, `LOGGED_REJECTS`); `glr/api.py:44-58` (`SITE_MARKER`, `PIP_INSTALL`, `PIP_TAIL`, `CUBLAS_CFG`, `ERR_TAIL`, `BAD_INPUT_CHARS`, `LOG_TAIL`) |
| §1.3/1.4 атомарный `write_json` (`allow_nan=False`); `Log` | `glr/api.py:63-95` |
| §2.1 список колёс, имя при стейджинге, чтение маркера | `glr/api.py:107-109, 128-139` |
| §2.2 `_site_dir`, `_unload` | `glr/api.py:176-185` |
| §2.9 `_torch_runtime` (meta `torch` и `device`, потоки, memfrac, детерминизм) | `glr/api.py:391-410` |
| провенанс: `sha256_file`, `_numba_version`, `_dist_version`, `cpu_model` | `glr/api.py:98-103, 225-248` |

**Контракт атрибутов переиспользуемых функций (К1-M1 = К2-M1):**
- `_torch_runtime(a, meta, log)` читает ровно `a.device`, `a.threads`, `a.memfrac` и `a.nondeterministic` (glr/api.py:391-410).
- Поэтому в парсере icr флаг `--nondeterministic` — это `store_true` с dest `nondeterministic`.
- Если dest назвать иначе, в защищённой области возникнет `AttributeError`, статус станет `error`, и ноутбук упадёт на c32:18.
- Тест проверяет, что у результата `parse([...])` есть ровно эти атрибуты.

**Не переиспользуется:**
- из `glr.core`: `canon`, `smiles_ok`, `Featurizer`, `batch_size`, `Predictor`;
- `glr.peaks.post` — отличается в 3 местах (спец. §3.4);
- из `glr.api`: `find_wheels`, `install_site`, `setup_env`, `load_model`, `parse`, `_read_input`, `main`, `_pred_stats` (у ICE другие ключи meta);
- `glr.api.align_onehot` — **никогда**: ICE использует полную таблицу из 4 приборов;
- всё из `glft/msp.py`.

### 2.2 `facade.py` → `icr_facade.py` (спец. §2.5, §5.3)

- Сделан по образцу `glr/facade.py:1-36`. Первый оператор — `sys.dont_write_bytecode = True`.
- Затем пакет `_icr_pkg` загружается по пути, реэкспортируется `api.main`, под `__main__` процесс выходит с его кодом.
- На уровне модуля импортируются только stdlib, numpy и numba (через `_glr.kernels`).
- torch, rdkit, `dglsub`, `tscatter` и вендор импортируются лениво.
- Тест (К2-LOW): после импорта фасада `'torch' not in sys.modules`, иначе `CUBLAS_WORKSPACE_CONFIG` не подействует.

### 2.3 `api.py` (спец. §1, §2.1–2.4, §2.9, §3.1)

**`parse(argv)`** (§1.1) — эталонный парсер с `allow_abbrev` argparse по умолчанию.
- Позиционные аргументы: `pkg`, `inp`, `out`.
- Опции и значения по умолчанию:
  - `--device cuda`, `--budget 0.0`;
  - `--site`: `$ICE_SITE` или `/tmp/ice_site`, читается при разборе;
  - `--bs 96`, `--chunk-jobs 3000`, `--threads 0`, `--memfrac 0.0`;
  - `--nondeterministic` (`store_true`, dest `nondeterministic`), `--any-rdkit`, `--quiet`.
- Опций `--wheels`, `--ckpt` и `--linsat` **нет**.

**Свои опции** — отдельный парсер с `allow_abbrev=False` и `parse_known_args` (образец `glr/api.py:323-338`):
- `--gen-sha`, `--inten-sha` — только для тестов;
- `--icr-stub-pl`, `--icr-vendor-ggc` — диагностика.

Ни одна из них не делит префикс с эталонной опцией, поэтому эталонные сокращения не меняются. Ошибка разбора → `SystemExit(2)`, файлы не пишутся.

**`main(argv)`** (§1.5–1.7). Порядок как в glr `main` (glr/api.py:421-…), с отличиями ICE:
1. **Детерминизм.** `CUBLAS_WORKSPACE_CONFIG` выставляется до любого импорта torch, как в glr/api.py:426-428.
2. **Лог и дедлайн.** Свой `Log` с префиксом `[icr …]`, затем `t_start`. Дедлайн равен `t_start + budget` при `budget > 0`, иначе ∞.
3. **Начальная meta.** Ключи 1–7 в порядке §1.4: `status, n_mols, n_mols_scored, n_mols_covered, n_cands, n_scored, errors`. Ключа `model` нет.
4. **Чтение входа под try.** При ошибке:
   - статус `bad_input`, `out = {}`;
   - meta только с ключами 1–7; в `errors` одна запись — repr исключения, обрезанный до `BAD_INPUT_CHARS`;
   - пишутся оба файла, код 0;
   - если не удалась сама запись, исключение выходит наружу (код 1).
5. **`out` строится вне try** (§1.2/§1.6):
   - ключ — `str(mid)`, значения — null для каждого кандидата, в порядке кандидатов;
   - повторный `mid`: позиция ключа от первого вхождения, значение от последнего;
   - вход не «список dict» → неперехваченное исключение, код 1, файлов нет.

   Это намеренно отличается от glr `_read_input` (glr/api.py:363-372).
6. **Счётчики и первая запись.** Заполняются `n_mols` и `n_cands`. Запись 1: `out.json` целиком из null.
7. **Защищённая область** (`BaseException`), по шагам:
   - `meta['rdkit'] = setup_env(a, log)`;
   - `_glr.api._torch_runtime(a, meta, log)`;
   - `load_models`, затем `t_load`;
   - создание `IcePredictor`;
   - `_glr.core.build_plans`, затем `n_mols_covered`;
   - `_glr.core.score_all(..., check=core.accept_smiles)`;
   - статистика в порядке `n_pred`, `n_pred_fail`, `t_pred` (округлён до 2 знаков), `n_bad_smiles`, `pred_per_s` (по неокруглённому времени);
   - `max_mem_gb` — только на `cuda*`;
   - статус `ok` или `budget`.

   Любое `BaseException` → статус `error`, в `errors` пишется хвост traceback длиной `ERR_TAIL`. Порядок вставки ключей даёт правило §1.4: «8–11 — заполненные, 12–17 — только после статистики».
8. **Хвост meta.** Сначала `seconds`, затем `log_tail` (последние `LOG_TAIL` строк). После `log_tail` идёт наш провенанс (§1.4 МОЖНО):
   - `runner='casmi-icr'`, `gen_sha256`, `inten_sha256`;
   - `numba`, `llvmlite`, `cpu_model`, `torch_cpu_capability`;
   - `pl` — версия или `'icr stub'`;
   - `ggc` — `'icr'` или `'vendor'`;
   - `dgl='icr.dglsub'`, `torch_scatter='icr.tscatter'`;
   - `n_unsupported` (§2.6, правило E5).
9. **Финальная запись.** Сначала `out`, потом `meta`. Ошибка записи → код 2. Строка лога о статусе пишется после записи.

Fail-fast нет (§3.6). Статусы `budget` и `error` роняют ноутбук на c32:18.

**`prepare_site(pkg_dir, site_dir, log)`** (§2.1). От `glr/api.py:142-173` отличается двумя правилами:
- колёса берутся **только** из `<abspath(pkg)>/wheels`;
- если колёс нет, site считается готовым только при маркере, который существует **и** равен `''`; иначе — исключение.

Остальное как в glr:
- `want` — базовые имена через `'\n'`, без завершающего перевода строки;
- маркер совпал → pip не запускается;
- иначе колёса копируются в `<site>/.wheels` без суффикса `.ice` и ставятся pip с флагами `PIP_INSTALL`;
- ненулевой код pip → исключение с хвостом вывода `PIP_TAIL`;
- затем `.wheels` удаляется и пишется маркер;
- строка лога пишется до pip.

**`setup_env(a, log)`** (§2.2–2.4):
1. `site = _site_dir(a.site)`; если site задан, вызывается `prepare_site`.
2. `sys.path = [vendor_root, site, остальное…]` без дублей.
3. Выгружаются корни `rdkit`, `dgl`, `torch_scatter`, `ms_pred`, `pytorch_lightning`, `pygmtools`; затем `invalidate_caches`.
4. Предупреждения `SyntaxWarning` и `DeprecationWarning` игнорируются.
5. `loader.load_iceberg(vendor_root, stub_pl=a.icr_stub_pl)` и одна строка лога со списком заглушённых корней.
6. `import rdkit`. Без `--any-rdkit` требуется версия с префиксом `2025.03`. Функция возвращает версию.

**`load_models(pkg, dev, log, gen_sha=None, inten_sha=None, vendor_ggc=False)`** (§3.1–3.2), для `gen` и `inten`:
1. `sha256_file(<pkg>/ckpt/<name>.pt)` равен пину `pins.ICR_*_SHA256`; тесты могут подменить пин.
2. Загрузка: `torch.load(map_location='cpu', weights_only=True)`.
3. Ключей hp на `_` быть не должно: при их наличии — исключение, а не фильтр (К2-M2).
4. `FragGNN(**hp)` / `IntenGNN(**hp)`, затем `load_state_dict(strict=True)`.
5. **Защитные проверки — по атрибутам построенной модели, а не по hp** (К1-M7). Так ловятся подставленные значения по умолчанию: у `inten_model.py` по умолчанию `"PNA"` (OFF:31).
   - У обеих моделей: `mpnn_type == 'GGNN'`, `root_encode == 'gnn'`, `pool_op == 'avg'`, `set_layers == 0`.
   - Нарушение → исключение, статус `error`.
6. `JointModel(gen, inten).to(dev).eval()`, затем `patches.install(vendor_ggc)`.
7. Строка в `<pkg>/icr_loads.jsonl` (образец `glr/api.py:268-276`).

### 2.4 `stubs.py` и `loader.py` (спец. §2.2, §2.3, §2.6, §2.8; К1-M2, К1-M3, К2-M5)

**`stubs.py`** — наш код, во время работы не зависит от `glft/msp.py`. Приёмы можно брать из msp: это наш MIT-код.
- **Absent-заглушка с семантикой спец. §2.3 п.3:**
  - ложна в логическом контексте;
  - итерация пустая, длина 0;
  - атрибут с заглавной буквы — класс, от которого можно наследоваться;
  - вызов возвращает заглушку.

  Это отличается от `msp._Absent`, который падает на bool, iter и len.
- **Плейсхолдеры** для трёх модулей:
  - `ms_pred.common.plot_utils` — функции `plot_*` ничего не делают;
  - `ms_pred.nn_utils.tune_utils`;
  - `ms_pred.nn_utils.base_hyperopt`.

  Все три помечены `__icr_placeholder__`.
- **Блок `ray`:** импорт даёт `ModuleNotFoundError` с `name='ray'`.
- **PL-заглушка** — только при `--icr-stub-pl`:
  - `LightningModule` с методами `save_hyperparameters`, `freeze`, `log`;
  - модули `pytorch_lightning.utilities`, `.loggers`, `.loggers.logger`.

**`load_iceberg(vendor_root, *, stub_pl=False) -> list[str]`:**
1. В `sys.modules` ставятся семейство `dgl` из `dglsub.build()` и `torch_scatter` из `tscatter.build()`. При `stub_pl` — ещё PL-заглушка.
2. Ровно для четырёх корней спец. §2.3 п.3 — `pygmtools`, `h5py`, `multiprocess`, `platformdirs`:
   - сначала пробуется **настоящий** импорт;
   - **любое** `BaseException` → записи этого корня удаляются из `sys.modules`, и он отдаётся absent-заглушкой.

   Все остальные модули (`einops`, `tqdm`, `pandas`, `rdkit`, настоящий PL, …) импортируются обычным образом, их сбой громкий. На GOOD_IMAGE ожидается заглушка только у `pygmtools`, как у эталона.
3. Плейсхолдеры ставятся первым элементом `meta_path`; добавляется блок `ray`.
4. `import ms_pred.common`, затем `patches.redirect_cache(...)`. Это делается до любой проверки SMILES (VEN `common/chem_utils.py:22, 306-319`).
5. Импорт `ms_pred.nn_utils` и `ms_pred.iceberg.{gen_model,inten_model,joint_model}`; последний подтягивает `magma.run_magma`.
6. **Проверка происхождения:**
   - у каждого модуля `ms_pred*` с заданным `__file__` файл лежит под `vendor_root`;
   - у пакетов-пространств имён (`ms_pred.iceberg`, `ms_pred.magma`) под `vendor_root` лежит каждый элемент `__path__`;
   - модули с `__icr_placeholder__` пропускаются.
7. Функция возвращает список заглушённых корней для лога.

### 2.5 `patches.py` — требования вместо кода (спец. §3.2, §2.8; К2-H1)

**Патч 1. Forward GGC.**
- **Куда ставится:** атрибут класса `ms_pred.nn_utils.dgl_modules.GatedGraphConv.forward`. Используются атрибуты вендора `_out_feats`, `_n_steps`, `_n_etypes`, `linears`, `gru` (VEN `dgl_modules.py:23-117`).
- **Зачем.** Forward вендора падает на графе без рёбер: assert на минимуме типов рёбер (VEN `dgl_modules.py:149-152`). Исключение в батче делит батч (правило E4), поэтому меняется состав соседних батчей и их биты.
- **Требования:**
  - (а) на любом графе, где forward вендора, исполненный на **нашем** dglsub, не падает, результат побитно равен ему;
  - (б) на графе без рёбер исключения нет, результат — GRU от нулевых агрегатов на каждом шаге;
  - (в) никаких записей в `ndata` и `edata`;
  - (г) `etypes=None` трактуется как «все рёбра типа 0». На пути это не встречается: GGNN всегда передаёт `e_ind` (VEN `nn_utils.py:256-260`).
- **Оракул (L1):** forward вендора на dglsub (VEN `dgl_modules.py:118-185`). Случайные графы, несколько типов рёбер, пустой тип, 2–3 шага, CPU и CUDA; сравнение побитное.

**Патч 2. Векторный pack.**
- **Куда ставится:** в оба имени — `ms_pred.nn_utils.pack_padded_tensor` **и** `ms_pred.nn_utils.nn_utils.pack_padded_tensor`. OFF `joint_model.py:130, 133` ищет функцию через пространство имён в момент вызова.
- **Зачем — скорость.**
  - Функция вендора (VEN `nn_utils.py:1086`) синхронизируется с хостом на каждой строке.
  - В вызове на :133 строк столько, сколько фрагментов в батче.
  - Бюджет ICE на скрытом прогоне — 5400 с, ожидаемое время ~4100 с (EXPERIMENTS: бенчмарк 3046 с на 300 молекул).
  - Замедление грозит статусом `budget` и падением на c32:18.
- **Требования:** побитно равен функции вендора на любых длинах, включая нулевые; без синхронизации с хостом на каждый элемент.
- **Оракул (L1):** функция вендора, побитно, на CPU и CUDA.

**Патч 3. Перенаправление кэша.**
- **Куда ставится:** `ms_pred.common.chem_utils.user_cache_dir`.
- **Зачем.** Вендор пишет в пользовательский кэш (VEN `chem_utils.py:22, 306-319`): это мусор в выходе кернела и зависимость от `platformdirs`.
- **Требования:** корень — отдельный временный каталог процесса под `/tmp`, вне `/kaggle/working`; создаётся с правом записи.
- **Тест:** в `~/.cache` ничего не пишется; работает и с absent-заглушкой `platformdirs`.

### 2.6 `core.py` (ICE; спец. §3.3–3.7)

**Константы (§3.7):**
- пороги длины SMILES 60/90/140 → делители 1/2/4, длиннее — 8;
- `K_POST = 100`, `MAX_NODES = 100`, `THRESHOLD = 0.0`, `PREC_MZ = 0.0`;
- константы OOM берутся из `_glr.core` (`OOM_MIN_KEYS`, `SPLIT_PARTS`).

**`accept_smiles(smi) -> (bool, str)`** (§3.5):
1. `MolFromSmiles` с санитизацией по умолчанию; None или 0 атомов → отказ.
2. Все `GetSymbol()` входят в `ms_pred.common.VALID_ELEMENTS` (VEN `chem_utils.py:38`).
3. Круг InChI на функциях вендора (`rm_stereo` → `inchi_from_smiles` → `smiles_from_inchi`) даёт непустой SMILES, который снова разбирается.
4. Любое исключение → отказ с причиной длиной до `REASON_CHARS` (glr/core.py:25).

Лимита 100 атомов, канонического ключа и собственного memo нет: memo за прогон живёт внутри `score_all`.

**`post_ice(arr, k)`** (§3.4):
1. Оставляются пики с интенсивностью > 0. Фильтра по m/z **нет**.
2. Ключ пика — m/z в float64, округлённое `np.round` до 4 знаков.
3. Уникальные ключи — `np.unique` с обратным индексом.
4. Сумма интенсивностей по ключу (float64) — `np.bincount` с весами.
5. Если ключей больше `k`: порядок по убыванию суммы — `np.argsort` с видом сортировки **по умолчанию**; берутся первые `k`, затем они снова упорядочиваются по ключу.
6. Результат — ключи float32 и суммы, делённые на максимум, float32. Пустой вход → два пустых массива float32.

**`cut_size(bs, L)`** = `max(1, bs // d)`, где `d` — делитель по порогам длины.

**`IcePredictor(model, dev, bs, log)`.** Отдаёт то, что использует `score_all`: `.cache` и `.predict(jobs, deadline) -> bool`. Плюс счётчики `n_pred`, `n_pred_fail`, `t_pred`, `n_unsupported` и рабочий `bs`.

| правило | содержание |
|---|---|
| P1 | К расчёту берутся задания чанка, которых **нет** в кэше. Ключ со значением None считается присутствующим, поэтому неудачи не повторяются в следующих чанках. Набор отсортирован. |
| P2 | Пустой набор → True без проверки дедлайна. |
| P3 | Группировка по условию (adduct, instr, ce); условия обходятся по возрастанию. Таймер `t_pred` стартует после группировки. |
| P4 | Внутри условия SMILES упорядочены по паре (длина строки, строка). |
| P5 | Перед каждым батчем: если `time.time()` больше дедлайна — прибавить прошедшее время к `t_pred` и вернуть False. |
| P6 | Размер батча. От текущей позиции берётся окно из рабочего `bs` элементов (или до конца условия). `L` — длина последнего SMILES в этом окне. Батч — первые `cut_size(bs, L)` элементов от текущей позиции; следующий батч начинается сразу за ним. Вектор: K1 ce40 = 96×7, 48, 28 (§9.1). |
| P7 | Выходы сопоставляются со входами по позиции. Записывается только сопоставленная часть: если выходов меньше, хвост не записывается и не считается. |
| P8 | Запись: пара (m/z float64, интенсивность float64), если выход есть и m/z непусты, иначе None. `n_pred` растёт на 1 на каждый сопоставленный ключ. `n_pred_fail` растёт только при отсутствии выхода (исключение); пустой спектр даёт None, но неудачей не считается. |

**Обработка исключения в батче из n ключей:**

| правило | содержание |
|---|---|
| E1 | Строка лога. Если устройство не равно строке `'cpu'` — `torch.cuda.empty_cache()`. |
| E2 | Если текст исключения содержит `'out of memory'` и n > `OOM_MIN_KEYS`, рабочий `bs` до конца прогона становится меньшим из текущего значения и max(`OOM_MIN_KEYS`, ⌊n/2⌋). |
| E3 | n = 1 → результат [None]. |
| E4 | Иначе батч делится на последовательные части по max(1, ⌊n/`SPLIT_PARTS`⌋) ключей; каждая обрабатывается рекурсивно по E1–E5. P6 к частям не применяется. |
| E5 | `IcrUnsupported` (наш класс, наследник `Exception`) обрабатывается так же — ради паритета — и дополнительно считается в `n_unsupported` (К2-LOW). Ворота S1, S5 и S6: `n_unsupported == 0`. |

**Вызов модели** — `JointModel.predict_mol` (сигнатура OFF `joint_model.py:64-78`) под `torch.no_grad()`:

| аргумент | значение |
|---|---|
| `smi` | **всегда список**, даже при n = 1: строка переключает на небатчевую ветку (OFF `joint_model.py:97-104`) |
| `collision_eng` | список из n значений `float(ce)` |
| `precursor_mz` | список из n значений `PREC_MZ` |
| `adduct`, `instrument` | списки из n одинаковых значений условия |
| `threshold`, `max_nodes`, `binned_out`, `device` | `THRESHOLD`, `MAX_NODES`, False, `dev` |

Каждый спектр из поля `spec` результата переводится в float32 на CPU, затем в numpy и передаётся в `post_ice(·, K_POST)`.

### 2.7 `fuse.py` (спец. §5; API ноутбука)

**Ограничения (§5.0):**
- один файл; импорты — ровно `os`, `sys`, `json`, `math`, `time`, `subprocess`;
- никаких numpy, torch, rdkit, `casmi`, относительных импортов, правок `sys.path` и `__file__` на уровне модуля;
- `__all__ = ['build_ice_input', 'ice_candidates', 'run_ice', 'rerank']`, плюс публичная `loads_audit` вне `__all__`.

**`ice_candidates`** — по §5.1.

**`build_ice_input`** (§5.2): порядок групп и ключей спектра, правила для списков чисел и строк, `covered_only` (точное `'positive'`, два аддукта).

**Правило списочного поля (К1-M8):**
- поэлементное приведение к float выполняется целиком под одной защитой;
- `TypeError`, где бы он ни возник (в том числе от элемента: None, `pd.NA`, вложенный список) → поле становится None, спектр остаётся;
- `ValueError` → спектр выбрасывается;
- предварительной проверки «итерируемо ли» **нет**.

Векторы — §9.5 плюс новые на `TypeError` от элемента.

**`run_ice(pkg_dir, items, workdir='/tmp/ice_work', device='cuda', budget_s=2700.0, site='/tmp/ice_site', python=None, extra_args=(), grace_s=300.0, log=print)`** (§5.3):
- `RUNNER = 'icr_runner.py'`; файлы `ice_in.json` / `ice_out.json`; `--wheels` не передаётся;
- тайм-аут: **None при `budget_s <= 0`**, иначе `budget_s + grace_s` (К2-LOW);
- вывод раннера читается как текст в строгой кодировке по умолчанию; ошибка декодирования обрабатывается как любая ошибка запуска — результат `{}` (К1-L5);
- код возврата не проверяется;
- `META_LOG_KEYS` — тот же кортеж из 11 ключей, что в `glr/fuse.py:22-23`;
- на своих ошибках функция не бросает; исключение из самого `log` выходит наружу.

**`rerank`** — §5.4, правила E1–E9:
- E4 **не** ловит `TypeError`/`ValueError`;
- E7: `lam` не приводится к float;
- сетки ничьих нет;
- `_z` — арифметика `glr/fuse.py:83-103` (наш MIT-код; совпадает с E6);
- оракул тестов — `glr.fuse.rerank_multi(..., [ice], [lam], top_n, min_covered)`.

**`loads_audit(pkg_dir)`** — по образцу `glr/fuse.py:169-185`.

### 2.8 `pins.py`

Только литералы:
- `ICR_GEN_SHA256 = '96aa974b…c823'`, `ICR_GEN_BYTES = 14561116`;
- `ICR_INTEN_SHA256 = 'a9bd8c89…a838'`, `ICR_INTEN_BYTES = 13792909`.

Полные значения — в §1.2.

---

## 3. DGL / torch_scatter с побитной семантикой

### 3.1 Принцип

- **Структура** (id, порядок рёбер, маски, степени, счётчики батча) считается целочисленно и точна при любой реализации. **Порядок** всё равно важен: он задаёт порядок накопления float.
- **Float-редукции.** Каждая — ровно тот примитив torch, что указан в §6.7. На CUDA при `use_deterministic_algorithms(True, warn_only=True)` и тех же порядке и формах он воспроизводится бит в бит.
- **Устройство — часть паритета:**
  - граф на CPU, проиндексированный CUDA-маской, остаётся на CPU (§6.2 `node_subgraph`);
  - `dgl.graph` без рёбер сохраняет устройство входа (VEN `dgl_graph_ops.py:276`).
- **Цена ошибки.** Ошибка в порядке float-сумм не всегда сводится к шуму ~1e-6 (К2-H3).
  - Хэш фрагментов вендора считается через `update_all(u_mul_e, sum)` и `sum_nodes` (VEN `dgl_graph_ops.py:451-467`; вызов — OFF `gen_model.py:645-652`).
  - От этого хэша зависит, какие фрагменты выживают.

### 3.2 Поверхность на пути

Источник — AST-инвентарь замыкания (`inv.py`). Что остальные ветки недостижимы, гарантируют проверки §2.3 п.5.

| имя | где | float? | приоритет |
|---|---|---|---|
| `dgl.graph` | VEN `mol_graph.py:149`, `dag_data.py:450`, `dgl_graph_ops.py:276` | нет | паритет |
| `dgl.batch`, `dgl.unbatch` | VEN `dag_data.py:634, 747, 1008`, OFF `gen_model.py:537, 563`, VEN `nn_utils.py:1186-1187` | порядок | паритет |
| `dgl.node_subgraph` / `.subgraph` (bool-маски), `dgl.NID` | VEN `dgl_graph_ops.py:156-171, 295` | нет | паритет |
| `dgl.reorder_graph` | VEN `dgl_graph_ops.py:187` | нет | паритет |
| `dgl.sum_nodes` | VEN `dgl_graph_ops.py:424, 432, 467` | да | паритет |
| `update_all(u_mul_e, sum)`; `fn.copy_u`/`copy_e`/`sum` (на уровне модуля и в forward вендора) | VEN `dgl_graph_ops.py:464`, `dgl_modules.py:19-20, 161, 179` | да | паритет; `copy_e` и subset `apply_edges` нужны для оракула L1 |
| `set_batch_num_*`, `local_scope`, `.to`, `apply_edges` (все рёбра), `edges()`, `in_degrees` | VEN `dgl_graph_ops.py`, `dag_data.py` | частично | паритет |
| `dgl.nn.AvgPooling` | OFF `gen_model.py:221`, `inten_model.py:259` | да | паритет |
| `torch_scatter.scatter(sum)` по long `e_ind` | VEN `nn_utils.py:1147` (`random_walk_pe`; у gen `pe_embed_k=14`) | нет (long) | паритет |
| `scatter_min` (long) | VEN `dgl_graph_ops.py:43-48` | нет | паритет; пустой слот = 0 |
| `scatter_softmax`, `scatter_add(dim_size=…)`, `scatter_max` | OFF `inten_model.py:665, 669, 685` | да / да / маска | паритет |
| `dgl.nn.GlobalAttentionPooling`, `GraphConv`, `dgl.backend.pytorch.pad_packed_tensor`/`pack_padded_tensor`, `rand_graph` | ветки `pool_op='attn'`, `set_layers>0` и другие | — | имена разрешаются (импорт в VEN `nn_utils.py:32`), вызов → `IcrUnsupported`; ветки закрыты проверками `pool_op == 'avg'` и `set_layers == 0` |

### 3.3 Правила (спец. §6; внутренние имена переименованы)

**`DGLGraph`** (§6.1):
- тензоры источников и приёмников (long) хранятся и отдаются `edges()` как есть;
- `ndata` и `edata` — обычные dict;
- **счётчики узлов и рёбер по членам батча** — long-тензоры на устройстве графа;
- `set_batch_num_*` принимает список или тензор, приводит к long, ничего не проверяет;
- `clone` копирует dict поверхностно;
- `local_scope`: на входе dict поверхностно копируются, на выходе восстанавливаются **исходные объекты** dict;
- `in_degrees`/`out_degrees` — через `bincount`;
- обращение к отсутствующему атрибуту → `IcrUnsupported` с именем атрибута (К2-LOW).

**Функции модуля** (§6.2):
- **`batch`:**
  - устройство — как у первого графа;
  - смещения узлов — исключающая кумулятивная сумма;
  - ключи `ndata`/`edata` — как у первого графа, конкатенация в порядке графов;
  - вложенные батчи раскрываются.
- **`node_subgraph`:**
  - bool-маска → узлы через `nonzero` по возрастанию; индекс-тензор → узлы в заданном порядке;
  - ребро остаётся, если остались оба его конца; порядок — по возрастанию старого id;
  - пишется `_ID`;
  - счётчики членов — `bincount(minlength=B)` при B > 1, иначе один элемент.
- **`reorder_graph('custom', edge_permute_algo='src')`:**
  - новый узел i = старый `perm[i]`;
  - рёбра упорядочены `torch.argsort(new_src, stable=True)`;
  - поддерживаются также варианты `'dst'` и `None`;
  - пишется `_ID`, счётчики копируются.
- **`sum_nodes`/`mean_nodes`:** аргумент `weight` **игнорируется**.

**`apply_edges`** (§6.3):
- на всех рёбрах результат UDF пишется в `edata`;
- на подмножестве id: если ключа ещё нет, создаются нули формы (E, …) с dtype результата; затем копия; строки пишутся с приведением к dtype существующего поля;
- батч рёбер даёт `.src` и `.dst` (все признаки узлов, собранные по концам рёбер) и `.data`.

**`update_all`** (§6.3) — только встроенные функции:
- сообщения: `copy_u`/`copy_src`, `copy_e`/`copy_edge`, `u_mul_e`, `u_add_e`, `u_mul_v`; при broadcast форма дополняется справа;
- `sum` — нули (N, …) и `index_add_` по оси 0 по приёмникам;
- `mean` — та же сумма, делённая на `bincount(dst, minlength=N).clamp(min=1)` в нужном dtype;
- `max`/`min` и `apply_node_func` → `IcrUnsupported`.

**`dgl.nn.AvgPooling`, `SumPooling`** (§6.4): сегменты — `repeat_interleave(arange(B), счётчики узлов)`.

**`tscatter`** (§6.6):
- `dim` берётся по модулю `src.dim()`; broadcast индекса и размер выхода — по §6.6.
- `scatter_add`/`scatter_sum`:
  - выход — `src.new_zeros(size)`, **если `out is None`, иначе `out`**; это проверка на None, а не на истинность тензора (К1-L5);
  - затем `scatter_add_`; переданный `out` накапливается на месте.
- `scatter_mean` — сумма, делённая на счётчик с `clamp(min=1)`.
- `scatter_max`/`scatter_min`:
  - значения — `new_zeros(size).scatter_reduce(amax|amin, include_self=False)`, поэтому пустой слот = 0;
  - arg — наименьшая позиция со значением слота; у пустого слота arg = длина оси;
  - arg вычисляется всегда: это часть API torch_scatter.
- `scatter(reduce=sum|add|mean|max|min)`.
- `scatter_softmax`:
  - максимум — `scatter_reduce` от −inf с `include_self=True`;
  - затем `exp(src − максимум по индексу)`;
  - знаменатель — `scatter_add_`;
  - деление.
- Для GL в msp `scatter` сделан через `scatter_reduce('sum')` (msp.py:221-225) и там остаётся. Для ICE используется `scatter_add_`.

### 3.4 Паритет исключений (новое; К1-M4)

- **Почему это важно.** Исключение внутри `predict_mol` запускает правило E4 и меняет состав батчей, а значит, и биты соседей.
- **Требование.** dglsub и tscatter бросают исключение **ровно** там, где эталон, и не бросают там, где он не бросает.
- **Таблица.** Грязная сторона дописывает в спецификацию таблицу §6.8 «условие → бросает ли / какой класс» для каждой функции из §3.2.
- **Минимальный набор строк:**
  - `batch([])`;
  - `pad`/`pack` с суммой длин ≠ N;
  - `scatter_*` с `dim_size` меньше максимального индекса + 1;
  - пустой индекс — размер 0, без исключения;
  - `node_subgraph`, после которого не осталось узлов, — без исключения;
  - `reorder_graph` с неполной перестановкой;
  - `graph` с `num_nodes` меньше максимального id;
  - `sum_nodes` на пустом графе.
- Тесты L0 проверяют каждую строку.

### 3.5 Лестница проверок (код обёртки нигде не исполняется)

| уровень | где | что | доказывает |
|---|---|---|---|
| L0 | CPU, локально | ручные векторы §6: порядок рёбер после batch/subgraph/reorder, `_ID`, счётчики, восстановление `local_scope`, нули subset `apply_edges`, broadcast, пустой слот `scatter_min` = 0; **таблица raise §6.8** | семантику |
| L1 | CPU, локально | оракулы из MIT-кода: forward GGC вендора **на нашем dglsub** против патча, побитно; pack вендора против векторного, побитно; эталоны в float64 для сегментных sum/mean/softmax | эквивалентность патчей и верность формул |
| L2 | CPU, локально | трассы через `TorchDispatchMode`, только для операций пути: `aten.index_add_` (ось 0, в нули того же dtype), `aten.index_put_`, `aten.scatter_add_`, `aten.scatter_reduce` amax/amin с заданными `include_self` и начальным значением; Linear на собранных строках E_i×d | что используются верные примитивы и формы |
| L3 | CPU, локально | AST-инвентарь замыкания (§3.2): каждое имя разрешается, имена вне пути дают `IcrUnsupported` | что ничего не пропущено (≈0.1 д) |
| L4 | T4, replay | `icr.selfcheck('cuda')`: L1 и правила устройства из L3 на GPU | поведение патчей на GPU |
| L5 | T4, replay | 6 эталонных классов, `ice_out.json` побайтно | сквозной паритет коммита (решающая проверка) |
| L6 | CPU, локально | **пытка** (К1-M4): вендорные gen+inten с крошечными весами (hp нашего экспорта, `hidden_size` 16) на списке `C`, `O`, `CO` (один в батче, граф без рёбер), `[Na+].[Cl-]`, Fe/Co/B/Si, изотопы, длина > 140, несвязные молекулы. Ожидание: ни одного `IcrUnsupported`, исключения только из таблицы §6.8 | отсутствие неожиданных raise |

Грязный рецензент сверяет таблицу операций L2 и таблицу raise с эталоном **чтением**. Расхождения уходят только поправками к спецификации; код не передаётся.

---

## 4. Изменения сборщика (`scripts/prepare_kaggle_e006.py`, `--own-ice`)

### 4.1 Константы (рядом с OWN-GL, B:3819-3872)

| константа | значение |
|---|---|
| `ICR_RELEASE` | `scripts/icr_release.json`: `manifest_sha256`, `facade_sha256`, `n_files`, `bytes` |
| `SIMWHEELS_RELEASE` | `scripts/simwheels_release.json`: `manifest_sha256`, `files` |
| `OWN_ICE_CKPT_KERNEL` | `"casmi-iceberg-ckpt"` |
| `OWN_ICE_CKPT_GLOBS` | `("casmi-iceberg-ckpt/**/ckpt/gen.pt", "casmi-iceberg-ckpt/**/ckpt/inten.pt")` |
| `OWN_ICE_WHEELS_KERNEL` | `"casmi-sim-wheels"` |
| `OWN_ICE_WHEELS_GLOB` | `"casmi-sim-wheels/**/simwheels_manifest.json"` |
| `OWN_ICE_DROP` | `["ahmedberatozer/casmi26-iceberg"]` (в варианте B не используется) |
| `OWN_ICE_OLD` | c25:59-61 дословно |
| `OWN_ICE_C8_OLD` | c8:74 дословно |

### 4.2 Новые блоки ноутбука

**`OWN_ICE_NEW`** — внутри try ICE в c25, по форме как `OWN_GL_NEW`. Порядок изменён (К1-L4, К2-M6):
1. **Сначала** `ICE_PKG = '/tmp/icr_pkg'` и симлинк `wheels` → `SIM_WHEELS_DIR`. Так GL (c25:146) и N1 (c25:1060) получают колёса даже при сбое проверок ICE.
2. Проверки:
   - sha файла `find('casmi-icr/**/icr_manifest.json')` равен `'__MANIFEST__'`;
   - sha каждого файла из манифеста совпадает.
3. Раскладка: `icr_runner.py` (копия фасада); симлинки `icr`, `ckpt/gen.pt`, `ckpt/inten.pt`.
4. `icr/fuse.py` загружается по пути как `icr_fuse`, регистрируется в `sys.modules`, затем `ice_fuse = …`.
5. `ICR_INFO = dict(kind='own', manifest_sha256, facade_sha256, wheels_manifest_sha256)`; печать `OWN-ICE …`.

c25:62 и всё, что дальше, не меняется. `_claw_preseed_site(ICE_PKG, …)` (c25:26-52, 104) пишет тот же маркер, что в c16h, если базовые имена колёс совпадают.

**`OWN_ICE_C8_NEW`:**
- sha файла `find(OWN_ICE_WHEELS_GLOB)` равен `'__WHEELS__'`;
- `_simulator_pkg = dirname(манифест)`;
- sha каждого колеса совпадает с манифестом;
- `SIM_WHEELS_DIR = join(_simulator_pkg, 'wheels')`.

Блок стоит вне try, как исходная строка, поэтому сбой громкий. c8:75 не меняется.

**Вариант B (без PyPI):**
- `SIM_WHEELS_DIR` — каталог `wheels` из casmi26-iceberg, найденный глобом `casmi26-iceberg/**/wheels/rdkit-2025.3.6-*.whl.ice`;
- sha пяти колёс сверяются с таблицей §1.2;
- больше ничего из этого датасета не читается.

**Прочие константы:**
- **`OWN_ICE_MANIFEST_ADD`:** `ice_runner=(dict(ICR_INFO, loads=ice_fuse.loads_audit(ICE_PKG)) if 'ICR_INFO' in globals() else None)`. Ставится после `PC_OURS_MANIFEST_AT` (B:1143) и `OWN_GL_MANIFEST_ADD` (B:3853).
- **`OWN_ICE_ATTR`:** `_subst` текста, который даёт `OWN_GL_ATTR` (B:3859-3868). Новая формулировка:
  - ICEBERG работает на нашем раннере `casmi-icr`: MIT, clean room по поведенческой спецификации; спектральные ядра — из MIT-пакета `casmi` ahmedberatozer; вендор ms-pred под MIT;
  - чекпойнты — наш экспорт официальных ms-pred MassSpecGym msg_all (`casmi-iceberg-ckpt`);
  - колёса site: rdkit 2025.3.6 (BSD-3), pytorch_lightning / torchmetrics / lightning_utilities (Apache-2.0), einops (MIT); взяты с PyPI кернелом `casmi-sim-wheels`, sha запинены;
  - `casmi26-iceberg` не подключён (в варианте B — «подключён только ради колёс»).
- **`OWN_ICE_ATTR_CKPT`:** заменяет текст B:2554-2556 («…being verified») на наши два экспорта.
- **Пункты плана §4 (К2-M7)**, только через `_subst` под `--own-ice`: ссылка на casmi26-training-code и сведённая лицензия COCONUT.
- **`OWN_ICE_NOTE`.**

### 4.3 Функции и проводка

**Функции:**
- `icr_release()` и `simwheels_release()` проверяют поля sha (образец B:3875-3883).
- `patch_own_ice(nb, args)` делает замены c25 OLD → NEW и c8 OLD → NEW, добавку в манифест и `_subst` атрибуции; возвращает заметку.
- `check_own_ice(nb, meta)` — AST только по коду, строковые литералы пропускаются (образец B:3901-3931). Требования:
  - нет `import fuse`, `ice_runner`, `from fuse …`;
  - нет `sys.path.append/insert(ICE_PKG)`;
  - нет литералов в `find`/`glob`/`find_all`/`iglob` с `casmi26-iceberg` (в варианте B разрешён ровно один глоб колёс);
  - `ice_fuse` и `_simulator_pkg` присваиваются ровно по одному разу;
  - каждый из двух глобов чекпойнта и глоб колёс встречается ровно один раз;
  - `ICE_PKG` присваивается до первой проверки манифеста;
  - метаданные: `casmi26-iceberg` ∉ `dataset_sources` (кроме варианта B); `{user}/casmi-icr` ∈ `dataset_sources`; `casmi-iceberg-ckpt` и `casmi-sim-wheels` ∈ `kernel_sources`.

**Флаги:**
- `--own-ice` (argparse рядом с B:4483):
  - **требует `--own-gl`**;
  - вместе с `--bench` и `--pseudo` даёт ошибку, пока эти режимы не проверены.
- `--ice-wheels {simwheels,iceberg}`, по умолчанию `simwheels`.

**Порядок вызовов и входы:**
- `patch_own_ice` — после `patch_own_gl` (B:4902);
- атрибуция — после `OWN_GL_ATTR` (B:5037);
- `check_own_ice` — после `check_own_gl` (B:5101);
- датасеты: добавить `{user}/casmi-icr`, убрать `OWN_ICE_DROP`;
- кернелы: добавить два новых.

**Побайтность старых сборок (К2-M8):**
- B:2551-2556 — текст ноутбука; меняется только через `_subst` под `--own-ice`.
- B:185 и B:2274 — комментарии сборщика, их правка безопасна.
- `CLEAN_ALLOWED` (B:1004) читается только в B:3241.
- `test_e006_line_artifacts_match_build` (tests/test_prepare_e006.py:5652) проходит по всем 12 папкам `E006_LINE` и остаётся в воротах.

### 4.4 Пины sha оставшихся входов ahmed (план c-линии §4; К2-M7)

Входы: `casmi26-fpnet-full1`, `-pubchem-tier`, `-v2-pool`, `-v3-models`, `-v4b-models`.
- **Флаг `--pin-ahmed-sha`.** Добавляет один блок в c8 после `find`/`sha256` (c8:17-27). Блок сверяет sha256 и байты каждого файла этих датасетов со списком из `scripts/ahmed_sha.json`.
- **Источник списка.** Приватный CPU-кернел `casmi-ahmed-sha` монтирует те же датасеты без версий, как c16h, и пишет `{path: {sha256, bytes}}` и общее время хэширования.
- **Ворота:** хэширование ≤ 120 с на CPU-части ноутбука. Иначе пинуются только файлы, которые ноутбук реально открывает (по `find`-скану §1.2), и это решение записывается в карточку.
- **Если блок не готов к сборке c16i,** c16i выходит без него, а отсрочка записывается в карточку. A/A для раннера от этого не зависит.

### 4.5 Тесты сборщика (`tests/test_prepare_e006.py`)

- Новая линия рядом с :5647: `E006_LINE["c16i"] = (C12A + N1 + ["--pc-cand-gate", "--own-gl", "--own-ice"] [+ "--pin-ahmed-sha"], "e006_c16i_kernel", "casmi26-e006-c16i")`.
- `test_own_ice_diff_vs_c16h` (образец :6101-6135):
  - меняются только ячейки {0, 8, 25, 27};
  - метаданные: −1 датасет, +1 датасет, +2 кернела;
  - `check_own_ice` проходит на новой сборке и падает на старой.
- `test_check_own_ice_ast` — в том числе проверка, что `ICE_PKG` присвоен раньше проверок.
- `test_rerank_reference_is_verbatim` (:1016) для own-ice пропускался. После T14 его заменил
  `test_dump_fuse_modules_match_vectors` (векторы `tests/fixtures/t14`, без пропуска для own-ice).

---

## 5. Процесс clean room

### 5.1 Роли

- **Грязная сторона** писала A–D, читает обёртку; делает скраб, поправки, аудит и ревью.
- **Чистая сторона** — отдельная сессия агента с ограниченным списком чтения и письменной аттестацией прочитанного.

### 5.2 Список чтения

**Чистой стороне можно:**
- `docs/icr-spec.md` (после скраба) и этот дизайн;
- `docs/glr-spec.md`, `src/casmi/glr/**`, `src/casmi/glft/**`;
- официальный ms-pred (OFF);
- ячейки c16h как потребителей и наши сборщики;
- публичную документацию DGL и torch_scatter.

**Нельзя:**
- `…/scratchpad/ice/ahmed_iceberg/**`, `…/scratchpad/glr/**`, `…/scratchpad/icr_review/**`;
- отчёт B, заметки taskc/taskD, `docs/own-glacier-runner.md`, критики К1/К2 (в них есть строки обёртки);
- `tests/test_prepare_e006.py:874-1000` (`GL_FUSE_REF`, `ICE_RERANK_REF`) — до T14; после T14 этих текстов в рабочем
  дереве нет, запрет остаётся на их историю в git (коммиты до T14);
- `scripts/prepare_kaggle_bcsim.py:814-870` (`FAKE_FUSE`);
- **`scripts/prepare_kaggle_e006.py`: присваивание `GL_COVERED_CELL` и 3 строки за ним** (К2-H2) — до выполнения T14
  (после T14 запрет — на прежний текст: git до T14 и ячейки с sha256 `GLC_CELL_OLD_SHA256` в старых сборках artifacts/kaggle);
  до T14 границы брались по AST (`KNOWN_T14`, тогда 2100-2163; на fae82f6 — 2097-2160); после T14 на этом месте
  новая ячейка чистой стороны (сейчас 2104-2186, sha256 текста b90bd791…), она под сканом `test_t14_cell_clean`;
- любые файлы casmi26-iceberg, кроме колёс.

### 5.3 Скраб (T1; К2-H1)

Скрипт — `scrub.py` (грязная сторона). Обёртка читается как текст через `python -I`; результат печатает только элементы проверяемого документа.

**Что ищется:**
1. **Общие идентификаторы:** идентификаторы документа, которые есть среди NAME-токенов обёртки, но отсутствуют в белом корпусе.
2. **Общие серии токенов** длиной ≥ 10, которых нет в белом корпусе.

**Белый корпус:**
- OFF и VEN;
- `src/casmi/**`;
- ячейки c16h;
- `scripts/**` и `tests/**` без запрещённых диапазонов из §5.2;
- `docs/glr-spec.md`;
- публичные имена DGL/torch_scatter и ключи контракта §1–§5.

**Что делается с находками:**
- отмеченное переписывается правилами, таблицами и векторами;
- внутренние имена переименовываются;
- к каждому правилу уровня операций добавляется строка о функциональной необходимости.

**Ворота:** 0 необъяснённых идентификаторов и 0 серий ≥ 10 — и для спецификации A, и для этого дизайна.

### 5.4 Поправки спецификации грязной стороной

Делаются до старта чистой стороны, в разделе «Поправки F-ice-N» (образец `glr-spec.md:1166`).

| поправка | содержание |
|---|---|
| F-ice-1 | O1 решён: таблица hp §1.2, пины, проверки по атрибутам модели; утверждение «pe_embed_k > 0» исправлено (у inten — 0) |
| F-ice-2 | контракт атрибутов (§2.1), dest `nondeterministic` |
| F-ice-3 | семантика absent и ровно 4 корня; ловится `BaseException` |
| F-ice-4 | область try для списочных полей (§2.7) |
| F-ice-5 | таблица raise §6.8 (§3.4) |
| F-ice-6 | тайм-аут None; строгое декодирование; `smi` всегда список; позиционное сопоставление выходов (P7) |
| F-ice-7 | **векторы состава батчей §9.6** (К2-H3): 6 эталонных `ice_in` при `--chunk-jobs` 200 и 500 (кэш между чанками); синтетика со смешанными `[M+H]+`/`[M+Na]+`; корзина NaN-CE; OOM, внесённый на заданном батче (рабочий `bs` и разбиение) |

**Про векторы F-ice-7:**
- их считает скрипт грязной стороны по правилам спецификации;
- на 6 эталонах при одном чанке скрипт обязан воспроизвести §9.1;
- это закрепление толкования, а не доказательство паритета; доказательства дают S5 и S7.

### 5.5 n-gram аудит

Копия `…/scratchpad/glr_audit/ngram_audit.py` → `…/scratchpad/icr_audit/ngram_audit.py`. Метод без изменений: K = 20 seeds, нарушение — серия ≥ 40 токенов.
- **OURS:** `icr/*.py` (включая `stubs.py`) и `icr/_glr/*.py` (симлинки разыменованы).
- **AH:** 8 файлов обёртки ICE.
- **MIT-корпус:** casmi.e1, `glft/vendor/**`, 4 новых файла вендора.
- **Белый список контракта:**
  - объявления CLI в glr/api.py:344-359 против эталона (без этого `_glr` не пройдёт);
  - ключи meta, флаги pip, сигнатуры §5;
  - публичные имена DGL/torch_scatter;
  - примитивы §6.7.
- **Вердикт по файлу:** PASS = 0 необъяснённых серий ≥ 40. Серии 30–39 выводятся для информации.
- `_glr` тоже должен пройти против обёртки ICE.

### 5.6 Поведенческое ревью (грязная сторона)

Сверяются:
- порядок meta §1.4 для каждого статуса;
- правила маркера §2.1 и post §3.4;
- правила P1–P8 и E1–E5;
- векторы fuse §5;
- таблица операций L2 и таблица raise §6.8.

Находки оформляются только как поправки F-ice-N.

### 5.7 Охранные тесты

**`tests/test_icr_cleanroom.py`:**
- в icr нет файлов `ice_runner.py` и `fuse.py` под `shim`;
- в датасете icr нет имён из `FORBIDDEN` и `find`-целей;
- тесты icr не импортируют `ICE_RERANK_REF` / `GL_FUSE_REF`;
- при `ICR_AUDIT_AH=<dir>` запускается аудит, ожидается PASS.

**`tests/test_cleanroom_scan.py`** (К2-H2) — скан всего репозитория против обеих обёрток (GL и ICE). Работает при заданной переменной окружения, иначе skip.
- Белый список:
  - `src/casmi/e1/*` и `glr/kernels.py` (MIT ahmed);
  - glr/api.py:344-359 (CLI);
  - строка `prepare_kaggle_bcsim.py:147` и `:236-239` (pip-контракт).
- До T14 ожидаемые находки были внутри `GL_COVERED_CELL` (`_gc_z`, B:2109-2151) и tests :874-1000 (`GL_FUSE_REF`,
  `ICE_RERANK_REF`) и помечались xfail. После T14 известных находок нет: xfail и `--expect` убраны, отдельный тест
  `test_t14_cell_clean` проверяет, что находки не задевают присваивание `GL_COVERED_CELL` (границы по AST).

**Скан артефактов выпуска** (`artifacts/kaggle/{casmi_icr, icr_replay, e006_c16i_kernel}`; `artifacts/` в git не входит, и
`--scan-repo` его не сканирует). Известные ожидаемые находки — не код WP11, а дословный блок N1A_MCE публичного ноутбука
ahmedberatozer/casmi26-v15-n1a (sha-пины `glb_core.py` f7a3b8cd…, `glb_driver.py` e919a154…; `N1_CORE_SHA256` /
`N1_DRIVER_SHA256` в `prepare_kaggle_glr.py`):
- c16i, яч. 25: помощник `n1_run` (25:1080-1086 = c16h 25:1053-1059; 49 ток.) и исходник `glb_driver.py` в `N1_DRIVER_SRC`
  (25:932-938 = c16h 25:905-911; 49 ток.); оба есть и в c16h без изменений;
- `icr_replay/run.py`: тот же текст `glb_driver.py` в `CFG['n1_src']` (pprint-строки; одна серия 49 ток. и близкие 30–39).

Ожидание для c16i называет блок N1A, а не T14. Ячейки c16i, изменённые против c16h (0; 8:74-83; 25:59-88; 27:169), —
без серий ≥ 30 ток. Если политике выпуска нужно ноль таких серий в публикуемых ноутбуках — убирать плечо N1A, а не
переписывать его. Режим скана артефактов (с наследованием белого списка источников) и сборка строк `''.join([...])`
(`N1_CORE_SRC`, `N1_DRIVER_SRC` ноутбука сейчас сканом не собираются) — доработка скрипта грязной стороны.

---

## 6. Локальные тесты

Среда: CPU; torch 2.14+cpu, numpy 2.5, rdkit 2026.03.3. Все эталонные значения — из векторов спецификации и выходов `…/scratchpad/{c1*,m1*}_out`. Обёртка не запускается.

**`test_icr_vendor`:**
- таблица sha в `icr/vendor/NOTICE.md` (21 файл + LICENSE);
- 17 симлинков побайтно равны `glft/vendor`;
- 4 новых файла совпадают с пинами §1.1;
- проверка происхождения после `load_iceberg` (§2.4 п.6);
- `glft/msp.load()` в подпроцессе по-прежнему работает;
- `test_glr_snapshot_current` проходит.

**`test_icr_stubs`:**
- семантика absent: ложна, пустая итерация, `len` 0, класс с заглавной буквы наследуется, вызов возвращает заглушку;
- заглушаются ровно 4 корня; сбой `einops` громкий;
- блок `ray`; плейсхолдеры;
- PL-заглушка: загрузка крошечного чекпойнта с `weights_only`.

**`test_icr_dgl` / `test_icr_scatter`:**
- L0 (включая таблицу raise), L2, L3;
- CUDA-случаи локально пропускаются, в replay их покрывает `icr.selfcheck`.

**`test_icr_patches`:**
- GGC вендора на dglsub равен патчу побитно;
- граф без рёбер: вендор бросает исключение, патч — нет;
- pack равен вендорному побитно;
- перенаправление кэша.

**`test_icr_core`:**
- `accept_smiles`: пустая строка, `*`, Na/K/Fe принимаются, Li отклоняется, неразбираемый SMILES, не-str, круг InChI;
- `post_ice`: векторы Q1, Q2, Q4, Q5 (§9.2); ничьи помечены как зависящие от платформы;
- `cut_size` на границах 60/61, 90/91, 140/141;
- **таблица §9.1:**
  - 6 `ice_in` с фейковой моделью, которая записывает батчи;
  - размеры батчей по условиям совпадают;
  - сумма равна `n_pred` из эталонной meta (1507/1505/1519/1518/1569/1573);
- **векторы §9.6:** несколько чанков, смешанные аддукты, NaN-CE, внесённый OOM;
- поведение на фейковой модели:
  - дедлайн и `t_pred`;
  - OOM и деление на четверти;
  - n = 1 → None;
  - пустой выход не считается неудачей;
  - None не пересчитывается;
  - кэш между чанками;
  - P7 (короткий выход);
- `IcrUnsupported` попадает в `n_unsupported`.

**`test_icr_api`:**
- CLI:
  - значения по умолчанию; сокращения `--chunk`, `--any`;
  - `--b` неоднозначно → код 2;
  - свои опции — только полным именем;
  - **атрибуты `parse`, нужные `_torch_runtime`**;
- `prepare_site` — все правила;
- порядок ключей meta по статусам; коды 0/1/2;
- запись из null делается до `setup_env`;
- не создаётся `__pycache__`;
- после импорта фасада `'torch' not in sys.modules`;
- **структурный replay** на 6 `ice_in` с фейковой моделью:
  - порядок ключей `out` и рисунок null (`m_06e13d` = 18 null);
  - `n_mols`, `n_cands`, `n_scored`, `n_mols_covered`, `n_pred` равны эталонной meta;
- **крошечные чекпойнты** (hp нашего экспорта, `hidden_size` 16, 1 слой, seed 0):
  - обе PL-ветки; настоящий PL — только если установлен, иначе skip;
  - strict-загрузка, проверка «нет `_`-ключей», пины, проверки по атрибутам модели;
  - сквозной `main --site none --any-rdkit` → `ok`.

**`test_icr_torture`** (L6, К1-M4): по §3.5, плюс `CO` один в батче.

**`test_icr_fuse`:**
- векторы §9.3 R1–R11, §9.4, §9.5 и векторы на `TypeError` от элемента;
- эталонные файлы после повторной сериализации совпадают байт в байт;
- `run_ice`:
  - argv; удаление старых файлов;
  - тайм-аут None или число;
  - хвост вывода;
  - функция никогда не бросает, но исключение из `log` выходит наружу;
  - ошибка декодирования → `{}`;
- белый список импортов; exec в пустом модуле;
- `rerank` равен `glr.fuse.rerank_multi(..., [ice], [lam])` на 10⁵ случаев.

**`test_prepare_icr`:**
- раскладка и манифест;
- `check_names` (включая `find`-цели);
- снимок актуален;
- исходник replay компилируется.

**`test_prepare_simwheels`:**
- пины §1.2;
- исходник компилируется;
- выход — ровно 5 `.whl.ice` и служебные файлы;
- манифест детерминирован.

---

## 7. Проверка на Kaggle

**Колёса (V1; нужно согласие; CPU + интернет, ~2 мин):**
- **Что делает кернел:** скачивает ровно 5 файлов из §1.2 и сверяет каждый с дайджестом PyPI JSON **и** с пинами §1.2 (наш `direct_url.json`).
- **Что пишет:**
  - `wheels/<имя>.whl.ice`;
  - `simwheels_manifest.json` (sort_keys, без дат);
  - `NOTICE.md`;
  - `licenses/**`: лицензии из `dist-info`, NOTICE-файлы Apache и список библиотек из `rdkit.libs`.
- **Ограничение:** голых `*.whl` в выходе нет.
- **Go:** совпали 5 из 5.
- **No-go:** любое расхождение → стоп; дальше вариант B или отдельный A/A.

| шаг | что | go / no-go | T4-ч |
|---|---|---|---|
| V0 | экспорт чекпойнта | **выполнен** (PASS, hp §1.2) | 0 |
| V1 | casmi-sim-wheels (или вариант B) | 5/5 sha = PyPI = пины | 0 (CPU) |
| V2 | тесты зелёные, скраб и аудит PASS, ревью закрыто → `prepare_kaggle_icr.py dataset --release`, приватный casmi-icr | — | 0 |
| V3 | replay `kratosyan/casmi-icr-replay`: T4, `GOOD_IMAGE`, без интернета; входы перечислены ниже | стадии S0–S7 и D ниже | ~0.6 за итерацию (+1.1 на S6) |
| S0 | инвентарь, окружение, selfcheck, имена файлов, данные для S5 (подробности ниже) | selfcheck зелёный, имена чистые | |
| S1 | наш `run_ice` на 6 эталонных `ice_in`, оба режима PL (подробности ниже) | 6/6 `ice_out` побайтно и метрики ниже | |
| S2 (CPU) | `ice_in`, `gl_in` и **`n1_in`** из нашего `build_ice_input` (подробности ниже) | 6/6 `ice_in`, 6/6 `gl_in`, `n1_in` для c16h/c13/c15/m13 | |
| S3 | повтор K1 в свежем процессе (тёплый маркер и кэш таутомеров) | побайтно | |
| S4 | glr `run_gl` на `gl_in` c16h и драйвер N1 на `n1_in` (c16h/c13/c15/m13) на **нашем** site | `gl_out` `d0d5d6a5…`, `n1_out` побайтно | |
| S5 | **обязателен, если S0 нашёл данные**: наш раннер на `ice_in` из bench-m7h/pseudo (подробности ниже) | `ice_out` побайтно и метрики ниже | +0.4–0.9 |
| S6 | масштаб: наш раннер на **всём видимом тесте** (400 молекул, `budget` 5400), без эталона для сравнения | метрики ниже | +1.1 |
| S7 | **только с согласия:** в одном приватном кернеле эталонный раннер и наш как чёрные ящики на одних входах (весь видимый тест) | `ice_out` побайтно; pred/s ≥ 0.95 в одной сессии; контрпримеры (только ключи) передаются чистой стороне | +2.3 вместе с S6 |
| D | только при FAIL: `--icr-vendor-ggc`, `--icr-stub-pl`; списки батчей по условиям; трасса `max_memory_allocated` по батчам; карта расхождений по батчам | расхождения целыми батчами → порядок операций или формы; расхождения везде → post, сортировка или RDKit | +0.3 |
| V4 | сборщик `--own-ice` → c16i; `check_own_ice`; дифф с c16h = ячейки {0, 8, 25, 27} + метаданные; коммит | условия ниже | 0.35–0.5 |
| V5 | LB A/A (сабмит разрешён: допустимый, приватный); карточка в EXPERIMENTS.md до сборки | ровно 0.443; любое Δ ≠ 0 — ошибка интеграции | — |
| V6 | позже, каждый шаг со своим A/A (подробности ниже) | — | — |

**Подробности по шагам:**
- **Входы V3:**
  - casmi-icr, casmi-glr, casmi-iceberg-ckpt, колёса;
  - кернелы c16h/c13/c14/m11/m12/m14, плюс c15 и m13 для N1;
  - bench-m7h и pseudo — если в S0 найден `ice_work`;
  - competition data;
  - без casmi26-iceberg (в варианте B — только колёса).
- **S0:**
  - инвентарь: sha эталонных файлов;
  - окружение: rdkit 2025.03.6, numba 0.60.0, torch 2.10.0+cu128, `cpu_model` и `torch_cpu_capability` (эталон c16h: Xeon @ 2.00GHz, AVX512);
  - `icr.selfcheck('cuda')`;
  - список файлов выходов кернелов против `find`-целей;
  - есть ли `ice_work` в выходах bench/pseudo и каков там sha раннера.
- **S1:**
  - запуск **в окружении ноутбука**: `PYTHONHASHSEED=0` как в c02:5, `NUMBA_CACHE_DIR` как в c08:16;
  - budget 300, `--any-rdkit`, site собирается как в `_claw_preseed_site`;
  - **оба режима PL**;
  - ворота:
    - 6/6 `ice_out` побайтно (4555 значений + 108 null);
    - meta равны по ключам `status`…`device`;
    - `n_unsupported` = 0;
    - `max_mem_gb` ≤ 1.10 × эталон (эталон 3.79–3.91);
    - pred/s ≥ 0.95 × эталон (эталон 39.5–42.1);
  - расхождение на другом ISA — «неубедительно»; до вердикта FAIL повтор на AVX512.
- **S2 (CPU):**
  - `te` — **дымовое подмножество** c11:3-16: первые 12 отсортированных `molecule_id`;
  - `cands` из каждого `ice_in` → наш `build_ice_input` → сравнение байтов;
  - `gl_items` по c25:142-143 → `gl_in`;
  - **`n1_in`** — через встроенный и sha-проверенный `n1_select` из `glb_core`, применённый к нашему `build_ice_input(covered_only=False)` (К1-L1).
- **S5:**
  - условие: в выходах bench-m7h/pseudo есть `ice_work`, и sha раннера тот же, что у эталона (`dc0d5d1e…`);
  - вход — их `ice_in`: несколько чанков, `[M+Na]+`, NaN-CE, ~300 молекул;
  - ворота:
    - `ice_out` побайтно;
    - `n_pred_fail` и `n_bad_smiles` как в эталоне;
    - `n_unsupported` = 0;
    - pred/s ≥ 0.95 × meta эталона — сравнение между сессиями, при провале повтор;
  - sha раннера в выходе не записан (provenance `unknown`) — прогон всё равно делается, результат остаётся в отчёте, но
    стадия — `INCONCLUSIVE` и в ворота не входит (вход мог посчитать другой версией casmi26-iceberg).
- **S6:**
  - `status ok`;
  - `n_unsupported` = 0;
  - `n_pred_fail` = 0, или каждый случай объяснён таблицей §6.8;
  - прогноз времени на 400 молекул ≤ 1.05 × оценка эталона (~4100 с). Прогноз — по нашему времени на этом входе
    (`t_load` + остальное × 400 / `n_mols`); отношение скоростей к эталону — только если эталон считал тот же вход тем же
    раннером (S5 с provenance `match`). pred/s коммита c16h (12 молекул) — для сведения: pred/s зависит от состава входа.
- **V4:**
  - побайтно равно c16h по всем файлам из «Цели»;
  - ICE meta: ok / 1507 / 0 неудач / 748 / `errors []` / 2025.03.6;
  - в логе: `OWN-ICE casmi-icr …`, тот же `.ice_site_ok`, `CLAW STAGE SCORED \| ice=11 gl=11`, N1A OK;
  - casmi26-iceberg не смонтирован (кроме варианта B).
- **V6:**
  - `--own-ice` переходит в c17 / финал A;
  - casmi-glr и casmi-icr объединяются в casmi-sim;
  - отказ от колёс PL, torchmetrics и lightning_utilities;
  - **einops не убирается:** вендор импортирует его на уровне модуля (VEN `nn_utils.py:17-18`).

**Ворота V3 → V4:**
- S1, S2, S3, S4 — PASS;
- S5 — PASS, если данные есть и раннер эталона тот же (иначе `INCONCLUSIVE`, вне ворот);
- S6 — PASS;
- S7 — PASS, если согласован.

**Правила:**
- replay и c16i запускаются строго по очереди: не больше 2 GPU-сессий одновременно;
- ожидаемый расход — 3–5 T4-ч без S7 и ~6 T4-ч с S7, из 30 в неделю.

---

## 8. Риски и запасной путь

| риск | обнаружение | смягчение |
|---|---|---|
| R1. Float-операция DGL/scatter другая (примитив, форма, порядок), вплоть до другого набора фрагментов | S1/S5; расхождения целыми батчами | L2; ревью таблицы операций; поправка спецификации |
| R2. Другой состав батчей (P1–P8, E1–E5, чанки) | §9.1, §9.6; `n_pred`; S5 | векторы F-ice-7 |
| R3. Нет паритета исключений | L6; таблица §6.8; `n_pred_fail` и `n_unsupported` в S5/S6/S7 | громкий `IcrUnsupported`; поправки |
| R4. Отличаются site, маркер или RDKit | S0; S4; текст маркера | те же базовые имена с `.ice`; правила §2.1 |
| R5. Скорость → `budget` → падение на c32:18 на скрытом | S1, S5, S6, S7 | векторные pack и GGC без синхронизаций по строкам; не продвигать до ворот. **Существующий риск c16h:** c32:18 требует от ICE `ok` и на скрытом прогоне — это вне WP11, см. вопрос 4 |
| R6. Настоящий PL против заглушки | S1 в двух режимах | по умолчанию настоящий |
| R7. Загрязнение clean room | скраб, аудит | переписать отмеченное (прецедент glr) |
| R8. Дрейф общих `_glr` / vendor | снимок в `test_prepare_icr` | новый выпуск casmi-icr + replay; glr ради ICE не трогать. От msp.py icr больше не зависит |
| R9. CPU ISA и окружение (numba fastmath, SIMD-argsort, хэш-сид) | S0, провенанс в meta | окружение ноутбука в S1; повтор на AVX512 |
| R10. Ничьи `argsort` в `post_ice` | спец. O2 | тот же образ; на эталонах ничьих нет |
| R11. Код из обёртки вне WP11 (`_gc_z` в `GL_COVERED_CELL`, B:2109-2151 до T14; tests :874-1000) | `test_cleanroom_scan` | T14 до финала A и до 30.11 (реализована, ждёт гейта грязной стороны и A/A) |

**Запасной путь, если побитное равенство невозможно.** Применяется только тогда, когда стадия D ограничила причину тем, что нельзя воспроизвести без обёртки.
1. **Офлайн-ворота:**
   - тот же рисунок null;
   - конечные значения остаются конечными;
   - max|Δ| ≤ 1e-5 на 6 классах **и на S5/S7**;
   - порядок ICE внутри групп формулы не меняется;
   - сабмит коммита и все файлы не-ICE совпадают побайтно.
2. **LB:** стандартное вето Δ ≥ −0.004, а не −0.020. Правка задумана как поведенчески нейтральная, поэтому потеря указывает на ошибку. Карточка в EXPERIMENTS.md пишется до сборки.
3. **Иначе:** остаёмся на c16h до прояснения лицензии ahmed или меряем вариант «без ICE» отдельной карточкой (план §4, запасной путь).

---

## 9. Порядок и трудоёмкость

- **Последовательность:** T1 → T2 → (T3–T7 ∥ T8 ∥ T15) → T5 → T9 → T10 → (T11) → T12 → T13. T14 идёт независимо, до финала A.
- **Трудоёмкость:** ~5.5–6.5 человеко-дней.
- **Календарно:** 6–8 рабочих дней с 2–3 итерациями replay; укладывается в «ICE WP11 до 15.11».
- **Главные риски сроков:** согласия (PyPI, S7) и лимит в 2 GPU-сессии.

---

## Изменения после критики

**Принято**
- **К1-M1 = К2-M1.**
  - Зафиксирован контракт атрибутов `_torch_runtime`.
  - `--nondeterministic` → `store_true` с dest `nondeterministic`; добавлен тест (§2.1, §2.3).
- **К1-M2.** Проверка происхождения учитывает пакеты-пространства имён (`__path__`) и плейсхолдеры (§2.4 п.6).
- **К1-M3 + К2-LOW (импорты).**
  - Своя absent-заглушка с семантикой спец. §2.3: ложна, пустая итерация, наследуемый класс.
  - Заглушаются ровно 4 корня, ловится `BaseException`.
  - Остальное импортируется обычным образом; matplotlib, seaborn и cairosvg больше не пробуются (§2.4).
- **К1-M4.**
  - Таблица raise §6.8 (§3.4).
  - Тест-пытка L6.
  - S5 обязателен при наличии данных; S7 вынесен в вопросы.
- **К1-M5 (частично).**
  - `max_mem_gb` в S1/S5 с допуском ≤ 1.10 × эталон.
  - Трасса памяти по батчам на стадии D.
  - arg в `scatter_max/min` считается всегда (это и так API).
- **К1-M6.**
  - S1 идёт в окружении ноутбука (`PYTHONHASHSEED`, `NUMBA_CACHE_DIR`).
  - `cpu_model` и `torch_cpu_capability` пишутся в S0 и в meta.
  - Расхождение на другом ISA считается «неубедительно».
- **К1-M7 = К2-M2.**
  - O1 решён: hp и пины в §1.2, поправка F-ice-1.
  - `GlobalAttentionPooling` не реализуется.
  - Проверки делаются по атрибутам модели, добавлено `set_layers == 0`.
  - Вместо фильтра `_`-ключей — исключение при их наличии.
  - L2 сосредоточен на операциях пути (§3.2).
- **К1-M8.** Описана область try для списочных полей (§2.7, F-ice-4).
- **К1-L1.** В S2 добавлен `n1_in` через `n1_select`; `te` — дымовое подмножество c11.
- **К1-L2 = К2-M3.** Настоящий PL по умолчанию, заглушка — `--icr-stub-pl`, S1 в обоих режимах.
- **К1-L3.** Пины колёс взяты из нашего `direct_url.json`; в выходах нет голых `*.whl` и `find`-целей (§1.2, S0).
- **К1-L4 = К2-M6.** `ICE_PKG` и `wheels` связываются до проверок (§4.2); добавлен AST-тест.
- **К1-L5.**
  - `out is None` вместо проверки истинности тензора.
  - Строгое декодирование, при ошибке — `{}`.
  - `smi` всегда список.
  - Выходы сопоставляются по позиции (P7).
- **К1-L6 = К2-M4.** Запасной путь: стандартное вето Δ ≥ −0.004 или c16h / «без ICE» (§8).
- **К2-H1.**
  - Скраб T1 (идентификаторы и серии ≥ 10) — для A и для этого дизайна.
  - §2.5, §2.6 и §3.3 переписаны правилами и таблицами.
  - Переименованы: окно заданий, счётчик неудач (теперь `n_pred_fail` из контракта), новый размер батча при OOM, счётчики членов батча.
  - Константы даны ссылками на glr (`ERR_TAIL`, `LOG_TAIL`, `BAD_INPUT_CHARS`, `CUBLAS_CFG`, `OOM_MIN_KEYS`, `SPLIT_PARTS`).
  - У каждого патча есть строка о функциональной необходимости.
- **К2-H2.**
  - Задача T14: `_gc_z` → арифметика `glr.fuse._z` со своим A/A; замена эталонов в тестах.
  - Скан всего репозитория (§5.7).
  - `GL_COVERED_CELL` (сейчас B:2100-2163, границы по AST) запрещён для чистой стороны.
  - Проверено: в c16h `_gc_z` нет (0 вхождений), поэтому T14 не на критическом пути c16i.
- **К2-H3.**
  - Векторы §9.6 (F-ice-7).
  - S5 обязателен при наличии данных.
  - S6 (весь видимый тест) и ворота скорости.
  - S7 вынесен в вопросы.
- **К2-M5.** icr не зависит от `glft/msp.py`: своя `stubs.py`, симлинк `msp.py` убран.
- **К2-M7.**
  - Пункты атрибуции плана §4 — через `_subst`.
  - Пины sha оставшихся входов ahmed — флаг `--pin-ahmed-sha`; если не готов, отсрочка записывается явно (§4.4).
- **К2-M8.** Правила побайтности старых сборок; `test_e006_line_artifacts_match_build` остаётся в воротах (§4.3).
- **К2-LOW (прочее).**
  - Тайм-аут None при `budget_s <= 0`.
  - `CO` один в батче.
  - Громкий `IcrUnsupported` и счётчик `n_unsupported`.
  - Тест «torch не импортирован фасадом».
  - Детерминированный манифест колёс, NOTICE и `rdkit.libs`.
  - einops в V6 не убирается.
  - Перенацелить `KAGGLE_WHEELS` (glr/api.py:46) и `ICEBERG_DS` (prepare_kaggle_glr.py:47) при следующем выпуске glr.
- **К2-(c).** Из S3 убран `--bs 48`; `GlobalAttentionPooling` не реализуется.

**Отклонено**
- **К1-M5:** равенство `max_mem_gb` с точностью ±0.01 и повторение аллокаций патча эталона.
  - Пик — 3.8–3.9 ГБ при лимите T4 15 ГБ и батче ≤ 96.
  - Жёсткое равенство падало бы на безвредных различиях, а повторять аллокации значит копировать структуру.
  - Вместо этого — допуск ≤ 1.10 ×.
- **К2-(c), отказ от L3.**
  - Инвентарь — AST-скан на ≈0.1 д; он ловит отсутствующее имя до итерации на T4.
  - Сохранён вместе с громким `IcrUnsupported`.
- **К2-H1, «pack-патч — скопированный выбор скорости, не нужен».** Патч оставлен:
  - функция вендора синхронизируется с хостом на каждой строке-фрагменте;
  - бюджет скрытого прогона (5400 с при ожидаемых ~4100 с) не терпит замедления;
  - требование сформулировано независимо: «побитно равно вендору, векторно».
- **К2-H1, рецепт `CUBLAS_WORKSPACE_CONFIG` и хвосты длиной 3000/40/500 как загрязнение.**
  - Это рецепт детерминизма PyTorch и константы контракта; они уже есть в чистом glr (glr/api.py:55-58, 426-428).
  - В тексте их всё равно заменили ссылками на константы glr.
- **К2-H3, обязательные ворота скорости «≥ 0.95 × в той же сессии».**
  - Без S7 одна сессия невозможна.
  - Ворота — между сессиями (S5) и по прогнозу (S6); «та же сессия» — только при согласии на S7.
- **К2-H2, «SIM-4 не закрыт, пока финал A несёт `_gc_z`» как блокер c16i.**
  - Ни c16h, ни c16i не содержат `GL_COVERED_CELL`.
  - Это блокер финала A (T14), а не WP11/c16i.

---

## Задачи (по порядку)

| # | задача | файлы | приёмка | оценка | сторона |
|---|---|---|---|---|---|
| T1 | Скраб спецификации A и этого дизайна; переписать отмеченное; переименования; строки о необходимости | `…/scratchpad/icr_audit/scrub.py`, черновик A, этот дизайн | 0 необъяснённых идентификаторов и 0 серий ≥ 10 вне белого списка в обоих документах | 0.5 д | грязная |
| T2 | Поправки F-ice-1…7 (O1, атрибуты, absent, try для списков, таблица raise §6.8, мелкие правила, векторы §9.6); снять теги → `docs/icr-spec.md` | `docs/icr-spec.md`, `…/scratchpad/icr_spec/tools/batchplan.py` (+ векторы) | скрипт векторов воспроизводит §9.1 на 6 эталонах; ревью подписано; повторный скраб PASS | 0.75 д | грязная |
| T3 | Пакет icr: вендор-оверлей, `stubs`, `loader`, `dglsub`, `tscatter`, `patches` | `src/casmi/icr/{stubs,loader,dglsub,tscatter,patches}.py`, `icr/vendor/**`, `icr/_glr/*` | `test_icr_{vendor,stubs,dgl,scatter,patches,torture}` зелёные; `test_glr_snapshot_current` зелёный | 1.5 д | чистая |
| T4 | Пакет icr: `core`, `api`, `facade`, `fuse`, `pins` | `src/casmi/icr/{core,api,facade,fuse,pins,__init__}.py` | `test_icr_{core,api,fuse}` зелёные, включая §9.1, §9.6, структурный replay и крошечные чекпойнты | 1–1.5 д | чистая |
| T5 | n-gram аудит (+ `_glr`), поведенческое ревью, `test_cleanroom_scan` | `…/scratchpad/icr_audit/ngram_audit.py`, `tests/test_icr_cleanroom.py`, `tests/test_cleanroom_scan.py` | аудит PASS по всем файлам OURS; в ревью нет открытых пунктов (поправки внесены, T3/T4 перепроверены) | 0.5 д | грязная (тесты-охранники — любая) |
| T6 | Упаковка: датасет и replay-кернел; кернел колёс | `scripts/prepare_kaggle_icr.py`, `scripts/prepare_kaggle_simwheels.py`, `tests/test_prepare_{icr,simwheels}.py` | тесты зелёные; `check_names` с `find`-целями; снимок актуален | 0.5 д | чистая |
| T7 | Сборщик `--own-ice` (+ `--ice-wheels`) | `scripts/prepare_kaggle_e006.py` (без чтения `GL_COVERED_CELL`, сейчас B:2100-2163), `tests/test_prepare_e006.py` | зелёные `test_own_ice_diff_vs_c16h`, `test_check_own_ice_ast`, `test_e006_line_artifacts_match_build` (все 12 + c16i); старые сборки побайтно те же | 0.75 д | чистая |
| T8 | V1: запуск casmi-sim-wheels (**после согласия**) или решение «вариант B» | `scripts/simwheels_release.json` | 5/5 sha = PyPI = пины §1.2; в выходе нет голых `*.whl` и `find`-целей | 0.1 д + ожидание | любая |
| T9 | V2: выпуск приватного casmi-icr | `scripts/icr_release.json` | манифест = снимок; `check_names` PASS | 0.1 д | любая |
| T10 | V3: replay S0–S6 (+ стадия D при FAIL) | replay-кернел из T6 | ворота §7 (S1 6/6, S2, S3, S4, S5 при наличии данных, S6) | 0.5 д + 1.7 T4-ч за итерацию | любая (запуск); разбор FAIL — грязная → поправки |
| T11 | S7 (**только с согласия**) | тот же кернел, флаг `--s7` | `ice_out` побайтно на всём видимом тесте; pred/s ≥ 0.95 в одной сессии | +2.3 T4-ч | грязная (исполнение эталона) |
| T12 | V4: сборка c16i и коммит; карточка в EXPERIMENTS.md до сборки | `artifacts/kaggle/e006_c16i_kernel/`, `EXPERIMENTS.md` | все хэши из «Цели» равны c16h; маркеры в логе; casmi26-iceberg не смонтирован | 0.25 д + 0.5 T4-ч | любая |
| T13 | V5: LB A/A | — | LB ровно 0.443 | 0.1 д | любая |
| T14 | Вне c16i, до финала A и до 30.11: `_gc_z` (в `GL_COVERED_CELL`, сейчас B:2109-2151) → арифметика `glr.fuse._z`, новая сборка c17 + A/A; заменить `GL_FUSE_REF`/`ICE_RERANK_REF` (tests :874-1000) записанными векторами и оракулами `glr.fuse`/`icr.fuse`, удалить эти тексты | `scripts/prepare_kaggle_e006.py`, `tests/test_prepare_e006.py` | `test_cleanroom_scan` без xfail; A/A c17 Δ = 0 | 0.75 д + коммит + сабмит | чистая (по векторам). Сделано чистой стороной: новая ячейка (sha256 текста b90bd791…), векторы `tests/fixtures/t14`, оракулы glr/icr, c17 пересобрана (отличие — только яч. 33), новая линия c18 = c16i + `--gl-covered-only final`; ждёт гейта, коммита и A/A |
| T15 | `--pin-ahmed-sha`: кернел `casmi-ahmed-sha`, `scripts/ahmed_sha.json`, блок в c8 | `scripts/prepare_kaggle_ahmedsha.py`, `scripts/prepare_kaggle_e006.py`, тесты | хэширование ≤ 120 с; дифф только в c8; иначе отсрочка записана в карточку | 0.5 д | любая |
| T16 | V6 (позже) | — | отдельные A/A | — | — |

## Вопросы пользователю

1. **Скачивания.**
   - Фраза «ок, оба скачивания разрешаю», скорее всего, относилась к уже выполненным скачиваниям 25.10:
     - архив msg_all.zip для кернела casmi-iceberg-ckpt (EXPERIMENTS §42: «скачивание разрешено пользователем 25.10»);
     - исходники — обёртка ahmed и ms-pred 708148c2, скачаны в 21:49–21:50.
   - Нужно ли отдельное разрешение на скачивание **5 колёс с PyPI (~38 МБ)** кернелом `casmi-sim-wheels` (Kaggle, с интернетом)?
     - **Да** → V1.
     - **Нет** → вариант B: casmi26-iceberg остаётся во входах только ради колёс (сторонние лицензии, sha запинены, его код не используется), и подпись в ячейке 0 говорит об этом.
2. **S7.** Можно ли в одном приватном кернеле запустить эталонный раннер ahmed и наш как чёрные ящики на всём видимом тесте?
   - Цена — ~2.3 T4-ч.
   - На Kaggle при этом исполняется код обёртки — так же, как в каждом коммите c16h.
   - Это единственное доказательство побайтного паритета на масштабе скрытого прогона до LB.
3. **Опционально:** один запрос к GitHub tree API (чтение, без скачивания файлов), чтобы сверить blob sha1 четырёх новых файлов вендора с коммитом 708148c2.
4. **Существующий риск c16h, вне WP11.**
   - c32:18 требует от ICE `status == 'ok'` и на скрытом прогоне.
   - Если ICE не уложится в 5400 с, сабмит упадёт: бенчмарк — 3046 с на 300 молекул, на 400 — ≈4100 с.
   - Завести отдельную карточку класса (a) — принимать статус `budget` с частичными скорами?
