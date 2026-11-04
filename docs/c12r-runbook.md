<!-- Ранбук c12-R, шаги 0–6. Ревизия 27.10 по ревью (41 замечание, решения — §8). Основан только на тексте кода ahmed (MIT,
«Copyright (c) 2026 Ahmed Berat Özer»), прочитанном как текст (байты, python -I); ничего из него локально не исполнялось.
Источники: docs/e2-recovery-plan.md §3–§6, отчёт e2r/c12r-report.md, копия пакета ahmedberatozer/casmi26-training-code
(363 файла, листинг 19.10 = копия 23.10). Код k0–k6 написан 28.10 (§9); k7, k8a / k8b, k9 и `--v4b-own` (строка c21) — 28.10
(§9, вторая часть); c20f, `--ours-sha` — не нужны (c20 по пути (ii)). -->

# c12-R: ранбук шагов 0–6 (27.10, ревизия по ревью)

**Обозначения.**
- `$S` = `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad` (временная папка сессии; всё, что нужно сохранить, уходит в git, §1.4).
- `$A` = `$S/ahmed_code` — локальная копия пакета ahmed. Ссылки вида `файл:строка` без префикса указывают в `$A`; ссылки на наш репозиторий начинаются с `scripts/`, `tests/`, `src/`, `docs/`.
- Датасеты:
  - **TC** — `ahmedberatozer/casmi26-training-code`;
  - **SC** — `ahmedberatozer/casmi26-spec-cache`;
  - **POOL** — `ahmedberatozer/casmi26-v2-pool`;
  - **V4B** — `ahmedberatozer/casmi26-v4b-models`;
  - **MIR** — `ahmedberatozer/casmi26-dreams-ssl-readiness-v1`;
  - **RDK** — `metric/rdkit-2026-3-3-wheel`;
  - **COMP** — соревнование `enveda-CASMI26-molecule-id-mass-spectra`;
  - **K0** — выход нашего кернела-снимка k0 (§3.1): байтовые копии используемых файлов TC / POOL / V4B под пинами.
- **D** — fe_D ahmed. **D'** — наш fe_D. **R0** — наш ранкер на виде D и ресурсах семейств ahmed. **R1** — наш ранкер на виде D' и своих ресурсах.
- **F4-множитель** — учёт сессии 2×T4 в квоте: 1 или 2 T4-ч за час (вопрос F4). Пока не измерен, считаем **×2**.

**Правила, которые действуют на каждом шаге:**
- Всё на Kaggle приватное. ARC-кернелы и ARC-соревнования не трогаем, только читаем статус (§5.2).
- GPU-кернелов на аккаунте одновременно не больше 2, считаются все кернелы аккаунта (ARC и другие сессии CASMI тоже), §5.2.
- Вызовы Kaggle API идут строго последовательно, через один фоновый ожидатель под блокировкой, с паузами ≥ 30 с (§5.3).
- Код ahmed исполняется только внутри кернелов. Локально — только чтение как текста.
- Локально скачиваются только малые файлы (`manifest.json`, `gates.json`, `*_summary.json`, `.log`, `.txt` ≤ 1 МБ); всё тяжёлое остаётся на Kaggle.
- Из интернета скачивается только `ssl_model.ckpt` с Zenodo 10997887 (k1, §3.2), плюс JSON метаданных той же записи.
- Принятый выход кернела больше не перезапускается под тем же slug; повтор — новый slug (`-r`, `-v2`), §1.3.

## 0. Коротко

1. **Цепочка.**
   - k0 (снимок входов ahmed и пины, CPU) → k1 (чекпойнт DreaMS, CPU) → k2 (кэш спектров, сплит, структуры из кода, CPU) → k2r (ресурсы семейств fragnet / priors и таблицы из кода, CPU);
   - c20f (офлайн-доля смен топ-1 OURS, CPU) → карточка c20 → c20 (коммит GPU) → сабмит или нет по правилу §4;
   - k3 (пробник: одна сессия 2×T4 — лейн F на GPU0, лейн S на GPU1) и k4c (пробник симуляции на CPU);
   - квотные ворота GQ (§5.1) → k5 (fe_D' 20k, G1);
   - k6 (6 шардов sim1x, G2) → k8a (сумма G2, GR(г), признаки feats_A / feats_O, R0, G4, G3 без D'; CPU — не ждёт k5);
   - k5 → k7 (вид D', GV / GV2; устройство — как у k6) → k8b (feats_OD, v4b_OD, R1, CPU) → k9 (бандл v4b, CPU);
   - флаг сборщика `--v4b-own` (шаг 5) → карточка c21 → c21 (шаг 6, G5).
2. **Цена.**
   - CPU (квоту GPU не тратят): k0, k1, k2, k2r, c20f, k4c, k8a, k8b, k9; k6 и k7 — по решению §3.5 (28.10: CPU).
   - GPU (часы сессии 2×T4; в T4-ч — × F4-множитель): c20 ≈ 0.5; k3 ≈ 1.2–1.5; k5 = 20 000 × 128 / r_F + 0.6 ч, то есть 4.7–8.9 ч при 80–150 спектрах/с на 4 vCPU (у ahmed 293–357 спектров/с на RTX 5090 с `--grad_ckpt`, `logs/probe_p60_bs128_ckpt*.log`); k6 — по пробнику (§3.5; 28.10 — на CPU); k7 — на устройстве k6 (28.10: CPU, 0 T4-ч); c21 ≈ 0.5.
   - **На этой неделе** (до сб 31.10 00:00 UTC, остаток ≤ 15 T4-ч, на c12-R ≤ 7.5): c20 и k3. k5 — только если проходят квотные ворота GQ (§5.1); иначе k5 стартует сразу после сброса. При ×2 и любой реалистичной скорости k5 уходит на следующую неделю.
3. **Что нашлось при чтении кода.** Это меняет детали плана, но не его суть.
   - **`kaggle kernels push` загружает только `code_file`** (CLI 2.2.4, `kaggle_api_extended.py:6413–6433`: `request.text = script_body`). Наши вспомогательные модули встраиваются в `run.py` (§3.0).
   - **Часть файлов ahmed — CRLF**: тренер, `simulate_v1ctx.py`, `evalfe.py`, `traindata.py`, `engine.py`, `ctxlib.py`, `build_feats.py`, `train_v4_ranker.py`, `res_fragnet.py`, `res_derivation.py`; `v2lib.py` смешанный (строки 1–253 CRLF, дальше LF); LF — `04_make_split.py`, `np_split.py`, `evalsets.py`, `extract_step20k_ema.py`, `v1engine.py`, `priors_build.py`, `priors.py`. Патчи — по байтам, однострочными якорями (§2.1).
   - **f для c20 считается офлайн по смене топ-1**, а 12 смоук-молекул коммита — только проверка здравого смысла: голос OURS там работает у одной (`ours_gap_rows: 1`, `artifacts/aa_refs/c19_v2/experiment_audit_factorial.json`; в c19 `SMOKE_N = 12`, `$S/e2r/c19cells/cell11_code.txt:6–15`).
   - **Признаки семейств в симуляции не считаются** (`simulate_v1ctx.py:142` передаёт в V1FE пустой список семейств; считаются в `build_feats.py`). Поэтому свои ресурсы семейств (k2r) нужны к k8, а не к симуляции.
   - **`train_structs.parquet` и `train_fp_raw.npy` строит публичный `scripts/01_build_train_structs.py`** (`01:37–38`). Значит, k2 воспроизводит и корень цепочки данных, а `04_make_split.py` идёт без патча (`:46` читает `work/train_fp_raw.npy`; `split.parquet` пишется раньше, на `:44`; `select_bits` с сидом 0, `casmi/structs.py:56–60`).
   - **Кэш спектров c19 собирает сам** функцией ahmed (`cell20_code.txt:9–10`, `rg 0…20` ≈ 82 с). SC нужен только для сверки (k2).
   - **G3 без патча не досчитается**: `fe_v4/evalfe.py:157` читает `work/analysis/diag_fpnet/class2_truth_g.csv`, которого в пакете нет (P-EVALFE).
   - **`fe_v4/ctx_addmodel.py` не запустится**: импортирует `simulate` из `engine_v6` (`:11–13`), которого нет в пакете, и пишет новую модель в слот 3 (`ctxlib.py:335–359`), а `fams/model_views.py:20` читает только слоты A, B, D. Вид D' считает наш `dview.py`, заменяя слот 2 (k7).
   - **`final_eval` тренера оценивает лучший EMA, а не EMA шага 20 000** (`train_dreams_fp.py:296–300`; у ahmed лучший — шаг 18 000, README.md:112–115). G1 считаем своим скриптом на EMA 20k, как в `dreams_ft/s2_eval/check_D20k.log`.
   - **bf16 есть не только в тренере, но и в валидации и оценке**: `casmi/traindata.py:162`, `fpnet_v2/v2lib.py:130`. Патч переводит их на fp16; D ahmed идёт контролем на том же T4 / fp16 (k3).
   - **Симуляция на T4 правок точности не требует**: на sm75 `autocast_dtype` даёт fp16 (`v1fe_code_casmi/fpnet.py:165–169`, `fpnet6.py:169–173`), assert `:140` проходит. Правка нужна только CPU-варианту.
   - **`extract_step20k_ema.py --check` для D' упадёт по построению**: требует равенства `bcfg` (`:42–43`), а у D' `attn_fp32 = True`, у D — `False`. Запускаем без `--check`, метаданные сверяем своим скриптом.
   - **Возобновление тренера неполное** (`:72`, `:76`, `:80`, `:155–159`, `:211–213`, `:274–288`): `_last.pt` пишется только на кратных `--save_every`, RNG данных и негативов при `--resume` пересеивается, `steps_done` и `hist` считают только последнюю сессию, `VAL final` на точке обрыва может переписать лучший чекпойнт. Отсюда протокол k5 (§3.6).
   - **Голова шарда симуляции нетипична**: первые структуры шарда дают 5 запросов на структуру (`v1fe_sim1x/log_0..5.txt:5–8`: 200 запросов на 40 структур), в среднем — 2.93 (15 701 / 5 350). Пробник берёт случайную выборку sid (`--sids`), а не голову (§3.5).
   - **`build_feats.py:69` молча пропускает ctx-файлы моложе 60 с**, число файлов печатает только `:73`. Перед каждой сборкой признаков — `sleep 70` или сдвиг `mtime`, и сверка числа файлов.

## 1. Входы Kaggle, пины, записи, раскладка `work/` (A)

### 1.1 Входы

| Вход | slug | Где в кернеле | Что берём | Пины |
|---|---|---|---|---|
| COMP | `enveda-CASMI26-molecule-id-mass-spectra` (`competition_sources`) | `/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet` (путь из лога c19) | `train.parquet` (k2) | — |
| TC | `ahmedberatozer/casmi26-training-code` | `find_root`, как `scripts/prepare_kaggle_ahmedsha.py:61–67` | только в k0: копия используемых файлов в снимок | **`scripts/ahmed_tc_sha.json`** — из хешей, посчитанных **на Kaggle** в k0, со сверкой с `$A` (§3.1) |
| SC | `ahmedberatozer/casmi26-spec-cache` | так же | `spec_{off,mz,it}.npy`, `spec_meta.parquet`, `split.parquet`, `docs/README.md` — только для сверки в k2 | **`scripts/ahmed_speccache_sha.json`** — хеши k0 (формат `release`, как `prepare_kaggle_ahmedsha.py`) |
| POOL | `ahmedberatozer/casmi26-v2-pool` | только в k0 | `pool_meta.parquet`, `pool_fp.npy`, `fp_bits.npy`, `pool_frag_off.npy`, `pool_frag_mass.npy`, `train_structs.parquet`, `train_fp_sel.npy` (1.69 ГБ) | `scripts/ahmed_sha.json` (7 файлов; снимок кернела `casmi-ahmed-sha`, считан на Kaggle) |
| V4B | `ahmedberatozer/casmi26-v4b-models` | только в k0 (и в c21 — под существующими пинами) | `fe_A.pt`, `fe_B.pt`, `fe_D.pt` (контроль и вид D), `ranker_v4b.pkl` (G4), `code/fe_v4/res/**` (паритет G3, эталон GR), `MANIFEST` | `scripts/ahmed_sha.json` (66 файлов; `fe_D.pt` 8ae5bee2…, `ranker_v4b.pkl` 6172e926…) |
| MIR | `ahmedberatozer/casmi26-dreams-ssl-readiness-v1` | k1 | `weights/ssl_model.ckpt` — только для сверки | не пинуется |
| RDK | `metric/rdkit-2026-3-3-wheel` | так же | колесо RDKit 2026.3.3 cp312 (у ahmed `rdkit 2026.03.3`, README.md:279); установка и assert — как `scripts/prepare_kaggle_e2rows.py:104–114` | версия, assert `2026.03.3` |
| A4PT | `kratosyan/casmi-train-a4ptrain` (`kernel_sources`) | k0 | `models/A4R.json` — только sha256 для c20 (§4) | версия 15.10 |
| K0 | `kratosyan/casmi-c12r-snap` (`kernel_sources`) | `/kaggle/input/notebooks/kratosyan/casmi-c12r-snap/snap/…` | всё, что раньше бралось из TC / POOL / V4B | `scripts/c12r_pins.json` (§1.3) |
| свои кернелы | `kratosyan/casmi-c12r-*` (`kernel_sources`) | `/kaggle/input/notebooks/kratosyan/<slug>/…` | ckpt DreaMS, данные k2, ресурсы k2r, D', шарды, признаки | `scripts/c12r_pins.json` (§1.3) |

- **Зачем снимок K0.** Версии датасетов в `kernel-metadata` не закрепить: монтируется последняя. Цепочка идёт три недели, а TC — живой пакет. Обновление у ahmed без снимка дало бы `PIN FAIL` во всех кернелах сразу, без возможности вернуть старую версию. k0 один раз копирует используемые файлы после сверки sha; все k-кернелы, кроме k2 (сверка с SC), монтируют только K0. c21 по-прежнему монтирует V4B под существующими пинами (это c-линия, §3.10).
- **Сверка кода TC.** Код TC совпадает с V4B побайтно по всем 29 общим .py (`code/casmi/*` = `v1fe_code_casmi/*`, `code/fe_v4/*`); сверено локально с `scripts/ahmed_sha.json` 27.10. Для этих файлов действуют оба набора пинов.
- **FPNet full1 и v3-models c12-R не нужны**: `fpnet_0/1` v3 — те же A / B (README.md:18–19).

### 1.2 Пины выходов своих кернелов (защита от «последней версии»)

`kernel_sources` тоже монтируют последнюю версию выхода. Повтор или неудачный прогон upstream-кернела иначе молча стал бы входом всех нижних. Свой `manifest.json` upstream этого не ловит: он из той же плохой версии. Поэтому:
1. Каждый кернел пишет в `out/manifest.json` `run_id` (uuid4 + время UTC) и sha256 каждого выходного файла; в `out/gates.json` — `status` (`PASS` / `FAIL` / `ERROR`) и ворота.
2. После **принятого** прогона локально скачиваются только `manifest.json` и `gates.json` (малые файлы). Ожидаемые `run_id`, `status` и sha256 **каждого потребляемого** файла вписываются в `scripts/c12r_pins.json` (`{slug: {version, run_id, files: {путь: sha256}}}`), как пины `scripts/ahmed_sha.json`. Сборщик встраивает их в `run.py` нижних кернелов.
3. Нижний кернел до использования: `gates.json.status == "PASS"`, `run_id` = пин, sha256 каждого потребляемого файла = пин; печатает slug, `run_id` и версию из пина. Иначе `UPSTREAM FAIL` и стоп. Исключение — вход возобновлённого кернела `-r` (`--resume-from`): k5 / k6 / k7 принимают `PARTIAL` (пин — `release --partial`), k8a — `FAIL` / `ERROR` / `PARTIAL` (пин — `release --resume-input`); продукты прежнего прогона берутся, только если его upstream `run_id` = нашим (`featlib.resume_upstream`, иначе `RESUME FAIL`; ревью 28.10, §9.3).
4. Пин DreaMS ckpt (`4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef`) дополнительно вшит прямо в k3 и k5.
5. Принятый slug больше не пушится. Повтор, возобновление и прогон «для публичности» — новый slug (`-r`, `-v2`) и новая запись в пинах.

### 1.3 Записи в git

`$S` временная, поэтому после каждого **принятого** кернела в репозиторий коммитятся его малые записи: `docs/c12r-records/<k>/` — `manifest.json`, `gates.json`, `*_summary.json`, логи ≤ 1 МБ, `record.json` (slug, версия, `run_id`, дата, время сессии). Плюс обновлённый `scripts/c12r_pins.json`. Ссылки на них — из EXPERIMENTS и compliance. Коммит — по правилам репозитория (pull `--rebase`, только свои файлы).

### 1.4 Раскладка `work/` (README.md:263–277) внутри кернела

Корень — `R=/tmp/c12r/R`, не в `/kaggle/working`: иначе символические ссылки на входы могут уйти в вывод. В `/kaggle/working/out/` копируется только итог. Код — копия из K0, а не ссылка, потому что часть файлов патчится (§2).

| Путь в `R` | Источник | Как | Кто читает |
|---|---|---|---|
| `src/casmi/` | K0 `casmi/` | копия; патч `traindata.py` | `scripts/01`, `03`, `04` (`sys.path` `../src`: `01:8`, `03:3`, `04:11`); тренер (`train_dreams_fp.py:26`); `v2lib.py:8–9` |
| `scripts/` | K0 `scripts/` | копия, без патчей | k2 |
| `work/analysis/dreams_ft/` | K0 `dreams_ft/*.py` (верхний уровень: `dreams_model.py`, `extract_step20k_ema.py` и др.) | копия; `logs/`, `ckpt/`, `evals/`, `s2/` создаются пустыми. `logs/*` и `runs.jsonl` ahmed **не копируются**: тренер дописывает свои (`:303–305`) | k3, k5 |
| `work/analysis/dreams_ft/review_fixes/train_dreams_fp.py` | K0 `dreams_ft/review_fixes/train_dreams_fp.py` | **отдельный подкаталог** `review_fixes/` (не сливать с верхним `dreams_ft/train_dreams_fp.py`, это другой файл); патчи P-ROOT-T, P-FP16-T | k3, k5 |
| `work/analysis/fpnet_v2/` | K0 `fpnet_v2/*.py` + `np_split.parquet`, `evalq.parquet` (из k2, если GS пройдены, иначе из K0) | копия; патч `v2lib.py` | тренер (`:26`, `:78`), G1 |
| `work/analysis/fe_v4/` | K0 `fe_v4/*.py`, `v4b_only.txt`, `v4_only.txt`, `fams/` | копия; патч `evalfe.py` (k8), `simulate_v1ctx.py` (только CPU) | k3/S, k4c, k6, k7, k8 |
| `work/analysis/fe_v4/res` | k2: пустой каталог (строит k2r); k3/S и паритет k8: K0 `code/fe_v4/res/`; R1 в k8: выход k2r | копия или ссылка — по кернелу | семейства (`fams/derivation.py:107`, `frag2.py:118–122`, `analog_struct.py:350–366`, `fragnet.py:100`) |
| `work/analysis/class3_v2/` | K0 `class3_v2/priors_build.py`, `priors.py` | копия; патчи P-ROOT-PB, P-ROOT-PR | k2r |
| `work/analysis/engine_v6/code/casmi/` | K0 `engine_v6_casmi/` | копия | `ctxlib.py:36–39` (V6CODE) — build_feats, evalfe, train_v4_ranker |
| `work/analysis/v1fe/code/casmi/` | K0 `v1fe_code_casmi/` | копия; патч E1-DET в `engine.py` | `simulate_v1ctx.py:18–21` |
| `work/spec_{off,mz,it}.npy`, `work/spec_meta.parquet`, `work/split.parquet`, `work/train_structs.parquet`, `work/fp_bits.npy` | выход k2, если GS пройдены (§3.3); иначе SC / POOL из K0 | ссылки | `traindata.py:14–28`, `library.py` v1 и v6, `simulate_v1ctx.py:61, :63` |
| `work/{pool_meta.parquet, pool_fp.npy, pool_frag_off.npy, pool_frag_mass.npy, train_fp_sel.npy}` | K0 (POOL) | ссылки, как в c19 (`cell20_code.txt:4–8`) | `pool.py` v1 `:17–32`, `traindata.py:22–28`, `simulate_v1ctx.py:137` |
| `work/fpnet_a.pt`, `work/fpnet_b.pt` | K0 `fe_A.pt`, `fe_B.pt` | ссылки | `simulate_v1ctx.py:36, :130, :139` (банк движка — строго строка `'work/fpnet_a.pt'`, `:139`) |
| `work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt` | K0 `fe_D.pt` | ссылка; в k5 этот путь пишет сам `extract_step20k_ema.py`, поэтому в k5 ссылки нет | вид D в симуляции (`simulate_v1ctx.py:36`) |
| `data/train.parquet` | COMP | ссылка | `01:19`, `03_build_spec_cache.py:7` |
| `data/external/dreams/ssl_model.ckpt` | выход k1 | ссылка | тренер, `--ssl_ckpt` по умолчанию (`train_dreams_fp.py:61`) |

## 2. Наши патчи к коду ahmed (B)

### 2.1 Механизм

Механизм тот же, что у `--e1-det` (`scripts/prepare_kaggle_e006.py:4439–4464`), только правка делается в копии файла и **по байтам**. Для каждого файла:
1. Чтение `open(p, 'rb')`; `sha256(байты оригинала) == пин` (`scripts/ahmed_tc_sha.json`; для общих с V4B файлов ещё и `scripts/ahmed_sha.json`), иначе `PATCH FAIL`.
2. Конец строки определяется **для каждого якоря**: по строке, где он найден (`\r\n` или `\n`; у `v2lib.py` строки 1–253 CRLF, 254–277 LF).
3. Каждый `old` — **одна строка без конца строки**; `bytes.count(old) == 1`, иначе `PATCH FAIL`. Многострочных `old` нет. Если `new` добавляет строки, они склеиваются концом строки этого места файла.
4. Замена в байтах, запись `open(p, 'wb')` (без перевода концов строк), `ast.parse(байты.decode('utf-8'))`.
5. В лог — `PATCH <id> <файл>:<строка, найденная по якорю> <sha12 до> -> <sha12 после>`; в `manifest.json` — полный sha до и после.

Таблица патчей и ожидаемые sha после — константы сборщика `scripts/prepare_kaggle_c12r.py`. Тест `tests/test_prepare_c12r.py` на `$CASMI_AHMED_TC` (если задан) делает то же самое в байтовом режиме: `count == 1` каждого якоря, номер строки = указанному в таблице, `ast.parse` проходит, **sha после = константе**; кернел сверяет ту же константу. Отдельный тест: в файлах, которые исполняются в кернелах, нет строки `C:/Users/omen`, кроме исправленных якорями (сейчас это тренер `:24`, `v2lib.py:7`, `np_split.py:12`, `evalsets.py:15`, `priors_build.py:15`, `priors.py:35`). Это текстовая обработка, без исполнения.

### 2.2 Таблица (все якоря проверены байтово 27.10: `count == 1`)

| id | Файл (sha256 оригинала, 16 зн., EOL) | Строка | Было → стало | Кернелы | Отступление? |
|---|---|---|---|---|---|
| P-ROOT-T | `dreams_ft/review_fixes/train_dreams_fp.py` (7b4c8573f45c1f3e, CRLF) | `:24` | `ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)` → `ROOT = os.environ['C12R_ROOT']; os.chdir(ROOT)` | k3, k5 | нет (README.md:263–264 так и велит) |
| P-ROOT-V | `fpnet_v2/v2lib.py` (01fac520347fe6f9, смешанный) | `:7` (CRLF) | `ROOT = 'C:/Users/omen/Desktop/envedaCasmi'` → `ROOT = os.environ['C12R_ROOT']` (`os` импортирован на `:6`) | k3, k5 | нет |
| P-ROOT-NS | `fpnet_v2/np_split.py` (a32d130acb54f741, LF) | `:12` | то же (`os` на `:11`; `:13` `os.chdir(ROOT)` не меняется) | k2 | нет |
| P-ROOT-ES | `fpnet_v2/evalsets.py` (77209e0b94c45f62, LF) | `:15` | то же (`os` на `:14`) | k2 | нет |
| P-ROOT-PB | `class3_v2/priors_build.py` (1c9a4188a0cd988a, LF) | `:15` | `R = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(R)` → `R = os.environ['C12R_ROOT']; os.chdir(R)` (`os` на `:14`) | k2r | нет |
| P-ROOT-PR | `class3_v2/priors.py` (32100de640671849, LF) | `:35` | `_R = 'C:/Users/omen/Desktop/envedaCasmi'` → `_R = os.environ['C12R_ROOT']` (`os` на `:27`) | k2r | нет |
| P-FP16-T (а) | тренер | `:152` | `opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8, fused=True)` → то же `+ "; scaler = torch.amp.GradScaler('cuda')   # C12R-FP16"` | k3, k5 | **да:** fp16 + GradScaler |
| P-FP16-T (б) | тренер | `:157` | строка без изменений + новая строка `    if 'scaler' in ck: scaler.load_state_dict(ck['scaler'])   # C12R-FP16` | k5 (`-r`) | да |
| P-FP16-T (в) | тренер | `:221` | `    with torch.autocast('cuda', dtype=torch.bfloat16):` → `dtype=torch.float16` | k3, k5 | да |
| P-FP16-T (г1) | тренер | `:232` | `    loss.backward()` → `    scaler.scale(loss).backward(); scaler.unscale_(opt)   # C12R-FP16: unscale before the clip` | k3, k5 | да |
| P-FP16-T (г2) | тренер | `:235` | `        opt.step()` → `        scaler.step(opt)` | k3, k5 | да |
| P-FP16-T (г3) | тренер | `:240` | `        print(f'non-finite grad at step {step}, skipped', flush=True)` → `        print(f'non-finite grad at step {step}, skipped (scale {scaler.get_scale():.3g})', flush=True)` + новая строка `    scaler.update()` (отступ 4: после if / else, перед `:241 seen += …`) | k3, k5 | да |
| P-FP16-T (д) | тренер | `:276` | `best=best, best_val=best_val), last)` → `best=best, best_val=best_val, scaler=scaler.state_dict()), last)`. Ключ лишний, но `extract_step20k_ema.py:28–33` читает только `ema` и `step` | k5 | да |
| P-FP16-W | `casmi/traindata.py` (cecb329d96362f11 = пин V4B `code/casmi/traindata.py`, CRLF) | `:162` | `            with torch.autocast('cuda', dtype=torch.bfloat16):` → `torch.float16` (валидация `window_mrr`) | k3, k5 | да: VAL в fp16 |
| P-FP16-E | `fpnet_v2/v2lib.py` | `:130` (CRLF) | то же в `Evaluator.logits` | k3, k5 | да: оценка в fp16 |
| A-ATTN | — (не патч) | флаг `:51`, `:122` | `--attn_bf16` не передаётся, поэтому `attn_fp32 = True`. У ahmed `attn fp32 False` (`dreams_ft/logs/pilot_d1.txt:5`) | k3, k5 | **да** |
| P-E1DET | `v1fe_code_casmi/engine.py` (d914bf9d5eb56cff = пин E1-DET c19, CRLF) | `:356` | `                ad = max(set(adducts), key=adducts.count)` → `ad = max(adducts, key=adducts.count)` — та же замена, что `E1DET_OLD/NEW` (`scripts/prepare_kaggle_e006.py:4440–4441`) | k3/S, k4c, k6 | **да:** детерминированный аддукт |
| P-EVALFE (1) | `fe_v4/evalfe.py` (597e7cfc350d0753, CRLF) | `:157` | `    gq = pd.read_csv(os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv')).groupby('sid').g.mean()` → `    _c2 = os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv'); gq = pd.read_csv(_c2).groupby('sid').g.mean() if os.path.exists(_c2) else None   # C12R-EVALFE` | k8 | да: строка `C2FAM_wt` невзвешенная (диагностика, не ворота) |
| P-EVALFE (2) | то же | `:158` | `    g = m.sid.map(gq).values; cap = np.nanquantile(g, 0.98)` → `    g = m.sid.map(gq).values if gq is not None else np.full(len(m), np.nan); cap = np.nanquantile(g, 0.98) if gq is not None else 0.0`. Строка `:159` не меняется: при `g = nan` `w_temp = 1.0`. Строка `:138` нужна только при `--train_w wtemp`, его не используем | k8 | да |
| P-CPU (1) (опц.) | `fe_v4/simulate_v1ctx.py` (11948e1145d8691a, CRLF) | `:132` | `    a = ap.parse_args()` + новая строка `    DEV = os.environ.get('C12R_DEVICE', 'cuda')   # C12R-CPU` | только k4c и CPU-шарды | **да:** логиты в fp32 на CPU |
| P-CPU (2) | то же | `:139` | оба `device='cuda'` → `device=DEV` | то же | да |
| P-CPU (3) | то же | `:140` | `    assert bank.dtype == torch.float16, bank.dtype` → `    assert bank.dtype == (torch.float16 if DEV == 'cuda' else torch.float32), bank.dtype` | то же | да |
| P-CPU (4) | то же | `:142` | `device='cuda'` → `device=DEV` | то же | да |
| P-SPLIT (запасной) | `scripts/04_make_split.py` (634f4382cb6ca884, 49 строк, LF) | `:46` | `    fp = np.load('work/train_fp_raw.npy')` → `    raise SystemExit(0)   # C12R: fp_bits.npy not rebuilt; POOL copy is pinned` (после записи `split.parquet` на `:44`; блок `:46–49` не исполняется) | k2 — **только если** GS(а) провалены (`01` не воспроизвёл `train_structs.parquet`) | да (отступление 11) |

Итог блока тренера `:231–241` после (г1)–(г3). Это стандартный рецепт AMP, так же в нашем порте `src/casmi/e1/train.py:374, :404–408`:
```python
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)   # C12R-FP16: unscale before the clip
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if torch.isfinite(gn):                                   # skip non-finite steps (one sync per step, as 06)
        scaler.step(opt)
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_mul_(ema_p, d); torch._foreach_add_(ema_p, mod_p, alpha=1 - d)
    else:
        print(f'non-finite grad at step {step}, skipped (scale {scaler.get_scale():.3g})', flush=True)
    scaler.update()
```
- **Пропуск шага.** Логика пропуска не меняется: при нечисловой норме шаг и EMA пропускаются, как у ahmed на `:234–240`. `scaler.update()` идёт на обеих ветках и уменьшает масштаб после inf; `found_inf` он берёт из `unscale_`.
- **Fused AdamW.** `scaler.step` с fused AdamW после `unscale_` передаёт оптимизатору `found_inf`.
- **Ожидаемые пропуски.** GradScaler удваивает масштаб каждые 2 000 чистых шагов (`growth_interval` по умолчанию). В k5 ожидаются периодические пропуски из-за переполнения, порядка ≤ 10 на 20 000 шагов, плюс несколько в самом начале. На пропущенном шаге `gn = inf` попадает в `acc` (`:242`), и строка лога этого окна печатает `gn inf`. Это **не** провал: пропуски считаются по строкам `non-finite grad`.

Не патчатся (запуск без правок):
- `simulate_v1ctx.py` на GPU: его корень относительный (`:16–17`);
- `ctxlib.py`: относительный `ROOT` (`:35–39`);
- `build_feats.py`, `train_v4_ranker.py` (с `--no_lock`, как README §2.3 шаг 4 и `after_sim1x_d2.sh:16`), `extract_step20k_ema.py`;
- `scripts/01_build_train_structs.py`, `03_build_spec_cache.py`, `04_make_split.py` (если GS(а) пройдены);
- `res_frag2.py`, `res_analog_struct.py`, `res_fragnet.py`, `res_derivation.py` (корень от `__file__`: `res_fragnet.py:22`, `res_derivation.py:18`, `res_common.py:7`);
- `dreams_model.py`.

Файлы `.sh` ahmed (`launch_sim1x.sh`, `build_sim1x_loop.sh`, `eval_sim1x.sh`, `after_sim1x_d2.sh`) содержат Windows-пути и powershell. Их команды наш драйвер повторяет дословно (ссылки в §3).

### 2.3 Отступления от рецепта (записать в EXPERIMENTS и compliance)

| # | Отступление | Где | Почему | Чем проверяется |
|---|---|---|---|---|
| 1 | fp16 + GradScaler вместо bf16 autocast | тренер `:221`, `:232–240` | у T4 (sm75) нет bf16 | k3: P0 / P1 против логов ahmed, доля пропусков; G1 |
| 2 | Внимание в fp32 (нет `--attn_bf16`); в `bcfg` D' `attn_fp32 = True` | тренер `:51`, `:122` | fp16-рецепт ahmed для DreamsFP: под fp16 внимание в fp32 (`fpnet6.py:220–236`) | G1 |
| 3 | Валидация и Evaluator в fp16 | `traindata.py:162`, `v2lib.py:130` | то же | контроль D / A / B на T4 против `D20k_report.txt:56–63` |
| 4 | Среда: T4 и torch 2.10.0+cu128 / Python 3.12.13 (GOOD_IMAGE, `scripts/prepare_kaggle_glr.py:49`) против RTX 5090 Laptop, torch 2.14.0+cu130 / Python 3.14.5 (README.md:103, :279); LightGBM — версия образа против 4.7.0; RDKit 2026.03.3 тот же | все | Kaggle | лог версий в `manifest.json` |
| 5 | Недетерминизм GPU; LightGBM многопоточный (`deterministic` = 0): **`evalfe --threads 4` против 6** (умолчание `evalfe.py:89`, `eval_sim1x.sh` не задаёт), **`train_v4_ranker --threads 4` против 12** (README §2.3 шаг 4; `ranker_v4b.json` `num_threads` 12) | k5, k8 | 4 vCPU; ahmed тоже не побитов (README.md:301–302) | G3, G4 |
| 6 | E1-DET в движке симуляции; `PYTHONHASHSEED=0` у всех подпроцессов | `engine.py:356` | воспроизводимость между запусками; та же замена, что в c19 | G2 (число запросов) |
| 7 | (только если выбран CPU) логиты A, B, D и банка в fp32 на CPU | `simulate_v1ctx.py:132–142` | квота GPU | G2, G3 |
| 8 | Процессов симуляции 1–3 на кернел, поочерёдно на GPU 0 / 1, против 6 на одной машине у ahmed (`launch_sim1x.sh:5–11`); потоки те же — `OMP_NUM_THREADS=2` и т. д. (`launch_sim1x.sh:4`, `simulate_v1ctx.py:134`) | k6 | 4 vCPU, 2×T4 | выборки зависят только от `(seed, sid)` (`simulate_v1ctx.py:7–8`, `:78`) |
| 9 | Вид D' считает наш скрипт (k7) вместо `ctx_addmodel.py` | — | `ctx_addmodel.py:11–13` импортирует отсутствующий `engine_v6/simulate.py`; слот 3 не читается `model_views.py:20` | GV, GV2 |
| 10 | `evalfe` без `class2_truth_g.csv` | `evalfe.py:157–158` | файл не опубликован | только строка `C2FAM_wt` |
| 11 | (только запасной путь) `fp_bits.npy` не пересобирается | `04_make_split.py:46` | только если `01` не воспроизвёл `train_structs.parquet` | пин POOL |
| 12 | Кэш спектров, сплит, `train_structs`, `fp_bits`, `np_split`, `evalq` пересобраны нашим кернелом | k2 | данные «из кода» | GS |
| 13 | `extract_step20k_ema.py` без `--check` (D' ≠ D по построению) | `:40–48` | — | своя сверка метаданных (k5) |
| 14 | Аргументы k5: `--save_every 2000` вместо 4000 (только частота чекпойнтов, численно не влияет); если так решил k3 — без `--grad_ckpt` и `--mem_cap_gb 14`; при двух сессиях — `--resume`. **При возобновлении RNG не восстанавливается**: `torch.manual_seed(11)` (`:72`), `Data(seed=11)` (`:76`) и `NegSampler(seed=10 011)` (`:80`) пересеиваются, и возобновлённый отрезок повторяет поток батчей с батча 0. `steps_done`, `hist` и `neg_stats` второй сессии считают только её (`:282`, `:292`) | тренер `:58`, `:68–69`, `:125`, `:155–159` | 12 ч сессии или скорость | `args` в summary; список допустимых отличий `meta_cmp` (§3.6); G1 |
| 15 | Промежуточные файлы POOL как есть, под пинами: `pool_meta`, `pool_fp`, `train_fp_sel`, `pool_frag_off`, `pool_frag_mass` (а `train_structs`, `fp_bits` — только на запасном пути) | k2–k8 | строятся `01`, `02`, `02b`, `05`, `05b` из COCONUT / PubChemLite (вне c12-R); compliance-2026-10-23: casmi26-v2-pool — ДОПУСК | пины `scripts/ahmed_sha.json` |
| 16 | Ресурсы семейств `res/**`: по умолчанию **пересобраны** публичными скриптами (k2r). Если пользователь оставит файлы ahmed (F3), c21 лишь частично свободен от «условных» артефактов: fragnet `stageA/B` и `prior_tables` — УСЛОВНО (compliance-2026-10-23.md:34) | k2r, k8, k9 | правки кода после фитов (README.md:296) | GR; G3 (`v4b_O − v4b_A`) |
| 17 | G1 считает наш `g1_eval.py`: скрипт ahmed `s2_eval` не опубликован (есть только `check_D20k.log`, `D20k_report.txt`) | k3, k5 | — | контроль D / A / B против `D20k_report.txt:56–63` |
| 18 | Банк движка симуляции — FPNet A (`work/fpnet_a.pt`), а в рантайме c19 / c21 Engine 1 работает на full1: перекос train / serve базовых признаков, унаследованный от v4b ahmed | k6 | так обучен ranker_v4b | не меняется в c12-R; записать |
| 19 | Флаги прогонов — как у ahmed: `train_v4_ranker --no_lock`; `build_feats --procs 3` (финальный проход, `build_sim1x_loop.sh:11`); инкрементальные проходы `--procs 2` (`:10`) не делаем — только один финальный. **k8a с 28.10 (k8a-r) и k7 с 29.10: `--procs 2`**, при зависании пула — перезапуск с `--procs 1` (§9.4): каждый ctx-файл считается независимо, число процессов на признаки не влияет | k3/S, k8 | итог тот же: build_feats пропускает готовые npz (`build_feats.py:34`) | GV2, G3 |
| 20 | Входы ahmed монтируются из нашего снимка K0 (байтовые копии под пинами), а не из живых датасетов | все k, кроме k2 (SC) | версию датасета нельзя закрепить в метаданных | sha в k0 = пины |

Неизменно: сиды (11 у D' — `:47`, `:72`, NegSampler `10_000 + seed` — `:80`; 21 у симуляции — `simulate_v1ctx.py:128`; 0–3 у ранкера; 2026 у сплита — `04:20`; 0 у `select_bits`; `--nspec 32000 --seed 0` у fragnet и `build 30000` у priors — README §2.4–2.5), данные, гиперпараметры (`dreams_ft/logs/pilot_d1_summary.json` `args`; `fe_v4/ranker_v4b.json` `params`).

## 3. Кернелы (C)

### 3.0 Общее для всех

- **Сборщик и тип кернела.** `scripts/prepare_kaggle_c12r.py build <k> --user kratosyan` → `artifacts/kaggle/casmi_c12r_<k>/{run.py, kernel-metadata.json}`. Кернел — script с **самодостаточным** `run.py`: `kaggle kernels push` отправляет только текст `code_file`, остальные файлы папки до кернела не доходят.
  - Наши модули (`scripts/c12r/*.py`: драйвер, патчи, `speccache_cmp`, `res_cmp`, `g1_eval`, `meta_cmp`, `dview`, `g4`) сборщик встраивает в `run.py` словарём исходников `LIB = {имя: исходник}` и `LIB_SHA`. На старте `run.py` пишет их в `/tmp/c12r/lib`, сверяет sha256, печатает манифест и добавляет каталог в `sys.path`. Конфигурация (пины, патчи, команды, пины upstream) — литерал `__CONFIG__`. Образец — `REPLAY` / `__CONFIG__` в `scripts/prepare_kaggle_glr.py:198–201, :540`.
  - Тест сборщика: `compile(run.py)`; AST-проверка, что верхний уровень импортирует только stdlib и пакеты образа (numpy, pandas, pyarrow, torch, lightgbm), а прочее — только модули из `LIB`; ни одного `import scripts…` / `from casmi…` на верхнем уровне (код ahmed импортируется только после раскладки `R` или в подпроцессах).
- **Метаданные** — как `scripts/prepare_kaggle_ahmedsha.py:105–109`:
  - `"is_private": true`, `"enable_tpu": false`;
  - `"docker_image"` = GOOD_IMAGE (`gcr.io/kaggle-private-byod/python@sha256:37c64f7d…`);
  - для GPU — `"enable_gpu": true` и `"machine_shape": "NvidiaTeslaT4"`. В этом проекте это сессия **2×T4** (`docs/msnet-team.md:7`): каждый GPU-кернел использует оба GPU через `CUDA_VISIBLE_DEVICES` подпроцессов, отображение — в `manifest.json`;
  - `"enable_internet": false`, кроме k1.
  - Тест сборщика: каждый кернел, который исполняет `01_build_train_structs.py`, `np_split.py`, симуляцию (генерация `derive` — RDKit), семейства (`derivation`, `analog_struct`, `fragnet`) или сборщики `res_*` / `priors_build.py`, монтирует RDK и ставит колесо с assert `2026.03.3`. Это k2, k2r, k3, k4c, k6, k7, k8a (и k8b — для единого окружения; k9 RDKit не исполняет).
- **Драйвер `run.py`:**
  1. версии в лог: python, torch, cuda, GPU (`nvidia-smi -L`), numpy, pandas, pyarrow, numba, lightgbm, rdkit; `os.cpu_count()`, RAM;
  2. `find_root` входов;
  3. при надобности — колесо RDK, assert `2026.03.3`;
  4. пины: K0 — по `MANIFEST.json` снимка и `scripts/c12r_pins.json`; upstream — `status == PASS`, `run_id`, sha потребляемых файлов (§1.2);
  5. раскладка `R` и патчи (§1.4, §2);
  6. шаги — подпроцессами с `cwd=R` и **явным** env: `C12R_ROOT=R PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8`, `FE_SIM` / `FE_CTX` / `FE_FEATS` / `FE_EVAL` для каждого вызова `build_feats` / `evalfe` / `train_v4_ranker` (`ctxlib.py:273–275` читает `FE_SIM` при импорте, без него берётся `sim10_s2`), `CUDA_VISIBLE_DEVICES`, потоки как у ahmed; у каждого шага `timeout` (свой бюджет стены), но не дальше общего бюджета кернела 11.7 ч от старта (`C12R_BUDGET_S`, ревью 28.10: иначе Kaggle снимает сессию на 12 ч без `gates.json` / `manifest.json`);
  7. лог каждого шага — в `/kaggle/working/out/logs/<шаг>.log` и в stdout;
  8. в конце — `out/gates.json` (`status`, ворота) и `out/manifest.json` (`run_id`, входы и sha, патчи до и после, команды, env, версии, отображение устройств, тайминги, где загрузка `weights_only=False` — только в функциях ahmed).
  - Исключение ловится: печатается `C12R ERROR` и трассировка, `gates.json.status = "ERROR"`, кернел завершается с кодом 0, чтобы вывод сохранился. Нижние кернелы такой выход не примут (§1.2).
- **Загрузка чекпойнтов.** Наши скрипты (`meta_cmp`, `g1_eval`, `dview`, `g4`) грузят только `torch.load(..., weights_only=True)`: чекпойнты DreamsFP — словари тензоров, `asdict()`-конфигов и примитивов (`dreams_model.save_dreams_fp:585–590`), а DreamsFP строится из словаря `dm.dreams_fp_from_ckpt(ck)` (`:593–597`). `weights_only=False` остаётся только внутри функций ahmed в кернелах (`casmi.fpnet.load_model`, `fpnet6.ModelBank`, `dm.load_dreams_fp`, `RankerBag.load`, `extract_step20k_ema.py`); это записывается в `manifest.json`.
- **Публикация и ожидание** (вызовы Kaggle — только последовательно, §5.3):
  ```bash
  cd /home/ashot/Documents/casmi/Enveda-CASMI-2026
  .venv/bin/python scripts/prepare_kaggle_c12r.py build k1 --user kratosyan
  .venv/bin/kaggle kernels push -p artifacts/kaggle/casmi_c12r_k1
  # затем ref добавляется в очередь единственного фонового ожидателя (scripts/kg_wait.py, §5.3)
  ```
  Перед push GPU-кернела — протокол слотов §5.2. После `COMPLETE` и `gates.json.status == PASS` — записи (§1.3) и пины (§1.2), коммит.

### 3.1 k0 `casmi-c12r-snap` — снимок входов ahmed и пины (CPU)

- **Устройство:** CPU, без интернета. **Никогда не публикуется** (байтовые копии датасетов ahmed; лицензия датасетов на перераспространение не проверена [?]).
- **Входы:** TC, SC, POOL, V4B, `kernel_sources`: `kratosyan/casmi-train-a4ptrain`.
- **Шаги:**
  1. sha256 и размер **всех** файлов TC (363) и SC → `out/tc_sha.json`, `out/sc_sha.json`;
  2. используемые файлы POOL и V4B — sha против `scripts/ahmed_sha.json` (вшиты), иначе `PIN FAIL`;
  3. sha256 `models/A4R.json` из `casmi-train-a4ptrain` → `out/a4r_sha.json` (для c20, §4);
  4. копия в `out/snap/`: файлы TC, используемые c12-R (`casmi/`, `scripts/`, `dreams_ft/` .py, `fpnet_v2/` .py + `np_split.parquet`, `evalq.parquet`, `fe_v4/` .py / .txt / `fams/` / `ranker_v4b.json`, `engine_v6_casmi/`, `v1fe_code_casmi/`, `class3_v2/priors_build.py`, `priors.py`, `LICENSE`, `THIRD_PARTY_NOTICES.txt`, `README.md`); POOL — 7 файлов; V4B — `fe_A.pt`, `fe_B.pt`, `fe_D.pt`, `ranker_v4b.pkl`, `code/fe_v4/res/**`, `MANIFEST`;
  5. `out/snap/MANIFEST.json`: путь, байты, sha256, датасет-источник.
- **Выход:** снимок ≈ 3.5 ГБ (остаётся на Kaggle), `tc_sha.json`, `sc_sha.json`, `a4r_sha.json`, `MANIFEST.json`.
- **Локально после прогона** (малые файлы, новая папка): `python -I` сверка `tc_sha.json` с sha файлов `$A` (чтение байтов). Совпало → `scripts/ahmed_tc_sha.json`; из `sc_sha.json` → `scripts/ahmed_speccache_sha.json`; пины k0 → `scripts/c12r_pins.json`.
- **Время:** 5–10 мин.
- **Ворота G0:** пины POOL / V4B прошли; sha каждого используемого файла TC = sha копии `$A` (23.10). Иначе стоп: ahmed обновил пакет; изменённые файлы прочитать как текст (скачать только их, в новую папку) до любых шагов дальше.

### 3.2 k1 `casmi-c12r-dreams-ckpt` — чекпойнт DreaMS (шаг 1)

- **Устройство:** CPU, интернет **включён** (только здесь).
- **Входы:** MIR — только для сверки. Кода ahmed нет.
- **Команды** (`run.py` без сторонних модулей: `urllib` / `hashlib`). Ровно **два** запроса к `zenodo.org`, переходы по другим адресам запрещены:
  1. `GET https://zenodo.org/api/records/10997887` — JSON метаданных записи, сохраняется **дословно** в `out/zenodo_record.json`. Это единственный источник md5 (у ahmed он не записан, README.md:110). Берём запись файла `ssl_model.ckpt`: `size`, `checksum` (`md5:…`), ссылку на файл.
  2. Assert: хост ссылки на файл — `zenodo.org` (схема https); `size == 1392710212` (README.md:109).
  3. `GET` этой ссылки **без следования редиректам** (свой `HTTPRedirectHandler`, который отказывает); при 3xx — стоп, `GD FAIL: redirect <host>`, вопрос пользователю. Потоковая запись в `/kaggle/working/ssl_model.ckpt`, sha256 и md5 на лету; до 3 попыток при сетевой ошибке (те же два адреса).
  4. Assert `sha256 == 4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef` (README.md:109), `md5 ==` md5 Zenodo, размер.
  5. sha256 копии MIR — в отчёт; равенство ожидается, но не обязательно.
  6. `ssl_model.ckpt.sha256`, `PROVENANCE.txt` и `NOTICE` (текст — §3.11).
- **PROVENANCE.txt** пишет прямо: независимая проверка — sha256 из README ahmed (пин, известный до загрузки); md5 взят из того же источника в том же кернеле и проверяет только целостность передачи; список запросов (2 URL) и их коды ответа.
- **Выход:** `ssl_model.ckpt` (1.39 ГБ, остаётся на Kaggle), `zenodo_record.json`, `PROVENANCE.txt`, `NOTICE`, `k1_report.json`.
- **Время:** 5–15 мин.
- **Ворота GD:** размер, sha256 и md5 равны. Иначе файл удаляется до конца прогона, отчёт `GD FAIL`, дальше не идём.
- **Отказ:** сеть или 5xx — повторить push позже (не чаще раза в 30 мин, новый slug по §1.2 п.5 не нужен, пока прогон не принят). Несовпадение sha — стоп и вопрос пользователю: ahmed пишет, что размер и MD5 совпали с Zenodo (README.md:110).

### 3.3 k2 `casmi-c12r-speccache` — структуры, кэш спектров, сплит, наборы оценки из кода (решение по SC)

- **Устройство:** CPU, без интернета.
- **Входы:** COMP, K0, SC (живой, только для сверки), RDK.
- **Команды** (`cwd=R`):
  1. `python scripts/01_build_train_structs.py` → `work/train_structs.parquet`, `work/train_fp_raw.npy` (`01:37–38`; RDKit, `structs.process_smiles(workers=20)`, `01:32`).
  2. `python scripts/03_build_spec_cache.py`: `build_spec_cache('data/train.parquet', 'work')` (`03:7` → `casmi/build.py:48–93`, чистка `0.001 / 512 / 2.0`, `:68`). Читает `work/train_structs.parquet` (`build.py:50–53`): свой из шага 1, если GS(а) пройдены, иначе POOL из K0.
  3. `python scripts/04_make_split.py` **без патча**: rng 2026 (`04:20`), фолды np (все 250) / nplib 3000 / syn 1500 / plusk 600 / twin (`04:20–41`, README.md:249–255); печать `fold.value_counts()` (`:43`); `split.parquet` (`:44`); `fp_bits.npy` из `train_fp_raw.npy` (`:46–49`, `select_bits` с сидом 0). Запасной путь (GS(а) провалены): P-SPLIT, `fp_bits` из POOL.
  4. `python work/analysis/fpnet_v2/np_split.py` (P-ROOT-NS). Ожидается 250 структур, `dev` 125 / `lock` 125; на нём проверяется RDKit-сборка.
  5. `python work/analysis/fpnet_v2/evalsets.py` (P-ROOT-ES). rng 2027; ожидается 15 517 запросов: np merged 380 / single 1184, nplib 3818 / 8673, npo 466 / 996 (данные TC `evalq.parquet`, прочитаны локально как таблица).
  6. Скрипты 4–5 отказываются перезаписывать выход (`np_split.py:19–21`, `evalsets.py:19–21`), поэтому их parquet из K0 в `R` не копируются и сверяются потом.
  7. Сверка (наш `speccache_cmp.py`):
     - sha256 каждого файла против SC (`scripts/ahmed_speccache_sha.json`), POOL (`ahmed_sha.json`), TC и `docs/README.md` SC;
     - `.npy` — побайтно;
     - `.parquet` — `pyarrow`: схема плюс `DataFrame.equals` после чтения обоих. sha parquet может отличаться из-за метаданных `created_by` / pandas, поэтому он только в отчёте.
- **Выход:** `work/{spec_off,spec_mz,spec_it}.npy`, `spec_meta.parquet`, `split.parquet`, `train_structs.parquet`, `fp_bits.npy`, `train_fp_raw.npy`, `np_split.parquet`, `evalq.parquet` (≈ 1.3 ГБ) и `speccache_report.json`.
- **Время:** 30–60 мин (шаг 1 — RDKit на 275 810 структурах на 4 vCPU; у нас локально `build_structures.py` ≈ 30 CPU-мин). Сборка кэша в c19 заняла ≈ 82 с (`spectra 2539608 peaks 133228108 sid<0: 0 nm nan: 339`).
- **Ворота GS:**
  - (а) `train_structs.parquet` = POOL по содержимому;
  - (б) `fp_bits.npy` = POOL побайтно;
  - (в) три `.npy` кэша побайтно = SC;
  - (г) содержимое `spec_meta` и `split` = SC;
  - (д) `np_split` и `evalq` = TC по содержимому;
  - (е) счётчики: 2 539 608 спектров, 133 228 108 пиков, 339 `nm nan`, 275 810 структур, фолды как в README.
- **Решение.**
  - Всё прошло → «структуры, кэш, сплит и наборы оценки воспроизведены кодом ahmed»; дальше все кернелы берут **выход k2**. Отступление 11 снимается.
  - Отличие только в sha parquet при равном содержимом → то же.
  - Провалено (а) → запасной путь: `train_structs` и `fp_bits` из POOL, P-SPLIT, отступление 11; остальное сверяется как прежде.
  - Отличие содержимого (в)–(д) → стоп и разбор: какой столбец, какие строки. Это вопрос F5. Сплит обязан быть **одним и тем же** в k5 и k6, иначе D' увидит структуры фолдов симуляции.

### 3.4 k2r `casmi-c12r-res` — ресурсы семейств из кода (по умолчанию, F3)

- **Зачем.** fragnet `stageA.npz` / `stageB.txt` и `prior_tables.pkl` в compliance-2026-10-23.md:34 — «УСЛОВНО» (код правился после фитов). R1 обучается на признаках fragnet и derivation (`v4b_only.txt`), а рантайм c21 грузит те же ресурсы (`MAN['families']`, `self_test` derivation). Без пересборки финал остаётся зависимым от «условных» артефактов.
- **Устройство:** CPU, без интернета.
- **Входы:** K0, k2, RDK.
- **Раскладка:** `R/work/analysis/fe_v4/res` — **новый пустой каталог** (не ссылка на V4B); `class3_v2/` с P-ROOT-PB / P-ROOT-PR.
- **Команды** (`cwd=R`, порядок README §2.4–2.6):
  1. `python work/analysis/fe_v4/res_frag2.py --step caps`; `… --step f1 --procs 4`;
  2. `python work/analysis/fe_v4/res_analog_struct.py --step rec`; `… --step str`;
  3. `python work/analysis/fe_v4/res_fragnet.py --step rec --procs 4`; `--step sets --nspec 32000 --seed 0` (`--nspec` обязателен, по умолчанию 30 000, `res_fragnet.py:396`; README.md:216); `--step countA --procs 4`; `--step featB --procs 4`; `--step fitA`; `--step fitB --procs 4`;
  4. `python work/analysis/class3_v2/priors_build.py build 30000`; `… tables`;
  5. копия `class3_v2/prior_tables.pkl` → `res/derivation/prior_tables.pkl` (побайтно, md5 и sha в отчёт) — детерминированная часть `res_derivation.py:66–67`; только эти таблицы читает семейство (`fams/derivation.py:107`);
  6. **`res_derivation.py` и `self_test()` — в k8, не здесь** (ревью 28.10): его проверка паритета собирает тройки из контекстов симуляции (`res_derivation.py:43–58`: `ctxlib.load_meta_all()`, `iter_views(ctx_files()[:12])`), а в k2r контекстов нет — `load_meta_all` упал бы на `pd.concat([])` после всей сборки. `parity_fixture.pkl` строит k8 на контекстах sim1x (k6).
- **Выход:** `res/**` (≈ 0.4 ГБ), логи, `res_report.json`.
- **Время:** ≈ 1–1.5 CPU-ч (у ahmed: priors 457 с на 6 процессах, fragnet rec / countA / featB 198 / 60 / 112 с, analog_struct ≈ 590 с, frag2 ≈ 330 с).
- **Ворота GR** (наш `res_cmp.py`, эталон — `res/` из K0):
  - (а) построенные таблицы (`frag2/*`, `analog_struct/*`, `fragnet/rec_*`) = V4B побайтно или по массивам (`rec_bond.npy` пересохранён в uint8 без записанной команды, README.md:298 — сравнивать значения);
  - (б) `fragnet/sets.pkl`, `countsA.npz`, `featB.npz` — по содержимому, отчёт; `stageA.npz` / `stageB.txt` — отчёт о разнице; MRR fragnet на V-наборе = 0.7712 ± 0.005 (`res_fragnet_fitB.log:4`);
  - (в) priors: parents 30 000, rows 3 378 874 → 3 378 502, found 36 145 (`priors_build.log`, `priors_tables.log`) — равенство; содержимое `prior_tables.pkl` — отчёт (в pickle есть время сборки, README.md:302);
  - (г) `self_test == 0` — **в k8** (после `res_derivation.py` на контекстах sim1x), в GR k2r не входит.
- **Решение:** GR прошли → признаки R1 в k8 и бандл k9 берут ресурсы k2r. (а) или (в) не сошлись → стоп и разбор. Если пользователь выберет оставить ресурсы ahmed (F3) — в карточке c21 и в compliance прямо писать, что c21 лишь частично свободен от «условных» артефактов.

### 3.5 k3 `casmi-c12r-probe` — пробник fe_D' и симуляции (шаг 2), k4c — пробник на CPU

- **Устройство:** одна GPU-сессия 2×T4, два лейна: **F** (fe_D') — `CUDA_VISIBLE_DEVICES=0`, **S** (симуляция) — GPU 1 (в S2 / S3 процессы поочерёдно на 0 / 1). Бывший k4 — это лейн S.
- **Входы:** K0, `kernel_sources`: k1, k2, RDK.
- **Фазы** (драйвер ведёт их по очереди, чтобы получить и одиночные скорости, и помехи):
  - **Ф1 (лейн F один):**
    - **P0 — точный повтор пробника ahmed** `probe_p60_bs128_ckpt` (аргументы — `logs/probe_p60_bs128_ckpt_summary.json`): `python work/analysis/dreams_ft/review_fixes/train_dreams_fp.py --name probe_p60_bs128_ckpt --steps 40 --bs 128 --n_peaks 60 --warm 20 --log_every 10 --val_every 0 --no_save --grad_ckpt --mem_cap_gb 6` (сид 11 по умолчанию; `attn fp32 True`, как у нас).
    - **P1 (рецепт):** `… --name probe_p60 --steps 300 --bs 128 --n_peaks 60 --grad_ckpt --no_save --log_every 50 --val_every 300 --mem_cap_gb 9` (флаги README.md:91–92 без `--attn_bf16`; `final_eval` при `--no_save` не идёт, `:296`).
    - **P2 (скорость и память без чекпойнтинга):** `… --name probe_p60_nockpt --steps 300 --bs 128 --n_peaks 60 --no_save --log_every 50 --val_every 0 --mem_cap_gb 14`, **без** `--grad_ckpt`. Шаг не фатальный: OOM записывается как «P2 infeasible», k3 идёт дальше. (С `--mem_cap_gb 9` из P1 P2 либо упал бы, либо был бы ограничен — 9–12 ГБ не измерить; `:68–69`.)
  - **Ф2 (лейн S один).** Выборки sid — случайные, сеяные (`numpy.random.default_rng(20261027)`), из отсортированных sid шарда, а не голова шарда. Запуск: `--sids <список> --shard 0 --nshard 1 --out $O/<фаза>_p<i>/rows --ctx $O/<фаза>_p<i>/ctx --part_every 10` (с `--sids` слайс `[shard::nshard]` всё равно применяется, `:146–147`, поэтому `--nshard 1`; у каждого процесса своя папка). Env — как `launch_sim1x.sh:4`: `NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, плюс `PYTHONHASHSEED=0`; P-E1DET применён.
    - **S1:** 1 процесс (GPU 1), 35 sid из шарда 0 → ≈ 100 запросов (2.93 на структуру; голова шарда дала бы 175).
    - **S2:** 2 процесса (GPU 0 и 1), по 25 sid из шардов 1 и 2.
    - **S3:** 3 процесса (GPU 1 / 0 / 1), по 20 sid из шардов 3, 4, 5.
  - **Ф3 (помехи, оба лейна):** P1c = P1 с `--steps 200 --val_every 0` на GPU 0 одновременно с S1c (1 процесс, 20 новых sid, GPU 1).
  - **Ф4:** лейн F — контроль харнесса G1 (GPU 0); параллельно лейн S — `sleep 70` (или `os.utime` −120 с всем ctx) → **B1** на папке S1: `FE_SIM=$O/s1_p0/rows FE_CTX=$O/s1_p0/ctx FE_FEATS=$O/s1_p0/feats python work/analysis/fe_v4/build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet --procs 3` (`build_sim1x_loop.sh:5–6, :11`; ресурсы — `res` из K0); `self_test()` derivation (как `assert` в c19, `cell21_code.txt:36–39`); затем **GV-пробник** (`dview.py` в режиме проверки, §3.8) на ctx S1 с моделью **D** (GPU 1).
- **Контроль харнесса G1** (наш `g1_eval.py`):
  - `Data('cuda', K=63, seed=11, holdout_folds=HOLD_FOLDS)` (`traindata.py:11`), затем `v2lib.Evaluator(D, 'cuda').run(models)` (`v2lib.py:104–184`);
  - FPNet — `casmi.fpnet.load_model` (`casmi/fpnet.py:180`); DreamsFP — `torch.load(…, weights_only=True)` → `dm.dreams_fp_from_ckpt(ck)` (`dreams_model.py:593–597`), затем внимание в fp32: `m.backbone.cfg.attn_fp32 = True` и `att.fp32 = True` для каждого слоя, как `fpnet6.apply_dreams_recipe` под fp16 (`fpnet6.py:223–235`);
  - наборы: A, B, A+B, D, A+B+D (логит-сумма, `v2lib.py:121–134`).
- **Выход:** `probe_summary.json` (лейн F: скорость — медиана строк `step … spec/s` P1 / P2 начиная с шага 100; maxmem; число `non-finite grad`; VAL; P0 построчно), `probe_sim.json` (лейн S: запросов по процессу, с/запрос из строк прогресса `:205–206` и итоговой `done shard`, суммарные q/ч по фазам; RAM и GPU-память — выборки `nvidia-smi`; мс/запрос B1; GV), `interference.json` (Ф3 против Ф1 / Ф2), `g1_control.json`.
- **Время:** Ф1 ≈ 20–25 мин (раскладка и `Data` ≈ 5 мин; P0 ≈ 1–2; P1 5–9 плюс VAL; P2 4–8), Ф2 ≈ 25–35 мин (S1 ≈ 100 запросов × 2–3.5 с; S2 ≈ 150; S3 ≈ 175), Ф3 ≈ 8 мин, Ф4 ≈ 20 мин: **≈ 1.2–1.5 ч сессии** (× F4-множитель в T4-ч).
- **Ворота GP1 (лейн F):**
  - (а) **P0 — паритет с `logs/probe_p60_bs128_ckpt.log`:** строки 1–5 равны дословно, включая `[dfp] negatives: v2lib.NegSampler(control); positives 268,839 train-fold structures, 2,409,534 spectra` (запасная ветка `_CleanNeg` при `ImportError` v2lib, `:77–100`, отключила бы и `final_eval` — её строка = провал) и `grad_ckpt True; attn fp32 True`. Поток батчей — только CPU и сеяный (`D.rng` сид 11 для выборки и аугментации, NegSampler 10 011), поэтому он побитово как у ahmed на любом GPU: если вытянуто 43 батча (сумма `neg_stats` = 8 064 × 43), то `neg_stats == [206916, 0, 139836]`; иначе сумма ∈ 8 064 × [40, 44] и `neg_stats[1] == 0`. Шаги 10–40 при 0 пропусков: |Δbce| ≤ 0.01, |Δctr| ≤ 0.03, |Δel| ≤ 0.03 (основание: bf16-внимание против fp32 на том же потоке расходится ≤ 0.0023 / 0.008 / 0.015, `probe_p60_bs128_ckpt_attnbf16.log`); при пропусках — только отчёт.
  - (а′) **P1:** строки 1–4 = `dreams_ft/logs/pilot_d1.txt:1–4` дословно; строка 5 — та же, кроме `attn fp32 True`. Среднее четырёх 50-шаговых окон до шага 200 против `pilot_d1.txt:6` (bce 0.5486, ctr 3.9283, top1 0.081, el 0.540): разогрев от `--steps` не зависит (`:162–166`), поток батчей тот же — допуски как у P0, отчёт.
  - (б) потери конечны; пропусков `non-finite grad` в P1 не больше 3 на любые 1 000 шагов и ни двух подряд (поправка пользователя 28.10; было «≤ 10 и ни одного после шага 100»: при начальном масштабе 2¹⁶ первое переполнение приходит с ростом gn на разогреве, в k3 v1 — шаг 213).
  - (в) maxmem P1 ≤ 9 ГБ. Порога скорости нет: скорость идёт в решения ниже.
  - (г) контроль: |метрика − эталон| ≤ 0.003 по `np_merged` и `nplib_single` для A, B, D, A+B, A+B+D. Эталоны (`D20k_report.txt:56–63`, query-level): np merged A 0.6144 / B 0.6245 / D 0.6369 / A+B 0.6309 / A+B+D 0.6436; nplib single 0.6904 / 0.6919 / 0.6798 / 0.6980 / 0.7059. `[Evaluator] 15517 queries, 3247 windows` (`check_D20k.log:2`).
- **Ворота GP2 (лейн S):**
  - (а) строки инициализации каждого процесса: `[Library] 2,539,608 spectra, 275,810 structures, 133,228,108 peaks`, `[Pool] 710,701 structures, nbits 10226, frag yes`, `[Engine] reps 445,686` (числа как `v1fe_sim1x/log_0.txt:1–3`) и `[sim1x] shard 0: 35 structures, 0 done, seed 21` (S1; у S2 / S3 — 25 / 20). Размеры полных шардов драйвер проверяет отдельно: `len(np.sort(split.sid[split.fold.isin(['np','nplib','syn','plusk'])])[s::6])` = 892, 892, 892, 892, 891, 891 (`log_*.txt:4`);
  - (б) без исключений, в каждом процессе `done shard`;
  - (в) B1: строка `N ctx files` — N = числу pkl в папке S1; без `non-finite` (`build_feats.py:47–49`); `self_test == 0`;
  - (г) GV: max|dz| ≤ 2 ulp fp16 (≤ 0.25 при |z| < 256; `check_D20k.log:5` даёт absmax 229). Ожидание — 0. (k3 на GPU прошёл побитно по прежнему правилу, max|dz| 0. С 29.10 `dview.py` везде, и в пересобранном k3, считает допуск 2 ulp fp16 при max(|z|, 1) — поправка §9.5 / F9.)
- **Решения после k3:**
  - **`--grad_ckpt`:** если P2 прошёл, скорость P2 ≥ 1.25 × P1 и maxmem P2 ≤ 12 ГБ → k5 без `--grad_ckpt` и с `--mem_cap_gb 14` (отступление 14; оба аргумента — в списке допустимых отличий `meta_cmp`). Иначе как в рецепте. Численно эквивалентно, RNG чекпойнтинга сохраняется.
  - **Время k5:** H5 = 20 000 × 128 / r_F + 0.6 ч (10 VAL, `final_eval`, извлечение EMA, G1, раскладка). Дальше — квотные ворота GQ (§5.1).
  - **Одна или две сессии k5:** H5 ≤ 11 ч → одна (с остановкой на границе сохранения как страховкой, §3.6); H5 > 11 ч → плановые две.
  - **Совместный прогон** (вопрос F8): если в Ф3 замедление F ≤ 15% и S ≤ 30% — вариант «k5 на GPU 0 + шард k6 на GPU 1 в одной сессии».
  - (г) не прошёл (сдвиг fp16 против bf16 > 0.003) → G1 считается относительно: D' ≥ D@T4 − 0.010 по тем же метрикам, сдвиг записать.
  - (а) или (б) провалены → стоп и разбор (рецепт или данные расходятся).
- **Решение по устройству и упаковке шардов k6** (вход в §3.7). r_N — суммарная пропускная способность (q/ч) при N процессах (Ф2: N = 1, 2, 3). Часов на кернел при N шардах: H_N = 2 617·N / r_N + 0.3 (раскладка; 2 617 — средний шард, 15 701 / 6). GPU-итог = ⌈6/N⌉ · H_N (часов сессии).
  - **По умолчанию — GPU** (рецепт ahmed: fp16 «Kaggle T4 precision», `simulate_v1ctx.py:7, :29–31`), с N, дающим минимальный итог при H_N ≤ 10.
  - **CPU** — только если GPU-итог × F4-множитель > 12 T4-ч **или** квоты до 07.11 не хватает. Тогда все 6 шардов на CPU (смешивать устройства нельзя), отступление 7 записать (вопрос F2).
  - Пример. При 2.5 с/запрос на одном процессе H_1 ≈ 2.1 ч и 6 кернелов ≈ 12.6 ч сессии. При r_2 ≈ 1.6·r_1 H_2 ≈ 2.9 ч и 3 кернела ≈ 8.7 ч сессии.
- **k4c `casmi-c12r-probe-sim-cpu`** (CPU, P-CPU, `C12R_DEVICE=cpu`): только S1 и S2 с выборками по 15 sid; ≈ 1–2 ч CPU. Входы — как у k3 без k1.

### 3.6 k5 `casmi-c12r-fed` — fe_D' 20k, EMA шага 20 000, G1 (шаг 3a)

- **Устройство:** GPU (2×T4; GPU 0 — обучение; GPU 1 — простаивает или шард k6 по решению F8).
- **Входы:** K0, k1, k2.
- **Команды** (`cwd=R`):
  1. До обучения: sha256 `data/external/dreams/ssl_model.ckpt` = `4b73da58…6fef` (вшит, §1.2 п.4).
  2. Обучение — команда README.md:91–92 без `--attn_bf16` и с `--save_every 2000` (только частота чекпойнтов). Без `--grad_ckpt` и с `--mem_cap_gb 14` — только если так решил k3:
     ```
     python work/analysis/dreams_ft/review_fixes/train_dreams_fp.py --name pilot_d1 --steps 20000 --bs 128 --n_peaks 60 \
            --grad_ckpt --save_every 2000 --final_eval --mem_cap_gb 9
     ```
     - По умолчанию (`:36–65`; сверено с `pilot_d1_summary.json` `args`): seed 11, lr 3e-5 / 3e-4, `llrd` 1.0, wd 0.01 / 0.05, warmup 1000, `lr_end` 0.05, K 63, `lam` 1.0, `mu` 0.1, `merge_p` 0.5, EMA 0.999, `neg_arm control`, `dropout` 0.1, `val_every` 2000, `kill_step` 10000, `kill_np_dev` 0.53, `log_every` 200.
     - Имя `pilot_d1` сохраняем, чтобы пути `ckpt/pilot_d1.pt` и `ckpt/pilot_d1_last.pt` совпали с ожиданиями `extract_step20k_ema.py:27–28`.
     - Правило остановки: на первой валидации на шаге ≥ 10 000, если np-dev < 0.53 (`:269–273`, ревизия `review_fixes`).
     - `_last.pt` пишется на шагах, кратных 2000 (`:274–276`), в той же итерации после VAL (`:257–266`), поэтому лучший чекпойнт и `_last.pt` всегда согласованы.
     - `--max_minutes` **не** используем: тренер прервётся на произвольном шаге (`:277–279`), потеряет до 1 999 шагов после последнего сохранения и сделает `VAL final` на точке обрыва (`:283–288`), который может переписать `ckpt/pilot_d1.pt` весами с брошенной ветки.
  3. **Сторож драйвера.** Драйвер читает stdout тренера. Строка `step N+200` при N % 2000 == 0 значит, что `_last.pt` шага N уже записан. На каждой такой границе драйвер оценивает конец: прошло + (20 000 − N) × 128 / r + 0.6 ч. Если это больше 11.4 ч от старта сессии, тренер останавливается здесь (SIGTERM, затем SIGKILL через 60 с), а `ckpt/` и лог копируются в `out/` для второй сессии. Жёсткий `timeout` 11.6 ч — последняя страховка: даже он теряет не больше 1 999 шагов, и `VAL final` при нём не случается.
  4. **Вторая сессия** `casmi-c12r-fed-r` (только если сторож остановил первую): `kernel_sources` — выход k5 (пины §1.2). Копирует в `R`: `ckpt/pilot_d1.pt` (лучший: `extract_step20k_ema.py:27` берёт из него `arch` / `nbits` / `fcfg` / `bcfg` / `args`, `:33–34`; `final_eval` идёт только при его наличии, `:296`), `ckpt/pilot_d1_last.pt`, лог первой сессии, а также `logs/pilot_d1_summary.json` и `runs.jsonl`, если они есть (после SIGTERM их нет). Команда та же плюс `--resume` (`:155–159`; с P-FP16-T (б) восстанавливается и масштаб GradScaler). Отступление 14: RNG данных и негативов пересеивается, возобновлённый отрезок повторяет поток батчей с батча 0.
  5. EMA шага 20k: `python work/analysis/dreams_ft/extract_step20k_ema.py --run_dir work/analysis/dreams_ft --name pilot_d1 --out work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt` (`:13–14`, **без** `--check`). Внутри — assert `last['step'] == 20000` (`:30`).
  6. Своя сверка метаданных с K0 `fe_D.pt` (`meta_cmp.py`, `torch.load(..., weights_only=True)`):
     - `arch`, `step`, `nbits`, `fcfg` и имена тензоров равны;
     - `bcfg` отличается **только** `attn_fp32` (True против False);
     - `args` — только `attn_bf16`, `save_every` (2000 против 4000) и, если меняли, `grad_ckpt`, `mem_cap_gb`, `resume`;
     - печатаются нормы разностей тензоров.
  7. G1: `g1_eval.py` (как в k3) на D', A+B+D', D, A+B+D, A, B, A+B.
- **Выход** в `/kaggle/working/out/`:
  - `fe_Dp.pt` (копия `s2/pilot_d1_step20k_ema.pt`, ≈ 486 МБ) и рядом `NOTICE` (§3.11);
  - `ckpt/pilot_d1.pt` (лучший EMA);
  - **`ckpt/pilot_d1_last.pt`** (≈ 2 ГБ: model, EMA, opt, scaler). Публикуем его, чтобы EMA можно было переизвлечь: у ahmed этого не было (README.md:288–289);
  - `evals/pilot_d1.parquet` (`final_eval` на лучшем);
  - `logs/pilot_d1_summary.json`, `runs.jsonl`, лог(и) сессий;
  - `g1.json`, `meta_cmp.json`, `manifest.json`, `gates.json`.
- **Время:** 20 000 × 128 = 2.56 млн спектров; при 80–150 спектрах/с — 4.7–8.9 ч, плюс 10 VAL и `final_eval` (≈ 10–15 мин), плюс раскладка и G1 (≈ 15 мин). У ahmed — 6 311 с при 405.6 спектрах/с (`pilot_d1.txt:118`; на RTX 5090 к концу без соседа до 644 спектров/с). Старт — только после ворот GQ (§5.1).
- **Ворота G1** (план §3, шаг 3a):
  - (а) правило 10k не сработало: np-dev ≥ 0.53 (у ahmed 0.5945, `pilot_d1.txt:60`);
  - (б) D' `np_merged` ≥ 0.627 (D 0.6369, `check_D20k.log:6`);
  - (в) D' `nplib_single` ≥ 0.670 (0.6798);
  - (г) A+B+D' `np_merged` ≥ 0.634 (0.6436, `check_D20k.log:9`).
  - Пороги относительные, если не прошёл контроль GP1(г).
- **Проверки и отчёт** (не пороги качества, но провал = разбор):
  - `last['step'] == 20000` (а не `steps_done`: при двух сессиях он считает только последнюю, `:282`);
  - summary последней сессии: `stop_reason == 'steps'`, ключ `final_eval` есть, в логе `[Evaluator] 15517 queries, 3247 windows`, `load_missing` и `load_unexpected` пусты;
  - `neg_stats[1] == 0`; сумма `neg_stats` ∈ 8 064 × [S, S + 4], где S — шагов этой сессии (у ahmed `[96187861, 0, 65124395]` = 8 064 × 20 004); число шагов первой сессии — по её логу;
  - пропуски — по строкам `non-finite grad` (`gn inf` в строке лога — не провал): < 0.1% шагов, ожидается ≤ 10 от роста масштаба;
  - парные разности D' − D на T4.
- **Отказ** (план, риск 2):
  - (а) провалено → один повтор (новый slug `casmi-c12r-fed-v2`) с lr головы и основы × 0.5 **или** `GradScaler(init_scale=2**12, growth_interval=4000)`. Выбор по логу: много пропусков → масштаб; потеря растёт → lr. Отступление записать.
  - Второй провал → c12-R только по ранкеру (R0 с D ahmed) — частичный допуск, записать.
  - (б)–(г) провалены при пройденном (а) → разбор: сравнить кривую VAL с `pilot_d1.txt` (по шагам 2000–20000); решение — за пользователем.

### 3.7 k6 `casmi-c12r-sim-s{K}` — симуляция sim1x, 6 шардов, D = fe_D ahmed (шаг 3b)

- **Устройство:** по решению k3 / k4c (по умолчанию GPU, сессия 2×T4).
- **Упаковка.** N ∈ {1, 2, 3} шардов на кернел, одновременными процессами; процесс i получает `CUDA_VISIBLE_DEVICES = i mod 2`. Slug: `casmi-c12r-sim-s0` … `-s5` (N = 1), `-s01`, `-s23`, `-s45` (N = 2), `-s012`, `-s345` (N = 3).
- **Входы:** K0, k2, RDK.
- **Команда на шард s** (дословно `launch_sim1x.sh:4–9` с нашими путями вывода; P-E1DET; `PYTHONHASHSEED=0`):
  ```
  CUDA_VISIBLE_DEVICES=<s mod 2> NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0 \
  python work/analysis/fe_v4/simulate_v1ctx.py --out /kaggle/working/out/sim1x/rows --ctx /kaggle/working/out/sim1x/ctx \
         --shard s --nshard 6
  ```
  - Сид 21, фолды `np,nplib,syn,plusk`, режимы `c1,c2,c3`, банк `work/fpnet_a.pt` — по умолчанию (`:125–131`; README.md:141–147).
  - Виды A / B / D — `MODELS_FE` (`:36`), D = ссылка на K0 `fe_D.pt`.
  - Драйвер запускает N процессов с паузой 15 с (`launch_sim1x.sh:11`), каждый под `timeout` (бюджет стены 11 ч минус раскладка). Отображение процессов на GPU — в `manifest.json`.
- **Выход** (`/kaggle/working/out/sim1x/`):
  - `rows_s_pNNN.npz` и `rows_s_pNNN_meta.parquet` — части, каждые 40 структур (`:161–170`, `--part_every` по умолчанию 40);
  - `ctx/ctx_s{s}_cNNN.pkl` — по одному на часть (`:166–168`);
  - `rows_s_done_sids.txt`;
  - в конце — `rows_s.npz` и `rows_s_meta.parquet` (`:207–219`);
  - `shard_report.json`: число запросов, `has_truth`, строк; первые строки лога; число частей и ctx-файлов.
  - Объём — ≈ 1.5–2 ГБ на шард, в основном ctx: виды A / B / D — 3 × (n_s + n_m) × 10 226 × 4 Б ≈ 0.7 МБ на запрос.
- **Время.** Пример: 2 617 запросов × 2–4 с ≈ 1.5–3 ч на шард при одном процессе. Точно — по k3. Лимит 12 ч не превышается при H_N ≤ 10.
- **Продолжение при обрыве.** Симуляция возобновляемая (`:151–156`), но ctx пишется только вместе с частью (`:166–168`) и для sid из `done` не пересоздаётся (`:174–175`), а финальное слияние собирает только строки (`:209–218`). Поэтому кернел `casmi-c12r-sim-s{K}-r` подключает выход прерванного (пины §1.2) и копирует в `out/sim1x/` **все записанные целиком части**: `rows_s_pNNN.npz`, `rows_s_pNNN_meta.parquet` и `ctx/ctx_s{s}_cNNN.pkl`, если есть все три и sid части уже в `rows_s_done_sids.txt` (`commit()`, `:161–170`, дописывает его последним; часть, оборванная таймаутом посреди записи, отбрасывается и считается заново), плюс `rows_s_done_sids.txt` до последней полной строки. Драйвер проверяет, что число ctx-pkl равно числу частей по каждому шарду — до возобновления и в конце. Без ctx завершённые части остались бы без контекстов: build_feats их пропустит, а evalfe и train_v4_ranker выбросят эти группы через пересечение покрытия (`evalfe.py:103–107`, `train_v4_ranker.py:27–31`). Выборки не зависят от того, где оборвалось (`default_rng([seed, sid])`, `:78`).
- **Ворота G2** — по каждому шарду и по сумме в k8:
  - (а) строки инициализации как GP2(а), с полными размерами шардов: `[sim1x] shard s: 892 structures, 0 done, seed 21` для s = 0–3 и 891 для s = 4–5 (`log_*.txt:4`; у `-r` — своё число `done`);
  - (б) запросов **ровно 15 701** в сумме. Шарды 3 и 4 — 2 607 и 2 595 (`log_3.txt:94`, `log_4.txt:94`); у остальных шардов ahmed были перезапуски, точных чисел нет. При другом банке ahmed повторил все 15 701 выборку с теми же `n_cand` и `has_truth` (`fe_v4/after_sim1x_d2.log:1`). Допуск плана ±0.5%;
  - (в) `has_truth` 11 086 ± 0.5%;
  - (г) строк в группах с истинной 1 204 705 ± 0.5% (README.md:174–175; `ranker_v4b.json` `n_groups` / `n_rows`);
  - (д) число ctx-pkl = числу частей по каждому шарду;
  - (б) не точно, но в пределах ±0.5% → прошло, расхождение разобрать. Кандидаты: E1-DET, `len(C.pid) == 0` (`:184`), `ok` аддуктов (`:91`).

### 3.8 k7 `casmi-c12r-dview` — вид D' (устройство — как у k6; 28.10: CPU, ≈ 3–6 ч)

- **Устройство.** Как у симуляции: сборщик берёт его из пинов k6 (`device` в `scripts/c12r_pins.json`, пишет `release k6`; 28.10 у всех трёх шардов — `cpu`). На CPU — P-CPU, логиты fp32 (отступление 7), `machine_shape` нет; на GPU был бы 2×T4 с fp16. Иначе GV не сойдётся по точности. Смешанные устройства шардов — ошибка сборки.
- **Входы:** K0 (`fe_D` — для GV, код, пул), k2, k5 (`fe_Dp.pt`; slug — единственный принятый `casmi-c12r-fed*`, иначе `--k5-slug`), все k6 (rows / meta / ctx), RDK.
- **Сборка sim1x** (как в k8a): `R/work/analysis/v1fe/sim1x/` — ссылки на `rows_s.npz`, `rows_s_meta.parquet` и `ctx/ctx_s*_c*.pkl` **по списку файлов пина** k6 (файл, которого нет в пине, не берётся; набор ctx пина = смонтированному); число ctx = сумме `shard_report.json` (138), сумма G2.
- **Наш `dview.py`** повторяет путь `V1FE.context` → `model_views` (`v1engine.py:87–117`) тем же кодом ahmed:
  1. `FE_SIM=<R>/work/analysis/v1fe/sim1x/rows` выставляется **до** импортов (`ctxlib.py:273` читает его при импорте). Первым импортируется `simulate_v1ctx` (как модуль, без `main()`): он переходит в `R`, ставит v1 `casmi` первым в `sys.path` (`:18–21`), патчит autocast (`:29–31`) и импортирует `v1engine` / `ctxlib` с v1-пакетом. Если первым импортировать `ctxlib`, он поставит `casmi` engine_v6 (`ctxlib.py:38–39`), и `from casmi import fpnet6` в `v1engine.v6_items` упадёт: `fpnet6` есть только в v1.
  2. `L = Library('work')`, `P = Pool('work')` (v1), `ctx = simulate_v1ctx.Ctx(L, P)`. Ресурсы — **не** конструктором `ctxlib.Resources()` (он зовёт `Library(wd, verbose, mmap=True, lean=True)` в сигнатуре v6, `ctxlib.py:108–116`, а v1 `Library(workdir, verbose)` даёт `TypeError`, `v1fe_code_casmi/library.py:30`), а как в симуляции (`resources_from_engine`, `v1engine.py:79`, `ctxlib.py:435–439`): `res = ctxlib.Resources.__new__(ctxlib.Resources)`; `res.cfg = EngineCfg()` (`max_query_spectra = 16`, `engine.py:38`); `res.cache = {}`. `res.prepare` использует только `cfg` и v1 `clean_peaks`.
  3. Assert `len(ctxlib.load_meta_all()) == 15701` до расчёта (`--expect_meta`).
  4. `bank = fpnet6.ModelBank([модель], device=<cpu | cuda>)` (как `V1FE.__init__`, `:78`); потоки torch = `OMP_NUM_THREADS` (2), как `simulate_v1ctx.py:134`. Для каждой записи ctx: `qidx` из meta по `(shard, gid)` → `ctx.spectra(qidx)` → `res.prepare` → `v1engine.v6_items(prep)` (`:47–70`) → `bank.logits_el_each(items_s)` и `(items_m)` **с умолчанием `bs=64`**, как `V1FE.model_views` (`:91`).
  5. В записи заменяются `z_s[2]`, `el_s[2]`, `z_m[2]`, `el_m[2]`; ctx пишется в tmp **с тем же именем файла** (`ctx_s{s}_cNNN.pkl`: build_feats называет признаки по имени ctx-файла, `build_feats.py:33, :55`), `mtime` −120 с (`build_feats.py:69`).
  6. Два процесса `dview.py` (`--part i --nparts 2`, по 2 потока: 4 vCPU), файлы делятся по отсортированному списку.
- **Шаги k7:**
  1. **GV (численная проверка):** `dview.py --mode check` с **D** (K0 `fe_D.pt`) на первых 2 ctx-файлах каждого шарда (12 файлов, ≈ 1 800 запросов — v1: 1 793, 2 процесса) — |dz| ≤ 2 ulp fp16 при max(|z|, 1) (аналог `--check_slot 2`, `ctx_addmodel.py:49–50`, где max|dz| только печатается), ожидание 0 (в k3 на GPU — ровно 0); `n_dz_nonzero` — число элементов, не совпавших побитно. **Поправка 29.10 (§9.5):** до неё допуск брался при |z| (2 ulp fp16 у самого значения) и у нуля падал до 1.2e-7, ниже шума fp32 на другом CPU — k7 v1 упал на 528 элементах (все при |z| < 2⁻⁵ ≈ 0.031, только в шардах k6 с другого типа CPU; шарды 0–3 — побитно); старое правило считается и пишется в отчёт (`n_over_2ulp`, `max_abs_z_over_2ulp`, `worst`), ворота — `n_over_tol = 0`; в отчёте ещё `per_file` / `files_not_identical`, `n_elements`, `n_nonfinite`. Пересчитанные файлы пишутся в tmp (`--out_ctx`).
  2. **GV2 (запись, ревью 28.10):** `dview.py --mode passthrough` (без модели, кода ahmed не импортирует) переписывает те же 12 файлов тем же писателем с **хранимым** слотом 2; `build_feats.py --fams model_views --procs 2` (с 29.10, `build_procs`) на 12 исходных (ссылки) и 12 переписанных — признаки равны: те же `ug` / `n` / имена, max|ΔF| ≤ 1e-6. Проверяет писатель ctx и сборку признаков независимо от численного дрейфа логитов.
  3. **GV2_D:** `model_views` 12 файлов, пересчитанных с D, против исходных. Ворота (≤ 1e-6) — только если GV совпал побитно (`n_dz_nonzero = 0`); иначе — отчёт: max|ΔF| ранговых (`fz*_rank`, `rank_spread`, `rank_worst`, `fzABD_rank`, `sp_rank_*`, `pol_*_rank`, `blk_*_rank`, `sp_top3_frac`) и прочих признаков, строки со сменой ранга, список изменённых признаков. Причина: логиты на CPU другого типа (AVX2 / AVX-512 ядра oneDNN / MKL) отличаются в последних битах, а ранговый признак на почти-ничьей прыгает на 1/(n−1) (`model_views.py:20–32`); шарды k6 могли идти на разных хостах (s45 ×1.7 быстрее), модель CPU k6 не записана. Структура (`ug` / `n` / имена / форма) обязана совпасть всегда. Модель CPU и флаги AVX теперь в `manifest.json` (`versions.cpu_model`, `cpu_flags`) у всех кернелов.
  4. GV, GV2 или GV2_D не прошли → стоп (FAIL), D' не считается.
  5. **D':** `dview.py --mode recompute --skip_existing` с k5 `fe_Dp.pt` по всем 138 файлам (2 процесса) → **`/kaggle/working/out/ctx_Dp/`** (файл пишется как `.part` и переименовывается: каждый файл в каталоге полный).
  6. `FE_SIM=<R>/…/sim1x/rows FE_CTX=/kaggle/working/out/ctx_Dp FE_FEATS=/kaggle/working/out/feats_Dp python work/analysis/fe_v4/build_feats.py --fams model_views --procs 2` (с 29.10, `build_procs`); строка `138 ctx files`, по npz на файл.
  7. PASS → `out/ctx_Dp` удаляется (7.6 ГБ; k8b нужен только `feats_Dp`), tmp тоже.
- **Обрыв (ревью 28.10).** Шаг 5 или 6 не прошёл (бюджет `C12R_BUDGET_S`, ошибка) → статус **PARTIAL**, готовые файлы D' остаются в `out/ctx_Dp` (обрезанный `.part` удаляется). Пин — `release k7 --partial`; затем `build k7 --resume-from casmi-c12r-dview` → `casmi-c12r-dview-r` (вход K7PREV, принимает PARTIAL, потребляет `out/ctx_Dp/*`): upstream `run_id` = прежним, иначе `RESUME FAIL`; копирует готовые файлы в свой `out/ctx_Dp` (mtime −120 с), GV / GV2 / GV2_D повторяются на новом хосте, D' считается только для остальных (`--skip_existing`). k8b берёт принятый (PASS) `casmi-c12r-dview(-r)*` (`accepted_source`, при нескольких — `--k7-slug`).
- **Выход:** `feats_Dp/model_views/*.npz` (≈ 150 МБ, 138 файлов), `gv.json` (GV, GV2, GV2_D), `gv_p*.json`, `gv_pass_p0.json`, `dview_Dp_p*.json`, `dview_report.json`; при PARTIAL — ещё `ctx_Dp/*.pkl` (до 138 файлов, ≤ 7.6 ГБ). Всего ≤ ≈ 330 файлов.
- **Время (оценка, CPU):** вид D (DreamsFP) — основная цена: по k6 / k3 модели на CPU добавляют ≈ 2.4–2.8 с/запрос на 4 прохода (банк A и виды A, B, D), DreamsFP — больше всех; ≈ 1–2 с/запрос на процесс → D' 15 701 / 2 × (1–2) с ≈ 2.2–4.4 ч (медленный хост Kaggle, как s01 / s23 против s45 ×1.7, — до ≈ 7 ч); GV ≈ 0.2–0.4 ч, GV2 / GV2_D (passthrough и три сборки `model_views` по 12 файлов) ≈ 5–10 мин; build_feats model_views ≈ 10–20 мин; при PASS удаление `out/ctx_Dp` — секунды, при PARTIAL хеширование до 7.6 ГБ в `finish` ≈ 1 мин (в запасе 18 мин бюджета); раскладка и пины (≈ 12 ГБ: ctx 7.6 ГБ) ≈ 5 мин. Итого ≈ 3–6 ч, худший случай ≈ 8.5 ч < `C12R_BUDGET_S` 11.7 ч. RAM: 2 процесса × ≈ 7 ГБ (v1 Library + Pool, как процесс k4c S1 7.2 ГБ) ≈ 14–15 ГБ из 32.9.

### 3.9 k8 — признаки, ранкеры, G3 / G4 (CPU): k8a `casmi-c12r-rank-a` и k8b `casmi-c12r-rank-b`

**Разделение (28.10).** Всё, что не требует D', идёт в k8a и может стартовать сразу (входы приняты: k0, k2, k2r, k6); k8b — после k7 (а k7 — после k5). Между ними пины §1.2: k8b монтирует выход k8a (`feats_A`, `feats_O`, `eval/`, `ranker_R0`).

**Общее k8a / k8b.**
- **RDK** (семейства считают RDKit: `analog_struct._rd()`, `derivation._rdk()` / `derive6`, `fragnet` при `ok == 2`; рантайм c21 проверяет ту же версию в ячейке 8). Колесо ставится и assert `2026.03.3` проверяется до build_feats, evalfe и ранкеров. k8b RDKit не исполняет, RDK у него — для единообразия окружения.
- **Сборка sim1x.** `R/work/analysis/v1fe/sim1x/` — ссылки на `rows_s.npz` и `rows_s_meta.parquet` всех шардов (только объединённые файлы: `_shards` берёт `_(\d+)\.npz$`, `ctxlib.py:278–283`) и `ctx/` — ссылки на все `ctx_s*_c*.pkl` **из списка файлов пина** k6 (k8b — без ctx). Источники k6 сборщик берёт из пинов: slug `casmi-c12r-sim-s<цифры>(-r)*` со статусом PASS, шарды 0–5 ровно по разу, при двух кернелах с одними шардами — поздний `-r`.
- **Env** каждого подпроцесса build_feats / evalfe / train_v4_ranker / g4: `FE_SIM=<R>/work/analysis/v1fe/sim1x/rows`, `FE_CTX=<R>/work/analysis/v1fe/sim1x/ctx`, `FE_FEATS=<набор>`, `FE_EVAL=/kaggle/working/out/eval` (иначе evalfe пишет в `R/work/analysis/fe_v4/eval`, `evalfe.py:23`; у ahmed задан, `eval_sim1x.sh:5`); build_feats — ещё `NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2` (`build_sim1x_loop.sh:4`).
- **Наборы признаков** — каталоги в `/tmp/c12r/feats_{A,O}` (k8a) и виды из ссылок в `/tmp/c12r/fv_*` (по семейству на ссылку): только `model_views` читает `z_s` / `z_m` (`model_views.py:16–67`), только `derivation` / `frag2` / `analog_struct` / `fragnet` читают `res`. **В выход — по одной пачке на семейство** (ревью 28.10): `out/feats_{A,O}/<семейство>.c12rpack` — zip без сжатия из npz набора (`featlib.pack_feats`; только npz, записанные до конца; метки времени членов фиксированы). Иначе 138 ctx × 8 семейств = 1 104 файла + логи и таблицы ≈ 1 150 файлов, а Kaggle исторически хранит ≤ 500 выходных файлов версии ноутбука (больше 412 у нас не проверялось — k0); расширение не архивное, поэтому смонтированный выход Kaggle не распаковывает. k8b (и k8a-r) распаковывают пачки в `/tmp/c12r` (`featlib.unpack_feats`: имена членов только `ctx_s<k>_c<NNN>.npz`, без сжатия, без повторов, CRC проверяется при чтении; иначе `PACK FAIL`).
- **Отладка локально:** `C12R_DRY_RUN=1` останавливает k7 / k8a / k8b после пинов, раскладки, сборки sim1x и G2 — до первого запуска кода ahmed (тест `tests/test_prepare_c12r.py`).

**k8a** (входы: K0 — код, пул, `res` V4B, `ranker_v4b.pkl`; k2; k2r; три k6; RDK):
1. Сборка sim1x; assert: число ctx = сумме `shard_report.json` k6 (138) и = пину; **сумма G2** (наш pandas по метам): 15 701 / 11 086 / 1 204 705 ± 0.5% (k6: 15 701 / 11 086 / 1 204 687); `ctxlib.load_meta_all()` ahmed (подпроцесс) = 15 701; `mtime` целей ссылок старше 70 с (`wait_old`, иначе build_feats молча пропустит файлы).
2. **GR(г)** на своих ресурсах: `R/work/analysis/fe_v4/res` → `/tmp/c12r/res_O` (`frag2`, `analog_struct`, `fragnet` — ссылки на k2r; `derivation` — настоящий каталог с копией таблиц k2r: туда `res_derivation.py` пишет фикстуру), `class3_v2/prior_tables.pkl` → таблицы k2r (`res_derivation.py:19`, md5 = копии в `res`, `:66`). `FE_SIM=… FE_CTX=… python work/analysis/fe_v4/res_derivation.py` — паритет порта на контекстах sim1x (`ctx_files()[:12]`), `mismatches 0`, `parity_fixture.pkl` (200 случаев); затем `derivation.self_test() == 0`. Фикстура → `out/res_O/derivation/parity_fixture.pkl` (для k9).
3. **feats_A** (`res` → K0 V4B): `build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet --procs 3` (`build_sim1x_loop.sh:5–6, :11`) → `/tmp/c12r/feats_A`, сразу после сборки — пачки `out/feats_A/<семейство>.c12rpack`; `138 ctx files`, по npz на файл и семейство, в каждой пачке 138 членов.
4. **feats_O** (`res` → свои): заново `derivation` и `fragnet`; `frag2` / `analog_struct` — только если их файлы k2r отличаются от V4B (sha256; `.txt` — после CRLF → LF: семейства читают их текстом; по GR(а) 28.10 равны) → `/tmp/c12r/feats_O`, пачки `out/feats_O/*.c12rpack`; прочее — из `feats_A`; что откуда — `out/feats_O_links.json`; вид `/tmp/c12r/fv_O`; сверка: одни и те же npz и векторы `ug` у всех семейств.
5. **R0** (README §2.3 шаг 4, `--threads 4`, абсолютный `--out`): `train_v4_ranker.py --no_lock --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat v4b_only.txt)" --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 4 --out /kaggle/working/out/ranker_R0.pkl` на `feats_A`; строка `groups 11086 of 15701 (coverage …), rows …, features 160` — groups = has_truth, rows = строкам групп с истиной из G2, features = 160.
6. **G4** (наш `g4.py`, подпроцесс): `ranker_v4b.pkl` (K0) и R0 на одних строках `feats_A` — строки как `train_v4_ranker.py:24–48`, `RankerBag.load` (ahmed: pickle строк бустеров, только в кернеле), MRR — `evalfe.rr_groups` (`:45–54`), согласие топ-1 (первая строка с максимумом) и разбивка по фолдам / режимам. |ΔMRR| ≤ 0.003, согласие ≥ 95%.
7. **G3** (`evalfe.py`, P-EVALFE, `--bag 3 --threads 4`): `v1_all4_b3` (`--fams derivation,frag2,analog_struct,model_views --only $V4`) и `v1_all5_b3` (`… ,fragnet --only $V4,<все fragnet:… из первого npz feats_A/fragnet>`, `eval_sim1x.sh:9–12`) — fold `all` / regime `ALL` против `v1fe_sim1x/eval` ahmed: base 0.9051, new 0.9157 / 0.9171, ± 0.003 (эталоны сборщика сверяются с файлами снимка K0 в кернеле); `v4b_A` (`feats_A`) и `v4b_O` (`fv_O`) с `--only "$V4B"` (`after_sim1x_d2.sh:15`); парно по группам (`_rr.parquet`, `rr_new`): `v4b_O − v4b_A` ≥ −0.003. `v4b_A` — тот же набор из 66 признаков, что `v1_all5_b3`: их разность показывает шум evalfe между прогонами (только отчёт). Базовый OOF считается один раз (кэш `eval/base_<md5>.npy`, `evalfe.py:128–133`), остальные прогоны его берут.
- **Выход k8a:** `feats_A/*.c12rpack` (6 файлов, ≈ 1 ГБ), `feats_O/*.c12rpack` (2–4 файла, ≈ 0.4 ГБ), `feats_O_links.json`, `eval/` (таблицы `<tag>.json`, `<tag>_rr.parquet`, кэш базы), `ranker_R0.pkl` / `.json`, `res_O/derivation/parity_fixture.pkl`, `g2.json`, `gr_d.json`, `g3.json`, `g4.json`, `k8a_report.json`, логи.
- **Время k8a (оценка):**
  - пины и раскладка (≈ 12.6 ГБ хешей: ctx 7.6, k2 1.7, K0 2.3, k2r 0.6) и RDKit ≈ 3–6 мин; G2, `load_meta_all`, GR(г) (`res_derivation` у ahmed — 8 с сбор + порт) ≈ 3–5 мин;
  - `feats_A`: B1 k3 — 917–1 136 мс/запрос на процесс при 3 процессах → 15 701 / 3 × (0.92–1.14) с ≈ 1.35–1.65 ч; на медленном хосте Kaggle (×1.7, как s01 / s23 против s45) — до ≈ 2.8 ч;
  - `feats_O`: derivation + fragnet ≈ 0.77 цены семейств (у ahmed ≈ 100 + 223 из ≈ 420 мс/запрос: `feats_derivation_build.log`, `build_fragnet.log`, `build_frag2_final.log`, `build_analog_struct.log`) → ≈ 1.0–1.3 ч (до ≈ 2.2 ч);
  - R0: у ahmed 193 с на 12 потоках (`after_sim1x_d2.log`) → ≈ 10–25 мин на 4 vCPU; G4 ≈ 5 мин;
  - evalfe × 4: у ahmed база 349 с + вариант 491 с на 6 потоках (`eval_sim1x.log`) → `v1_all4_b3` ≈ 30–50 мин, остальные три (база из кэша) по ≈ 15–30 мин → ≈ 1.2–2.5 ч;
  - **итого ≈ 4–5.5 ч, худший случай ≈ 8 ч < 11.7 ч** (`C12R_BUDGET_S`; порядок шагов — сначала сборки признаков, потом ранкер и оценки).
- **RAM k8a:** CPU-сессия Kaggle 4 vCPU / 32.9 ГБ (`manifest.json` k6). Пик — build_feats `--procs 3` (максимум самого `build_feats.py:72`): каждый процесс держит `BaseRows` всех 1.75 млн строк (X 94 × float32 ≈ 0.66 ГБ), мету, mmap библиотеки / пула и ресурсы семейств (таблицы приоров, fragnet `rec_*`) — ≈ 1.5–2.5 ГБ → ≈ 5–8 ГБ; evalfe / train_v4_ranker / g4 — по одному, ≈ 3–5 ГБ (X 1.2 млн × 160 float32 ≈ 0.77 ГБ, все признаки семейств ≈ 1 ГБ, датасет LightGBM). Запас ×4; `--procs` уменьшать незачем. **Оценка опровергнута k8a v1 (28.10, §9.4):** при `--procs 3` пик 32.2 / 32.4 из 32.9 ГБ (`MemTotal − MemAvailable`), один воркер пула в каждой сборке убит, `Pool.map` (`build_feats.py:94–95`) ждал до таймаута шага. С k8a-r: `--procs 2` (`build_procs`, `BUILD_PROCS`; с 29.10 и у k7), сторож прогресса в `featlib.build_feats` (нет строки `[pK] ctx_…` 2 400 с или смерть от сигнала → kill, удаление обрезанных npz, перезапуск с `--procs 1`).

**k8b** (входы: K0 — код, `pool_meta`, `ranker_v4b.pkl`; k8a; k7; три k6 — только rows / meta; RDK):
1. Сборка sim1x без ctx, G2.
2. **feats_OD:** `model_views` — k7 `out/feats_Dp/model_views`; остальное — из `feats_O` k8a (пачки k8a распаковываются в `/tmp/c12r/k8a/feats_{A,O}`; пересобранные семейства — из `feats_O`, прочие — из `feats_A` по `feats_O_links.json`); вид `/tmp/c12r/fv_OD`. Проверки: у всех семейств одни npz (138) и одни `ug` по файлам; имена признаков `model_views` = именам `feats_A`.
3. **v4b_OD:** evalfe `--bag 3 --threads 4 --only "$V4B"` на `fv_OD` (кэш базы — копия из k8a: те же группы); **`v4b_OD − v4b_O`** (парно, `_rr.parquet` k8a) ≥ −0.003.
4. **R1:** `train_v4_ranker` как R0, но на `fv_OD` → `out/ranker_R1.pkl` (+ `.json`); groups / rows / features — как у R0.
5. **g4b:** `ranker_v4b` (`feats_A`), R0 (`feats_A`), R1 (`fv_OD`) на одних группах: MRR и согласие топ-1; 1 − согласие R1 с v4b — офлайн-f для карточки c21 (§3.10 шаг 6). Только отчёт.
- **Выход k8b:** `ranker_R1.pkl` / `.json`, `eval/v4b_OD*`, `g3_od.json`, `g4b.json`, `k8b_report.json`. **Время** ≈ 0.6–1.2 ч (пины ≈ 2 ГБ, v4b_OD ≈ 15–30 мин, R1 ≈ 10–25 мин, g4b ≈ 5–10 мин).

- **Ворота G3:**
  - `v1_all4_b3` / `v1_all5_b3` «all / ALL»: base 0.9051 ± 0.003, new 0.9157 / 0.9171 ± 0.003 (`v1fe_sim1x/eval/v1_all{4,5}_b3.json`) — k8a;
  - свои ресурсы: `v4b_O − v4b_A` (new, парно по группам из `_rr.parquet`) ≥ −0.003 — k8a;
  - D': `v4b_OD − v4b_O` ≥ −0.003 — k8b.
- **Ворота G4:** |MRR(R0) − MRR(v4b)| ≤ 0.003, согласие топ-1 ≥ 95% — k8a. Оговорка: обе модели видели эти запросы (in-sample). Чистая версия — мини-симуляция с сидом 22 на ≈ 300 структурах (опционально).
- **Отказ.**
  - G3 base вне допуска → дрейф среды: LightGBM, E1-DET или данные; разбор по фолдам.
  - base в норме, а new нет → семейства или `res`.
  - `v4b_O − v4b_A` < −0.003 → разбор ресурсов (GR(б)); решение F3 — за пользователем.
  - G4 → сравнить по режимам c1 / c2 / c3 (`g4.json`: `fold`, `regime`).
  - k8a FAIL → k8b не стартует (принимается только PASS); после разбора — повтор под новым slug (§1.2 п.5) или решение пользователя. Если наборы признаков уже собраны (пачки в выходе пишутся сразу после сборки, и при FAIL / ERROR / обрыве по бюджету), повтор — `build k8a --resume-from casmi-c12r-rank-a` → `casmi-c12r-rank-a-r` (вход K8APREV, принимает FAIL / ERROR / PARTIAL, пин — `release k8a --resume-input`; upstream `run_id` = прежним, иначе `RESUME FAIL`): пачки распаковываются в `/tmp/c12r/feats_{A,O}` до сборок, `build_feats` пропускает готовые npz (`build_feats.py:34`) и считает только недостающие; экономия ≈ 2.5–5 ч. k8b и k9 берут принятый (PASS) `casmi-c12r-rank-a(-r)*` (`accepted_source`, при нескольких — `--k8a-slug`).

### 3.10 k9 `casmi-c12r-v4b` — бандл (CPU), шаги 5–6

**k9.** Бандл собирается **выходом CPU-кернела**, а не локальным `kaggle datasets create`: ≈ 1.1 ГБ при 1.7 ГБ свободного места, а тяжёлое по правилам локально не качаем.
- **Входы** (`kernel_sources`, пины §1.2): k5 (`fe_Dp.pt`; slug — как у k7), k8b (`ranker_R1.pkl` + `.json`), k2r (`res/**`), k8a (`res_O/derivation/parity_fixture.pkl`), k1 (`zenodo_record.json`), K0 (`snap/v4b/MANIFEST.json` — шаблон: `families`, `engine`).
- **Выход — подкаталог `out/v4b_own/`** (MANIFEST бандла не лежит рядом с `manifest.json` драйвера): `fe_Dp.pt`, `ranker_R1.pkl` (+ `.json`), `res/**` (k2r + фикстура k8a), `LICENSE`, `NOTICE`, `MANIFEST.json` в формате V4B (`build_v4v1.py:244–248`): `families` (из MANIFEST V4B; = `fams` R1), `family_features` (признаки R1 с `__`), `fe_models` = `[A: fe_A.pt, src v4b, sha = пин scripts/ahmed_sha.json; B: так же; D': fe_Dp.pt, src bundle, sha]`, `ranker` (файл, sha, `n_features`, `rounds`, `seeds`, `n_boosters` — из `ranker_R1.json`, без распаковки pickle), `res`, `files` (`{путь: sha256}` всех файлов бандла, кроме самого MANIFEST), `sources` (`run_id` всех входов), `run_id` k9. Плюс `k9_report.json`.
- `fe_A`, `fe_B` и код в бандл **не копируются**: c21 монтирует их из V4B под существующими пинами `scripts/ahmed_sha.json`.
- **Время** ≈ 10 мин (копии ≈ 1.1 ГБ с хешами).

**Шаг 5 — флаг сборщика `--v4b-own`** в `scripts/prepare_kaggle_e006.py` (требует `--pin-ahmed-sha`; только с Engine 1 ahmed — без `--no-e1` / `--e1-own` / `--clean`; не с `--pseudo` / `--bench`):
- `kernel_sources` = база + `kratosyan/casmi-c12r-v4b` (последним); `dataset_sources` не меняются (V4B остаётся ради `fe_A`, `fe_B`, кода).
- **Ячейка настройки (8)** — три правки:
  1. **сторож V4B-OWN** — сразу после `def sha256`, **до** AHMED-SHA и до первого чтения входов: `sys.addaudithook` на событие `open`; файл с именем `fe_D.pt` или `ranker_v4b.pkl` (по `realpath`, то есть и через ссылку с другим именем) — `PermissionError` и запись в `V4B_OWN_VIOLATIONS`; печать `V4B-OWN GUARD armed`. Хук видит открытия из Python процесса ядра (`open`, `io.open`, `os.open`, numpy / torch / pickle); подпроцессы и C-библиотеки он не видит — поэтому сборщик проверяет текст всех ячеек (ниже);
  2. **пины AHMED-SHA без двух файлов**: из литерала `AHMED_SHA_PINS` удалены `fe_D.pt` и `ranker_v4b.pkl` V4B (иначе `_ahmed_sha_check` открыл бы их для хеша); `AHMED_SHA_UNREAD = {V4B: (fe_D.pt, ranker_v4b.pkl)}`, строка «not pinned» их не считает лишними. `check_pin_ahmed_sha` принимает это подмножество только вместе со сторожем в той же ячейке;
  3. **MANIFEST бандла вместо MANIFEST V4B** (строки `MAN = json.load(…)` … `assert not bad` ячейки 8; в MANIFEST V4B есть `fe_D.pt` и `ranker_v4b.pkl`, и цикл сверки их хеширует): `V4B_OWN_PINS` — sha256 `out/v4b_own/{MANIFEST.json, fe_Dp.pt, ranker_R1.pkl}` из `scripts/c12r_pins.json` (release k9; без пина сборка — DRAFT, ноутбук стоит на первом assert); `find('casmi-c12r-v4b/**/v4b_own/MANIFEST.json')`, sha = пину; все файлы бандла = его MANIFEST; assert `fe_models` = `[(A, v4b, fe_A.pt), (B, v4b, fe_B.pt), (D', bundle, fe_Dp.pt)]`, sha A / B = пинам AHMED-SHA, D' и R1 = пинам k9; `V4B_OWN_FE`, `V4B_OWN_RANKER`; **дерево кода `/tmp/v4b_own_code`**: ссылки на все файлы кода V4B, кроме `fe_v4/res/**`, и `fe_v4/res` → `res` бандла, `V4CODE` = этому дереву (семейства берут `res` от своего `__file__`: `fams/derivation.py:106–107`, `fragnet.py:100`, `frag2.py:92`, `analog_struct.py:111`; `self_test` — фикстура k8a). Ячейка 20 (`sys.path` от `V4CODE`) не меняется; E1-DET читает `engine.py` через ссылку — те же байты, тот же пин.
- **Ячейка Engine 1 (21):** `V1FE(E, V4B_OWN_FE, MAN['families'], …)` вместо `os.path.join(V4MOD, m['file']) for m in MAN['fe_models']`; R1 — `V4B_OWN_RANKER` после повторной сверки sha с пином; после `engine ready` — `assert not V4B_OWN_VIOLATIONS` и строка `V4B-OWN: Engine 1 on [fe_A.pt, fe_B.pt, fe_Dp.pt] + ranker_R1.pkl`.
- **Ячейка 0:** заметка V4B-OWN (после E1-DET); атрибуция AHMED-SHA — вариант `--v4b-own` (веса ahmed — только FPNet A, B, full1; fe_D, ranker_v4b, fragnet stage A / B, таблицы приоров не используются; абзац c12-R: код MIT ahmed, строка CC BY 4.0 DreaMS с title / creators из `docs/c12r-records/k1/zenodo_record.json` дословно и «fine-tuned (modified) by kratosyan, 2026», MIT Bushuiev; исключение двух файлов из пинов).
- **Проверка сборщика `check_v4b_own`** (AST всех ячеек): сторож — по разу и раньше вызова `_ahmed_sha_check` и любого вызова со строкой — именем файла ahmed; строковые литералы с `fe_D.pt` / `ranker_v4b.pkl` — только в `V4B_OWN_FORBIDDEN` и `AHMED_SHA_UNREAD`; нет сверки MANIFEST V4B, `os.path.join(V4MOD, MAN[…])`; `V4B_OWN_PINS` = пинам; кернел бандла — в `kernel_sources`; заметка и атрибуция в ячейке 0.
- **Строка линии** `c21 = c19 + --v4b-own` (`E006_LINE` в `tests/test_prepare_e006.py`; база c19 — путь (ii) c20, EXPERIMENTS §50). Тест `test_c21_diff_vs_c19`: отличаются только ячейки 0, 8 (настройка: сторож, литерал пинов без двух файлов, `AHMED_SHA_UNREAD`, MANIFEST бандла) и 21; `kernel_sources` = c19 + `kratosyan/casmi-c12r-v4b`; `dataset_sources` равны; AST-скан: путей к `fe_D.pt` / `ranker_v4b.pkl` в коде нет. Тесты сторожа: подложные события `open` (хук не ставится в процесс pytest) и настоящий аудит-хук в подпроцессе (`open` / `io.open` / `os.open` / `Path.read_bytes` блокируются, `os.walk` / `getsize` — нет). Папка `artifacts/kaggle/e006_c21_kernel` не собирается до карточки c21 (сверка с собранной — пропуск, как было с c20).

**Шаг 6 — c21** (база — c19, путь (ii) §4; ≈ 0.5 ч GPU).
- Карточка в EXPERIMENTS — **до сборки** (поля как у c20, §4 п.2: механизм; класс (a); f-top1 против базы, оценённый офлайн по согласию топ-1 R1 и v4b на строках k8b (`g4b.json`); σ_Δ; три полосы Δ с действиями). Измеренное и решение дописываются потом.
- Коммит, проверка выхода, сабмит командой с `-v` (§4 п.8).
- **G5:** без ошибок; `AHMED-SHA OK` (пины без двух файлов); `V4B-OWN GUARD armed`, `guard violations 0`; E1-DET в логе; строка `V4B-OWN: bundle … run_id <k9>`; f₁₂ и смена топ-1 против базы — в отчёт.
- Вето по классу (a): Δ ≥ −0.004 → принять; −0.020 < Δ < −0.004 → принять с пометкой (правка допуска); Δ ≤ −0.020 → вето, разбор и сабмит варианта R0 (план §3, шаг 6; §4.3; вопрос F7).
- Псевдотест для сборки от c19 недоступен (`--pseudo` запрещён с `--n1a` / `--own-ice` / `--e1-det`, `scripts/prepare_kaggle_e006.py:5403, :5418, :5430`).

### 3.11 Лицензии и атрибуция (k1, k5, k9, c21)

Одинаковый текст в `PROVENANCE.txt` k1, `NOTICE` рядом с `fe_Dp.pt` в k5, `NOTICE` / `LICENSE` k9 и (кратко, со ссылкой) в ячейке 0 c21:
- **Полный текст MIT** «Copyright (c) 2026 Ahmed Berat Özer» (`$A/LICENSE`): код ahmed, по которому обучены D', R1 и собраны `res`.
- **Полный текст MIT** «Copyright (c) 2024 Roman Bushuiev» (`THIRD_PARTY_NOTICES.txt`): порт архитектуры DreaMS (`dreams_model.py`).
- **Строка CC BY 4.0** (§3(a)(1)(B) лицензии требует указать изменения и дать ссылку на неё): «<title> (<creators>), Zenodo record 10997887, https://zenodo.org/records/10997887, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); fine-tuned (modified) by kratosyan, 2026». Title и creators — из `zenodo_record.json` k1, дословно. Код DreaMS: github.com/pluskal-lab/DreaMS (MIT); статья Bushuiev et al., Nat Biotechnol 2025. Ahmed прямо требует атрибуцию MIT или CC BY для производных весов (`dreams_model.py:622–623`).

## 4. c20 = c19 + A4R (D)

1. **Офлайн f — до карточки.** f = доля молекул, у которых **меняется топ-1**: правки без смены топ-1 сабмита не стоят (c-line-plan §1).
   - Новый CPU-этап `c20f` в `scripts/prepare_kaggle_train.py` (после `base`, `feat`, `a4pfeat`, `a4ptrain`; GPU не тратит) с новым скриптом `scripts/c20_top1.py`: на запросах CALIB (сплиты enveda / npx / nph / pcl / npo × режимы a / b / c, те же строки `rec2fpFP`, что у `ltr.py evaluate --name A4R --base A4P`) — топ-1 A4R против A4P; `p_diff` в целом и по сплитам и режимам → `results/c20f.json`. Это то, что просил план §5 (возражение 9).
   - g — доля молекул в ветке `ours_gap`: в коммите c19 1 из 12 (`ours_gap_rows: 1`); если в наших записях есть аудит ≥ 400 молекул — берём его [?].
   - f̂ = g × p_diff; ожидаемое число молекул скрытого теста ≈ f̂ × 400.
2. **Карточка §50 в EXPERIMENTS — до сборки** (c-line-plan §1):
   - механизм: допуск — A4P обучен локально, а `ltr.py` правился (compliance-10-15 O-2); A4R — тот же рецепт на Kaggle с логом;
   - класс (a);
   - f̂-top1 и молекулы; σ_Δ ≈ 0.043·√f (c-line-plan §0);
   - полосы: Δ ≥ −0.004 → вход; −0.020 < Δ < −0.004 → вход с пометкой (правка допуска); Δ ≤ −0.020 → вето и разбор;
   - вход `casmi-train-a4ptrain` — наш, ДОПУСК; sha256 `models/A4R.json` (из k0);
   - **путь, выбранный заранее по правилу:**
     - f̂ × 400 ≥ 1 молекулы → **(i)** сабмит c20; база c21 = c20;
     - f̂ × 400 < 1 → **(ii)** c20 не сабмитится (строка линии и тесты остаются); c21 = c19 + `--v4b-own` (A4P сохраняется); A4R — потом отдельной правкой c22 = c21 + A4R (одна правка против c21; правка допуска, а финал обязан быть сабмиченной сборкой) или записанный no-op с измеренным f — по решению пользователя (F1).
   - Измеренное f₁₂ и решение дописываются после коммит-прогона.
3. **Сборщик:** новый необязательный флаг `--ours-sha <sha256>`. С ним ячейка OURS после `OURS_KERNEL_LINK` (`scripts/prepare_kaggle_e006.py:456–464`) считает sha256 `models/A4R.json`, делает assert на пин и печатает `ours model: A4R sha <sha12> (kratosyan/casmi-train-a4ptrain)`. Без флага сборки старых линий не меняются.
4. **Строка линии** в `tests/test_prepare_e006.py` после строки c19:
   ```python
   # c20 = c19 + A4R (голос OURS — модель из выхода нашего кернела casmi-train-a4ptrain, 15.10, лог есть; sha — из k0)
   E006_LINE["c20"] = (E006_LINE["c19"][0] + ["--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain",
                                              "--ours-sha", A4R_SHA256], "e006_c20_kernel", "casmi26-e006-c20")
   ```
5. **Тест `test_c20_diff_vs_c19`** (по образцу `test_c19_diff_vs_c18`):
   - число и типы ячеек равны;
   - отличаются только ячейка 0 (атрибуция: `A4R` и «the output of our training notebook casmi-train-a4ptrain», `scripts/prepare_kaggle_e006.py:5693–5694`) и ячейка OURS (`MODEL = 'A4R'`, блок `OURS_KERNEL_LINK` перед `OURS_KERNEL_AT`, сверка sha), плюс, если сборщик так делает, ячейка кредитов;
   - `mb["dataset_sources"] == ma["dataset_sources"]`; `mb["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + ma["kernel_sources"]` (сборщик ставит `--ours-kernel` первым, `:5785`);
   - проходят `check_e1_det`, `check_pin_ahmed_sha`, `check_own_ice`, `check_own_gl`.
   - Если какая-то проверка отвергает новый `kernel_source`, правится её allowlist; это отдельная строка в коммите.
6. **Сборка, тесты, коммит:**
   ```bash
   cd /home/ashot/Documents/casmi/Enveda-CASMI-2026
   .venv/bin/python $S/build_line.py c19 casmi26-e006-c20 e006_c20_kernel --ours-model A4R --ours-kernel casmi-train-a4ptrain --ours-sha <sha>
   .venv/bin/python -m pytest tests/test_prepare_e006.py -q -k "c20 or c19 or e006_line"   # затем весь набор
   ```
   В git — только тесты, изменения сборщика и карточка. `artifacts/` в `.gitignore` (строка 8), собранная папка не коммитится; sha собранного ноутбука записывается в EXPERIMENTS, как у c19 (ноутбук afc8bbb8…). Затем push кернела (GPU, ≈ 0.5 ч: c19 шёл 1 768 с) по протоколу слотов §5.2, ref — в очередь ожидателя.
7. **Проверка коммит-прогона:**
   - `.venv/bin/python -I scripts/compare_aa.py artifacts/aa_refs/c19_v2 <выход c20>`. Ожидаются DIFF в `ours_lists*.json` (в MUST-EQUAL они стоят для A/A, здесь это и есть правка). Всё прочее в MUST-EQUAL (`gl_*`, `n1_*`, `eng_lists.json`, `pc_lists.json`) — SAME;
   - положительная проверка лога: строка `ours input:` содержит `casmi-train-a4ptrain`; строка `ours model: A4R sha …` = пину;
   - `submission.csv` обоих (≈ 0.5 МБ) — каждый в новую папку через ожидатель (`kernels output … --file-pattern 'submission\.csv$'`);
   - f₁₂-top1 (смена первого из 12 `processed_ids`) и `ours_gap_rows` — **только проверка здравого смысла**, в карточку.
8. **Путь (i)** — сабмит именно проверенной версии:
   ```bash
   .venv/bin/kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k kratosyan/casmi26-e006-c20 \
       -v <проверенная версия> -f submission.csv -m "c20 = c19 + A4R (OURS voice retrained on Kaggle) ..."
   ```
   (в CLI 2.2.4 соревнование — позиционный аргумент, как `scripts/prepare_kaggle.py:15–16`). Версия — в карточку. Счёт ждёт тот же ожидатель (`competitions submissions`, описание начинается с `c20 `); итог и решение по полосам — в карточку.
   **Путь (ii)** — отчёт пользователю: f̂, p_diff, g, f₁₂; c21 собирается от c19.

## 5. Квота, слоты, ожидание, порядок (E)

### 5.1 Цена по кернелам и квотные ворота GQ

| Кернел | Устройство | Часы сессии | CPU-ч | Неделя |
|---|---|---|---|---|
| k0, k1, k2, k2r | CPU | — | ≈ 0.2 + 0.2 + 1 + 1.5 | до 31.10 |
| c20f | CPU | — | ≈ 0.5–1 | до 31.10 |
| c20 коммит | GPU | ≈ 0.5 | — | до 31.10 |
| k3 | GPU (оба лейна) | ≈ 1.2–1.5 | — | до 31.10 |
| k4c | CPU | — | 1–2 | до 31.10 |
| k5 | GPU | 20 000 × 128 / r_F + 0.6 (4.7–8.9 + 0.6) | — | по GQ; иначе сразу после сброса 31.10 00:00 UTC |
| k6 (6 шардов) | GPU (по умолчанию) | по k3 (пример 8.7–12.6) | 0 (или 25–50 при CPU) | после 31.10, старт ≤ 07.11 |
| k7 | как k6 (28.10: CPU) | — | ≈ 3–6 (до 8.5) | после k5 и k6 |
| k8a | CPU | — | ≈ 4–5.5 (до 8); v1 — 10.1 ч, FAIL (§9.4); k8a-r ≈ 2–4.5 | сразу (k0, k2, k2r, k6 приняты) |
| k8b | CPU | — | ≈ 0.6–1.2 | после k7 и k8a |
| k9 | CPU | — | ≈ 0.2 | после k8b |
| c21 коммит | GPU | ≈ 0.5 | — | 07–14.11 |
| (опц.) c12-pseudo | GPU | 2.5–5 | — | по желанию (план §3, шаг 6) |

- **В T4-ч** — часы сессии × F4-множитель (пока ×2).
- **Квотные ворота GQ** (после k3, до push k5): k5 стартует до сброса 31.10 только если «потрачено c12-R на этой неделе (T4-ч) + H5 × F4-множитель ≤ 7.5». Иначе — сразу после 31.10 00:00 UTC. Правило «старт до сброса не позже 30.10 12:00 UTC» остаётся. Остаток квоты недели — под ARC (пользователь просил и их сабмиты) и #5; k5 не может съесть их долю.
- **29.10: GQ пересмотрен.** Пользователь: в квоте недели ≈ 16 ч; резерв под ARC и #5 не нужен (#5 закрыт, ARC — пересабмиты той же версии без наших сессий). k5 запущен 29.10 05:55 UTC с `build k5 --stop-h 7.5` (`K5_STOP_H` 11.4 по умолчанию; жёсткий таймаут +0.2 ч): медленный прогон кончится PARTIAL на чекпойнте, а не обрывом по квоте (худший случай ≈ 15.4 T4-ч при ×2).
- **Учёт.** Прогноз и факт часов каждого GPU-кернела — в EXPERIMENTS (строка в карточке c12-R).
- **Неделя 31.10–06.11:** k5 (если не успел) + k6 + k7 + c21 ≈ 15–25 ч сессии; при ×2 это больше 30 T4-ч недели, тогда k6 переезжает на CPU по правилу §3.5 (вопрос F2).

### 5.2 Протокол слотов (правило: ≤ 2 GPU-сессии на аккаунте; считаются все кернелы аккаунта)

1. **Перед каждым push GPU-кернела** — под блокировкой ожидателя (§5.3), по одному вызову с паузами ≥ 30 с:
   - `.venv/bin/kaggle kernels list --mine --sort-by dateRun --page-size 20`;
   - `kernels status` каждого кернела из списка, запущенного за последние 12 ч, включая `kratosyan/arc-agi-3-lalalia-memory-fork`, `kratosyan/arc-agi-2-boyko-dualpass-fork` и кернелы другой сессии CASMI (#5, WP11). ARC-кернелы — только чтение статуса.
2. Считаются RUNNING и QUEUED. Если их ≥ 2 — фоновый цикл `sleep 600` и повтор проверки.
3. Если push ответил `Maximum batch GPU session count` — тот же цикл, повтор push через ≥ 10 мин.
4. Пока ARC-кернелы идут, у c12-R одновременно не больше одного GPU-кернела. Когда они простаивают, во второй слот может идти шард k6.

### 5.3 Один ожидатель на сессию

`scripts/kg_wait.py` (новый, наш) — единственный фоновый процесс, который ходит в Kaggle (`run_in_background`):
- очередь ref’ов в файле `artifacts/kg_wait/queue.json` (push добавляет ref; сам push и проверка слотов берут ту же блокировку);
- каждый вызов `kaggle` — под `flock` на `artifacts/kg_wait/kaggle.lock`, между вызовами ≥ 30 с; опрос каждого ref не чаще раза в 120 с;
- при 429 / `Too Many Requests` в stderr — пауза 60–120 с (случайная) и повтор;
- терминальный статус — только регулярка `KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)` (CLAUDE.md), а не слово `ERROR`;
- после терминального статуса — `kernels output <ref> -p <новая папка> --file-pattern <SMALL>` (листинг постраничный, по 20; CLI 2.2.4 сам проходит все страницы, если `--page-token` не задан, `kaggle_api_extended.py` `kernels_output`: `while token and page_token is None`; если CLI напечатает `Next page token`, `kg_wait.output_pages` пойдёт по нему) (`scripts/kg_wait.py`: `manifest`, `gates`, `*_summary`, `*_report`, `*_sha` (`tc_sha`, `sc_sha`, `a4r_sha` — для `release k0`), `probe_sim*`, `interference`, `g1*`, `meta_cmp`, `gv_probe`, `sim_plan`, `watchdog`, `zenodo_record` `.json` и `.log` / `.txt`, кроме снимка `out/snap/**`) с повтором (до 5 раз, ошибки не глотаются), пока в папке нет `manifest.json` и `gates.json`; для ERROR / CANCEL — только лог;
- печатает строку итога на каждый ref и завершается, когда очередь пуста (уведомление сессии).
- Старый `$S/wait_kernel.sh` не используем: он глотает ошибки `kernels output` (`>/dev/null 2>&1`), после 429 выходит с кодом 0 и пустой папкой и ловит голое `*ERROR*`.
- Сабмиты ждёт он же (`competitions submissions`, описание с префиксом). Пуши разносятся во времени: в сессии всегда не больше одного ожидателя. Сессия ARC блокировку не разделяет, поэтому интервалы держим не короче 120 с.

### 5.4 Порядок

| Когда | Что | Условие перехода |
|---|---|---|
| 27–28.10 | Ранбук в git. `scripts/prepare_kaggle_c12r.py` (k0–k5), `scripts/c12r/*.py`, `scripts/kg_wait.py`, `tests/test_prepare_c12r.py` (байтовые патчи и sha после, `C:/Users/omen`, самодостаточный `run.py`, RDK у нужных кернелов, метаданные `is_private`, GOOD_IMAGE, `machine_shape`, slugs). `c20f` в `prepare_kaggle_train.py` + `scripts/c20_top1.py` | тесты зелёные |
| 28.10 | push k0 → пины (`ahmed_tc_sha.json`, `ahmed_speccache_sha.json`, `c12r_pins.json`, sha A4R) → k1 → k2 (CPU, по очереди); push `c20f` (CPU) | G0, GD |
| 28–29.10 | k2r (CPU); карточка c20 (f̂ из c20f) → сборка c20, тесты → push c20 (GPU, §5.2); по GD и GS — k3 (GPU) и k4c (CPU) | GS, GR, GP1, GP2 |
| 29–30.10 | c20: проверка, путь (i) / (ii). Квотные ворота GQ → k5 (GPU) или перенос | G1 |
| 31.10–01.11 | k5 после сброса (если перенесён); решение по устройству k6 (§3.5); при GPU — шарды по одному-два слота; при CPU — все кернелы сразу (лимит одновременных CPU-сессий не проверен [?]) | G2 по шардам |
| ≤ 07.11 | Старт последнего шарда k6 (план §3, оговорка критика) | — |
| 28.10 | Код k7, k8a / k8b, k9, `--v4b-own` и строка c21 (тесты); сборка k8a (пины upstream есть), push k8a (CPU). **Сделано:** v1 FAIL (таймауты build_feats, §9.4) → `casmi-c12r-rank-a-r` PASS | G2 сумма, GR(г), G3 (A / O), G4 |
| после k5 | k7 (CPU, как k6) → k8b → k9 → `release`, сборка c21 с пинами k9 → карточка c21 → c21 коммит (G5) → сабмит. **29.10:** k5 PASS (05:55 → 09:12, 3.29 ч 2×T4, `docs/c12r-records/k5/`), k7 push 09:16 (CPU) → v1 FAIL по GV (допуск у нуля, §9.5) → v2 с поправкой (push 10:13) → **PASS** (10:14 → 12:44, 2.5 ч CPU; `docs/c12r-records/k7/`, §9.5); k8b push 12:50 (CPU) → **PASS** (12:50 → 13:39, 0.81 ч; `docs/c12r-records/k8b/`): `v4b_OD − v4b_O` +0.00089, R1 11 086 / 1 204 687 / 160, офлайн f_top1 (in-sample) 0.0017; k9 push 13:51 (CPU) → **PASS** (≈ 1 мин; бандл 35 файлов, MANIFEST d393162f…, `docs/c12r-records/k9/`); далее карточка c21 → сборка c21 (b081dd02); **F9 принят 29.10 ~21:15 UTC → c21 v1 push 21:16 (GPU)** → G5 PASS → сабмит 21:42 → **LB 0.427, Δ −0.016 (полоса 2: принят с пометкой; финал B = c21, EXPERIMENTS §51)**; разбор 30.10 (c21r0 / c21o / c21od, EXPERIMENTS §52): ресурсы −0.006, D' −0.009, R1 −0.001 (R0 −0.003) — потеря во входах, не в ранкере; финалы те же | G1; GV / GV2, G3 (OD), вето класса (a) |
| ≤ 22.11 | c12-R завершён: записи в EXPERIMENTS, compliance (отступления §2.3) и `docs/c12r-records/` | — |
| ≤ 30.11 | Публичность k1–k9 и бандла — только по явному согласию (F6) | — |

## 6. Сводка ворот

| Ворота | Где | Критерий | При провале |
|---|---|---|---|
| G0 | k0 | пины POOL / V4B; sha используемых файлов TC = копия `$A` | стоп, прочитать изменения |
| GD | k1 | размер 1 392 710 212, sha256 4b73da58…6fef, md5 = Zenodo; 2 запроса, без редиректов | стоп |
| GS | k2 | `train_structs` и `fp_bits` = POOL; `.npy` кэша = SC побайтно; `spec_meta`, `split` = SC, `np_split`, `evalq` = TC по содержимому; счётчики | (а) → запасной путь; иначе стоп, F5 |
| GR | k2r (+ k8a) | таблицы = V4B; priors-счётчики равны; fragnet V-MRR 0.7712 ± 0.005; GR(г) `res_derivation` `mismatches 0` и `self_test` 0 — в k8a (нужны контексты) | стоп, F3 |
| GP1 | k3/F | P0 = `probe_p60_bs128_ckpt.log` (строки 1–5, `neg_stats`, потери); P1 = `pilot_d1.txt:1–6`; потери конечны; пропуски ≤ 3 на 1 000 шагов, не подряд (28.10); контроль ±0.003 | §3.5 |
| GP2 | k3/S | инициализация (35 / 25 / 20 структур; 892 / 891 в драйвере); `done shard`; B1 конечен, `N ctx files`; `self_test` 0; GV-пробник | §3.5 |
| GQ | после k3 | потрачено + H5 × F4 ≤ 7.5 T4-ч | k5 после сброса |
| G1 | k5 | 10k ≥ 0.53; D' `np_merged` ≥ 0.627; `nplib_single` ≥ 0.670; A+B+D' ≥ 0.634; `last['step']` 20 000; `final_eval`; `neg_stats` | §3.6 |
| G2 | k6; сумма — k8a (и k7, k8b) | 15 701 запрос (допуск ±0.5%); 11 086; 1 204 705; ctx-pkl = частям = пину (138); `load_meta_all()` = 15 701 | §3.7 |
| GV, GV2, GV2_D | k3/S, k7 | GV: слот 2 с D воспроизводится (≤ 2 ulp fp16 при max(|z|, 1), поправка 29.10 §9.5; 12 файлов, по 2 на шард); GV2: признаки `model_views` файлов, переписанных писателем dview с хранимым слотом 2, = исходных (≤ 1e-6); GV2_D: из пересчитанных с D = из исходных (≤ 1e-6) — ворота только при побитном GV, иначе отчёт (28.10, §3.8) | стоп (D' не считается) |
| G3 | k8a, k8b | k8a: `v1_all4_b3` / `v1_all5_b3` base 0.9051, new 0.9157 / 0.9171 ± 0.003; `v4b_O − v4b_A` ≥ −0.003; k8b: `v4b_OD − v4b_O` ≥ −0.003 | разбор |
| G4 | k8a | \|ΔMRR(R0, v4b)\| ≤ 0.003; согласие топ-1 ≥ 95% (k8b: R1 против v4b — только отчёт, f для c21) | разбор, мини-симуляция с сидом 22 |
| G5 | c21 | коммит чистый; AHMED-SHA (без fe_D.pt / ranker_v4b.pkl); `V4B-OWN GUARD armed`, нарушений 0; E1-DET; MANIFEST k9 (`run_id`) | стоп |
| (все) | нижние кернелы | upstream `status == PASS`, `run_id` и sha = пины | `UPSTREAM FAIL`, стоп |

## 7. Открытые вопросы к пользователю (F)

1. **Путь c20.** Правило выбрано заранее (§4 п.2): f̂ × 400 ≥ 1 → сабмит c20, база c21 = c20; иначе c21 от c19 (A4P), а A4R — отдельной правкой c22 или записанным no-op. Нужно подтверждение правила и выбор для ветки (ii): c22 или no-op. **Ответ 28.10:** правило принято; путь (ii) — A4R записан как no-op, c22 не делаем, c21 = c19 + `--v4b-own`.
2. **Устройство симуляции**, если GPU-итог × F4 по k3 > 12 T4-ч или квоты до 07.11 не хватает: ждать GPU (верность рецепту fp16) или CPU fp32 (отступление 7, календарь быстрее, 25–50 CPU-ч)?
3. **Ресурсы семейств.** По умолчанию пересобираем (k2r, ≈ 1–1.5 CPU-ч), иначе c21 частично зависит от «условных» fragnet `stageA/B` и `prior_tables` (compliance-2026-10-23.md:34). Подтвердить; если оставить файлы ahmed — это будет прямо записано в карточке c21 и в compliance.
4. **Учёт квоты 2×T4** (1× или 2× за час). Прошу посмотреть счётчик квоты на kaggle.com до и после k3 (≈ 1.2–1.5 ч сессии). Через API этого не узнать. До ответа считаем ×2.
5. **Если GS не пройдены** по содержимому кэша или сплита: брать SC ahmed как «промежуточные данные с кодом» или свою пересборку? От этого зависит, совпадёт ли сплит с тем, на котором учились модели ahmed.
6. **Публичность к 30.11:** кернелы k1–k9 и бандл k9 (MIT ahmed и Bushuiev, CC BY DreaMS — §3.11). Нужна явная команда. k0 (копии датасетов ahmed) не публикуется: для публичных версий нижние кернелы придётся перевести на прямое подключение датасетов ahmed (те же пины).
7. **Вариант R0 при вето c21** (Δ ≤ −0.020) — тоже сабмит? R0 по-прежнему зависит от «условного» fe_D ahmed. Он только разделяет вклады и в финал не годится.
8. **Совместный прогон k5 + шард k6** в одной сессии 2×T4 (GPU 0 / GPU 1), если k3 (Ф3) покажет малые помехи: экономит слот и квоту, но замедляет k5. Разрешить?
9. **Поправка GV (29.10, §9.5).** k7 v1 упал по GV только из-за допуска у нуля: шарды 0–3 воспроизведены побитно, дрейф fp32 только в шардах k6 с другого типа CPU, признаки без смены рангов. Предлагаю допуск 2 ulp fp16 при max(|z|, 1). k7 v2 → k8b → k9 идут; **коммит и сабмит c21 ждут ответа**. Принять или отклонить? Отклонение = прежнее правило: перепрогон `sim-s45` и k7, пока оба не попадут на один тип CPU (≈ 3.2 CPU-ч за попытку, хост не выбирается), и затем повтор k8b → k9 (и, вероятно, k8a) и пересборка c21 (§9.5). **Ответ 29.10 ~21:15 UTC: поправка принята** («ок, допуск принимаю, пушь c21»); k7 v2 → k8b → k9 и
   пины c21 действительны, c21 v1 запушен 21:16 UTC.

## 8. Ревью 27.10: замечания и решения

Каждое замечание проверено по коду ahmed (байты `$A`), CLI Kaggle 2.2.4 и нашему репозиторию. Отклонённых нет. «Принято с изменением» — суть принята, но решение другое, причина в строке.

| № | Замечание (кратко) | Решение | Где |
|---|---|---|---|
| R1 | k5: вторая сессия копирует только `_last.pt`; `extract` и `final_eval` требуют `pilot_d1.pt`; `_last.pt` раз в 4 000 шагов; RNG пересеивается; `steps_done`; `VAL final` на обрыве | Принято с изменением: `--save_every 2000`, копия `pilot_d1.pt` + `_last.pt` + логи / summary / `runs.jsonl`, проверка `last['step']`, RNG и обрыв — в отступлении 14. Вместо `--max_minutes` — остановка драйвером сразу после сохранения: `--max_minutes` срабатывает на произвольном шаге и вызывает `VAL final` | §3.6, §2.3 п.14 |
| R2 | CRLF / смешанные файлы ломают многострочные `old` | Принято: байтовые патчи, однострочные якоря, EOL по месту, sha после в тесте и кернеле | §2.1, §2.2 |
| R3 | P2 наследует `--mem_cap_gb 9`; `--steps 100` даёт пустую медиану | Принято: P2 `--steps 300 --log_every 50 --mem_cap_gb 14`, без `--grad_ckpt`; аргументы — в отступлении 14 и `meta_cmp` | §3.5, §3.6 |
| R4 | GP2(а) «892 структуры» ложно при `--max_structs`; голова шарда — 5 запросов на структуру | Принято с изменением: строка `35 structures, 0 done, seed 21`, 892 / 891 — в драйвере; вместо головы — случайная сеяная выборка `--sids` (≈ 2.93 запроса на структуру), поэтому бюджет ≈ 100, а не 175 запросов на процесс | §3.5 |
| R5 | `-r` шардов без ctx теряет контексты завершённых частей | Принято: копировать ctx-pkl, assert ctx = частям | §3.7 |
| R6 | build_feats пропускает ctx моложе 60 с; B1 ссылается на `:10` | Принято: `sleep 70` / `utime`, проверка `N ctx files`, ссылка `:11` | §3.5, §3.8, §3.9 |
| R7 | Ссылки на `04_make_split.py` сдвинуты на +7 | Принято: `:11`, `:20–44`, `:43`, `:44`, `:46–49` | §0, §1.4, §2.2, §3.3 |
| R8 | GP1(а) с многоточием пропустит запасные негативы; нет точного повтора пробника | Принято: полная строка негативов, P0 = `probe_p60_bs128_ckpt`, `neg_stats`, P1 против `pilot_d1.txt:6` | §3.5 |
| R9 | `dview`: `Resources()` с v6-сигнатурой, порядок импорта, `bs`, имена tmp-ctx, `FE_SIM` | Принято | §3.8 |
| R10 | k8: `--out` от `cwd=R`, неполные пути `*_only.txt`, нет `FE_EVAL` | Принято: абсолютные пути, `FE_EVAL=/kaggle/working/out/eval` | §3.9 |
| R11 | evalfe шёл с 6 потоками, а не 12; цифра 194–308 мс/запрос без источника | Принято: evalfe 4 против 6, ранкер 4 против 12; цена сборки — из B1 | §2.3 п.5, §3.9 |
| R12 | GradScaler растит масштаб каждые 2 000 шагов → пропуски и `gn inf` в k5 | Принято: пропуски — по строкам `non-finite grad`, `gn inf` не провал, < 0.1% | §2.2, §3.6 |
| R13 | `review_fixes/` слит в одну строку раскладки; у `DEV` нет места вставки; P-CPU на `:139` двойной | Принято: отдельный подкаталог; `DEV` после `:132`; правки `:139`, `:140`, `:142` по одной | §1.4, §2.2 |
| R14 | Бюджет k3 / k4 / k5 занижен для 4 vCPU | Принято: 80–150 спектров/с → 4.7–8.9 ч; решение о неделе k5 — после k3 | §0, §5.1 |
| R15 | **blocker:** push отправляет только `code_file` | Принято (проверено: `kaggle_api_extended.py:6413–6433`): модули встраиваются в `run.py`, тест самодостаточности. Вариант с датасетом кода не выбран: лишняя загрузка и ещё один «живой» вход | §3.0 |
| R16 | Бандл `datasets create` локально не собрать (≈ 1.3 ГБ при 1.7 ГБ свободных) | Принято: k9 — CPU-кернел, c21 монтирует через `kernel_sources`; `fe_A` / `fe_B` / код — из V4B под пинами | §3.10 |
| R17 | Оставленные `res` ahmed противоречат цели c12-R | Принято: пересборка по умолчанию (k2r, GR), использование в k8 и k9 | §3.4, §3.9, §7 F3 |
| R18 | `kernel_sources` монтируют последнюю версию; кернел выходит с 0 при ошибке | Принято: `run_id`, `status`, sha в `scripts/c12r_pins.json`, проверка внизу, новые slug для повторов, пин DreaMS в k3 / k5 | §1.2, §3.0 |
| R19 | RDK не подключён в k8 | Принято: RDK в k8 (и в k2r, k7), тест сборщика | §3.0, §3.9 |
| R20 | f₁₂ по любой позиции и на 12 молекулах малоинформативен | Принято: f по смене топ-1, офлайн-оценка `c20f` на CALIB × доля `ours_gap`, f₁₂ — только проверка | §4 п.1, п.7 |
| R21 | F1(а) даёт c21 с двумя правками против c19 | Принято: путь выбирается заранее правилом (i) / (ii), база c21 названа в карточке и в тесте | §4 п.2, §3.10, §7 F1 |
| R22 | k5 при 80 спектрах/с съедает квоту ARC | Принято: квотные ворота GQ с F4-множителем, учёт прогноза и факта | §5.1 |
| R23 | Параллельные `wait_kernel.sh` нарушают правило 4; глотают ошибки; голое `ERROR` | Принято: один ожидатель `kg_wait.py` под `flock`, регулярка `KernelWorkerStatus`, повтор `output` до `manifest` / `gates` | §5.3 |
| R24 | Сессия 2×T4, а работает только GPU 0 | Принято: лейны k3 на GPU 0 / 1, шарды k6 поочерёдно, отображение в манифесте, вариант k5 + шард (F8) | §3.0, §3.5, §3.7 |
| R25 | Проверяются только известные кернелы | Принято: `kernels list --mine` + статусы всех за 12 ч | §5.2 |
| R26 | k7 шаг 4 без `FE_SIM` | Принято (совпадает с R9) | §3.8 |
| R27 | P2 под капом 9 ГБ; OOM P2 не должен ронять k3 | Принято (совпадает с R3): cap 14, P2 не фатален | §3.5 |
| R28 | Запасные негативы `_CleanNeg` пройдут GP1(а); k5 без проверок `final_eval` | Принято (совпадает с R8): дословная строка; в k5 — `final_eval`, `[Evaluator] 15517 queries, 3247 windows`, `neg_stats[1]`, `stop_reason` | §3.5, §3.6 |
| R29 | Ссылки `04_make_split.py:53–56`, `:51` | Принято (совпадает с R7); номер строки печатается в логе патча по найденному якорю | §2.1 |
| R30 | Список отступлений неполон; `01` публичен | Принято: строки 15–20; k2 запускает `01` и непатченный `04`, отступление 11 — только на запасном пути | §2.3, §3.3 |
| R31 | Записи в `$S` пропадут | Принято: `docs/c12r-records/<k>/` в git | §1.3 |
| R32 | NOTICE без полных MIT-текстов и строки CC BY | Принято: полные тексты MIT (ahmed, Bushuiev), строка CC BY 4.0 с «modified» | §3.11 |
| R33 | `weights_only=False` в наших скриптах | Принято: `weights_only=True`, `False` — только в функциях ahmed, запись в манифест | §3.0 |
| R34 | `--pin-ahmed-sha` открывает `fe_D.pt` и `ranker_v4b.pkl` для хеша, это противоречит G5 | Принято: удалить их из пинов при `--v4b-own`, сторож `addaudithook`, assert порядка `fe_models` | §3.10 |
| R35 | c20 не сверяет sha `A4R.json`; тест не проверяет `dataset_sources` | Принято: `--ours-sha`, строка лога, проверки в тесте | §4 п.3–5, п.7 |
| R36 | Карточка пишется после коммита и без полос класса (a) | Принято: карточка до сборки, три полосы | §4 п.2, §3.10 |
| R37 | Сабмит без явной версии | Принято с исправлением: в CLI 2.2.4 нет `-c`, соревнование — позиционный аргумент (`scripts/prepare_kaggle.py:15–16`) | §4 п.8 |
| R38 | `artifacts/` в `.gitignore` | Принято: коммитим тесты, сборщик, карточку; sha ноутбука — в EXPERIMENTS | §4 п.6 |
| R39 | Пины TC из локальной копии 23.10; ahmed может обновить пакет | Принято: хеши TC / SC считает k0 на Kaggle со сверкой с `$A`; снимок K0 вместо живых датасетов | §1.1, §3.1 |
| R40 | `--max_minutes` теряет до 3 999 шагов; RNG не восстанавливается | Принято с изменением (как R1): `--max_minutes` нельзя привязать к сохранению (он по времени стены), поэтому драйвер сам останавливает тренер сразу после записи `_last.pt`; RNG — в отступлении 14 | §3.6 |
| R41 | k1 делает второй запрос к Zenodo, не записанный в правилах | Принято: ровно 2 запроса, хост `zenodo.org`, без редиректов, JSON дословно в выход; в PROVENANCE — что md5 проверяет только передачу | §3.2 |

## 9. Реализация 28.10 (k0–k6, c20)

- **Файлы.** `scripts/prepare_kaggle_c12r.py` (сборщик: `build <k>`, `build-all`, `release <k>`), `scripts/c12r/*.py` (драйвер, патчи, модули кернелов, `speccache_cmp`, `res_cmp`, `trainlog`, `simlane`, `g1_eval`, `meta_cmp`, `dview`), `scripts/kg_wait.py` (единственный ожидатель, §5.3), `tests/test_prepare_c12r.py`; строка `c20` и `test_c20_diff_vs_c19` — в `tests/test_prepare_e006.py`.
- **Сборка.** `build <k> --out-root <папка>` → `<папка>/casmi_c12r_<slug без casmi-c12r->/{run.py, kernel-metadata.json}` (по умолчанию `artifacts/kaggle`). Без пинов upstream в `scripts/c12r_pins.json` сборка — DRAFT: пин `None`, кернел остановится на `UPSTREAM FAIL`. Пины и `scripts/ahmed_tc_sha.json` / `ahmed_speccache_sha.json` пишет `release` (для k0 — с G0 против локальной копии `$A`, `--ahmed-code`).
- **Отличия от текста ранбука** (записать в compliance вместе с §2.3):
  - k0 снимает **все** 363 файла TC (надмножество «используемых»); G0 сверяет все 363 с `$A`;
  - все выходы кернелов — под `/kaggle/working/out/` (k1: `out/ssl_model.ckpt`; k2: `out/data/`; k2r: `out/res/`; k6: `out/sim1x/`);
  - статус `PARTIAL` — у k5 после остановки сторожем и у k6 после таймаута; его принимают только кернелы `-r` (`--resume-from`);
  - parquet в GS сравнивается по содержимому (`DataFrame.equals`, при вложенных значениях — `pyarrow.Table.equals`); схема arrow (string / large_string) и sha — только отчёт;
  - в k3 провал P0 / P1 не останавливает лейн S (ворота `GP1_rc`); G1-контроль (г) в GP1 не входит, а переключает G1 на относительные пороги (`--g1-gates` у k5);
  - патчи применяются набором на файл (одна sha после): тренер (все P-FP16-T и P-ROOT-T) — в k3 и k5, P-CPU — только в CPU-вариантах (k4c, `k6 --device cpu`), P-SPLIT — только на запасном пути k2.
- **c20.** Строка `c20 = c19 + --ours-model A4R --ours-kernel casmi-train-a4ptrain`; отличия от c19 — ячейка 0 (A4P → A4R и кредит выхода кернела), ячейка OURS (`MODEL = 'A4R'` и блок `OURS_KERNEL_LINK`) и строка «A4R gap vote» в ячейке отчёта; датасеты те же, `casmi-train-a4ptrain` — первым в `kernel_sources`. `--ours-sha` (sha256 `models/A4R.json` из k0) добавится после k0; c20 не собирается до карточки (§4 п.2).
- **Ревью кода 28.10 (исправлено до первого push):**
  - k2r упал бы на шаге `res_derivation.py` (нужны контексты симуляции, §3.4 п.6): в k2r — только копия `prior_tables.pkl` драйвером, `parity_fixture.pkl` и GR(г) `self_test` — в k8 (§3.9);
  - `kg_wait.py` не скачивал `tc_sha.json` / `sc_sha.json` (без них `release k0` падает), `probe_sim*.json`, `interference.json`, зато тянул ~200 файлов ahmed из `out/snap/**`: шаблон переписан (§5.3);
  - k5 копировал `ckpt/` в выход только после extract / meta_cmp / G1: ошибка после обучения (rc ≠ 0 в `final_eval`, assert extract, нет summary) теряла 5–9 ч GPU. Теперь `ckpt/`, `evals/`, `logs_train/`, `runs.jsonl` копируются сразу после тренера; k2 и k2r так же сначала пишут продукты, потом сравнивают;
  - общий бюджет стены кернела 11.7 ч на каждый шаг (`C12R_BUDGET_S`): сумма таймаутов k2r доходила до 25 ч, при зависании Kaggle снял бы сессию без `gates.json`;
  - `g1_eval.py`: ошибка загрузки одной модели (например, `weights_only=True` на чужом чекпойнте) больше не валит все наборы — наборы с ней пропускаются (`skipped`), G1 для D' считается;
  - `-r` шардов k6 копирует только части, записанные целиком (npz + meta + ctx и sid в `done_sids.txt`), `done_sids.txt` — до последней полной строки (§3.7);
  - slug повторного возобновления — `<прежний>-r` (`fed-r` → `fed-r-r`), а не slug монтируемого кернела.

### 9.2 Реализация 28.10, часть 2 (k7, k8a / k8b, k9, `--v4b-own`, строка c21)

- **Файлы.** `scripts/c12r/featlib.py` (общее k7 / k8: сборка sim1x по пинам k6, суммы G2, виды из ссылок, build_feats / evalfe / train_v4_ranker подпроцессами с `FE_*`, парные разности `_rr.parquet`), `k7_dview.py`, `k8a_rank.py`, `k8b_rank.py`, `k9_bundle.py`, `g4.py` (ранкеры на одних строках: MRR, топ-1); `dview.py`: `--device`, `--part` / `--nparts`, потоки torch = `OMP_NUM_THREADS`, запись ctx и в режиме `check` (GV2). Вызов k3 прежний (умолчания `cuda`, одна часть), но `run.py` k3 из-за нового `dview.py` уже не равен запушенному 27.10 (k3 не перезапускается). k0, k1, k2, k2r, k6 этой частью не затронуты (сборка побайтно как раньше); `run.py` k3 / k4c / k5 меняет ещё и `trainlog.py` (поправка GP1(б), коммит 37efcae): k5 из текущего сборщика — b2a5ae58…, а не 425233dc… папки `artifacts/kaggle/casmi_c12r_fed` от 28.10 03:07 — перед push k5 пересобрать.
- **Сборщик** (`scripts/prepare_kaggle_c12r.py`): kernels k7, k8a, k8b, k9 (`build`, `build-all`, `release`); источники k6 — из пинов (`k6_sources`: `casmi-c12r-sim-s<цифры>(-r)*`, PASS, шарды 0–5 по разу), k5 — единственный принятый `casmi-c12r-fed*` или `--k5-slug` (`k5_source`); устройство k7 = `device` пинов k6 (`k6_device`, смешанные — ошибка). `release k6` пишет в пин `device` (по `devices` манифеста), `release k7` — `device` вида D'. Существующим пинам s01 / s23 / s45 вписано `device: cpu` по `docs/c12r-records/k6_*/manifest.json`.
- **Статус сборок 28.10:** k8a — полная (`artifacts/kaggle/casmi_c12r_rank_a`; пины k0, k2, k2r, k6 есть); k7 — DRAFT (нет пина k5), k8b — DRAFT (k8a, k7), k9 — DRAFT (k5, k8a, k8b): кернел остановится на `UPSTREAM FAIL`. После `release` нужного upstream — пересобрать.
- **`kg_wait.py` SMALL:** + `gv` / `gv_p*` / `g2` / `gr_d` / `g3` / `g3_od` / `g4` / `g4b` / `feats_O_links` / `ranker_R*` / `dview_Dp_p*` `.json`, таблицы evalfe `eval/<tag>.json` (без кэша базы и `_rr.parquet`), MANIFEST бандла (`out/v4b_own/MANIFEST.json`); текстовые файлы данных под `res/**` (stageB.txt, caps.txt) не качаются.
- **Отличия от текста ранбука до этой части** (записать в compliance вместе с §2.3):
  - k8 разделён на k8a (без D', стартует сразу) и k8b (с D'); k8b монтирует k6 только ради rows / meta (evalfe и ранкер читают `BaseRows` и мету), RDK у k8b — для единого окружения;
  - k7 — на устройстве k6 (28.10: CPU, P-CPU, отступление 7); GV — на 12 файлах (по 2 на шард), GV2 — сборка `model_views` на этих же 12 файлах (исходных и пересчитанных с D);
  - бандл k9 — в подкаталоге `out/v4b_own/` (MANIFEST бандла не рядом с `manifest.json` драйвера; путь длиннее корня V4B);
  - `--v4b-own`: ресурсы семейств бандла подключаются деревом кода `/tmp/v4b_own_code` (ссылки на код V4B + `fe_v4/res` бандла, `V4CODE` → дерево) в ячейке 8, поэтому ячейка 20 не меняется; AHMED-SHA не считает fe_D.pt / ranker_v4b.pkl «лишними» (`AHMED_SHA_UNREAD`); MANIFEST V4B в c21 не читается;
  - база c21 — c19 (путь (ii) c20).
- **Оценки и RAM** — §3.8 (k7 ≈ 3–6 ч, до 8.5; RAM ≈ 15 ГБ), §3.9 (k8a ≈ 4–5.5 ч, до 8; пик RAM ≈ 5–8 ГБ при build_feats `--procs 3`; k8b ≈ 0.6–1.2 ч), §3.10 (k9 ≈ 10 мин). Все в пределах `C12R_BUDGET_S` 11.7 ч на CPU-сессии 4 vCPU / 32.9 ГБ.
- **Тесты** (`tests/test_prepare_c12r.py`): метаданные новых кернелов (приватные, CPU, без интернета, RDK у k7 / k8a / k8b, slugs, `kernel_sources`), самодостаточность и побайтная повторяемость сборки (через `build-all`), DRAFT k7 / k8b / k9 и полная k8a, устройство k7 по пинам k6 (CPU / GPU / смешанные), источники k6 / k5, `device` в release, конфиги k8a / k8b / k9, эталоны G3 = записи ahmed (66 признаков `v1_all5_b3` = `v4b_only.txt`, 160 = 94 + 66), функции featlib на подложных данных, раскладка R k7 / k8a / k8b по локальной копии; `run.py` k7 / k8a / k8b на подложных входах с `C12R_DRY_RUN=1` (пины, RDKit, раскладка с патчами, сборка sim1x, G2, вид feats_OD — и остановка до первого шага с кодом ahmed); `run.py` k9 целиком на подложных входах (бандл, MANIFEST в формате V4B, LICENSE / NOTICE с CC BY по записи k1). `tests/test_prepare_e006.py`: строка c21, `test_c21_diff_vs_c19`, отказы `check_pin_ahmed_sha` / `check_v4b_own`, DRAFT-пины бандла, сторож на подложных событиях `open` и в подпроцессе с настоящим аудит-хуком, аргументы `--v4b-own`.

### 9.3 Ревью сборки f3d1198 (28.10): исправления

| # | Замечание | Проверка | Исправление | Тест |
|---|---|---|---|---|
| 1–2а | k8a писал ≈ 1 150 выходных файлов (feats_A 6 × 138, feats_O 2 × 138, логи, таблицы); Kaggle исторически хранит ≤ 500 на версию, больше 412 (k0) у нас не проверялось — k8b упал бы на `UPSTREAM FAIL missing` после 5–8 ч k8a | подтверждено по коду (`build_feats.py:55`; 138 ctx; `FAMS_BUILD`); сам лимит без интернета не проверить — устраняем независимо от него | наборы собираются в `/tmp/c12r/feats_{A,O}`, в выход — **одна пачка на семейство** `out/feats_{A,O}/<семейство>.c12rpack` (zip без сжатия, только полные npz, фиксированные метки времени; `featlib.pack_feats`), сразу после каждой сборки; k8b распаковывает в `/tmp/c12r/k8a/feats_{A,O}` (`featlib.unpack_feats`: имена, без сжатия, CRC, иначе `PACK FAIL`); потребление K8A — `out/feats_{A,O}/*.c12rpack`; выход k8a ≈ 55 файлов; драйвер пишет заметку `OUTPUT FILES > 450` в манифест | `test_pack_unpack_feats`, `test_k8a_k8b_orchestration_on_stubs` (пачки, < 60 файлов, k8b на распакованном), dry-run k8b на пачках, `test_driver_cpu_info_and_output_count` |
| 2б | `kernels output` CLI 2.2.4 будто бы берёт одну страницу из 20 — manifest / gates за 1 100 записями не скачались бы | **не подтверждено:** `kernels_output` сам идёт по `next_page_token`, пока `--page-token` не задан (`while token and page_token is None`), — так и скачался `tc_sha.json` k0 за 400+ файлами | только страховка: `kg_wait.output_pages` идёт по `Next page token`, если CLI его напечатает (≤ 100 страниц) | `test_kg_wait_output_pages` (в т.ч. проверка исходника CLI) |
| 3 | у k7 и k8a не было возобновления: обрыв по бюджету терял 2.2–7 ч D' (ctx в `/tmp`) или 2.5–5 ч признаков | подтверждено | k7: D' пишется в `out/ctx_Dp` (`.part` → переименование), PASS удаляет его, обрыв шагов 5–6 → **PARTIAL** с готовыми файлами; `build k7 --resume-from casmi-c12r-dview` → `-dview-r` (K7PREV, PARTIAL) копирует их, `dview --skip_existing`. k8a: `build k8a --resume-from casmi-c12r-rank-a` → `-rank-a-r` (K8APREV, FAIL / ERROR / PARTIAL, пин `release --resume-input`) распаковывает пачки до сборок, build_feats пропускает готовые npz. Оба — только при тех же upstream `run_id` (`featlib.resume_upstream`, иначе `RESUME FAIL`). k8b / k9 берут принятый (PASS) `rank-a(-r)*` / `dview(-r)*` (`accepted_source`, `--k8a-slug` / `--k7-slug`); вход с пином не того статуса — DRAFT | `test_k7_partial_and_resume`, `test_k8a_resume_reuses_packs`, `test_resume_release_and_sources`, сборки `k7_r` / `k8a_r` |
| 4 | GV2 (≤ 1e-6) на CPU фактически требовал побитного пересчёта D: другой тип CPU (AVX2 / AVX-512) → последние биты логитов → ранговые признаки на почти-ничьих прыгают на 1/(n−1) → FAIL без неисправности | подтверждено (`model_views.py:20–32`: `fz*_rank`, `rank_spread`, `rank_worst`, `fzABD_rank`; k6 s45 ×1.7 быстрее s01 / s23 — разные хосты; модель CPU не записана) | GV2 разделён: **GV2** — писатель (`dview --mode passthrough`: хранимый слот 2 тем же писателем, кода ahmed не импортирует) = исходные ≤ 1e-6; **GV2_D** — пересчитанные с D против исходных: ворота только при побитном GV (`n_dz_nonzero = 0`), иначе отчёт (max\|ΔF\| ранговых / прочих, строки со сменой ранга); GV — прежняя численная проверка. `versions` манифеста всех кернелов: `cpu_model`, `cpu_vendor`, `cpu_flags` (AVX / AVX-512 / AMX) | `test_k7_orchestration_on_stubs`, `test_k7_gv2_d_report_when_logits_drift` (дрейф → отчёт, PASS; тот же сдвиг при побитном GV → FAIL), `test_dview_cli_compat` |
| 5 | атрибуция c21 (ячейка 0) перечисляла правки без P-CPU (логиты fp32 на CPU в симуляции k6 и виде D' k7), NOTICE бандла — с ним | подтверждено | `V4B_OWN_ATTR_TEXT`: «paths, fp16 on T4, CPU fp32 logits in the simulation and the D' view on CPU, and a deterministic adduct tie-break; the list is in NOTICE of that output»; та же формулировка в `BUNDLE_NOTICE` и общем `NOTICE` кернелов (было «CPU logits» / без CPU) | `test_v4b_own_attr_patch_list_matches_bundle_notice`, `test_c21_diff_vs_c19` |
| 6 | тесты `--v4b-own` не доказывали заявленного: numpy / torch / pickle / joblib не проверялись; блок AHMED-SHA варианта `--v4b-own` не исполнялся на дереве с fe_D.pt / ranker_v4b.pkl; блок MANIFEST бандла — только до первого assert | подтверждено (поведение верное, не было защиты от регрессий) | тесты дописаны | `test_v4b_own_guard_real_audit_hook` (+ `numpy.load`, `torch.load(weights_only=True)`, `pickle.load`, `joblib.load`), `test_v4b_own_pin_block_with_guard` (4 раскладки: сторож + AHMED-SHA OK, нарушений 0; полный блок под сторожем — PermissionError), `_v4b_own_block_on_bundle` в `test_run_py_k9_bundle_on_fake_inputs` (блок ячейки 8 на выходе k9: A / B из V4B, D' / R1 и `fe_v4/res` из бандла; правка файла бандла — assert) |

- Тесты после правок: весь набор 2 113 passed, 20 skipped (было 2 101).
- Попутно: `release(pins_path=…)` по умолчанию брал путь пинов при импорте модуля (тест с подменой `PINS` писал в настоящий `scripts/c12r_pins.json`) — теперь при вызове.
- **Сборки 28.10 (после правок):** k8a полная `artifacts/kaggle/casmi_c12r_rank_a` (run.py bdbd0efa…); DRAFT `casmi_c12r_dview` (k7, CPU, ждёт K5), `casmi_c12r_rank_b` (k8b, ждёт K8A, K7), `casmi_c12r_v4b` (k9, ждёт K5, K8A, K8B). Драйвер (`cpu_info`, заметка о числе файлов) и общий `NOTICE` меняют `run.py` всех кернелов: уже прошедшие k0–k4c, k6 не перезапускаются; k5 из текущего сборщика — 8bf292e0… (папка `casmi_c12r_fed` от 28.10 03:07 устарела — перед push пересобрать).

### 9.4 k8a v1 (28.10): FAIL по таймаутам build_feats — разбор и исправление

- **Прогон.** `kratosyan/casmi-c12r-rank-a` v1 (CPU, Intel Xeon 2.20 ГГц, AVX2; 07:22 → 17:27 UTC, 36 283 с). PASS: сборка sim1x (138 ctx = пину = отчётам k6), **сумма G2 15 701 / 11 086 / 1 204 687** (эталон 15 701 / 11 086 / 1 204 705, −0.0015%), `load_meta_all()` 15 701, **GR(г)**: `res_derivation` — 1 500 продуктов, 1 421 с признаками приоров, 39 033 сиблинга, `mismatches 0`, фикстура 200 случаев (RDKit 2026.03.3); `derivation.self_test() == 0`. FAIL: `feats_A` (rc −15, таймаут 19 800 с, 118 из 138 ctx) и `feats_O` (rc −15, таймаут 16 200 с, 128 из 138); R0, G4, G3 не считались. Записи — `docs/c12r-records/k8a_v1_fail/`.
- **Причина.** RAM `MemTotal − MemAvailable` — 32.18 ГБ (feats_A) и 32.38 ГБ (feats_O) из 32.9: в каждой сборке убит один воркер пула (feats_A — p2 после `ctx_s3_c008` на 1 297 с; feats_O — p0 после `ctx_s4_c013` на 1 201 с); два других дошли свои куски за 2 941 / 1 853 с, а `Pool.map` ждал потерянную задачу до таймаута шага. Зависание не связано с конкретным файлом: `ctx_s3_c011` (место смерти в feats_A) в feats_O собран, `ctx_s4_c016` (feats_O) — в feats_A. Вероятный источник роста — кэши семейства `derivation` (`group`: до 5 000 записей на процесс, `derivation.py:232–275`; есть в обеих сборках). Оценка RAM §3.9 (5–8 ГБ) неверна. Скорость сборок как ожидалось: 450–750 мс/запрос на процесс (feats_A), 280–350 (feats_O).
- **Исправление** (не ворота, а наша конфигурация): `featlib.build_feats` — сторож прогресса: нет строки `[pK] ctx_… queries` (`build_feats.py:57`) `STALL_S` = 2 400 с (самый длинный промежуток в v1 — 661 с) или смерть от сигнала не по нашему таймауту → kill группы процессов, удаление обрезанных npz (`npz_ok`) и устаревших `.slot*`, перезапуск с `--procs 1` (без пула; готовые npz пропускаются), до 2 перезапусков в пределах таймаута шага; попытки — в отчёте (`attempts`, `restarts`). k8a: `--procs 2` (`build_procs`). Тест `test_build_feats_stall_restart` (зависание / SIGKILL / ошибка). Весь набор: 2 116 passed, 20 skipped.
- **Повтор — возобновление (§3.9 «Отказ»):** `release k8a --resume-input` (пин FAIL v1: 8 пачек, feats_A 6 × 118, feats_O 2 × 128) → `build k8a --resume-from casmi-c12r-rank-a` → **`casmi-c12r-rank-a-r`**: пачки распаковываются, досчитываются 20 + 10 ctx-файлов (≈ 0.5 ч), затем R0, G4, G3. Оценка ≈ 2–4.5 ч.
- **Итог k8a-r** (28.10 18:25 → 21:28 UTC, 10 950 с): **PASS**, принят (`release k8a`, пин e2df2262…; записи `docs/c12r-records/k8a/`). Досчитано 20 + 10 ctx за 1 013 / 193 с при `--procs 2` без перезапусков (RAM 15.5 / 17.1 ГБ); R0 `groups 11086 of 15701 … rows 1204687, features 160`; G4 |ΔMRR| 0.00006, топ-1 99.86%; G3 `v1_all4_b3` 0.90632 / 0.91638, `v1_all5_b3` 0.90632 / 0.91805 (± 0.003 к 0.9051 / 0.9157 / 0.9171); `v4b_O − v4b_A` −0.00073. k8b / k9 монтируют `casmi-c12r-rank-a-r` (`accepted_source`); DRAFT k7 / k8b / k9 пересобраны.
- **Вопросы воркфлоу — решения 29.10:**
  1. `--procs 2` и перезапуск с `--procs 1` записаны как отступление 19: каждый ctx-файл считается независимо, признаки от числа процессов не зависят.
  2. k7 тоже на `--procs 2`: `BUILD_PROCS` (бывш. `K8A_BUILD_PROCS`) общий для k7 и k8a, все 4 вызова `build_feats` в `k7_dview.py` берут `procs` из `cfg['build_procs']`; тесты `test_k7_device_follows_k6`, `test_k7_build_feats_uses_build_procs`. k7 — DRAFT, пересобирается после `release k5`.
  3. k5 ждёт только сброса GPU-квоты (сб 31.10 00:00 UTC): решение по GP1(б) принято 28.10 (37efcae). Перед push папку `casmi_c12r_fed` пересобрать (run.py устарел).

### 9.5 k7 v1 (29.10): FAIL по GV — допуск у нуля; поправка (принята пользователем 29.10, F9)

- **Что было.** `kratosyan/casmi-c12r-dview` v1 (CPU Intel Xeon @ 2.20GHz, avx / avx2 / fma; 09:16 → 09:37 UTC, run_id 7b95aa30…). Сборка sim1x и сумма G2 (15 701 / 11 086 / 1 204 687) — PASS. **GV — FAIL**: 12 файлов, 1 793 запроса; max|dz| 6.1e-5 при max|z| 221; **528 элементов вне «2 ulp fp16 при |z|»**; max|Δel| 2.6e-6. По файлам (`logs/gv_p*.log`, накопительные max|dz| и счётчик):
  - **8 файлов шардов 0–3 (k6 `sim-s01`, `sim-s23`) — побитно** (max|dz| 0);
  - весь дрейф — в 4 файлах шардов 4–5 (k6 `sim-s45`, хост ×1.6 быстрее: 11 636 с против 18 832 / 18 906): 20 114 850 небитовых элементов, 205 + 162 + 89 + 72 = 528 нарушений;
  - общее число сравненных элементов в v1 не записывалось (≈ 7 364 предмета × 10 226 бит ≈ 75 млн), так что 528 — ≈ 0.0007% всех и 0.0026% небитовых.
  GV2 (passthrough) — PASS, max|ΔF| 0. **GV2_D (отчёт): 191 525 строк, ранговые признаки не сменились ни в одной строке, прочие max|ΔF| 7.6e-6 (`fzABD_gap`, `fzD_gap`, `fzD_z`).** По §3.8 п. 4 — стоп, D' не считался (≈ 0.35 ч CPU).
- **Разбор.**
  - Код, чекпойнт и предобработка воспроизводят хранимый слот 2 **побитно** там, где тип CPU совпал с хостом шарда (s0–s3). Это прямое подтверждение, что путь dview верен.
  - Шарды k6 считались минимум на двух типах CPU. На другом типе (AVX2 / AVX-512 ядра oneDNN / MKL) fp32-логиты (отступление 7) меняют порядок суммирования. Ошибка абсолютная, ~ eps32 × масштаб суммы, и не убывает с |z|.
  - Допуск GV был 2 ulp fp16 **при самом значении** |z| (`np.spacing(|old|.astype(float16))`). Это наше правило. У ahmed `--check_slot` только печатает max|dz| (`ctx_addmodel.py:49–50`). На GPU (k3) пересчёт был побитным, так что на шуме правило не проверялось.
  - У нуля шаг fp16 падает до 6e-8 (субнормали), и 2 ulp = 1.2e-7. Так как 2 ulp fp16 при |z| ≥ 2⁻⁵ уже ≥ 2⁻¹⁴ ≥ max|dz|, все 528 нарушений лежат при |z| < 2⁻⁵ (≈ 0.031).
  - Ошибка модели (D' — отдельно обученный чекпойнт), сдвиг или перестановка предметов, другая предобработка пиков или путаница слотов сдвигают логиты на O(0.1–10). Это на 2–4 порядка больше нового допуска.
  - Старое правило на CPU, вероятно, непроходимо ни на одном хосте: s0–s3 и s4–s5 пришли с разных типов CPU.
- **Поправка (моё предложение 29.10; решение — за пользователем, F9).**
  - Допуск GV — 2 ulp fp16 при **max(|z|, 1)**: 1.95e-3 для |z| < 1, прежний для |z| ≥ 1 (`dview.GV_FLOOR = 1.0`, `gv_compare`). Ворота — `n_over_tol = 0`.
  - Порог выбран не по данным v1: 2 ulp fp16 при 1.0 — естественная единица шкалы логитов. Запас к v1 — ×32. При |z| ≥ 1 правило совпадает с прежним и не шире его. Чем мы платим: GV перестаёт ловить дефекты величиной 1e-7–2e-3 у нуля, например понижение точности счёта. Режим счёта зафиксирован конфигом: устройство k6, рецепт `autocast none`.
  - **Отчёт** (не ворота):
    - `n_over_2ulp` — старое правило;
    - `max_abs_z_over_2ulp`, `worst` (8 элементов [|z|, |dz|]), `max_ratio_tol`;
    - `n_elements`, `n_nonfinite`;
    - **`per_file`** — на каждый файл счётчики и max|dz|; в воротах GV — `files_not_identical`;
    - **`dview_Dp.vs_D`** — та же проверка D' против хранимого D, то есть мощность GV на реальных данных: ожидание `n_over_tol` ≫ 0.
  - NaN / inf: несовпадение конечности считается как |dz| = inf и проваливает ворота; одинаковые NaN / inf с обеих сторон только попадают в отчёт. До поправки NaN был невидим. Значения |z| обрезаются до 2¹⁵ перед приведением к fp16.
- **Контроль приёма v2** (разбор до `release`, не автоматические ворота):
  - небитовые файлы — целыми шардами k6: оба файла шарда либо побитные, либо нет;
  - `max_abs_dz` ≤ 2⁻¹² (2.4e-4, ×4 к v1) и `max_abs_dz` / (2⁻²³ · `max_abs_z`) ≤ 32 (v1 ≈ 2.3);
  - `n_nonfinite` = 0;
  - GV2_D: ранговые признаки без смен (или ≤ 0.1% строк), прочие max|ΔF| ≤ 1e-4;
  - `vs_D.n_over_tol` ≫ 0.
  Прежний пункт «`max_abs_z_over_2ulp` ≥ 1» снят: при пройденных воротах он < 1 по построению (ревью 29.10).
- **Итог k7 v2** (29.10 10:14 → 12:44 UTC, CPU Intel Xeon @ 2.20GHz, run_id 87daa729…): **PASS**, принят (`release k7 --version 2`; записи `docs/c12r-records/k7/`). Все пункты контроля приёма выполнены:
  - GV: 12 файлов, 1 793 запроса, `n_elements` 75 304 264, `n_over_tol` 0, `max_ratio_tol` 0.0053, `n_nonfinite` 0;
  - дрейф тот же, что в v1, бит в бит: s0–s3 побитно, `files_not_identical` — 4 файла `sim-s45` (целые шарды), max|dz| 6.1e-5 при max|z| 221 (отношение к масштабу 2.3 ≤ 32), `n_over_2ulp` 528 (205 + 89 + 162 + 72), `max_abs_z_over_2ulp` 0.00134;
  - GV2 max|ΔF| 0; GV2_D: 191 525 строк, `rows_rank_changed` 0, прочие max|ΔF| 7.6e-6;
  - D': 138 / 138 ctx, 15 701 запрос, 7 116 с; **`vs_D`: `n_over_tol` 593 322 681 из 596 186 026 (99.5%)**, max|dz| 56.6 — GV отличает другой чекпойнт;
  - `feats_Dp`: 138 ctx × 36 признаков; сборка 138 / 138; G2 15 701 / 11 086 / 1 204 687.
- **Решение F9 (29.10 ~21:15 UTC): поправка принята пользователем.** Пункт ниже — запись состояния до ответа.
- **Ожидание решения (F9).** Внутренние CPU-шаги k7 v2 → k8b → k9 и сборка c21 идут, они обратимы и квоту GPU не тратят. **Коммит c21 (G5) и сабмит c21 ждут ответа пользователя по F9.** Если поправку отклонить, GV остаётся по старому правилу. Тогда нужен один тип CPU у всех шардов k6 и у k7:
  - перепрогон `sim-s45` (≈ 3.2 CPU-ч, 0 T4-ч), затем k7 — оба должны попасть на тип Xeon @ 2.20GHz, а тип хоста Kaggle не выбирается; из 4 виденных CPU-сессий 3 были этого типа;
  - при промахе — повтор.
  D' на GPU не поможет: хранимый слот 2 — CPU fp32 из k6, и сборщик привязывает устройство k7 к устройству k6 (§3.8).
  **Уточнение 29.10 (ревью карточки c21):** при отклонении недействительны не только k7, но и всё ниже: k8b (R1 на `feats_Dp`
  k7), k9 (бандл с R1), пины c21 и f / G3 карточки c21. Цепочка повтора: `sim-s45` → (k8a — вероятно: его признаки собраны со
  старых ctx s45 [?]) → k7 → k8b → k9 → release → пересборка c21 → новая карточка; ≈ 3.2 + (4–5) + 2.5 + 0.8 + 0.1 CPU-ч.
- **Slug.** Повтор под тем же slug (v2): прогон не принят (§3.2, правило 5xx-повтора). Пины — по run_id. Записи v1 — `docs/c12r-records/k7_v1_fail/`.
- **Тесты.**
  - `test_dview_gv_compare_tolerance`: шум fp32 у нуля проходит, сдвиг 0.05 у |z| < 8 — нет; NaN / inf; |z| вне fp16; `gv_fold`.
  - Заглушка k7 с дрейфом: файлы s4–s5 небитовые, 528 по старому правилу, PASS, `files_not_identical`.
  - `n_over_tol` 3 → FAIL без D'.
  - `vs_D` у D'.
- **Ревью поправки (29.10, воркфлоу из 12 агентов, `wf_f4e46a26-10f`).** Принято: пофайловый разбор (s0–s3 побитно), NaN / inf, обрезка до fp16, мощность `vs_D`, исправление контроля приёма, честный режим GV2_D при FAIL GV («report (GV failed)»), поля k3 (`n_over_tol`, `tol_rule`), `gv_pass_p*.json` в шаблоне `kg_wait`, согласованная заглушка. Отклонено как не дефект: отдельный slug.

## Ссылки

- **План и отчёт:** `docs/e2-recovery-plan.md` §3–§6, «Возражения критика» (9, 12); `$S/e2r/c12r-report.md`; `docs/c-line-plan-2026-10-25.md` §0–§1; `docs/compliance-2026-10-23.md:34`; EXPERIMENTS §24, §48–§49.
- **Код ahmed** (`$A`, MIT):
  - README.md §2.2–§2.6, §3, §4, §5;
  - `dreams_ft/review_fixes/train_dreams_fp.py`, `dreams_ft/extract_step20k_ema.py`, `dreams_ft/dreams_model.py`;
  - `casmi/traindata.py`, `casmi/build.py`, `casmi/structs.py`, `scripts/01_build_train_structs.py`, `scripts/03_build_spec_cache.py`, `scripts/04_make_split.py`;
  - `fpnet_v2/{v2lib,np_split,evalsets}.py`;
  - `fe_v4/{simulate_v1ctx,v1engine,ctxlib,build_feats,evalfe,train_v4_ranker,ctx_addmodel,res_frag2,res_analog_struct,res_fragnet,res_derivation}.py`, `fe_v4/fams/{model_views,derivation,analog_struct,fragnet}.py`, `fe_v4/*.sh`;
  - `class3_v2/{priors_build,priors}.py`;
  - `v1fe_code_casmi/{engine,fpnet,fpnet6,library}.py`, `engine_v6_casmi/ranker.py`; `LICENSE`, `THIRD_PARTY_NOTICES.txt`.
- **Логи и записи ahmed:**
  - `dreams_ft/logs/pilot_d1.txt`, `pilot_d1_summary.json`, `probe_p60_bs128_ckpt{,_attnbf16,_rep}.log` и `_summary.json`;
  - `dreams_ft/s2_eval/{check_D20k.log, D20k_eval_info.json, D20k_report.txt}`;
  - `v1fe_sim1x/log_*.txt`, `v1fe_sim1x/eval/v1_all5_b3.json`;
  - `fe_v4/{ranker_v4b.json, after_sim1x_d2.log, build_sim1x_loop_day1.log, build_fragnet.log, eval_sim1x.log, res_fragnet_*.log}`, `class3_v2/{priors_build,priors_tables}.log`.
- **Наше:**
  - `scripts/prepare_kaggle_e006.py` (`--e1-det` :4421–4592, `OURS_KERNEL_LINK` :453–464, `--ours-model` / `--ours-kernel` :5106–5108 и :5505–5508, `kernel_sources` :5785–5803);
  - `scripts/prepare_kaggle_glr.py:198–201, :540` (встраивание `REPLAY` / `__CONFIG__`);
  - `scripts/prepare_kaggle_ahmedsha.py` и `scripts/ahmed_sha.json`; `scripts/prepare_kaggle_train.py` (`STAGES`, `a4ptrain`);
  - `scripts/prepare_kaggle_e2rows.py:104–114` (RDKit); `scripts/prepare_kaggle.py:15–16` (сабмит);
  - `tests/test_prepare_e006.py` (`E006_LINE`, `test_c19_diff_vs_c18`);
  - ячейки c19 `$S/e2r/c19cells/cell{08,11,20,21}_code.txt`; выход коммита c19 v2 `artifacts/aa_refs/c19_v2`;
  - `scripts/compare_aa.py`, `$S/build_line.py`; `.venv/lib/python3.12/site-packages/kaggle/api/kaggle_api_extended.py:6413–6433` (push).
