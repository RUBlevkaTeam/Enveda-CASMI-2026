<!-- Ранбук c12-R, шаги 0–6 (27.10). Основан только на тексте кода ahmed (MIT, «Copyright (c) 2026 Ahmed Berat Özer»), прочитанном
как текст; ничего из него локально не исполнялось. Источники: docs/e2-recovery-plan.md §3–§6, отчёт e2r/c12r-report.md, копия пакета
ahmedberatozer/casmi26-training-code (363 файла, листинг 19.10 = копия 23.10). Код по ранбуку ещё не написан. -->

# c12-R: ранбук шагов 0–6 (27.10)

**Обозначения.**
- `$S` = `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad`.
- `$A` = `$S/ahmed_code` — локальная копия пакета ahmed. Ссылки вида `файл:строка` без префикса указывают в `$A`; ссылки на наш репозиторий начинаются с `scripts/`, `tests/`, `src/`, `docs/`.
- Датасеты:
  - **TC** — `ahmedberatozer/casmi26-training-code`;
  - **SC** — `ahmedberatozer/casmi26-spec-cache`;
  - **POOL** — `ahmedberatozer/casmi26-v2-pool`;
  - **V4B** — `ahmedberatozer/casmi26-v4b-models`;
  - **MIR** — `ahmedberatozer/casmi26-dreams-ssl-readiness-v1`;
  - **RDK** — `metric/rdkit-2026-3-3-wheel`;
  - **COMP** — соревнование `enveda-CASMI26-molecule-id-mass-spectra`.
- **D** — fe_D ahmed. **D'** — наш fe_D. **R0** — наш ранкер на виде D. **R1** — наш ранкер на виде D'.

**Правила, которые действуют на каждом шаге:**
- Всё на Kaggle приватное.
- GPU-кернелов на аккаунте одновременно не больше 2, ARC-кернелы тоже в счёт (§5.2).
- Вызовы Kaggle API идут строго последовательно, с паузами 30–120 с.
- Код ahmed исполняется только внутри кернелов.
- Локально скачиваются только `.log`, `.json`, `.txt` (`$S/wait_kernel.sh`), всё тяжёлое остаётся на Kaggle.
- Из интернета скачивается только `ssl_model.ckpt` с Zenodo 10997887 (k1).

## 0. Коротко

1. **Цепочка.** Шаги идут так:
   - c20 = c19 + A4R;
   - k1 (чекпойнт DreaMS) и k2 (кэш спектров и сплит из кода, сверка с SC);
   - пробники k3 (fe_D') и k4 / k4c (симуляция);
   - k5 (fe_D' 20k, G1);
   - k6 (6 шардов sim1x, G2);
   - k7 (вид D', GV);
   - k8 (признаки, R0 / R1, G3 / G4);
   - флаг сборщика (шаг 5) и c21 (шаг 6, G5).
2. **Цена.**
   - На этой неделе (до сб 31.10 00:00 UTC) — ≈ 5–7.5 T4-ч: c20, k3, k4, k5.
   - Симуляция — после сброса квоты, 5–12 T4-ч в зависимости от пробника (§3.6).
   - Остальное — CPU-кернелы. Вся c12-R укладывается в 11–20 T4-ч. Это ниже оценки плана (14–22): симуляция у ahmed шла 2.0–2.5 с на запрос на процесс (`v1fe_sim1x/log_3.txt:91–94`), то есть всего ≈ 10 процессо-часов.
3. **Что нового нашлось при чтении кода.** Это меняет детали плана, но не его суть.
   - **f для c20 считается только на 12 смоук-молекулах.** Коммит-прогон c-линии обрабатывает 12 молекул: в c19 ячейка 11 задаёт `SMOKE_N = 12` (`$S/e2r/c19cells/cell11_code.txt:6–15`), а в логе стоит `test: 41 spectra / 12 molecules`. Голос OURS в смоуке работает у одной молекулы (`ours_gap_rows: 1`, `$S/c19_out_v2/experiment_audit_factorial.json`). Ожидаемое f₁₂ — 0 или 1 (§4).
   - **Признаки семейств в симуляции не считаются.** `simulate_v1ctx.py:142` передаёт в V1FE пустой список семейств, а считаются они только в `build_feats.py`. Поэтому решение о переобучении fragnet / prior_tables нужно до k8, а не до симуляции (поправка к плану §3, «Открытые вопросы»).
   - **Кэш спектров c19 собирает сам**, функцией ahmed: `cell20_code.txt:9–10`; по логу c19 сборка `rg 0…20` занимает ≈ 82 с. Значит, SC нужен только обучению, а пересобрать его дёшево (k2).
   - **G3 без патча не досчитается.** `fe_v4/evalfe.py:157` читает `work/analysis/diag_fpnet/class2_truth_g.csv`, которого в пакете нет: падение случится после OOF, до записи json (патч P-EVALFE).
   - **`scripts/04_make_split.py:53` читает `work/train_fp_raw.npy`**, которого нет ни в одном публичном датасете. `split.parquet` пишется раньше, на строке `:51` (патч P-SPLIT).
   - **`fe_v4/ctx_addmodel.py` не запустится:** он импортирует `simulate` из `engine_v6` (`:11–13`), а этого файла нет в пакете. Кроме того, он кладёт новую модель в слот 3 (`ctxlib.py:335–359`), а `fams/model_views.py:20` читает только слоты A, B, D. Поэтому свой скрипт должен заменять слот 2 (k7).
   - **`final_eval` тренера оценивает лучший EMA, а не EMA шага 20 000** (`train_dreams_fp.py:296–300`; у ahmed лучший был на шаге 18 000, README.md:112–115). G1 считаем своим скриптом на EMA 20k, как в `dreams_ft/s2_eval/check_D20k.log`.
   - **bf16 есть не только в тренере, но и в валидации и оценке:** `casmi/traindata.py:162`, `fpnet_v2/v2lib.py:130`. Патч переводит их на fp16, а D ahmed идёт контролем на том же T4 / fp16 (k3).
   - **Симуляция на T4 правок точности не требует:** на sm75 `autocast_dtype` возвращает fp16 (`v1fe_code_casmi/fpnet.py:165–169`, `fpnet6.py:169–173`), и assert на `:140` проходит. Правка нужна только CPU-варианту.
   - **`extract_step20k_ema.py --check` для D' упадёт по построению.** Он требует равенства `bcfg` (`:42–43`), а у D' `attn_fp32 = True`, у D — `False` (`D20k_eval_info.json`, `dckpt_bcfg`). Поэтому запускаем без `--check` и сверяем метаданные своим скриптом.

## 1. Входы Kaggle и раскладка `work/` (A)

### 1.1 Входы

| Вход | slug | Где в кернеле | Что берём | Пины |
|---|---|---|---|---|
| COMP | `enveda-CASMI26-molecule-id-mass-spectra` (`competition_sources`) | `/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet` (путь из лога c19, строка `COMP`) | train.parquet | — |
| TC | `ahmedberatozer/casmi26-training-code` | `/kaggle/input/datasets/ahmedberatozer/casmi26-training-code/` или `/kaggle/input/casmi26-training-code/`; поиск — `find_root`, как в `scripts/prepare_kaggle_ahmedsha.py:61–67` | код: `casmi/`, `scripts/`, `dreams_ft/`, `fpnet_v2/` (+ `np_split.parquet`, `evalq.parquet`), `fe_v4/`, `engine_v6_casmi/`, `v1fe_code_casmi/`, LICENSE, THIRD_PARTY_NOTICES | **новый** `scripts/ahmed_tc_sha.json`: sha256 всех 363 файлов из копии `$A` (23.10; размеры = листинг 19.10, `$S/e2r/work/files_all.txt`). Кернел сверяет каждый используемый файл до копирования |
| SC | `ahmedberatozer/casmi26-spec-cache` | так же | `spec_{off,mz,it}.npy`, `spec_meta.parquet`, `split.parquet` (README.md:241–247), `docs/README.md` (список sha) | пинов нет; k2 создаёт `scripts/ahmed_speccache_sha.json` |
| POOL | `ahmedberatozer/casmi26-v2-pool` | так же | `pool_meta.parquet`, `pool_fp.npy`, `fp_bits.npy`, `pool_frag_off.npy`, `pool_frag_mass.npy`, `train_structs.parquet`, `train_fp_sel.npy` | `scripts/ahmed_sha.json` (7 файлов) |
| V4B | `ahmedberatozer/casmi26-v4b-models` | так же | `fe_A.pt`, `fe_B.pt`, `fe_D.pt` (контроль и вид D в симуляции), `ranker_v4b.pkl` (G4), `code/fe_v4/res/**` (ресурсы семейств) | `scripts/ahmed_sha.json` (66 файлов; `fe_D.pt` 8ae5bee2…, `ranker_v4b.pkl` 6172e926…) |
| MIR | `ahmedberatozer/casmi26-dreams-ssl-readiness-v1` | так же | `weights/ssl_model.ckpt` — только для сверки в k1 | не пинуется |
| RDK | `metric/rdkit-2026-3-3-wheel` | так же | колесо RDKit 2026.3.3 cp312 (у ahmed `rdkit 2026.03.3`, README.md:279); установка — как в `scripts/prepare_kaggle_e2rows.py:104–114` | версия проверяется assert |
| свои кернелы | `kratosyan/casmi-c12r-*` (`kernel_sources`) | `/kaggle/input/notebooks/kratosyan/<slug>/…` (путь из лога c19, `casmi-e2rows-ob`) | ckpt DreaMS, кэш спектров, D', шарды | sha из `manifest.json` выхода |

- **Сверка кода TC.** Код TC совпадает с V4B побайтно по всем 29 общим .py (`code/casmi/*` = `v1fe_code_casmi/*`, `code/fe_v4/*`); сверено локально с `scripts/ahmed_sha.json` 27.10. Для этих файлов действуют и пины `ahmed_sha.json`.
- **Версии датасетов в `kernel-metadata` не закрепить** (монтируется последняя версия). Защита — sha до использования: при несовпадении кернел пишет `PIN FAIL` и останавливается.
- **Аккаунт.** FPNet full1 и v3-models c12-R не нужны: `fpnet_0/1` v3 — те же A / B (README.md:18–19).

### 1.2 Раскладка `work/` (README.md:263–277) внутри кернела

Корень — `R=/tmp/c12r/R`, не в `/kaggle/working`: иначе символические ссылки на входы могут уйти в вывод. В `/kaggle/working/out/` копируется только итог. Код — копия, а не ссылка, потому что часть файлов патчится (§2).

| Путь в `R` | Источник | Как | Кто читает |
|---|---|---|---|
| `src/casmi/` | TC `casmi/` | копия; патч `traindata.py` | `scripts/03`, `04` (`sys.path` `../src`, `03_build_spec_cache.py:3`, `04_make_split.py:18`); тренер (`train_dreams_fp.py:26`); `v2lib.py:8–9` |
| `scripts/` | TC `scripts/` | копия; патч `04_make_split.py` | k2 |
| `work/analysis/dreams_ft/` | TC `dreams_ft/*.py` + `review_fixes/train_dreams_fp.py` | копия; патч тренера. `logs/`, `ckpt/`, `evals/`, `s2/` создаются пустыми. `logs/*` и `runs.jsonl` ahmed **не копируются**: тренер дописывает свои (`:303–305`) | k3, k5 |
| `work/analysis/fpnet_v2/` | TC `fpnet_v2/*.py` + `np_split.parquet`, `evalq.parquet` (из k2, если GS пройдены, иначе из TC) | копия; патч `v2lib.py` | тренер (`:26`, `:78`), G1 |
| `work/analysis/fe_v4/` | TC `fe_v4/*.py`, `v4b_only.txt`, `v4_only.txt`, `fams/` | копия | k4, k6, k7, k8 |
| `work/analysis/fe_v4/res` | V4B `code/fe_v4/res/` | ссылка на каталог (пины V4B) | семейства (`fams/derivation.py:107`, `frag2.py:118–122`, `analog_struct.py:350–366`, `fragnet.py:727–731`) |
| `work/analysis/engine_v6/code/casmi/` | TC `engine_v6_casmi/` | копия | `ctxlib.py:36–39` (V6CODE) — build_feats, evalfe, train_v4_ranker |
| `work/analysis/v1fe/code/casmi/` | TC `v1fe_code_casmi/` | копия; патч E1-DET в `engine.py` | `simulate_v1ctx.py:18–21` |
| `work/spec_{off,mz,it}.npy`, `work/spec_meta.parquet`, `work/split.parquet` | выход k2, если GS пройдены (§3.2); иначе SC | ссылки | `traindata.py:14–21`, `library.py` v1 и v6, `simulate_v1ctx.py:61` |
| `work/{pool_meta.parquet, pool_fp.npy, fp_bits.npy, pool_frag_off.npy, pool_frag_mass.npy, train_structs.parquet, train_fp_sel.npy}` | POOL | ссылки, как в c19 (`cell20_code.txt:4–8`) | `pool.py` v1 `:17–32`, `traindata.py:22–28`, `simulate_v1ctx.py:63, :137` |
| `work/fpnet_a.pt`, `work/fpnet_b.pt` | V4B `fe_A.pt`, `fe_B.pt` | ссылки | `simulate_v1ctx.py:36, :130, :139` (банк движка — строго строка `'work/fpnet_a.pt'`, `:139`) |
| `work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt` | V4B `fe_D.pt` | ссылка; в k5 этот путь пишет сам `extract_step20k_ema.py`, поэтому в k5 ссылки нет | вид D в симуляции (`simulate_v1ctx.py:36`) |
| `data/train.parquet` | COMP | ссылка | `03_build_spec_cache.py:7` |
| `data/external/dreams/ssl_model.ckpt` | выход k1 | ссылка | тренер, `--ssl_ckpt` по умолчанию (`train_dreams_fp.py:61`) |

## 2. Наши патчи к коду ahmed (B)

### 2.1 Механизм

Механизм тот же, что у `--e1-det` (`scripts/prepare_kaggle_e006.py:4439–4464`), только правка делается в копии файла, а не в памяти. Для каждого файла из таблицы ниже:
1. `sha256(оригинал из TC) == пин` (из `scripts/ahmed_tc_sha.json`; для общих с V4B файлов ещё и `scripts/ahmed_sha.json`), иначе `PATCH FAIL`;
2. каждая строка `old` встречается в файле ровно один раз, иначе `PATCH FAIL`;
3. замена, запись, `ast.parse` нового текста;
4. в лог — `PATCH <id> <файл> <sha12 до> -> <sha12 после>`, в `manifest.json` — полный sha до и после.

Таблица патчей — константы сборщика `scripts/prepare_kaggle_c12r.py`. Код ещё не написан; тесты будут в `tests/test_prepare_c12r.py`. Тест проверяет на `$CASMI_AHMED_TC` (если задан), что каждый `old` встречается ровно один раз и результат проходит `ast.parse`. Это текстовая обработка, без исполнения.

### 2.2 Таблица

| id | Файл (sha256 оригинала, 16 зн.) | Строки | Было → стало | Кернелы | Отступление? |
|---|---|---|---|---|---|
| P-ROOT-T | `dreams_ft/review_fixes/train_dreams_fp.py` (7b4c8573f45c1f3e) | `:24` | `ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)` → `ROOT = os.environ['C12R_ROOT']; os.chdir(ROOT)` | k3, k5 | нет (README.md:263–264 так и велит) |
| P-ROOT-V | `fpnet_v2/v2lib.py` (01fac520347fe6f9) | `:7` | `ROOT = 'C:/…/envedaCasmi'` → `ROOT = os.environ['C12R_ROOT']` (`os` импортирован на `:6`) | k3, k5 | нет |
| P-ROOT-NS / P-ROOT-ES | `fpnet_v2/np_split.py` (a32d130acb54f741), `fpnet_v2/evalsets.py` (77209e0b94c45f62) | `:12–13` / `:15–16` | то же | k2 | нет |
| P-FP16-T | тренер (см. выше) | `:152`, `:157`, `:221`, `:231–240`, `:275–276` | (а) после `opt = torch.optim.AdamW(…, fused=True)` (`:152`) — `scaler = torch.amp.GradScaler('cuda')`; (б) в возобновлении (`:157`) дописать `if 'scaler' in ck: scaler.load_state_dict(ck['scaler'])`; (в) `:221` `dtype=torch.bfloat16` → `dtype=torch.float16`; (г) `:231–240` — блок ниже; (д) в `torch.save(dict(…), last)` (`:275–276`) добавить `scaler=scaler.state_dict()`. Ключ лишний, но `extract_step20k_ema.py:28–33` читает только `ema` и `step` | k3, k5 | **да:** fp16 + GradScaler вместо bf16 |
| P-FP16-W | `casmi/traindata.py` (cecb329d96362f11 = пин V4B `code/casmi/traindata.py`) | `:162` | `torch.autocast('cuda', dtype=torch.bfloat16)` → `torch.float16` (валидация `window_mrr`) | k3, k5 | да: VAL в fp16 |
| P-FP16-E | `fpnet_v2/v2lib.py` | `:130` | то же в `Evaluator.logits` (G1) | k3, k5 | да: оценка в fp16 |
| A-ATTN | — (не патч) | флаг `:51`, `:122` | `--attn_bf16` не передаётся, поэтому `attn_fp32 = True`. У ahmed `attn fp32 False` (`dreams_ft/logs/pilot_d1.txt:5`) | k3, k5 | **да** |
| P-E1DET | `v1fe_code_casmi/engine.py` (d914bf9d5eb56cff = пин E1-DET c19) | `:356` | `ad = max(set(adducts), key=adducts.count)` → `ad = max(adducts, key=adducts.count)` — та же замена, что `E1DET_OLD/NEW` (`scripts/prepare_kaggle_e006.py:4440–4441`) | k4, k4c, k6 | **да:** детерминированный аддукт |
| P-SPLIT | `scripts/04_make_split.py` (634f4382cb6ca884) | `:53–56` | четыре строки `fp = np.load('work/train_fp_raw.npy')` … `print('informative bits', …)` → `print('C12R: fp_bits.npy not rebuilt (train_fp_raw.npy is not published); casmi26-v2-pool copy is pinned')` | k2 | да: `fp_bits` не пересобирается (берётся из POOL, пин) |
| P-EVALFE | `fe_v4/evalfe.py` (597e7cfc350d0753) | `:157–159` | три строки чтения `class2_truth_g.csv` и расчёта `w_temp` → то же под `if os.path.exists(csv)`, иначе `m['w_temp'] = 1.0`. Строка `:138` нужна только при `--train_w wtemp`, мы его не используем | k8 | да: строка `C2FAM_wt` невзвешенная (диагностика, не ворота) |
| P-CPU (опц.) | `fe_v4/simulate_v1ctx.py` (11948e1145d8691a) | `:139–142` | `device='cuda'` (×3) → `device=DEV`, где `DEV = os.environ.get('C12R_DEVICE', 'cuda')`; `assert bank.dtype == torch.float16` → `assert bank.dtype == (torch.float16 if DEV == 'cuda' else torch.float32)` | только k4c и CPU-шарды | **да:** логиты в fp32 на CPU |

Блок (г) P-FP16-T. Это стандартный рецепт AMP, так же сделано в нашем порте `src/casmi/e1/train.py:374, :404–408`:
```python
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)                                     # C12R-FP16: unscale before the clip
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if torch.isfinite(gn):
        scaler.step(opt)
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_mul_(ema_p, d); torch._foreach_add_(ema_p, mod_p, alpha=1 - d)
    else:
        print(f'non-finite grad at step {step}, skipped (scale {scaler.get_scale():.3g})', flush=True)
    scaler.update()
```
- **Пропуск шага.** Логика пропуска не меняется: при нечисловой норме шаг и EMA пропускаются, как у ahmed на `:234–240`. Добавлено только `scaler.update()`: он уменьшает масштаб после inf.
- **Fused AdamW.** `scaler.step` с fused AdamW после `unscale_` передаёт оптимизатору `found_inf`.

Не патчатся (запуск без правок):
- `simulate_v1ctx.py` на GPU: его корень относительный (`:16–17`);
- `ctxlib.py`: относительный `ROOT` (`:35–39`);
- `build_feats.py`;
- `train_v4_ranker.py`: запускается с `--no_lock`, как в README.md:168;
- `extract_step20k_ema.py`;
- `03_build_spec_cache.py`;
- `dreams_model.py`.

Файлы `.sh` ahmed (`launch_sim1x.sh`, `build_sim1x_loop.sh`, `eval_sim1x.sh`) содержат Windows-пути и powershell. Их команды наш драйвер повторяет дословно (ссылки в §3).

### 2.3 Отступления от рецепта (записать в EXPERIMENTS и compliance)

| # | Отступление | Где | Почему | Чем проверяется |
|---|---|---|---|---|
| 1 | fp16 + GradScaler вместо bf16 autocast | тренер `:221` | у T4 (sm75) нет bf16 | k3: потери конечны, доля пропусков; G1 |
| 2 | Внимание в fp32 (нет `--attn_bf16`); в `bcfg` D' `attn_fp32 = True` | тренер `:51`, `:122` | fp16-рецепт ahmed для DreamsFP: под fp16 внимание в fp32 (`fpnet6.py:220–236`) | G1 |
| 3 | Валидация и Evaluator в fp16 | `traindata.py:162`, `v2lib.py:130` | то же | контроль D / A / B на T4 против `D20k_report.txt:56–63` |
| 4 | Среда: T4 и torch 2.10.0+cu128 / Python 3.12.13 (GOOD_IMAGE, `scripts/prepare_kaggle_glr.py:49`) против RTX 5090 Laptop, torch 2.14.0+cu130 / Python 3.14.5 (README.md:103, :279); LightGBM — версия образа против 4.7.0; RDKit 2026.03.3 тот же | все | Kaggle | лог версий в `manifest.json` |
| 5 | Недетерминизм GPU; LightGBM multithread (`deterministic` = 0), `--threads 4` против 12 (README.md:169, :301) | k5, k8 | ahmed тоже не побитов (README.md:301–302) | G3, G4 |
| 6 | E1-DET в движке симуляции; `PYTHONHASHSEED=0` у всех подпроцессов | `engine.py:356` | воспроизводимость между запусками; та же замена, что в c19 | G2 (число запросов) |
| 7 | (только если выбран CPU) логиты A, B, D и банка в fp32 на CPU | `simulate_v1ctx.py:139–142` | квота GPU | G2, G3 |
| 8 | Число процессов симуляции: 1–3 на кернел против 6 на одной машине у ahmed (`launch_sim1x.sh:5–11`); потоки те же — `OMP_NUM_THREADS=2` и т. д. (`launch_sim1x.sh:4`, `simulate_v1ctx.py:134`) | k6 | 4 vCPU | выборки зависят только от `(seed, sid)` (`simulate_v1ctx.py:7–8`, `:78`) |
| 9 | Вид D' считает наш скрипт (k7) вместо `ctx_addmodel.py` | — | `ctx_addmodel.py:11–13` импортирует отсутствующий `engine_v6/simulate.py`; слот 3 не читается `model_views.py:20` | GV, GV2 |
| 10 | `evalfe` без `class2_truth_g.csv` | `evalfe.py:157` | файл не опубликован | только строка `C2FAM_wt` |
| 11 | `fp_bits.npy` не пересобирается (`train_fp_raw.npy` не опубликован) | `04_make_split.py:53` | — | пин POOL |
| 12 | Кэш спектров, сплит, `np_split`, `evalq` пересобраны нашим кернелом | k2 | данные «из кода» | GS |
| 13 | `extract_step20k_ema.py` без `--check` (D' ≠ D по построению) | `:40–48` | — | своя сверка метаданных (k5) |
| 14 | (только при необходимости) `--max_minutes`, `--resume` в двух сессиях; без `--grad_ckpt` | тренер `:56`, `:155–159`, `:125` | лимит 12 ч или скорость | `args` в summary |

Неизменно: сиды (11 у D' — `:47`, `:72`, NegSampler `10_000 + seed` — `:80`; 21 у симуляции — `simulate_v1ctx.py:128`; 0–3 у ранкера), данные, гиперпараметры (`dreams_ft/logs/pilot_d1_summary.json` `args`; `fe_v4/ranker_v4b.json` `params`).

## 3. Кернелы (C)

### 3.0 Общее для всех

- **Сборщик и тип кернела.** Сборщик — `scripts/prepare_kaggle_c12r.py build <k> --user kratosyan`, результат кладётся в `artifacts/kaggle/casmi_c12r_<k>/`. Кернел — script (`run.py`, драйвер на наших модулях `scripts/c12r/*.py`, копируются в папку кернела). Метаданные — как `scripts/prepare_kaggle_ahmedsha.py:105–109`:
  - `"is_private": true`, `"enable_tpu": false`;
  - `"docker_image"` = GOOD_IMAGE (`gcr.io/kaggle-private-byod/python@sha256:37c64f7d…`);
  - для GPU — `"enable_gpu": true` и `"machine_shape": "NvidiaTeslaT4"` (как `scripts/prepare_kaggle_glr.py:556`);
  - `"enable_internet": false`, кроме k1.
- **Драйвер `run.py`:**
  1. версии в лог: python, torch, cuda, GPU (`nvidia-smi`), numpy, pandas, pyarrow, numba, lightgbm, rdkit; `os.cpu_count()`, RAM;
  2. `find_root` входов;
  3. при надобности — колесо RDK, assert `2026.03.3`;
  4. сверка пинов используемых файлов (V4B + POOL ≈ 3.4 ГБ, ≈ 25–40 с: у `casmi-ahmed-sha` 11.2 ГБ заняли 78.6 с);
  5. раскладка `R` и патчи (§1.2, §2);
  6. шаги — подпроцессами с `cwd=R` и env `C12R_ROOT=R PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8` (+ потоки, как у ahmed), с `timeout` (свой бюджет стены);
  7. лог каждого шага — в `/kaggle/working/out/logs/<шаг>.log` и в stdout;
  8. в конце — `out/gates.json` и `out/manifest.json` (входы и sha, патчи до и после, команды, версии, тайминги).
  - Исключение ловится: печатается `C12R ERROR` и трассировка, кернел завершается с кодом 0, чтобы вывод сохранился.
- **Публикация и ожидание** (вызовы Kaggle — последовательно):
  ```bash
  cd /home/ashot/Documents/casmi/Enveda-CASMI-2026
  .venv/bin/python scripts/prepare_kaggle_c12r.py build k1 --user kratosyan
  .venv/bin/kaggle kernels push -p artifacts/kaggle/casmi_c12r_k1
  # фоном (run_in_background), новая папка на каждый выход; качает только .log/.json/.txt:
  bash $S/wait_kernel.sh kratosyan/casmi-c12r-dreams-ckpt $S/c12r/k1_out_v1
  ```
  Перед push GPU-кернела — протокол слотов §5.2.

### 3.1 k1 `casmi-c12r-dreams-ckpt` — чекпойнт DreaMS (шаг 1)

- **Устройство:** CPU, интернет **включён** (только здесь).
- **Входы:** MIR — только для сверки. Кода ahmed нет.
- **Команды** (`run.py` без сторонних модулей, `urllib` / `hashlib`):
  1. `GET https://zenodo.org/api/records/10997887`: метаданные той же записи. Это единственный способ узнать md5, у ahmed он не записан (README.md:110 и :290). Берём запись `ssl_model.ckpt`: `size`, `checksum` (`md5:…`), ссылку на файл.
  2. Assert `size == 1392710212` (README.md:109).
  3. Потоковая загрузка в `/kaggle/working/ssl_model.ckpt`, sha256 и md5 считаются на лету; до 3 попыток при сетевой ошибке.
  4. Assert `sha256 == 4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef` (README.md:109), `md5 ==` md5 Zenodo, размер.
  5. sha256 копии MIR — в отчёт; равенство ожидается, но не обязательно.
  6. Запись `ssl_model.ckpt.sha256`, `PROVENANCE.txt`: Zenodo 10997887, CC BY 4.0, Bushuiev et al., Nat Biotechnol 2025; github.com/pluskal-lab/DreaMS (MIT); дата; URL.
- **Выход:** `ssl_model.ckpt` (1.39 ГБ, остаётся на Kaggle), `PROVENANCE.txt`, `k1_report.json`.
- **Время:** 5–15 мин.
- **Ворота GD:** размер, sha256 и md5 равны. Иначе файл удаляется до конца прогона, отчёт `GD FAIL`, дальше не идём.
- **Отказ:** сеть или 5xx — повторить push позже (не чаще раза в 30 мин). Несовпадение sha — стоп и вопрос пользователю: ahmed пишет, что размер и MD5 совпали с Zenodo (README.md:110).

### 3.2 k2 `casmi-c12r-speccache` — кэш спектров, сплит, наборы оценки из кода (решение по SC)

- **Устройство:** CPU, без интернета.
- **Входы:** COMP, TC, SC, POOL, RDK.
- **Команды** (`cwd=R`):
  1. `python scripts/03_build_spec_cache.py`: `build_spec_cache('data/train.parquet', 'work')` (`03:7` → `casmi/build.py:48–93`, чистка `0.001 / 512 / 2.0`, `:68`). Нужен `work/train_structs.parquet` (POOL; `build.py:50–53`).
  2. `python scripts/04_make_split.py` с P-SPLIT. rng 2026, фолды np (все 250) / nplib 3000 / syn 1500 / plusk 600 / twin (`04:27–51`, README.md:249–255). Печатает `fold.value_counts()` (`:50`).
  3. `python work/analysis/fpnet_v2/np_split.py` с P-ROOT-NS. Ожидается 250 структур, `dev` 125 / `lock` 125; на нём проверяется RDKit-сборка.
  4. `python work/analysis/fpnet_v2/evalsets.py` с P-ROOT-ES. rng 2027; ожидается 15 517 запросов: np merged 380 / single 1184, nplib 3818 / 8673, npo 466 / 996 (данные TC `evalq.parquet`, прочитаны локально как таблица).
  5. Скрипты 3–4 отказываются перезаписывать выход (`np_split.py:19–21`, `evalsets.py:19–21`), поэтому их parquet из TC в `R` не копируются и сверяются потом.
  6. Сверка (наш `speccache_cmp.py`):
     - sha256 каждого файла против SC, TC и `docs/README.md` SC;
     - для `.npy` — побайтное равенство;
     - для `.parquet` — `pyarrow`: схема плюс `DataFrame.equals` после чтения обоих. sha parquet может отличаться из-за метаданных `created_by` / pandas, поэтому он только в отчёте.
- **Выход:** `work/{spec_off,spec_mz,spec_it}.npy`, `spec_meta.parquet`, `split.parquet`, `np_split.parquet`, `evalq.parquet` (≈ 1.15 ГБ) и `speccache_report.json`. Локально из отчёта — `scripts/ahmed_speccache_sha.json` (`release`, как в `prepare_kaggle_ahmedsha.py`).
- **Время:** 10–20 мин. Сама сборка кэша в c19 заняла ≈ 82 с (лог c19, `rg 20 … 82s`; итог `spectra 2539608 peaks 133228108 sid<0: 0 nm nan: 339`).
- **Ворота GS:**
  - (а) три `.npy` побайтно = SC;
  - (б) содержимое `spec_meta` и `split` = SC;
  - (в) `np_split` и `evalq` = TC;
  - (г) счётчики: 2 539 608 спектров, 133 228 108 пиков, 339 `nm nan`, фолды как в README.
- **Решение.**
  - Всё прошло → «кэш, сплит и наборы оценки воспроизведены кодом ahmed»; дальше все кернелы берут **выход k2**, SC больше не монтируется.
  - Отличие только в sha parquet при равном содержимом → то же.
  - Отличие содержимого → стоп и разбор: какой столбец, какие строки. Это вопрос F5. Сплит обязан быть **одним и тем же** в k5 и k6, иначе D' увидит структуры фолдов симуляции.

### 3.3 k3 `casmi-c12r-probe-fed` — пробник fe_D' (шаг 2)

- **Устройство:** GPU T4, без интернета.
- **Входы:** TC, POOL, V4B (`fe_A`, `fe_B`, `fe_D` — контроль), RDK (не обязателен), `kernel_sources`: k1, k2.
- **Команды** (`cwd=R`, `C12R_ROOT=R`):
  1. **P1 (рецепт)**: `python work/analysis/dreams_ft/review_fixes/train_dreams_fp.py --name probe_p60 --steps 300 --bs 128 --n_peaks 60 --grad_ckpt --no_save --log_every 50 --val_every 300 --mem_cap_gb 9`. Флаги — по README.md:91–92, без `--attn_bf16`. `--save_every` не нужен из-за `--no_save`, `final_eval` при `--no_save` не идёт (`:296`).
  2. **P2 (только скорость и память)**: то же, `--steps 100 --val_every 0` и **без** `--grad_ckpt`.
  3. **Контроль харнесса G1** (наш `g1_eval.py`):
     - `Data('cuda', K=63, seed=11, holdout_folds=HOLD_FOLDS)` (`traindata.py:11`), затем `v2lib.Evaluator(D, 'cuda').run(models)` (`v2lib.py:104–184`);
     - FPNet — `casmi.fpnet.load_model` (`casmi/fpnet.py:180`); DreamsFP — `dreams_model.load_dreams_fp` (`dreams_model.py:600–601`), затем внимание в fp32: `m.backbone.cfg.attn_fp32 = True` и `att.fp32 = True` для каждого слоя, как `fpnet6.apply_dreams_recipe` под fp16 (`fpnet6.py:220–236`);
     - наборы: A, B, A+B, D, A+B+D (логит-сумма, `v2lib.py:121–134`).
- **Выход:** логи, `probe_summary.json` (спектров в секунду — медиана строк `step … spec/s` после шага 100; maxmem; число `non-finite grad`; VAL), `g1_control.json`.
- **Время:** ≈ 0.4 T4-ч: раскладка и `Data` ≈ 5 мин; P1 при 150–300 спектрах/с ≈ 2–4 мин плюс VAL; P2 ≈ 1–2 мин; контроль 5 × 15 517 запросов ≈ 5 мин.
- **Ворота GP1:**
  - (а) **паритет строк лога с `dreams_ft/logs/pilot_d1.txt:1–5`**:
    - `[Data] train spectra 2,409,534 groups 364,451 pool 710,701 nbits 10226`;
    - `positives 268,839 … 2,409,534 spectra`;
    - `val: np-dev 636 spectra, nplib 2000`;
    - `[dreams] loaded 64 tensors (95.55M params) … missing 0, unexpected 0 … step 71500`;
    - `params 121.6M (backbone 95.5M)`, `attn fp32 True`;
  - (б) потери конечны, пропусков `non-finite grad` ≤ 10 и ни одного после шага 100 (разогрев GradScaler);
  - (в) ≥ 150 спектров/с (план §3, шаг 2), maxmem ≤ 9 ГБ;
  - (г) контроль: |метрика − эталон| ≤ 0.003 по `np_merged` и `nplib_single` для A, B, D, A+B, A+B+D. Эталоны (`D20k_report.txt:56–63`, query-level): np merged A 0.6144 / B 0.6245 / D 0.6369 / A+B 0.6309 / A+B+D 0.6436; nplib single 0.6904 / 0.6919 / 0.6798 / 0.6980 / 0.7059. `[Evaluator] 15517 queries, 3247 windows` (`check_D20k.log:2`).
- **Решения:**
  - (в) < 150 → если P2 ≥ 1.25 × P1 и maxmem P2 ≤ 12 ГБ, k5 без `--grad_ckpt` (отступление 14: численно эквивалентно, RNG чекпойнтинга сохраняется). Иначе k5 как есть, если ≥ 80 спектров/с (20k × 128 / 80 = 8.9 ч); при < 80 — две сессии с `--resume` (§3.5).
  - (г) не прошёл (сдвиг fp16 против bf16 > 0.003) → G1 считается относительно: D' ≥ D@T4 − 0.010 по тем же метрикам, сдвиг записать.
  - (а) или (б) провалены → стоп, разбор (рецепт или данные расходятся).

### 3.4 k4 `casmi-c12r-probe-sim` (GPU) и k4c `casmi-c12r-probe-sim-cpu` (CPU) — пробник симуляции (шаг 2)

- **Устройство:** k4 — GPU T4; k4c — CPU (P-CPU, `C12R_DEVICE=cpu`).
- **Входы:** TC, POOL, V4B (`fe_A`, `fe_B`, `fe_D`, `code/fe_v4/res`), RDK, k2.
- **Команды** (`cwd=R`). Env — как `launch_sim1x.sh:4`: `NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, плюс `PYTHONHASHSEED=0`. P-E1DET применён.
  - **S1:** `python work/analysis/fe_v4/simulate_v1ctx.py --out $O/sim1x/rows --ctx $O/sim1x/ctx --shard 0 --nshard 6 --max_structs 35 --part_every 10`. Сид 21, фолды и режимы — по умолчанию (`:125–131`). 35 структур ≈ 100 запросов: у ahmed ≈ 2.93 запроса на структуру, 15 701 / 5 350.
  - **S2:** два процесса одновременно, `--shard 1` и `--shard 2`, `--max_structs 35`.
  - **S3:** три процесса, шарды 3, 4, 5.
  - **k4c:** только S1 и S2 с `--max_structs 15`.
  - **B1** (только k4): `FE_SIM=$O/sim1x/rows FE_CTX=$O/sim1x/ctx FE_FEATS=$O/sim1x/feats python work/analysis/fe_v4/build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet --procs 3` (`build_sim1x_loop.sh:5–6, :10`). Плюс `self_test()` семейства derivation (`fams/derivation.py:546`) — ожидается 0, как `assert` в c19 (`cell21_code.txt:36–39`).
  - **GV-пробник** (только k4): наш `dview.py` в режиме проверки (§3.7) на ctx S1 с моделью **D** — пересчёт слота 2 должен совпасть с записанным.
- **Выход:** `probe_sim.json`: для каждого режима число запросов, с/запрос из строк `(…s/q, ETA…)` (`simulate_v1ctx.py:205–206`), пропускная способность q/ч на кернел; RAM и GPU-память (`nvidia-smi`); мс/запрос build_feats; GV.
- **Время:** k4 ≈ 0.5–0.7 T4-ч; k4c ≈ 1–2 ч CPU.
- **Ворота GP2:**
  - (а) строки инициализации = `v1fe_sim1x/log_0.txt:1–4`: `[Library] 2,539,608 spectra, 275,810 structures, 133,228,108 peaks`, `[Pool] 710,701 structures, nbits 10226, frag yes`, `[Engine] reps 445,686`, `[sim1x] shard 0: 892 structures, … seed 21`. Шарды 1–3 — 892 структуры, 4–5 — 891 (`log_*.txt:4`);
  - (б) без исключений, `done shard`;
  - (в) build_feats без `non-finite` (`build_feats.py:47–49`), `self_test == 0`;
  - (г) GV: max|dz| ≤ 2 ulp fp16 (≤ 0.25 при |z| < 256; `check_D20k.log:5` даёт absmax 229). Ожидание — 0.
- **Решение по устройству и упаковке шардов** (вход в §3.6). r_N — суммарная пропускная способность (q/ч) при N процессах. Часов на кернел при N шардах: H_N = 2 617·N / r_N + 0.3 (раскладка; 2 617 — средний шард, 15 701 / 6). GPU-итог = ⌈6/N⌉ · H_N.
  - **По умолчанию — GPU** (рецепт ahmed: fp16 «Kaggle T4 precision», `simulate_v1ctx.py:7, :29–31`), с N, дающим минимальный итог при H_N ≤ 10.
  - **CPU** — только если GPU-итог > 12 T4-ч **или** квоты до 07.11 не хватает. Тогда все 6 шардов на CPU (смешивать устройства нельзя), отступление 7 записать (вопрос F2).
  - Пример. При 2.5 с/запрос на одном процессе H_1 ≈ 2.1 ч и 6 кернелов ≈ 12.6 T4-ч. При r_2 ≈ 1.6·r_1 H_2 ≈ 2.9 ч и 3 кернела ≈ 8.7 T4-ч.

### 3.5 k5 `casmi-c12r-fed` — fe_D' 20k, EMA шага 20 000, G1 (шаг 3a)

- **Устройство:** GPU T4.
- **Входы:** TC, POOL, V4B (`fe_A`, `fe_B`, `fe_D` — контроли G1), k1, k2.
- **Команды** (`cwd=R`):
  1. Обучение — команда README.md:91–92 без `--attn_bf16`. Без `--grad_ckpt`, только если так решил k3:
     ```
     python work/analysis/dreams_ft/review_fixes/train_dreams_fp.py --name pilot_d1 --steps 20000 --bs 128 --n_peaks 60 \
            --grad_ckpt --save_every 4000 --final_eval --mem_cap_gb 9
     ```
     - По умолчанию (`:36–65`; сверено с `pilot_d1_summary.json` `args`): seed 11, lr 3e-5 / 3e-4, `llrd` 1.0, wd 0.01 / 0.05, warmup 1000, `lr_end` 0.05, K 63, `lam` 1.0, `mu` 0.1, `merge_p` 0.5, EMA 0.999, `neg_arm control`, `dropout` 0.1, `val_every` 2000, `kill_step` 10000, `kill_np_dev` 0.53, `log_every` 200.
     - Имя `pilot_d1` сохраняем, чтобы пути `ckpt/pilot_d1.pt` и `ckpt/pilot_d1_last.pt` совпали с ожиданиями `extract_step20k_ema.py:27–28`.
     - Правило остановки: на первой валидации на шаге ≥ 10 000, если np-dev < 0.53 (`:269–273`, ревизия `review_fixes`).
     - `_last.pt` пишется на шагах, кратных 4000, в том числе 20 000 (`:274–276`).
  2. EMA шага 20k: `python work/analysis/dreams_ft/extract_step20k_ema.py --run_dir work/analysis/dreams_ft --name pilot_d1 --out work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt` (`:13–14`, **без** `--check`). Assert `last['step'] == 20000` (`:30`).
  3. Своя сверка метаданных с V4B `fe_D.pt`:
     - `arch`, `step`, `nbits`, `fcfg` и имена тензоров равны;
     - `bcfg` отличается **только** `attn_fp32` (True против False);
     - `args` — только `attn_bf16` (+ `grad_ckpt` / `max_minutes` / `resume`, если меняли);
     - печатаются нормы разностей тензоров.
     - Загрузка — `torch.load(..., weights_only=False)` внутри кернела, функцией ahmed. Локально чекпойнты не открываем.
  4. G1: `g1_eval.py` (как в k3) на D', A+B+D', D, A+B+D, A, B, A+B.
- **Выход** в `/kaggle/working/out/`:
  - `fe_Dp.pt` (копия `s2/pilot_d1_step20k_ema.pt`, ≈ 486 МБ);
  - `ckpt/pilot_d1.pt` (лучший EMA);
  - **`ckpt/pilot_d1_last.pt`** (≈ 2 ГБ: model, EMA, opt). Публикуем его, чтобы EMA можно было переизвлечь: у ahmed этого не было (README.md:288–289);
  - `evals/pilot_d1.parquet` (`final_eval` на лучшем);
  - `logs/pilot_d1_summary.json`, `runs.jsonl`;
  - `g1.json`, `meta_cmp.json`, `manifest.json`.
- **Время:** 20 000 × 128 = 2.56 млн спектров. При 150–300 спектрах/с — 2.4–4.7 ч, плюс 10 VAL и `final_eval` (≈ 10–15 мин), плюс раскладка и G1 (≈ 15 мин): **3–5.5 T4-ч**. У ahmed — 6 311 с при 405.6 спектрах/с (`pilot_d1.txt:118`).
- **Лимит 12 ч.**
  - Если k3 дал ≥ 80 спектров/с — укладываемся.
  - Иначе `--max_minutes 600 --resume`: вторая сессия `casmi-c12r-fed-r` подключает выход первой как `kernel_source`, копирует `ckpt/pilot_d1_last.pt` в `R` и продолжает (`:155–159`; с P-FP16-T восстанавливается и масштаб GradScaler). В `args` попадут `max_minutes` / `resume` — отступление 14.
- **Ворота G1** (план §3, шаг 3a):
  - (а) правило 10k не сработало: np-dev ≥ 0.53 (у ahmed 0.5945, `pilot_d1.txt:60`);
  - (б) D' `np_merged` ≥ 0.627 (D 0.6369, `check_D20k.log:6`);
  - (в) D' `nplib_single` ≥ 0.670 (0.6798);
  - (г) A+B+D' `np_merged` ≥ 0.634 (0.6436, `check_D20k.log:9`).
  - Пороги относительные, если не прошёл контроль GP1(г).
  - Только отчёт: парные разности D' − D на T4; `steps_done` = 20 000; пропусков < 0.1% шагов.
- **Отказ** (план, риск 2):
  - (а) провалено → один повтор с lr головы и основы × 0.5 **или** `GradScaler(init_scale=2**12, growth_interval=4000)`. Выбор по логу: много пропусков → масштаб; потеря растёт → lr. Отступление записать.
  - Второй провал → c12-R только по ранкеру (R0 с D ahmed) — частичный допуск, записать.
  - (б)–(г) провалены при пройденном (а) → разбор: сравнить кривую VAL с `pilot_d1.txt` (по шагам 2000–20000); решение — за пользователем.

### 3.6 k6 `casmi-c12r-sim-s{K}` — симуляция sim1x, 6 шардов, D = fe_D ahmed (шаг 3b)

- **Устройство:** по решению k4 / k4c (по умолчанию GPU T4).
- **Упаковка.** N ∈ {1, 2, 3} шардов на кернел, одновременными процессами. Slug: `casmi-c12r-sim-s0` … `-s5` (N = 1), `-s01`, `-s23`, `-s45` (N = 2), `-s012`, `-s345` (N = 3).
- **Входы:** TC, POOL, V4B (`fe_A`, `fe_B`, `fe_D`), RDK, k2.
- **Команда на шард s** (дословно `launch_sim1x.sh:4–9` с нашими путями вывода; P-E1DET; `PYTHONHASHSEED=0`):
  ```
  NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0 \
  python work/analysis/fe_v4/simulate_v1ctx.py --out /kaggle/working/out/sim1x/rows --ctx /kaggle/working/out/sim1x/ctx \
         --shard s --nshard 6
  ```
  - Сид 21, фолды `np,nplib,syn,plusk`, режимы `c1,c2,c3`, банк `work/fpnet_a.pt` — по умолчанию (`:125–131`; README.md:141–147).
  - Виды A / B / D — `MODELS_FE` (`:36`), D = ссылка на V4B `fe_D.pt`.
  - Драйвер запускает N таких процессов с паузой 15 с (`launch_sim1x.sh:11`), каждый под `timeout` (бюджет стены 11 ч минус раскладка).
- **Выход** (`/kaggle/working/out/sim1x/`):
  - `rows_s_pNNN.npz` и `_meta.parquet` — части, каждые 40 структур (`:161–170`, `--part_every` по умолчанию 40);
  - `ctx/ctx_s{s}_cNNN.pkl`;
  - `rows_s_done_sids.txt`;
  - в конце — `rows_s.npz` и `rows_s_meta.parquet` (`:207–219`);
  - `shard_report.json`: число запросов, `has_truth`, строк; первая строка лога.
  - Объём — ≈ 1.5–2 ГБ на шард, в основном ctx: виды A / B / D — 3 × (n_s + n_m) × 10 226 × 4 Б ≈ 0.7 МБ на запрос.
- **Время.** Пример: 2 617 запросов × 2–4 с ≈ 1.5–3 ч на шард при одном процессе. Точно — по k4. Лимит 12 ч не превышается при H_N ≤ 10.
- **Продолжение при обрыве.** Симуляция возобновляемая (`:151–156`). Кернел `casmi-c12r-sim-s{K}-r` подключает выход прерванного, копирует части и `done_sids` в `out/sim1x/` и продолжает. Выборки не зависят от того, где оборвалось (`default_rng([seed, sid])`, `:78`).
- **Ворота G2** — по каждому шарду и по сумме в k8:
  - (а) строки инициализации, как GP2(а);
  - (б) запросов **ровно 15 701** в сумме. Шарды 3 и 4 — 2 607 и 2 595 (`log_3.txt:94`, `log_4.txt:94`); у остальных шардов ahmed были перезапуски, точных чисел нет. При другом банке ahmed повторил все 15 701 выборку с теми же `n_cand` и `has_truth` (`fe_v4/after_sim1x_d2.log:1`). Допуск плана ±0.5%;
  - (в) `has_truth` 11 086 ± 0.5%;
  - (г) строк в группах с истинной 1 204 705 ± 0.5% (README.md:174–175; `ranker_v4b.json` `n_groups` / `n_rows`).
  - (б) не точно, но в пределах ±0.5% → прошло, расхождение разобрать. Кандидаты: E1-DET, `len(C.pid) == 0` (`:184`), `ok` аддуктов (`:91`).

### 3.7 Шаги 4–6 (контур)

**k7 `casmi-c12r-dview` — вид D' (GPU T4, ≈ 0.3–0.6 T4-ч).**
- **Входы:** TC, POOL, V4B (`fe_D` — для GV, `code/fe_v4/res`), k2, k5 (`fe_Dp.pt`), все k6.
- **Наш `dview.py`** импортирует функции ahmed:
  1. `ctxlib.load_meta_all()` при `FE_SIM` = собранный префикс строк (`ctxlib.py:273–301`);
  2. для каждого `ctx_*.pkl` (`pickle.load` внутри кернела, это наш же выход) и каждой записи: `qidx` из meta → `simulate_v1ctx.Ctx.spectra(qidx)` (`:115–120`) → `ctxlib.Resources.prepare` с `max_query_spectra = 16` (`ctxlib.py:119–129`; `EngineCfg`, `engine.py:38`) → `v1engine.v6_items(prep)` (`:47–70`) → `fpnet6.ModelBank([fe_Dp.pt], 'cuda').logits_el_each(items_s / items_m)` (`fpnet6.py:270`). Это ровно путь `V1FE.context` → `model_views` (`v1engine.py:87–117`);
  3. в записи заменяются `z_s[2]`, `el_s[2]`, `z_m[2]`, `el_m[2]`; временный `ctx_Dp` пишется по шардам в `/tmp`, `mtime` сдвигается на 2 мин назад (`ctx_files` требует > 60 с, `ctxlib.py:327–329`; `build_feats.py:69`);
  4. `FE_CTX=<tmp> FE_FEATS=/kaggle/working/out/feats_Dp python work/analysis/fe_v4/build_feats.py --fams model_views --procs 3`;
  5. tmp удаляется.
- **Ворота GV:** на первых 2 файлах каждого шарда тот же пересчёт с **D** даёт max|dz| ≤ 2 ulp fp16 (аналог `--check_slot 2`, `ctx_addmodel.py:49–50`).
- **Ворота GV2:** признаки `model_views` из ctx с пересчитанным D равны признакам из исходного ctx (max|Δ| ≤ 1e-6).
- **Выход:** `feats_Dp/model_views/*.npz` (≈ 150 МБ), `gv.json`.
- Если симуляция шла на CPU, k7 тоже на CPU, иначе GV не сойдётся по точности.

**k8 `casmi-c12r-rank` — признаки, ранкеры, G3 / G4 (CPU, ≈ 3–4 ч).**
- **Входы:** TC, POOL, V4B (`ranker_v4b.pkl`, `res`), k2, все k6, k7.
- **Сборка.** `R/work/analysis/v1fe/sim1x/` — ссылки на `rows_s.npz` и `rows_s_meta.parquet` всех шардов (только объединённые файлы: `_shards` берёт `_(\d+)\.npz$`, `ctxlib.py:278–283`) и `ctx/` — ссылки на все `ctx_s*_c*.pkl`.
- **Сумма G2.**
- **Признаки R0:** `FE_SIM=…/rows FE_CTX=…/ctx FE_FEATS=…/feats build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet --procs 3` (`build_sim1x_loop.sh:5–6, :11`; у ahmed 194–308 мс на запрос на процесс, `build_sim1x_loop_day1.log`).
- **`feats_Dp/`** — ссылки на `ids`, `derivation`, `frag2`, `analog_struct`, `fragnet` из `feats/` плюс `model_views` из k7. Только `model_views` читает `z_s` / `z_m`: grep по `fams/*.py`, `model_views.py:16–67`.
- **G3** (`evalfe.py`, P-EVALFE, `--threads 4`):
  - `--bag 3 --fams derivation,frag2,analog_struct,model_views --only $(cat v4_only.txt) --tag v1_all4_b3` и `… ,fragnet --only $V4,<все fragnet:…> --tag v1_all5_b3` (`eval_sim1x.sh:7–12`);
  - то же с `FE_FEATS=feats_Dp` → `v1_all5_b3_Dp`;
  - v4b-набор: `--fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat v4b_only.txt)" --bag 3` (`after_sim1x_d2.sh:15`) на `feats` и `feats_Dp`.
- **Ранкеры:** `train_v4_ranker.py --no_lock --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat v4b_only.txt)" --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 4 --out out/ranker_R0.pkl` (README.md:166–171); `FE_FEATS=feats_Dp` → `ranker_R1.pkl`. Ожидается `groups 11086 … features 160` (`train_v4_ranker.py:49`).
- **G4:** предсказания `ranker_v4b.pkl` (dict со строками бустеров, `engine_v6_casmi/ranker.py` `RankerBag.save/load`) и R0 на одних строках. Строки собираются как `train_v4_ranker.py:43–48`, MRR — `evalfe.rr_groups` (`:45–54`); плюс согласие топ-1.
- **Ворота G3:**
  - `v1_all5_b3` «all / ALL»: base 0.9051 ± 0.003, new 0.9171 ± 0.003 (`v1fe_sim1x/eval/v1_all5_b3.json`);
  - R1 − R0 (`v4b`, new на `feats_Dp` минус на `feats`, парно по группам) ≥ −0.003.
- **Ворота G4:** |MRR(R0) − MRR(v4b)| ≤ 0.003, согласие топ-1 ≥ 95%. Оговорка: обе модели видели эти запросы (in-sample). Чистая версия — мини-симуляция с сидом 22 на ≈ 300 структурах (опционально).
- **Отказ.**
  - G3 base вне допуска → дрейф среды: LightGBM, E1-DET или данные; разбор по фолдам.
  - base в норме, а new нет → семейства или `res`.
  - G4 → сравнить по режимам c1 / c2 / c3.

**Шаг 5 — флаг сборщика.**
- Наш датасет `kratosyan/casmi-c12r-v4b` в формате V4B:
  - `MANIFEST.json` с sha всех файлов; `fe_models` — `fe_A.pt` и `fe_B.pt` (ahmed, пины), `fe_Dp.pt` (наш); `families`; `ranker` = `ranker_R1.pkl`;
  - `NOTICE`: MIT ahmed + CC BY 4.0 DreaMS.
- Флаг `--v4b-own` в `scripts/prepare_kaggle_e006.py` правит ячейку 8 (поиск V4MOD и сверка MANIFEST, `cell08_code.txt:193–205`), ячейку 21 (`MAN['fe_models']`, `MAN['ranker']`, `cell21_code.txt:35, :40`) и ячейку 0 (заметка и атрибуция).
- Проверка сборщика: пути к `fe_D.pt` и `ranker_v4b.pkl` ahmed недостижимы (AST-скан).
- Тест `test_c21_diff_vs_c20`: отличаются только ячейки 0, 8, 21 и `dataset_sources`.

**Шаг 6 — c21 = c20 + `--v4b-own`.**
- Коммит (≈ 0.5 T4-ч).
- **G5:** без ошибок; `AHMED-SHA OK`; E1-DET в логе; MANIFEST наш; f₁₂ и смена топ-1 против c20 — в отчёт.
- Карточка в EXPERIMENTS — до сабмита.
- Вето по классу (a): Δ > −0.020 → принять (полоса −0.020…−0.004 тоже принимается, с пометкой); Δ ≤ −0.020 → вето, разбор и сабмит варианта R0 (план §3, шаг 6; §4.3).
- Псевдотест для сборки от c19 недоступен (`--pseudo` запрещён с `--n1a` / `--own-ice` / `--e1-det`, `scripts/prepare_kaggle_e006.py:5403, :5418, :5430`).

## 4. c20 = c19 + A4R (D)

1. **Строка линии** в `tests/test_prepare_e006.py` после `:5692`:
   ```python
   # c20 = c19 + A4R (голос OURS — модель из выхода нашего кернела casmi-train-a4ptrain, 15.10, лог есть); отличия — test_c20_diff_vs_c19
   E006_LINE["c20"] = (E006_LINE["c19"][0] + ["--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain"],
                       "e006_c20_kernel", "casmi26-e006-c20")
   ```
2. **Тест `test_c20_diff_vs_c19`** (по образцу `test_c19_diff_vs_c18`, `:6801–6830`):
   - число и типы ячеек равны;
   - отличаются только ячейка 0 (атрибуция: `A4R` и «the output of our training notebook casmi-train-a4ptrain», `scripts/prepare_kaggle_e006.py:5693–5694`) и ячейка OURS (`MODEL = 'A4R'`, блок `OURS_KERNEL_LINK` перед `OURS_KERNEL_AT`, `:453–464`, `:5505–5508`), плюс, если сборщик так делает, ячейка кредитов;
   - `kernel_sources` = `["kratosyan/casmi-train-a4ptrain"]` + источники c19 (`:5785`);
   - проходят `check_e1_det`, `check_pin_ahmed_sha`, `check_own_ice`, `check_own_gl`.
   - Если какая-то проверка отвергает новый `kernel_source`, правится её allowlist; это отдельная строка в коммите.
3. **Сборка, тесты, коммит:**
   ```bash
   cd /home/ashot/Documents/casmi/Enveda-CASMI-2026
   .venv/bin/python $S/build_line.py c19 casmi26-e006-c20 e006_c20_kernel --ours-model A4R --ours-kernel casmi-train-a4ptrain
   .venv/bin/python -m pytest tests/test_prepare_e006.py -q -k "c20 or c19 or e006_line"   # затем весь набор
   ```
   Коммит в git: собранная папка и тесты. Затем push кернела (GPU, ≈ 0.5 T4-ч: c19 шёл 1 768 с) по протоколу слотов §5.2 и фоном `bash $S/wait_kernel.sh kratosyan/casmi26-e006-c20 $S/c20_out_v1`.
4. **Офлайн f** (только на смоук-молекулах коммита):
   - `.venv/bin/python -I $S/aa_tools/compare_aa.py $S/c19_out_v2 $S/c20_out_v1`. Ожидаются DIFF в `ours_lists*.json`; в списке MUST-EQUAL они стоят для A/A, здесь это и есть правка. Всё прочее в MUST-EQUAL (`gl_*`, `n1_*`, `eng_lists.json`, `pc_lists.json`) должно быть SAME;
   - `submission.csv` обоих (≈ 0.5 МБ, правило 8 соблюдено) — каждый в новую папку: `kaggle kernels output kratosyan/casmi26-e006-c19 -p $S/c19_sub --file-pattern 'submission\.csv$'` (последняя версия = v2, побайтно равна v1, EXPERIMENTS §48), то же для c20;
   - **f₁₂** = число из 12 `processed_ids` (`experiment_audit_factorial.json`), у которых итоговый список (строка `submission.csv`) отличается; f₁₂-top1 — смена первого;
   - механизм: `ours12` и `ours12-top1` — смены списка OURS (`ours_lists.json`); `ours_gap_rows` (в c19 — 1).
5. **Правило:**
   - **f₁₂ ≥ 1** → карточка §50 в EXPERIMENTS **до** сабмита. Поля по c-line-plan §1:
     - механизм: допуск, A4P обучен локально, а `ltr.py` правился (compliance-10-15 O-2); A4R — тот же рецепт на Kaggle;
     - класс (a);
     - f₁₂, σ_Δ ≈ 0;
     - порог Δ ≥ −0.004 (план §4.3);
     - вход `casmi-train-a4ptrain` — наш, ДОПУСК.
     
     Затем сабмит с описанием, начинающимся с `c20 `, и `bash $S/wait_score.sh "c20 "` фоном; итог записать.
   - **f₁₂ = 0** → не сабмитить. Отчёт пользователю: f₁₂, ours12, `ours_gap_rows`; варианты по возражению 9 (вопрос F1). Сборку и тесты всё равно закоммитить: c20 — база для c21.

## 5. Квота, слоты, порядок (E)

### 5.1 Цена по кернелам

| Кернел | Устройство | T4-ч | CPU-ч | Неделя |
|---|---|---|---|---|
| c20 коммит | GPU | ≈ 0.5 | — | до 31.10 |
| k1, k2 | CPU | — | ≈ 0.5 | до 31.10 |
| k3 | GPU | ≈ 0.4 | — | до 31.10 |
| k4 / k4c | GPU / CPU | ≈ 0.6 | 1–2 | до 31.10 |
| k5 | GPU | 3–5.5 | — | до 31.10 (старт ≤ 30.10 12:00 UTC); иначе после сброса |
| k6 (6 шардов) | GPU (по умолчанию) | 5–12 (по k4) | 0 (или 25–50 при CPU) | после 31.10, старт ≤ 07.11 |
| k7 | GPU | 0.3–0.6 | — | после k5 и k6 |
| k8 | CPU | — | 3–4 | после k7 |
| c21 коммит | GPU | ≈ 0.5 | — | 07–14.11 |
| (опц.) c12-pseudo | GPU | 2.5–5 | — | по желанию (план §3, шаг 6) |

- **На этой неделе c12-R берёт ≤ 7.5 T4-ч** из ≈ 15 оставшихся. Остальное — под ARC и #5.
- **Неделя 31.10–06.11:** k6 + k7 + c21 ≈ 6–13 из 30 T4-ч, остальное — #5 (план §5).
- **Сессии 2×T4 могут считаться вдвое** [?] (F4). Тогда все GPU-строки ×2, и k6 переезжает на CPU по правилу §3.4.

### 5.2 Протокол слотов (правило: ≤ 2 GPU-сессии на аккаунте, ARC-кернелы тоже в счёт)

1. **Перед каждым push GPU-кернела** — статусы по одному, с паузой 30 с: `.venv/bin/kaggle kernels status kratosyan/arc-agi-3-lalalia-memory-fork`, затем `…/arc-agi-2-boyko-dualpass-fork`, затем наши GPU-кернелы в работе. Сами ARC-кернелы не трогать, только читать статус.
2. Если в работе (RUNNING / QUEUED) два и больше — фоновый цикл с `sleep 600` и повтором проверки.
3. Если push ответил `Maximum batch GPU session count` — тот же цикл, повтор push через ≥ 10 мин.
4. Ожидание завершения — только `wait_kernel.sh` фоном (опрос раз в 120 с); без ручного поллинга.
5. Пока ARC-кернелы идут, у c12-R одновременно не больше одного GPU-кернела. Когда они простаивают, в два слота идут k5 и шард k6.

### 5.3 Порядок

| Когда | Что | Условие перехода |
|---|---|---|
| 27–28.10 | Ранбук в git. `scripts/ahmed_tc_sha.json` из `$A` (sha 363 файлов, чтение без исполнения). `scripts/prepare_kaggle_c12r.py` (k1–k5) и `scripts/c12r/*.py` + `tests/test_prepare_c12r.py` (патчи: ровно одно вхождение, `ast.parse`, метаданные `is_private`, GOOD_IMAGE, `machine_shape`, slugs). c20: строка линии, тест, сборка | тесты зелёные |
| 28.10 | push k1 → k2 (CPU, по очереди); push c20 (GPU, §5.2) | — |
| 28–29.10 | По GD и GS — k3 (GPU) и k4c (CPU); после k3 — k4 (GPU). c20: f₁₂ → сабмит или отчёт (§4) | GP1, GP2 |
| 29–30.10 | k5 (GPU, 3–5.5 ч) | G1 |
| 30.10–01.11 | Решение по устройству k6 (§3.4). При GPU — шарды после сброса 31.10 по одному или по два слота; при CPU — все кернелы сразу (лимит одновременных CPU-сессий не проверен [?]) | G2 по шардам |
| ≤ 07.11 | Старт последнего шарда k6 (план §3, оговорка критика) | — |
| после k6 | k7 → k8 → G3 / G4 → шаг 5 (флаг, тесты) → c21 коммит (G5) → карточка → сабмит | вето класса (a) |
| ≤ 22.11 | c12-R завершён: записи в EXPERIMENTS и compliance (отступления §2.3) | — |
| ≤ 30.11 | Публичность кернелов k1–k8 и датасета `casmi-c12r-v4b` — только по явному согласию (F6) | — |

## 6. Сводка ворот

| Ворота | Где | Критерий | При провале |
|---|---|---|---|
| GD | k1 | размер 1 392 710 212, sha256 4b73da58…6fef, md5 = Zenodo | стоп |
| GS | k2 | `.npy` = SC побайтно; `spec_meta` и `split` = SC, `np_split` и `evalq` = TC по содержимому; счётчики | стоп, F5 |
| GP1 | k3 | паритет строк `pilot_d1.txt:1–5`; потери конечны; ≥ 150 спектров/с; контроль ±0.003 | §3.3 |
| GP2 | k4 | паритет `log_0.txt:1–4`; build_feats конечен; `self_test` 0; GV-пробник | §3.4 |
| G1 | k5 | 10k ≥ 0.53; D' `np_merged` ≥ 0.627; `nplib_single` ≥ 0.670; A+B+D' ≥ 0.634 | §3.5 |
| G2 | k6, k8 | 15 701 запрос (точно, допуск ±0.5%); 11 086; 1 204 705 | §3.6 |
| GV, GV2 | k4, k7 | слот 2 с D воспроизводится (≤ 2 ulp); признаки `model_views` равны | стоп |
| G3 | k8 | base 0.9051 и new 0.9171 ± 0.003; R1 − R0 ≥ −0.003 | разбор |
| G4 | k8 | \|ΔMRR(R0, v4b)\| ≤ 0.003; согласие топ-1 ≥ 95% | разбор, мини-симуляция с сидом 22 |
| G5 | c21 | коммит чистый; AHMED-SHA; E1-DET; MANIFEST наш; файлы ahmed fe_D и v4b не открываются | стоп |

## 7. Открытые вопросы к пользователю (F)

1. **c20 при f₁₂ = 0.** f считается только на 12 смоук-молекулах; голос OURS там работает у одной (`ours_gap_rows: 1`). Вероятнее всего, f₁₂ = 0. Варианты:
   - (а) по правилу не сабмитить, A4R входит в c21 — экономит сабмит; при вето c21 разделение и так даст R0;
   - (б) отдельный сабмит c20 ради чистоты протокола;
   - (в) приватный «полный видимый» прогон c19 и c20 (`SMOKE_N` = 400), чтобы измерить f на 400; ≈ 2 × 3–4 T4-ч, не на этой неделе.
   
   Рекомендация — (а).
2. **Устройство симуляции**, если GPU-итог по k4 > 12 T4-ч или квоты до 07.11 не хватает: ждать GPU (верность рецепту fp16) или CPU fp32 (отступление 7, календарь быстрее, 25–50 CPU-ч)?
3. **fragnet stageA/B и prior_tables:**
   - оставить файлы ahmed из V4B (пины; статус «условно, риск низкий»; README.md:189–220, правки после прогонов — :291–298);
   - или переобучить своими кернелами (≈ 1–2 CPU-ч, `res_fragnet.py --nspec 32000`, `priors_build.py build 30000`).
   
   Решить нужно **до k8**: в симуляции семейства не считаются.
4. **Учёт квоты 2×T4** (1× или 2× за час). Прошу посмотреть счётчик квоты на kaggle.com до и после k3 (≈ 0.4 ч). Через API этого не узнать.
5. **Если GS не пройдены** (кэш или сплит не воспроизводятся побайтно или по содержимому): брать SC ahmed как «промежуточные данные с кодом» или свою пересборку? От этого зависит, совпадёт ли сплит с тем, на котором учились модели ahmed.
6. **Публичность к 30.11:** кернелы k1–k8 и датасет `casmi-c12r-v4b` (уведомление MIT ahmed — в патчах есть его строки; атрибуция CC BY DreaMS). Нужна явная команда.
7. **Вариант R0 при вето c21** (Δ ≤ −0.020) — тоже сабмит? R0 по-прежнему зависит от «условного» fe_D ahmed. Он только разделяет вклады и в финал не годится.

## Ссылки

- **План и отчёт:** `docs/e2-recovery-plan.md` §3–§6, «Возражения критика» (9, 12); `$S/e2r/c12r-report.md`; `docs/c-line-plan-2026-10-25.md` §1; EXPERIMENTS §48–§49.
- **Код ahmed** (`$A`, MIT):
  - README.md §2.2–§2.3, §3, §4, §5;
  - `dreams_ft/review_fixes/train_dreams_fp.py`, `dreams_ft/extract_step20k_ema.py`, `dreams_ft/dreams_model.py`;
  - `casmi/traindata.py`, `casmi/build.py`, `scripts/03_build_spec_cache.py`, `scripts/04_make_split.py`;
  - `fpnet_v2/{v2lib,np_split,evalsets}.py`;
  - `fe_v4/{simulate_v1ctx,v1engine,ctxlib,build_feats,evalfe,train_v4_ranker,ctx_addmodel}.py`, `fe_v4/fams/model_views.py`, `fe_v4/*.sh`;
  - `v1fe_code_casmi/{engine,fpnet,fpnet6}.py`, `engine_v6_casmi/ranker.py`.
- **Логи и записи ahmed:**
  - `dreams_ft/logs/pilot_d1.txt`, `pilot_d1_summary.json`;
  - `dreams_ft/s2_eval/{check_D20k.log, D20k_eval_info.json, D20k_report.txt}`;
  - `v1fe_sim1x/log_*.txt`, `v1fe_sim1x/eval/v1_all5_b3.json`;
  - `fe_v4/{ranker_v4b.json, after_sim1x_d2.log, build_sim1x_loop_day1.log, eval_sim1x.log}`.
- **Наше:**
  - `scripts/prepare_kaggle_e006.py` (`--e1-det` :4421–4592, `--ours-model` / `--ours-kernel` :5106–5108 и :5505–5508);
  - `scripts/prepare_kaggle_ahmedsha.py` и `scripts/ahmed_sha.json`;
  - `scripts/prepare_kaggle_e2rows.py:66, :104–114` (RDKit);
  - `tests/test_prepare_e006.py:5671–5692, :6801`;
  - ячейки c19 `$S/e2r/c19cells/cell{08,11,20,21}_code.txt`; выход коммита c19 v2 `$S/c19_out_v2`;
  - `$S/aa_tools/compare_aa.py`, `$S/wait_kernel.sh`, `$S/wait_score.sh`, `$S/build_line.py`.
