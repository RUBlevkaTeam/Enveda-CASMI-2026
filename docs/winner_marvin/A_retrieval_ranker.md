# CASMI 2026 — разбор решения 1-го места (marvin_casmi, тег v13-winning-submission)
## Часть A: генерация кандидатов из каталога и первичное ранжирование (Stage A)

Репозиторий только для чтения: `/mnt/raid/ashot/casmi/third_party_ro/marvin_casmi`.
Ничего не запускалось — только чтение файлов (cat/sed/grep).

Все пути ниже — относительно корня репозитория. Числа — только те, что реально есть
в коде или в `results/*.md` (со ссылкой на место).

---

## 0. Что именно считается «победным путём» и где в нём Stage A

Оркестратор победного сабмита: `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py`
(kernel `v13-v8contract-cleanlib`, внутренний ярлык `full5_22_18_12_8_40_v8arm2`, ZeroSU).

Последовательность в `main()` (`casmi_arm_v13_v8contract.py:1536-1670`):

1. поиск датасетов по маркерам (`find`, строки 1542-1559): `test.parquet`,
   `casmi-assets.json` (база ассетов), `casmi-overlay.json` (оверлей W1 = Stage A код/модели),
   `casmi-writer.json` (writer-релиз: чекпойнт + аргументы стадии),
   `casmi-v8-release.json` (Stage B), `casmi-c3-v7.json` (package-v7),
   `casmi-torch.json` (рантайм), опционально `casmi-isomers.json`,
   `casmi-inverse-catalogue.json`;
2. `--commit-stub` преflight на коммит-прогонах (защита недельной GPU-квоты), на
   scoring rerun пропускается (`DEFAULT_COMMIT_STUB_ONLY = True`, строка 54);
3. **разворачивание дерева**: `shutil.copytree(overlay/"src", TREE/"src")` (строка 1595) —
   то есть исполняется именно код оверлея (`kaggle/overlay_s2o/src/casmi/...` в репо),
   а `data/` из ассетов и оверлея симлинкуется в `TREE` (1596-1605);
4. фоновая зеркализация каталога фингерпринтов (`start_mirror`, 1635) и
   isomers-стора (`mount_isomers`, 1636);
5. `harden(test, TREE/"hardened/test.parquet")` (1637) — починка схемы входа;
6. `run("casmi.data.test_set", "--src", hardened)` (1638) — конверсия test-спектров
   в корпус-формат + spectrum store + queries.parquet;
7. `mount_entropy_reference(...)` (1640) — подмонтировать подписанный Flash-Entropy
   индекс аналогов как `TREE/data/test/work/analog_index`;
8. **Stage A**: `run(writer/"w1.py", --release ... --test TREE/data/test --work TREE/writer/work ...
   -- --mode <mode> --sample ... --out TREE/writer/stage_a_submission.csv)` (1645-1660).
   Важно: CSV Stage A **не публикуется** (`stage_a_submission.csv` внутри TREE);
9. **Stage B**: `run_v8_release_stage(...)` (1663) → `scripts/v8_release/run_v8_stage.py`,
   который читает `TREE/writer/work/ranked.parquet` и `slot_fill.parquet`
   (`run_v8_stage.py:354-356`, `collect_slot_fill` 81-94) и уже он публикует
   `submission.csv` атомарно после проверки receipt (`nan_scores == 0`,
   `duplicate_metric_keys == 0`, SHA-256 и размер) — `validate_and_publish_stage_b`,
   строки 1361-1439.

Из этого следует главное для нашей части: **артефакт Stage A, который реально кормит
победный Stage B, — это `ranked.parquet`** (полный ранжированный пул с финальным
stage-2 скором W1) **плюс `slot_fill.parquet`** (табличка признаков writer-стадии).
Ответы (CSV), которые Stage A рисует сам, в победном сабмите выбрасываются.

`ranked.parquet` пишется в `kaggle/writer/w1.py:199-230` (`staged()`), колонки:
`qid, ik14, smiles, formula, score` + те из `FLAGS = ("in_pubchem","in_coconut","in_lotus","generated")`
что есть в пуле (`w1.py:61`, `w1.py:212-215`). Если колонки `generated` нет (то есть
Stage A упал до stage-1), она дописывается `False` — специальная заплатка
(`w1.py:208-211`).

Публичные LB-числа по этой линии (из логов):
- `v7-fix`/`fsi-fix` (чистый Stage A W1 + writer) — **public 0.518**
  (`results/2026-W48.md:641`, `results/2026-W48.md:95`);
- `v8-release/v1` — **public 0.526** (+0.008 к 0.518), ref 59145729 (`results/2026-W48.md:641`);
- `v13` — **public 0.529**, а контроль `v13-no-fwd5` — 0.526, Kaggle 59734098
  (`results/2026-W50.md:239`).
Private 0.509 в логах не зафиксирован (логи обрываются до оглашения private).

---

## 1. База кандидатов и ретривал

### 1.1 Что за база

`src/casmi/core/data/structure_db.py` строит `data/db/structures.parquet` из трёх источников:

- **PubChem** (`pubchem_cids`, строки 14-33): `CID-Mass.gz` + `CID-SMILES.gz` + `CID-InChI-Key.gz`;
  фильтры: `mono BETWEEN 90.0 AND 1600.0` (`MIN_MASS, MAX_MASS`, строка 11),
  формула начинается с `C%`, элементы только из `ALLOWED = (Cl|Br|C|H|N|O|P|S|F|I)` (строка 12),
  отброшены изотопно-меченые (`\[[0-9]+[A-Z]`) и смеси/соли (`strpos(smiles,'.')=0`).
  Схлопывание до **ik14** (первые 14 символов InChIKey): `pc_ik` (строки 62-77) берёт
  представителя по `min(cid)` и агрегирует популярностные счётчики
  `pc_n_cids, pc_literature (cid_literature.tsv.gz), pc_patents (CID-Patent.gz),
  pc_synonyms (CID-Synonym-filtered.gz)`.
- **COCONUT** (`coconut_csv-10-2026.csv`, строки 80-98): ik14, smiles, formula, exact mass,
  `np_likeness`, `coconut_organisms` (число организмов), `coconut_collections`,
  NPClassifier `np_pathway/np_superclass/np_class`.
- **LOTUS** (`260413_frozen_metadata.csv.gz`, строки 100-111): ik14, 2D-SMILES, формула,
  точная масса, `lotus_organisms` (count DISTINCT organism_name).

FULL OUTER JOIN по ik14 (строки 113-131) → флаги `in_pubchem / in_coconut / in_lotus`,
финальный фильтр по массе/формуле/солям, **сортировка по `mono`** и
`ROW_GROUP_SIZE 1000000` (строки 132-139). Сортировка по массе — ключевая:
на ней работают и bucket-join ретривала, и зеркализация каталога по спанам.

Размер базы: **91 048 415 строк** (`results/2026-W47.md:155`, `results/2026-W47.md:185`,
`results/2026-W48.md:17`). Изомерный стор e2s покрывает 90 821 723 из них в
2 925 791 формулах (`results/2026-W46.md:42`).

**Curated-флаги** (`in_hmdb, in_chebi, in_lipidmaps, in_npatlas`) живут отдельно:
`src/casmi/core/data/curated.py` (`SOURCES`, строка 10; `flags()` строка 30), таблица
`data/db/curated_flags.parquet`. В коде Stage A победного пути
(`kaggle/overlay_s2o/...`) они **не встречаются ни разу** — grep по `in_hmdb` даёт
только `kaggle/kernel/casmi_submit.py` (старый кернел) и
`kaggle/writer/v7_stage2_infer.py:584`, где это лишь *нейтральные дефолты* 0.0 для
prebuilt eval-паков (`_ensure_stage2_meta_defaults`, строки 578-598). То есть
curated-флаги в победном сабмите де-факто не признак, а заполнение схемы.

Вторая («drawing variants») база — `src/casmi/core/data/catalogue_variants.py`,
подключается через `build_candidates(..., variants=...)`. В `casmi.submit.main`
(`kaggle/overlay_s2o/src/casmi/submit.py:1310`) вызов идёт **без** `variants`
→ в победном Stage A альтернативные начертания не используются.

### 1.2 Как ищутся кандидаты

Никакого предсказания формулы на этапе ретривала нет. Ретривал — чисто по
**нейтральной массе прекурсора**:

1. `query_masses` (`src/casmi/core/eval/candidates.py:25-35`): для каждого скана запроса
   `parse_adduct(adduct).neutral_mass(precursor_mz)`, затем **медиана** по всем сканам
   молекулы → `query_mass` (одна масса на запрос).
   `neutral_mass` = `(mz*|z| + z*ELECTRON - delta_mass) / n_mol`
   (`kaggle/overlay_s2o/src/casmi/chem.py:100-101`), то есть мультимеры `[2M+...]` и
   многозарядные аддукты учитываются честно.
2. окно: `lo = query_mass*(1 - ppm*1e-6)`, `hi = query_mass*(1 + ppm*1e-6)`,
   **ppm = 10.0** по умолчанию (`submit.py:1268` `--ppm`, оркестратор его не передаёт
   → дефолт) — `retrieve()` `candidates.py:70-90`.
3. join по бакетам: `BUCKET = 100.0` (строка 60), ключ `floor(mono*100)`; окно
   разворачивается в список бакетов (`window_buckets`, 63-68), DuckDB джойнит
   `read_parquet(DB)` по бакету и дофильтровывает `d.mono BETWEEN lo AND hi`.
   Тот же join делается по **референсной библиотеке** (`lib`), чтобы пометить
   измеренные структуры.
4. `library_structures()` (строки 117-123) — структуры обучающей библиотеки
   (`data/library/structures.parquet`): `smiles, formula, mono, lib_mol_id,
   train_ik14s, lib_metric_key`. На тесте маска исключений не применяется
   (`submit.py:1310` зовёт `library_structures()` без аргументов — «вся обучающая
   библиотека как референс», см. докстринг `submit.py:3-4`).
5. `build_candidates` (`candidates.py:146-184`): объединяет DB-строки и
   library-only строки (`lib_only`), ставит `in_library = lib_mol_id is not null`,
   заполняет `in_pubchem/in_coconut/in_lotus` → False и популярностные счётчики → 0,
   приклеивает `query_mass`. Алиасы библиотеки раскрываются по `train_ik14s`
   (одна библиотечная молекула может иметь несколько ik14-начертаний).

Сколько кандидатов на запрос: в логе про 400 видимых запросов — **6.38 млн строк**
на этапе `own_keys` (`results/2026-W47.md:256` и `:261`), то есть порядка ~16 тыс.
строк на запрос **включая** сгенерированные (см. §4). Для eval-пула W1 фигурирует
1 371 319 строк шортлиста (`results/2026-W43.md:23`, `results/2026-W47.md:261`).
Отдельного печатного числа «кандидатов на тестовый запрос» в логах нет; сам код
печатает его в рантайме (`submit.py:1311`).

Аддукты: словарь — из корпуса (`data/corpus/spectra_store/adducts.txt`), применяется
к тестовому стору при его сборке (`src/casmi/core/data/test_set.py:78-79`).
Спектр с неизвестным аддуктом (`adduct_id < 0`) **не становится сканом запроса**
(`test_set.py:81-90`), и молекула без читаемых сканов вообще не запрос — ей
отдаётся `FALLBACK = "CCO"` (`submit.py:93`).

### 1.3 Зеркализация каталога (инженерия, но важная)

`casmi_arm_v13_v8contract.py:1106-1152` (`MIRROR` скрипт) + `start_mirror` (1153-1191):
прежде чем считать что-либо, кернел по тем же нейтральным массам считает окна
**±20 ppm** (`MIRROR_PPM = 20`, строка 1104 — заведомо шире рабочих 10 ppm),
переводит их в диапазоны физических строк `data/db/structures.parquet`
(binary search по колонке `mono` в каждом row-group), склеивает в непересекающиеся
спаны и копирует только эти участки 105.8 ГБ каталога фингерпринтов/графов с
gcsfuse на локальный диск (`casmi.inverse.catalogue.mirror`,
`kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py:601+`, 8 потоков,
`MIRROR_REQUEST = 64 MiB`, склейка дыр `MIRROR_GAP = 32 MiB`).
Мотив виден в логе: на Kaggle gcsfuse даёт 223.6 МБ/с на 128 MiB последовательно,
но 2.05 МБ/с на рассеянных 1 MiB и 0.047 МБ/с на 4 KiB (`results/2026-W47.md:155`).

---

## 2. Inverse-модель

### 2.1 Что реально используется в победном пути

Каталог `src/casmi/models/inverse/` — 254 файла, это research-свалка. В победном
пути Stage A импортируется ровно:

- `casmi.inverse.score` → `load_inverse`, `score_candidates`
  (оверлейная версия: `kaggle/overlay_s2o/src/casmi/inverse/score.py`);
- `casmi.inverse.data` → `FingerprintStore`, `collate_spectra`, `fp_cache`,
  `pack_first_fit`, `spectrum_peaks`, `cross_top`
  (`kaggle/overlay_s2o/src/casmi/inverse/data.py`);
- `casmi.inverse.fingerprint` → определение отпечатка
  (`kaggle/overlay_s2o/src/casmi/inverse/fingerprint.py`);
- `casmi.inverse.model`, `casmi.inverse.annotate`, `casmi.inverse.fragments`,
  `casmi.inverse.atom_masks` — из основного дерева `src/casmi/models/inverse/`;
- `casmi.inverse.catalogue` — оффлайн-кэш фич (frozen_w1_updates).

Чекпойнты выбираются `inverse_models()` (`submit.py:190-199`): по умолчанию
`data/models/inverse.pt` (основная) **плюс каждый** `data/models/inverse_<name>.pt`
как именованные члены ансамбля. Оркестратор `--inverse` не передаёт → работает
дефолт, т.е. состав ансамбля задаётся составом файлов в оверлее (самих весов в репо нет).

### 2.2 Архитектура

`src/casmi/models/inverse/model.py`. Это **двухбашенная контрастная модель
(спектр ↔ молекула) с опциональной cross-головой**, а не генератор.

`InverseConfig` (строки 23-67) — дефолты: `d_model=384, n_layers=6, n_heads=8,
ffn_mult=4, d_embed=512, mol_hidden=2048, dropout=0.1, condition="domain",
n_adducts=64, n_fourier=64, qk_norm=True, zero_init=True, relu2=True,
mol_tower="fp"|"graph", graph_d=256, graph_layers=6, graph_heads=8,
cross_layers=0, cross_peaks=64, cross_heads=8, fragment_cuts=0,
fragment_alternatives=0`.

**Башня спектра** `SpectrumEncoder` (строки 83-178):
- вход на пик: `Fourier(mz)` и `Fourier(precursor - mz)` (нейтральная потеря!),
  по 2*n_fourier синусов/косинусов каждый, плюс сама интенсивность и
  `log(clamp(I,1e-4))/10` → `4*n_fourier + 2 = 258` признаков → MLP `peak_in`
  (строки 110-118). Периоды Фурье логарифмически от 1e-3 до 2000 (строки 72-75),
  углы считаются в float64 и берутся по модулю 2π — защита от потери точности на
  больших m/z.
- **условный токен** на спектр: `Fourier(precursor_mz)`, флаг наличия CE,
  `mean(CE)/100`, `spread(CE)/100` (max−min), `precursor/1000` → MLP `cond`,
  плюс эмбеддинги `adduct`, `domain` (тип прибора), `lib` (библиотека)
  (строки 119-129). Неизвестный аддукт → последняя строка таблицы.
- трансформер из `n_layers` блоков с **маской внутри спектра**
  (`allowed = (seg[:,:,None]==seg[:,None,:])`, строка 131) — несколько спектров
  пакуются в один ряд токенов, но не видят друг друга.
- выход: `F.normalize(out(x[spec_tok]))` — нормированный эмбеддинг спектра.

**Башня молекулы**, вариант `fp` — `MoleculeEncoder` (строки 190-214): разреженный
counts-фингерпринт `log1p(count)` → линейка `FP_DIM×mol_hidden` → GELU/Dropout →
Linear → GELU/Dropout → LayerNorm → Linear(d_embed) → L2-норма.
Отпечаток (`kaggle/overlay_s2o/src/casmi/inverse/fingerprint.py:8-12`):
**Morgan r=3, 4096 бит + AtomPair 2048 + TopologicalTorsion 1024 = FP_DIM 7168**,
count-версии, значения клиппятся в uint8 (`fingerprint_mol`, строки 34-40).

Вариант `graph` — `GraphTower` (строки 216-244): тот же FP-энкодер даёт глобальный
вектор, который подаётся в графовый энкодер форвард-модели (`GraphEncoder` из
`casmi.forward.model`, `global_input=True`), `TOWER_TOKENS = MAX_ATOMS + 1`.

**Cross-голова** `CrossHead` (строки 283-356): запросы = условный токен спектра +
`cross_peaks` самых интенсивных пиков (`cross_top`, `data.py:223-228`), к каждому
добавлены «аннотационные» признаки (`annotation_features`, строки 246-255:
log1p счётчиков элементов формулы фрагмента и потери, флаг «сопоставлено»,
log1p числа сопоставлений, one-hot вида, ppm-ошибка/100) и, если включено
`fragment_cuts`, код фрагмента и его статистики. Дальше `cross_layers` слоёв
«cross-attention к атомным состояниям молекулы + self-блок», финальный
`score: Linear(d,1)` → логит (спектр, кандидат). Логит считается в float32
(`torch.autocast(..., enabled=False)`, строки 352-356).

`scale()` — обучаемая температура `exp(log_scale).clamp(max=100)`, инициализация
`log(20)` (строки 390-402).

### 2.3 Выход модели и как он ранжирует кандидатов

`score_candidates` (`kaggle/overlay_s2o/src/casmi/inverse/score.py:117-170`):
- эмбеддит все сканы запросов (`embed_spectra`), эмбеддит молекулы блоками
  (`MOL_CHUNK = 16384`, строка 58), считает `scale * emb_mol @ emb_spec.T`;
- агрегирует по сканам запроса: **`inv_mean` и `inv_max`** (строки 161-169);
- с cross-головой добавляются `xe_mean/xe_max` и их сумма `joint_mean/joint_max`
  (докстринг строки 1-4);
- кандидаты обязаны быть отсортированы по qid; молекулы внутри блока читаются
  в порядке кэша (`np.unique`), чтобы не делать random-access по многогигабайтному
  memory-map (строки 150-156).

Ключевой момент условия на тесте: `load_inverse` (строки 42-56) ставит
`model.spec.condition_unseen_as(unseen_lib)` и `condition_all_as_unseen()`, то есть
**все тестовые спектры читаются как «библиотека, которой не было в обучении»**.
`unseen_lib_default()` (`submit.py:183-187`) берёт `data/models/unseen_lib`, иначе
`"unknown"`. Сами тестовые спектры помечены библиотекой `enveda-np-examples`
(`test_set.py:28` `PROXY_LIB`) — тот же прибор/пайплайн, но без обучающих спектров.

Есть «ручка» подмены домена: `INVERSE_DOMAIN` (`submit.py:95-96`, `inverse_store()`
строки 117-131) — все тестовые спектры читаются под токеном указанного прибора.
Это инструмент LB-проб (W47: чтение W1 как `qtof` вместо `timstof` давало
+.021 [+.004,+.039] RR@25 на board-миксе — `results/2026-W47.md:416`).
В оркестраторе v13 эта переменная **не выставляется** (grep по
`casmi_arm_v13_v8contract.py` — пусто), то есть в победном сабмите домен не подменяется.

Что получает ранкер: сырые `inv_*`, `xe_*`, `joint_*` под именем модели
(`named_scores`, `rank.py:203-209`: вторые модели ансамбля переименовываются в
`{name}.{score}`).

### 2.4 Обучение inverse

`src/casmi/models/inverse/train.py`:
- **Объектив — контрастный InfoNCE** (`contrastive_loss`, строки 638-680):
  логиты `scale * spec @ mol.T`, таргет — своя молекула; исключаются из знаменателя
  позиции с тем же metric-key-хэшем, что у таргета (`mol_hash == target_hash`,
  строка 656) — защита от «ложных негативов»-таутомеров. Если есть cross-голова,
  к лоссу добавляется её кросс-энтропия с весом `cross_weight` (строки 670-678).
  Есть и альтернативный `objective="lists"` (списочная дообучка), и
  `supervised_contrastive_loss` с CSLS/SIGReg — но это другие рецепты.
- **Негативы — same-formula decoys**: `cfg.decoys = 15` на молекулу
  (`InverseTrainConfig`, строка 112), источники — `DECOY` (изомеры из базы, 48 на
  формулу: `src/casmi/core/data/decoys.py:18` `--per-formula 48`), `HARD`
  (похожие по Morgan r2/2048, `src/casmi/core/data/hard.py:22-40`), `MINED`
  (намайненные ретривалом), `SWITCH`, `matched_negatives` (по домену съёмки),
  `FOREIGN`. Логика набора слотов — `ContrastiveBatches.plan`, строки 504-558.
- Гиперпараметры по умолчанию: `epochs 7.0, lr 5e-4, optimizer "normuon",
  muon_lr 0.005, muon_wd 0.05, weight_decay 0.05, warmup_epochs 2.0,
  schedule cosine, ema_epochs 0.5, batch_mols 256, max_peaks 128,
  max_abs_ppm 20.0, min_peaks 2, high_res_only True` (строки 82-160).
- Данные — корпус соревнования `data/corpus` (строится из `train.parquet`,
  `src/casmi/core/data/corpus.py:21` `RAW`), расширенный библиотеками
  (MassBank/GNPS/MoNA/HMDB/… — `data/library`, см. `library_build.py`).
  MassSpecGym в AGENTS.md разрешён, но в коде Stage A он не фигурирует.
- Из логов: NorMuon lr .005 дал val MRR .567 против Muon .508 и подняло headline
  0.518 → 0.545 (paired +0.027, 90% .015-.039) — `results/2026-W40.md:16`;
  графовая башня + cross-голова: isomer MRR .7029 → .7132, fragment evidence
  `v3_frag` .7605 против `v3_base` .7428 (`results/2026-W40.md:17`);
  mined-децои: stage 1 .4702 → .4813, но stage 2 −0.001 — **не приняты**
  (`results/2026-W41.md:8`).

### 2.5 Инженерия скоринга (важно для бюджета)

`scored_on_devices` (`submit.py:280-420`): пул режется на части целых запросов
(`query_parts`, стоимость = строки × (1 + число сканов)), каждая часть — отдельный
процесс на своей GPU (`score_part`, строки 251-277, `PR_SET_PDEATHSIG`, таймаут
`PART_TIMEOUT_S = 3600`, порог дробления `SPLIT_ROWS = 65536`). Пока GPU считают
inverse, на главном потоке выполняется CPU-часть доказательств
(`while_running` → `_run_cpu_evidence`), с заявленной экономией «~6-7 min on 2xT4»
и побитовой идентичностью (`stage1_evidence` докстринг, `submit.py:452-455`).
При любом сбое части — пересчёт целиком на уцелевшей GPU.

Аудит стоимости Stage A на 2×T4: весь прогон v8-release 11 288 с, из них
**Stage A 10 303 с = 91.3 %**; внутри — `library_features` 739 с,
`search_analogs` 261 с, фингерпринты+молграфы+morgan2 3 381 с
(`results/2026-W49.md:7`).

---

## 3. Stage-1 / Stage-2 ранкер

### 3.1 Общая форма

`kaggle/overlay_s2o/src/casmi/rank.py` — **это LightGBM lambdarank**, никакого PoE в
победном пути. Параметры (`PARAMS`, строки 338-352):

```
objective=lambdarank, metric=map, eval_at=[25], lambdarank_truncation_level=25,
learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
deterministic=True, force_col_wise=True
```

Обучение — `fit_oof` (строки 366-466): 5 фолдов по запросам (`query_folds`, 360-364),
`rounds=600`, `max_neg=2000` случайных негативов на запрос (+ опциональные
`hard_neg` лучших по `inv_mean`). Тест-тайм — `predict()` (строки 478-513):
**среднее предсказаний пяти fold-бустеров** (бэггинг), фичи считаются блоками
целых запросов (`feature_blocks`, 317-332, блок ~1<<17 строк), а деревья при
наличии GPU обходятся на ней (`casmi.forest`, бит-в-бит с LightGBM —
подтверждено в логе: 1.37M строк × 1500 деревьев × 12 рунгов, 0 различий,
`results/2026-W48.md:26`).

Где зовётся: stage 1 — `ranker_scores` (`submit.py:522-562`), stage 2 — `rerank`
(`submit.py:634-...`, `stage2 = predict(ranker, sub)`), шортлист `--top 500`
(`submit.py:1301`).

### 3.2 Признаки

`feature_exprs` (`rank.py:117-196`). Схема: сырой скор + **четыре query-relative
преобразования** на каждый скор:

```
{s}        сам скор
{s}_gap    s - max(s) по запросу
{s}_pct    процентиль ранга внутри запроса
{s}_fgap   s - max(s) внутри (запрос, формула)
{s}_fmax_gap  max(s) по формуле - max(s) по запросу
{s}_fmean  среднее s внутри (запрос, формула)
```

плюс `ens_{s}_pct` — средний процентиль по моделям ансамбля, несущим этот скор
(строки 177-182). Идея из докстринга (строки 7-11): формула определяется куда
надёжнее структуры, поэтому изомерные доказательства надо читать относительно
её группы.

Список скоров `SCORES` (строки 77-89): `prior, inv_mean, inv_max, xe_mean, xe_max,
joint_mean, joint_max, fwd_ll, fwd_ll_mean, fwd_explained, fwd_score, fwd_readout,
comb_readout, omni_score, omni_novel_bonus, lib_sim_max, lib_sim_mean, lib_frag_max,
ana_max, ana_wmean, ana_t1, ana_tmax5, omni_total, omni_ll, omni_r_cell, omni_r_list,
omni_spec_max, omni_spec_mean, omni_spec_min, anb_max, anb_wmean, anb_t1, anb_tmax5`.

Непрямые (не относительные) признаки:
- `log_{c}` для `PRIOR_COUNTS = (pc_literature, pc_patents, pc_synonyms, pc_n_cids,
  coconut_organisms, lotus_organisms, seed_organisms, seed_literature,
  guided_seed_literature)` — строка 71 и 134-136;
- флаги `FLAGS = (in_pubchem, in_coconut, in_lotus, in_library, generated, guided)` (строка 76);
- `np_likeness, seed_np_likeness, n_routes, ana_s1, anb_s1, guided_sim,
  guided_routes, spec_n` (строки 140-142);
- масс-признаки: `ppm = (mono - query_mass)/query_mass*1e6`, `abs_ppm`, `query_mass` (149-151);
- размерности списка: `n_cands = log1p(len по qid)`, `n_formulas`,
  `formula_isomers = log1p(len по (qid,formula))`, `formula_share`,
  `formula_literature`, `formula_np`, `formula_library` (152-159);
- категориальные `edit_kind`, `guided_kind` как фиксированные Enum
  (`EDIT_KINDS = (attach, detach, redox, move)`, `CATEGORICAL`, строки 93-95, 184-187);
- 7 one-hot по NPClassifier pathway (`PATHWAYS`, строки 90-92, 188-189).

`prior` — **популярностный приор**: `prior_score()` =
`log1p(pc_literature) + log1p(pc_patents) + 0.5*log1p(pc_synonyms)`
(`src/casmi/core/eval/report.py:26-29`). Он включён в фичи
(`rank.py:166`) и используется как «нулевой уровень» ранжирования
(`submit.py:1313`, `interim(..., "prior")`).

### 3.3 Популярностные / каталожные признаки: что запрещено и где

Прямого `assert_no_forbidden_features` в Stage A нет; защита иная и узкая:
`src/casmi/pipeline/v8_unify/__init__.py:5-14` — `FORBIDDEN_FEATURE_TOKENS =
("pc_sid","pc_sids")`, и функция падает на любой колонке, где встречается подстрока.
Её зовут модули Stage B / v10 / v15 (`v8_unify/{replay,decision,common_key,
serve_engines,serve_specuni,serve_c1_matcher,displacement}.py`, `v10_native/*`,
`v15_clean/*`, `specworld/*`). То есть **`pc_sids` (число SID в PubChem) запрещено
по всему современному стеку**, и Stage-2 v5 собран «zero pc_sids»
(`kaggle/writer/v7_stage2_infer.py:15`; лог `results/2026-W48.md:353`:
«Kaggle-safe Stage2-v5.3 + gate-clean E2E v10.2 (ZERO pc_sids)»).

А вот остальные популярностные признаки (`pc_literature/pc_patents/pc_synonyms/
pc_n_cids`, `coconut_organisms`, `lotus_organisms`, `np_likeness`) **в победном
Stage A используются** — они и в `PRIOR_COUNTS`, и в `prior_score`, и в
`formula_literature`. Команда это измеряла:
- «the board priced the 28 popularity/catalogue features at −.016 (nopop-safe .502
  vs v7-fix .518)» — `results/2026-W48.md:95`;
- TreeSHAP-атрибуция: половинное демпфирование каталожного вклада даёт
  W1 −.02371 [−.03469,−.01297], H1 −.03333 (`results/2026-W48.md:480`);
- точный `v7-fix` против matched-nopop: Δ −.04523 [−.05927,−.03171]
  (`results/2026-W48.md:474`).
То есть популярность стоила ~1.6 pp публичного LB в плюс и её сознательно оставили.

Второй контур — **антипопулярностная регуляризация через обучение**:
`as_non_np` (`rank.py:298-304`) обнуляет NP-аннотации истинной структуры
(`NP_DB`, строки 100-105: `in_coconut, in_lotus, np_likeness, coconut_organisms,
coconut_collections, lotus_organisms, np_pathway, generated, n_routes, edit_kind,
edit_name, seed_np_likeness, seed_organisms, seed_literature`), и каждая обучающая
запись с NP-членом-истиной входит в обучение **дважды**: как есть с весом
`1 - f` и «очищенная» копия с весом `f = NON_NP_SHARE = 0.22`
(`report.py:10`; реализация — `fit_oof` строки 404-410, `clear_np` 326-336,
копия получает `qid + NON_NP_QID`, строка 106). Мотив: в eval все C1/C2-истины —
члены COCONUT/LOTUS, а в скрытом тесте — нет.

`envprior` (environment-count приор) в коде победного Stage A **отсутствует**: grep
даёт только `kaggle/kernel/casmi_submit.py` (старый кернел) и `kaggle/build_assets.py`
(опция стейджинга для PoE-артефакта). В логах он отвергнут:
«env prior +.0065 not adopted» (`results/2026-W41.md:33`), «env's increment given
mined8x is about zero at the judge» (`results/2026-W43.md:32`).

**PoE / `arithmetic_mean_scores` — не в победном пути.** `casmi.poe` импортируется
только `kaggle/kernel/casmi_submit.py` и упоминается в `kaggle/build_assets.py`
как опциональный backend `--stage2-backend poe`. Строка
`"model_count": 5, "aggregation": "arithmetic_mean_scores"` встречается **только** в
тестах (`tests/kaggle/test_kaggle_assets.py:518,571,587,645`,
`tests/kaggle/test_kaggle_kernel.py:269`) — это схема PoE-артефакта. История: P6
(convex spline PoE) показал офлайн .5649 → .5962, но на LB дал **.408 против .484
у W1** (`results/2026-W46.md:89`, `results/2026-W45.md:15`), и линия PoE была
свёрнута. В победном сабмите stage 2 — LightGBM `ranker_s2` плюс отдельные
нейродвижки Stage B.

### 3.4 Какие уровни ранжирования пишутся

`submit.main` (`submit.py:1313-1340`) в режиме `ranker` пишет промежуточный сабмит
на **каждом уровне**: `prior` → `stage1` → `guided` → `stage2`
(`interim`, `submit.py:1220-1232`, журнал `CASMI_LEDGER`). Любая упавшая стадия
откатывает к предыдущему уровню (`fell_back`, 1196-1217) — конструкция «всегда
отдать хоть какой-то сабмит». В победном v13 это запасной путь: публикует только
Stage B и только при валидном receipt.

---

## 4. Генерация кандидатов-аналогов и редактирование структур

### 4.1 Класс-3 генерация (`generate/pipeline.py`) — В ПОБЕДНОМ ПУТИ

`kaggle/frozen_w1_updates/src/casmi/generate/pipeline.py`, вызывается в
`ranker_scores` первым делом (`submit.py:539-541`:
`gen = generate(masses, ppm, workers)`; `pool = merge_generated(...)`).

Механизм:
1. `find_seeds` (строки 64-86): для каждого запроса и каждой правки берутся
   структуры из базы с массой `query_mass - edit.mass ± ppm*query_mass*1e-6`
   (тот же bucket-join), **но только `in_coconut OR in_lotus`** — то есть сиды
   это природные соединения. Вместе с сидом тянется провенанс:
   `seed_np_likeness`, `seed_organisms = max(coconut_organisms, lotus_organisms)`,
   `seed_literature = pc_literature`.
2. Правки — `generate/edits.py`. 14 групп-заместителей `GROUPS` (строки 36-50):
   methyl, hydroxyl, methoxy, acetyl, malonyl, prenyl, hexose, deoxyhexose,
   pentose, glucuronide, sulfate, galloyl, coumaroyl, caffeoyl — каждая с
   формульной дельтой и списком допустимых атомов-хозяев. Плюс 4 редокс-правки
   `REDOX` (строка 54): `reduce_CC(+H2), oxidise_CC(−H2),
   alcohol_to_ketone(−H2), ketone_to_alcohol(+H2)`.
   Итоговый набор `EDITS` (строки 219-224): 14 attach + 14 detach + 4 redox +
   6 move (`MOVABLE = methyl, hydroxyl, methoxy, hexose, acetyl, prenyl`) = **38 правок**.
   `attach` вешает группу на каждый валидный атом (строки 80-99), `detach` снимает
   терминальную ациклическую копию группы (112-153), `move` = detach затем attach
   (`apply_edit`, 232-255), `redox` меняет порядок связи (156-196). Всё
   санитизируется RDKit (`_sanitized`, 57-64).
3. Продукты кэшируются по задаче «индекс правки\tSMILES сида»
   (`EDIT_CACHE`, ключ — sha1 исходника `edits.py`, строка 37) — то есть кэш
   инвалидируется при любом изменении правил.
4. Один ряд на (запрос, продукт); при нескольких путях сохраняется самый
   «природный» провенанс (сортировка по `seed_organisms, seed_literature,
   seed_ik14, edit_name`), считается `n_routes` (строки 168-186).
5. Идентичности продукта (`ik14` с `-SNon`, формула, моноизотопная масса)
   — через слитый однопроходный `identities_and_featurise`
   (`stage1_fast.py:275`), который из одного `MolFromSmiles` достаёт и
   идентичность, и `fp_morgan3`, и molgraph, и morgan2 (докстринг `pipeline.py:3-10`).

Эффект по логам: «C3 loss is ranking not reach» (`results/2026-W41.md:33`) —
генерация дотягивается, но ранжировать не умеет; «under W1 truths lose mostly to
database rows, not generated» (`results/2026-W46.md:66`); «generated reach ~.002
board» (`results/2026-W47.md:380`); «W1's net MRR mass on generated truths about .01»
(`results/2026-W46.md:46`, known-first проба дала .474 против .484).

### 4.2 Спектрально-направленная генерация (`generate/guided.py`) — В ПОБЕДНОМ ПУТИ

Включается, если существует каталог `data/models/ranker_g`
(`submit.py:1284-1286`, `submit.py:1316-1319`). Логика — `guided_scores`
(`submit.py:564-581`):

1. `reference_smiles` (`guided.py:56-69`): топ-`guided_refs = 5` кандидатов
   запроса по стадии-1 скору;
2. `select_seeds` (`guided.py:235-304`): окна считаются только для
   `GUIDED_EDITS` — 11 правок (строки 37-54): attach methyl/hydroxyl/methoxy/acetyl,
   4 редокса, move methyl/hydroxyl/methoxy; одинаковые массовые дельты
   объединяются в одно окно. **Сиды берутся из всей базы** (не только NP —
   `window_seeds`, строки 72-85, без фильтра in_coconut/in_lotus), и из окна
   оставляются `k = guided_k = 20` структур, **наиболее похожих по Morgan-Tanimoto
   на референсы запроса** (max по 5 референсам), ties — по `seed_literature`, затем ik14.
   Похожесть считается numba-ядром `_nearest_reference` (строки 213-233) по
   упакованным битам; фингерпринты базы читаются по физическому номеру строки из
   `isomers/fp.npy` (`catalogue_fingerprints`, 88-116; MORGAN r2/2048).
3. `guided_products` (306-364) — те же правки, тот же кэш, но продукт отбрасывается,
   если `ik14 == seed_ik14`; провенанс выбирается по `seed_sim`.
4. `merge_guided` (`src/casmi/core/eval/pool.py:60-88`) добавляет колонки
   `guided, guided_kind, guided_sim, guided_seed_literature, guided_routes`.
5. Доказательства считаются **только для новых строк** (`submit.py:574-577`:
   `new = grown.join(pool, how="anti")`, затем `extend`), после чего
   **второй ранкер** `ranker_g`, обученный на guided-пуле, ранжирует выросший пул.
6. Падение guided-стадии откатывает к stage-1 ранжированию (`submit.py:552-558`).

Эффект (`results/2026-W41.md:25`): «spectrum-guided C3 generation (top 20 PubChem
seeds/edit): C3 recall np .866 → .990, pub .624 → .766; stage 2 0.5225 → 0.5406
(+0.018, 90% +.000..+.034, p .95)». Это единственная генеративная компонента с
измеренным плюсом в конвейере.

Цена: isomers-каталог фингерпринтов нужен ровно затем, чтобы не считать Morgan
на лету — «~1,300 s of v7's 1,735 s guided-seed stage»
(`kaggle/writer/casmi_w1_writer.py` докстринг, строки 60-66).

### 4.3 Спектральные аналоги (`analogs.py`) — В ПОБЕДНОМ ПУТИ

`kaggle/overlay_s2o/src/casmi/analogs.py`. Это **не генерация**, а источник признаков:
поиск похожих библиотечных спектров **при любой массе прекурсора**.

- Движок: Flash Entropy **hybrid search** (`ms_entropy.FlashEntropySearchCore`,
  `search_hybrid`), то есть одновременный матч по фрагментным ионам и по
  нейтральным потерям, сдвинутым на разницу масс (докстринг, строки 1-10).
  Толеранс `TOL_DA = 0.02` (строка 60), индекс строится с `MAX_TOL_DA = 0.024`
  (строка 61).
- Чистка спектра перед поиском (`_clean`, 68-72): `clean_spectrum(max_mz =
  precursor - 1.6, noise_threshold = 0.01, min_ms2_difference_in_da = 0.05,
  normalize_intensity = True)`.
- `K_SPECTRA = 2000` лучших библиотечных спектров на скан, из них **`K_ANALOGS = 25`
  структур** на запрос (строки 62-63, `_search_chunk` 240-266, `search_analogs`
  266-302). Дедуп до структуры — лучший спектр на структуру.
- Признаки (`_feature_chunk`, 354-407), по Morgan-Tanimoto `t` кандидата к аналогу и
  спектральной похожести `s`:
  ```
  ana_max    = max(t * s)
  ana_wmean  = t · w,  w = s^4 / Σ s^4      (доминируют ближайшие спектры)
  ana_t1     = t к лучшему аналогу
  ana_tmax5  = max(t) среди топ-5 аналогов
  ana_s1     = s лучшего аналога            (насколько вообще можно верить)
  ```
- `withhold_own=True` (как зовёт `submit.py:517`) добавляет второй комплект
  `anb_*` — те же признаки, но у кандидата **исключён его собственный аналог**
  по metric-key: измеренная структура иначе «узнаёт сама себя» через свои же
  референсные спектры, чего ненаблюдаемый кандидат никогда не получит
  (докстринг строки 18-22, реализация 399-406). `anb_s1` остаётся запросным.
  Именно `anb_*` читает stage 2 варианта S2o-nbL (`rank.py:84-86`).
- Индекс на тесте строится по **всему** корпусу (`everything = np.ones(len(corpus))`,
  `submit.py:489`), либо подмонтирован как подписанный замороженный
  (`mount_entropy_reference`).

### 4.4 `spectral_tail.py` — в победном пути УСЛОВНО (скорее нет)

`kaggle/overlay_s2o/src/casmi/spectral_tail.py:13-51` — `search_analog_depths`:
один проход поиска, из которого воспроизводятся несколько глубин среза
(например `(K_ANALOGS=25, 64)`), чтобы «долить хвост» после скрининга
алиасов/копий для live Iso-RAG.
Включается только при `wide_live_donors` (`submit.py:516-521`), а он истинен лишь
если `omni.json` релиза задаёт `isoformer.requires_library` и
`4 < live_donor_width <= 25` (`_live_donor_search`, `_wide_live_donors`,
`submit.py:402-412`) **и** существует форвард-модель. Содержимого `omni.json`
победного релиза в репозитории нет (это датасет), поэтому однозначно утверждать
нельзя; по коду это опциональная ветка поверх обычного `search_analogs`.

### 4.5 `generate/morgan_rows.py`, `stage1_fast.py` — инфраструктура

`morgan_rows.py` (146 строк) — закреплённый компактный стор упакованных Morgan-битов
по физической строке базы (`MorganRows`, `open_bound`), читается guided-сидами.
`stage1_fast.py` (665 строк) — слитый однопроходный фичеризатор (один
`MolFromSmiles` на уникальный SMILES → разреженный FP, molgraph, morgan2) плюс
`prepopulate_stage1_caches` (строка 530), которая зовётся перед дроблением
inverse-скоринга (`submit.py:356-362`). Семантику не меняют, только скорость
(докстринг `stage1_fast.py:1-16`: «bit-identical output»).

---

## 5. Обработка входного test.parquet, мульти-сканы, CE

### 5.1 `harden` — защита от «другого» скрытого теста

`casmi_arm_v13_v8contract.py:964-1049`. Мотив явный (докстринг
`kaggle/writer/casmi_w1_writer.py:38-41`): «v7 (58747217) passed its commit run and
then raised on the rerun, which scores nothing».

Что делает по `SCHEMA` (`casmi_arm_v13_v8contract.py:72-85` — 12 колонок с типами):
1. недостающую колонку добавляет как `lit(None, dtype)`; колонку не того типа
   кастует (скаляр → `concat_list` для list-колонок), всё с `strict=False`;
2. **выбрасывает строки**: без `molecule_id`, с нечитаемым аддуктом
   (`parse_adduct(...) is None`), без положительного конечного `precursor_mz`
   (строки 994-1001);
3. «чинит» списки пиков (строки 1002-1029): null, разная длина `ms2_mzs` и
   `ms2_normalized_intensities`, не-конечные значения → обрезка до
   `min(len)`, фильтр по `is_finite`, пустой список вместо null;
4. делает `spectrum_id` уникальным: null → `spectrum-{i}`, дубликаты → `{id}~{k}`
   (строки 1030-1040);
5. если ничего не изменилось — отдаёт исходный файл как есть («test set read as given»).

### 5.2 Конверсия в корпус-формат

`kaggle/overlay_s2o/src/casmi/data/test_set.py`:
- `_clean_peaks` (из `src/casmi/core/data/corpus.py:28-60`, numba): оставляет пики с
  `I > 0`, конечными m/z и I, `mz > 0` и `mz <= precursor + ABOVE_PRECURSOR (2.0 Da)`;
  если осталось больше **`MAX_PEAKS = 512`** — оставляет 512 самых интенсивных
  (`corpus.py:23-24`);
- строит таблицу спектров (строки 50-70): `mol_id` (по алфавиту molecule_id),
  `lib = "enveda-np-examples"`, `domain = instrument_domain(instrument_type)`,
  `high_res = True`, аддукт и заряд из `parse_adduct`, `mode`, `precursor_mz`,
  `ce = collision_energy_ev`, `ce_units`, `n_peaks`;
- `build_spectrum_store` (`kaggle/overlay_s2o/src/casmi/spectra.py:48-100`) пишет
  memory-mapped `mz.npy, intensity.npy, peak_off.npy, ce.npy, meta.parquet,
  adducts.txt`; **словарь аддуктов берётся из корпуса**, не из теста (`test_set.py:78`);
- Защита от device-side assert: `_table_ids` (`spectra.py:122-139`) проверяет на
  хосте, что `adduct_id/lib_id/domain_id` в допустимых диапазонах, иначе подменяет
  на «unknown» и печатает строку. В комментарии указан прецедент: «the ood cut's
  null instrument, 2026-11-23: a device-side assert in the spectrum encoder,
  stage 1 lost whole». Вторая такая же проверка — в `query_batch`
  (`inverse/score.py:72-104`).

### 5.3 Мульти-скановые запросы

Запрос = молекула. `queries.parquet` (`test_set.py:81-90`) — строка на `mol_id`
со списком `spectra` (индексы в сторе) **только читаемых сканов**:
`adduct_id >= 0 AND n_peaks > 0`. Молекула без таких сканов не запрос вовсе.

Как сканы агрегируются дальше:
- масса запроса — **медиана** нейтральных масс по сканам (`candidates.py:25-35`);
- inverse: `mean` и `max` косинуса по сканам запроса (`score.py:161-169`);
- библиотечные признаки: `max` по спектрам кандидата, затем `max/mean` по сканам
  запроса (`src/casmi/core/eval/library.py:58-63`);
- аналоги: поиск по каждому скану, затем лучший спектр на структуру и
  топ-25 структур на запрос (`analogs.py:296-302`);
- `spec_n` (число сканов, которые прочитала omni) — сырой признак ранкера
  (`rank.py:88`, `OMNI_CHANNELS` `submit.py:704-706`);
- упаковка сканов в ряды токенов: first-fit decreasing, несколько спектров в
  одном ряду, но с маской внутри спектра (`inverse/data.py:181-217`).

### 5.4 Collision energy

- В сторе `ce.npy` — матрица `(n_spectra, MAX_CE_VALUES=6)`, заполненная первыми
  шестью не-null значениями `collision_energy_ev`, остальное `NaN`
  (`spectra.py:40`, `spectra.py:82-88`);
- энкодер спектра не читает CE поканально: он делает из неё три числа —
  флаг наличия `has`, `mean(CE)/100` и `spread = max−min` (нормированный на 100),
  всё по известным значениям (`model.py:119-127`). То есть CE входит как
  «есть/нет + центр + разброс», что устойчиво к разному числу и единицам CE.
- Единицы (`collision_energy_orig_units`) сохраняются в таблице как `ce_units`,
  но в признаки inverse-модели не идут.
- В логах есть отдельные страты «ce_absent», «1s&0CE», «0%-CE»
  (`results/2026-W50.md:7`) — то есть отсутствие CE отслеживалось как отдельный
  режим.

### 5.5 Выдача ответов (для полноты)

`top_answers` (`submit.py:1125-1156`): берёт `4*MAX_RANK = 100` лучших на запрос,
дедуплицирует по **metric key = InChIKey14 таутомер-канонизованной структуры**
(`chem.py:185-193`, `rdMolStandardize.TautomerEnumerator`), отдаёт 25 лучших
различных ключей. Оптимизация: сначала голова `MAX_RANK + 7 = 32`, точный добор до
100 только для запросов, где уникальных ключей меньше 25; `TautomerEnumerator`
запускается только на кандидатах с коллизией «тяжёлого скелета»
(`_dedupe_tautomers_fast`, строки ~1040-1124) — «~20x fewer calls, bit-identical
output». `write_submission` (1158-1183) пишет во временный файл, валидирует его
ровно так, как читает скорер (`check_submission`, 1237-1261: колонки, ровно те же
molecule_id, 1..25 непустых guesses, ни одного значения, которое pandas считает NA
— `PANDAS_NA`, строки 1234-1235), и только потом переименовывает.

---

## 6. Сводка «что из Stage A реально в победном сабмите»

| Компонент | Файл | В победном пути | Комментарий |
|---|---|---|---|
| База PubChem∪COCONUT∪LOTUS, 91.0M строк | `core/data/structure_db.py` | да | 90–1600 Да, CHNOPS+Hal, без солей/изотопов |
| Ретривал по нейтральной массе, 10 ppm, bucket-join | `core/eval/candidates.py:70-90,146-184` | да | формулу не предсказывают |
| Library-структуры как кандидаты + `in_library` | `candidates.py:117-123,160-170` | да | алиасы по `train_ik14s` |
| drawing variants (альтернативные начертания) | `core/data/catalogue_variants.py` | **нет** | `build_candidates` зовётся без `variants` |
| C3-генерация (38 правок, NP-сиды) | `generate/pipeline.py`, `edits.py` | да | `merge_generated` в `ranker_scores` |
| Guided-генерация (11 правок, 20 сидов, 5 референсов) | `generate/guided.py` | да, если есть `ranker_g` | +0.018 stage 2 в логе W41 |
| Inverse (двухбашенная, cosine + cross-голова) | `models/inverse/{model,score}.py` | да | `inv_mean/inv_max[/xe/joint]`, тест как unseen library |
| INVERSE_DOMAIN подмена домена | `submit.py:117-131` | **нет** (не выставлена) | инструмент LB-проб |
| Library entropy similarity | `core/eval/library.py:32-67` | да | `lib_sim_max/mean`, `lib_frag_max` |
| Flash-Entropy hybrid аналоги, K=25 | `analogs.py` | да | `ana_*` + `anb_*` (withhold own) |
| `search_analog_depths` (wide live donors) | `spectral_tail.py` | условно | только при `isoformer.live_donor_width > 4` |
| Stage-1 ранкер LightGBM lambdarank | `rank.py` | да | 5 фолдов, 600 раундов, bagged predict |
| Stage-2 ранкер (`ranker_s2`, top 500) | `rank.py` + `submit.py:634` | да | шортлист 500, `above_shortlist` |
| PoE / `arithmetic_mean_scores` | `pipeline/poe.py` | **нет** | только старый кернел и тесты; P6 дал LB .408 |
| `envprior` | `models/envprior.py` | **нет** | «+.0065 not adopted» (W41:33) |
| curated-флаги (`in_hmdb` …) | `core/data/curated.py` | **нет** | только как нейтральные дефолты 0.0 |
| `pc_sids` | — | **запрещено** | `FORBIDDEN_FEATURE_TOKENS` в v8/v10/v15 |
| Остальная популярность (`pc_literature` …) | `rank.py:71`, `report.py:26` | да | оценена в −.016 LB при удалении (W48:95) |
| `as_non_np` / `NON_NP_SHARE = 0.22` | `rank.py:298-304`, `report.py:10` | да | обучающая копия с обнулёнными NP-аннотациями |
| `harden` входного parquet | оркестратор 964-1049 | да | схема, невалидные строки, кривые списки пиков |
| Пошаговые interim-сабмиты + ledger | `submit.py:1196-1232` | да (как страховка) | публикует всё равно Stage B |

---

## 7. Что переносимо к нам

Ниже — конкретные идеи, отранжированные по соотношению «эффект / затраты», с
указанием, откуда взято.

### 7.1 Дёшево и почти наверняка полезно

1. **Query-relative + formula-relative преобразования каждого скора.**
   На каждый сырой скор — `gap` до лучшего в запросе, перцентиль в запросе,
   `fgap` до лучшего внутри (запрос, формула), `fmax_gap` формулы относительно
   запроса, `fmean` по формуле (`rank.py:168-176`). Это главный приём, который
   делает скоры сравнимыми между запросами разного размера, и он не требует
   ни новых моделей, ни новых данных. У нас (CASMI-постмортем, 15.12) стэкинг
   собирался поверх сырых скоров — это ровно та часть, которой не хватало.
2. **`ens_{score}_pct`** — средний внутризапросный перцентиль по моделям ансамбля
   (`rank.py:177-182`): согласие моделей как отдельный признак, вместо того чтобы
   учить веса смеси. Одна строка кода, устойчиво к сдвигу шкал.
3. **Медиана нейтральной массы по сканам** вместо массы одного скана
   (`candidates.py:25-35`) + bucket-join по `floor(mono*100)` на отсортированном по
   массе parquet (`candidates.py:60-90`). Ретривал на 91M строк без индекса и без БД.
4. **`harden` входа как обязательный шаг.** Схема колонок с типами, выбрасывание
   нечитаемых строк, «починка» списков пиков, уникализация `spectrum_id`,
   и — отдельно — хостовая проверка всех индексов в таблицы эмбеддингов перед
   отправкой на GPU (`spectra.py:122-139`, `inverse/score.py:72-104`). У них
   зафиксирован случай, когда null instrument уронил stage 1 целиком
   device-side assert'ом. Это буквально «не потерять сабмит».
5. **Валидация сабмита ровно как его читает скорер**, перед переименованием файла
   (`check_submission`, `submit.py:1237-1261`, включая список `PANDAS_NA`).
6. **Fail-closed публикация**: промежуточный CSV пишется внутрь рабочего дерева,
   а финальный `submission.csv` появляется только после проверки SHA-256, размера,
   нулевых NaN и отсутствия дублей метрик-ключей (`casmi_arm_v13_v8contract.py:1361-1439`).

### 7.2 Средняя цена, заметный эффект

7. **`withhold_own` для аналоговых признаков** (`analogs.py:399-406`). Любой
   признак «похожесть на измеренные структуры» даёт измеренному кандидату
   самоматч, которого ненаблюдаемый кандидат получить не может → утечка,
   которая ломает ранжирование именно C2/C3. Их решение: считать оба комплекта
   (`ana_*` и `anb_*` с исключением собственного metric-key) и дать stage 2
   читать «честный». Сопоставление по **метрик-ключу**, а не по ik14 — иначе
   референс в другом таутомерном написании самоматч сохраняет (комментарий там же).
8. **Flash Entropy hybrid search как источник признаков** (`analogs.py`):
   топ-2000 спектров на скан → топ-25 структур → 5 признаков
   (`max(t*s)`, `t·s^4/Σs^4`, `t1`, `tmax5`, `s1`). Веса `s^4` — резкий акцент на
   ближайших спектрах; `ana_s1` как «можно ли вообще доверять остальным».
   261 с на 400 запросов (`results/2026-W49.md:7`) — дёшево.
9. **Обучающая копия с обнулёнными «каталожными» аннотациями истины**
   (`as_non_np` + `NON_NP_SHARE = 0.22`, `rank.py:298-304`). Если в нашем eval
   все истины — члены NP-баз, а в скрытом тесте нет, это прямой способ не дать
   бустеру выучить «истина = член COCONUT». Реализация аккуратная: NP-аннотации
   входят в фичи только пер-кандидат или пер-(запрос, формула), поэтому
   пересчитывать надо лишь группы формулы истины (`clear_np`, 326-336).
10. **Явный список запрещённых признаков с падением при их появлении**
    (`assert_no_forbidden_features`, `v8_unify/__init__.py:5-14`). Проверять
    подстроку в именах колонок на входе каждого слоя — дёшево и ловит регресс,
    когда признак «протекает» через переименование.
11. **Двойная генерация кандидатов: массовая (NP-сиды) + направленная спектром.**
    Именно вторая дала измеримый плюс (C3 recall np .866 → .990, pub .624 → .766,
    stage 2 +0.018, `results/2026-W41.md:25`). Рецепт воспроизводим: топ-5
    кандидатов стадии-1 как референсы → в окне `масса − дельта_правки ± ppm`
    выбрать 20 структур, наиболее похожих по Morgan-Tanimoto на референсы →
    применить 11 «мягких» правок → дооценить **только новые строки** и
    переранжировать вторым бустером, обученным на выросшем пуле.
12. **Кэш продуктов правок с ключом = sha1 исходника правил** (`pipeline.py:37`).
    Автоматическая инвалидация кэша при изменении химии, без ручного версионирования.

### 7.3 Инженерия, которая покупает время (а время = ещё один эксперимент)

13. **Зеркализация только нужных диапазонов базы** по спанам физических строк,
    полученных из массовых окон запросов (`casmi_arm_v13_v8contract.py:1106-1191`),
    с запасом по ppm (20 против рабочих 10). На Kaggle/сетевых ФС рассеянное
    чтение катастрофично (0.047 МБ/с на 4 KiB против 223.6 МБ/с на 128 MiB,
    `results/2026-W47.md:155`).
14. **Оверлап GPU и CPU-стадий**: пока inverse считается в дочерних процессах на
    обеих GPU, главный поток считает library/analog признаки
    (`submit.py:443-521`, `while_running`), с требованием побитовой идентичности.
    Экономия в их замере — «~6-7 min on 2xT4».
15. **Обход деревьев LightGBM на GPU** (`casmi.forest`) при бит-в-бит совпадении
    с CPU-предсказаниями (`rank.py:478-513`; проверка в `results/2026-W48.md:26`:
    1.37M×1500×12, 0 различий, ~30× быстрее).
16. **Блочное вычисление признаков по целым запросам** (`feature_blocks`,
    `rank.py:317-332`): query-relative признаки точны поблочно, а полная матрица
    (~100 float-колонок × десятки миллионов строк) никогда не материализуется.
17. **Слитый однопроходный фичеризатор**: один `MolFromSmiles` на уникальный SMILES
    → FP + molgraph + morgan2 (`stage1_fast.py`), и разреженный
    `GetNonzeroElements()` вместо плотного вектора 7168.
18. **Прогрессивная дедупликация таутомеров**: `TautomerEnumerator` запускать
    только там, где совпал «тяжёлый скелет» (`submit.py:1040-1156`) — у них
    «~20x fewer calls, bit-identical output». Для нашей метрики (InChIKey14 после
    канонизации таутомеров) это прямо применимо.
19. **Ledger уровней + interim-сабмит на каждом уровне** (`submit.py:1196-1232`):
    упавшая стадия не обнуляет прогон, а публичный скор при пробе показывает,
    какая стадия упала.

### 7.4 Чего НЕ повторять (их же отрицательные результаты)

20. **PoE поверх стадии 2.** Офлайн .5649 → .5962, на LB .408 против .484 у
    простого LightGBM (`results/2026-W46.md:89`, `results/2026-W45.md:15`).
    Прямая параллель с нашим 15.12: public-layer стэкинг рассыпался на private.
21. **Env prior** — +.0065 офлайн и ноль у судьи, не принят
    (`results/2026-W41.md:33`, `results/2026-W43.md:32`).
22. **Mined-децои в inverse** — +0.011 на стадии 1 и −0.001 на стадии 2
    (`results/2026-W41.md:8`). Выигрыш первой стадии не переносится.
23. **Опора на популярность** даёт ~+1.6 pp публичного LB (`results/2026-W48.md:95`),
    но это ставка на то, что скрытый тест по популярности похож на публичный;
    `pc_sids` они при этом запретили полностью. Если у нас есть сомнения в
    совпадении распределений — это первый кандидат на удаление, и мерить надо
    leak-free eval'ом, а не дельтой публичного LB.
