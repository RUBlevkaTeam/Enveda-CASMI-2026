<!-- Перечень всего, что грузит финальный ноутбук (c10/c8), вердикты по правилу воспроизводимости весов и план замены. 4 подсистемы, каждая перепроверена независимо. -->

# Допуск финального сабмита: перечень и план замены весов

**Дата:** 2026-10-15. **Статус:** проект решения.
**Область:** финальные кандидаты c10 и c8, а также все форки E006 (c2–c10). Это `artifacts/kaggle/e006_c10_kernel/` (20 датасетов) и `artifacts/kaggle/e006_c8_kernel/` (26 датасетов).
**Основание:** аудит четырёх подсистем: Engine 1, PubChem-канал, Engine 2, симуляторы + OURS + zoli. Каждый аудит независимо перепроверен, правки проверяющих учтены. 15 октября дополнительно проверены карточки датасетов ahmedberatozer (лицензии) и лог c10.

---

## 0. Коротко

1. **c4, c8 и c10 в текущем виде выбирать финалом нельзя.** Они грузят веса ahmedberatozer, для которых нет опубликованного кода обучения:
   - FPNet банка Engine 1 (`fpnet_full1.pt`);
   - FPNet A, B и D семейств (`fe_A`, `fe_B`, `fe_D`; D — это дообученный DreaMS);
   - ранкер Engine 1 (`ranker_v4b.pkl`);
   - модель фрагментов fragnet (stage A и B);
   - FPNet A+B PubChem-канала (`v3 fpnet_0/1`).

   По ответу хоста это основание снять сабмит с лидерборда, а не только лишить приза. c8 дополнительно грузит ранкеры zoli800, которые питаются копией FPNet prvsiyan.
2. **Уже чисто:**
   - все данные: пул v2-pool, PubChem-tier и популярность dmitriigluzdov, COCONUT, ChEBI/LIPID MAPS, train.parquet;
   - наш OURS: A4P, A3, `fpnet_f*`, приоры;
   - код слияния из публичных ноутбуков;
   - ICEBERG и GLACIER — это официальные чекпойнты MassSpecGym, но тензоры ещё нужно сверить.
3. **Что выяснилось 15 октября и меняет план:**
   - **Код ahmedberatozer (`code/casmi` и `code/fe_v4`) с 2026-10-13 под MIT.** Это записано в карточках v4b-models и v3-models. Архитектуру FPNet, загрузчик данных `traindata.Data`, движок Engine 1 и `chem.score_key` можно переносить в наш датасет и использовать с атрибуцией. Код обучения к весам он при этом не выложил: в карточке `fpnet-full1` сказано только «Weights only», «trained only on train.parquet».
   - **Код обучения FPNet prvsiyan опубликован.** Это `TRAIN_SCRIPT_SRC` в его публичном ноутбуке `analog-propagation-casmi-2026-baseline` (Apache-2.0). Значит, `fp-models-v2` — это «риск», а не «недопуск». Остаток риска снимается, если перезапустить его скрипт нашей подготовкой данных: около 2 ч T4 на модель.
   - Код обёрток ICEBERG и GLACIER (`ice_runner`, `fuse`, `gl_runner`, шимы) по-прежнему без явной лицензии: в карточке и README её нет.
4. **Рекомендация:**
   - (a) за 2–3 дня собрать **Ч-мин** — финал без Engine 1, как страховку;
   - (b) сразу отправить запросы авторам («План 0»): если ahmedberatozer опубликует код обучения, большая часть работы отпадёт;
   - (c) за 3–4 недели собрать **Ч-полн**: своя FPNet двух архитектур, своя симуляция и свои ранкеры;
   - (d) ZOLI из финалов исключить (−0.001, ничья);
   - (e) больше не отправлять на LB сборки с недопустимыми весами.

   Финал, по словам участника, около 14 декабря, так что время на Ч-полн есть.

---

## 1. Правило и шкала

**Правило** (ответы хоста от 13–14 октября, `docs/discussions-2026-10-15.md` §1):
- Чужие веса допустимы, только если предоставлены их исходный код обучения и разрешённые данные. Иначе модель переобучаем своим кодом; архитектуру участника брать можно.
- Официальные чекпойнты одобренных моделей (ICEBERG и GLACIER MSG, DreaMS SSL, FRIGID) допустимы со ссылкой на код авторов и с нашим кодом инференса. Дообученный другим участником DreaMS без его кода не допускается.
- Данные и их пересборка из первоисточников допустимы. Численные данные, которые породила невоспроизводимая модель, — под подозрением.
- Правило одно для приза и для лидерборда. Проверить могут любой сабмит.

**Вердикты:**
- **ДОПУСК** — разрешено, нужна только атрибуция.
- **РИСК** — формально спорно: неполный код, лицензия, не сверено.
- **НЕДОПУСК** — нарушает правило.
- **НЕ ГРУЗИТСЯ** — датасет подключён, но файл не читается.

**Уровни строгости финала:**
- **S (строгий, рекомендуется).** Всё загружаемое — это:
  - наш код и наши веса;
  - официальный чекпойнт одобренной модели;
  - первоисточник или детерминированная производная от него.
- **P (прагматичный).** Плюс чужие веса, к которым опубликован код обучения, но не хватает обвязки данных (FPNet prvsiyan, `rank_train.npz`). Финал уровня P — только с явно записанным риском и лучше после ответа хоста.

---

## 2. Полная таблица артефактов

Сокращения: «яч.» — ячейка ноутбука c10 (в c8 ячейки 7, 12, 15, 17, 18, 20, 22, 26, 29, 30, 31 побайтно совпадают; отличаются 13, 24 и 33). v4b — `ahmedberatozer/casmi26-v4b-models`, v3 — `ahmedberatozer/casmi26-v3-models`.

### 2.1 Engine 1 (ahmedberatozer v4n, яч. 7, 17, 18, 20) → список BASE

| # | Датасет / файл | Что это | Где грузится | Код обучения | Вердикт | Замена | Трудоёмкость |
|---|---|---|---|---|---|---|---|
| E1-1 | `casmi26-fpnet-full1` / `fpnet_full1.pt` | FPNet спектр → фингерпринт (d 512, 8 слоёв, 10 226 бит), банк движка. Задаёт f·z: признаки fz_\*, fp_\*, el_\*, gen_rank_fz, \*_x_fz, порядок frag_max_cand, а также наборы фрагментов семейств fragnet, frag2 и derivation | яч. 18 `ModelBank`; если glob промахнулся, молча берётся `fpnet_0.pt` | **Частично.** Архитектура и `traindata.Data` есть (MIT). Цикла обучения, функции потерь и `split.parquet` нет. Карточка: «trained on ALL train folds incl. np-examples», только train.parquet | **НЕДОПУСК** | Своя FPNet той же архитектуры с нашим циклом обучения (WP6). Резервный путь заменить на assert | средняя–большая |
| E1-2 | v4b / `fe_A.pt` (sha совпадает с `fpnet_0.pt`), `fe_B.pt` | FPNet A и B, слоты семейства model_views: 7 признаков ранкера. Наборы фрагментов от них **не** зависят | яч. 18 `V1FE`; `context()` вызывается всегда, даже при families=[] | Частично, как у E1-1 | **НЕДОПУСК** | Убрать вместе с семействами: обойти V1FE и вызывать `E.run()` (E1-lite) | малая (но нужен новый ранкер) |
| E1-3 | v4b / `fe_D.pt` (486 МБ) | Дообученный DreaMS → фингерпринт; признаки fzD_\* и fzABD_\* | яч. 18 V1FE (fpnet6 → dreams_model) | **Нет.** `train_dreams_fp.py` не опубликован. Хост прямо запретил чужой fine-tune DreaMS без кода | **НЕДОПУСК** | Убрать: DreaMS в ранкере даёт < 0.004 (по форуму), заодно экономится время GPU | малая |
| E1-4 | v4b / `ranker_v4b.pkl` | LightGBM lambdarank, 160 признаков, 4 бустера, 500 раундов; формирует BASE | яч. 18 (загрузка), яч. 20 (скоринг топ-60) | **Частично.** Есть общий `RankerBag`. Драйвера симуляции и сборщика строк нет (`simulate_v1ctx.py`, `replay_ctx.py`, `build_v4v1.py`, `casmi.pipeline`) | **НЕДОПУСК** | Наша симуляция на `Engine.run` и наш LightGBM на 94 признаках (WP7) | большая |
| E1-5 | v4b / `fpnet_0.pt` | Резервный банк (то же, что fe_A) | яч. 18 (fallback), яч. 7 (проверка sha) | Частично | **НЕДОПУСК** (дремлет) | Удалить ветку fallback | малая |
| E1-6 | v4b / `fe_v4/res/fragnet/stageA.npz`, `stageB.txt` | Обученные таблицы LLR фрагментов (A) и LightGBM на 31 признак (B) → 14 признаков fn_\* | `fragnet.prepare` из V1FE | A — частично: `fit_chain` есть, наборов и счётчиков нет. B — нет | **НЕДОПУСК** | Убрать семейство (E1-lite). Позже, по желанию, пересобрать своим драйвером из MIT-функций | малая / средняя |
| E1-7 | v4b / `fragnet/countsA.npz`, `featB.npz`, `sets.pkl` | Промежуточные данные обучения fragnet | только проверка sha в яч. 7 | Сборщика нет | **НЕ ГРУЗИТСЯ** | Снять проверку sha по MANIFEST | малая |
| E1-8 | v4b / `fe_v4/res/derivation/prior_tables.pkl` | Счётные приоры трансформаций класса 3 (COCONUT, без спектров) → 19 признаков dg_\*, dp_\*, dj_\* | `derivation.prepare` | Сборщика нет | **РИСК** | Убрать семейство; позже — свой сборщик | малая / средняя |
| E1-9 | v4b / `parity_fixture.pkl`, `rec_*.npy`, `frag2/*`, `analog_struct/*` (14 файлов) | Тестовая фикстура и детерминированные таблицы по SMILES пула (analog_struct проверен: обучаемых параметров нет) | семейства V1FE | n/a | ДОПУСК | Уходят вместе с семействами | — |
| E1-10 | v4b / `code/casmi/*`, `code/fe_v4/*` (вкл. `hooks_v1.py`, `chem.score_key`) | Код инференса движка и семейств. `hooks_v1` подменяет `E.generate`. `chem.score_key` используется в яч. 26, 30, 33 и 34 | яч. 7/17/18/20/26/30/33/34, pc_runner | n/a. **MIT** с 2026-10-13 (карточка проверена 10-15); `dreams_model.py` — реимплементация DreaMS (MIT) | **ДОПУСК** | Перенести в наш датасет с текстом MIT, чтобы не подключать v4b вместе с весами | малая |
| E1-11 | v4b / `MANIFEST.json` | Конфиг и sha всех файлов v4b | яч. 7 (sha), яч. 18, яч. 24 (`run_manifest(families=MAN[...])`) | n/a | ДОПУСК | Свой манифест; правки яч. 7, 18, 24 | малая |
| E1-12 | `casmi26-v2-pool`: `pool_meta.parquet`, `train_structs.parquet`, `pool_fp.npy` (909 МБ), `fp_bits.npy` (10 226 бит из 16 551 бита `raw_fingerprint`), `train_fp_sel.npy`, `pool_frag_off/mass.npy` | Пул 710 701 структура (train + COCONUT), детерминированные фингерпринты RDKit и массы фрагментов | яч. 17 (симлинки), яч. 18 (Pool, Library), pc_runner | n/a. Карточка: только train.parquet и COCONUT (CC BY 4.0) | ДОПУСК | Оставить с атрибуцией COCONUT. Пересобирать только с тем же порядком строк (к нему привязаны pool_lsid и lpmid) | — |
| E1-13 | dmitriigluzdov / `pool_lsid.npy`, `pool_lpmid.npy` | Популярность PubChem по строкам пула (POOLPOP, μ 0.15) | яч. 20 | n/a, в датасете есть `build_pop.py` | ДОПУСК | — | — |
| E1-14 | соревнование / `train.parquet` | Спектральная библиотека | яч. 17 | n/a | ДОПУСК | — | — |
| E1-15 | v3 / `ranker_0.pkl` | Ранкер v3.6; в ноутбуке служит только якорем пути V3MOD | яч. 7 `find()` | Частично | **РИСК** (подключён, не загружается) | Переписать якорь, отключить датасет | малая |
| E1-16 | `metric/rdkit-2026-3-3-wheel` | RDKit 2026.03.3, как у скорера. Жёсткая зависимость: ключи и фингерпринты сгенерированных кандидатов должны совпадать с `pool_fp` | яч. 7 (assert версии) | n/a | ДОПУСК | Пересборку таблиц делать только этой сборкой | — |

### 2.2 PubChem-канал (яч. 7, 15, 22, 24, 29, 31)

| # | Датасет / файл | Что это | Где грузится | Код обучения | Вердикт | Замена | Трудоёмкость |
|---|---|---|---|---|---|---|---|
| PC-1 | v3 / `fpnet_0.pt`, `fpnet_1.pt` (FPNet A+B) | z по 10 226 битам. Проход 1 — блок ECFP4, топ-5000; проход 2 — полный raw-fp. Дальше fz_top и best_pool_fz → rel (гейт REL_TH 600, продвижение rel > 150 в c10 и > 250 в c8); S → продвижение S > 6 и pop ≥ 5 | яч. 15 pc_runner (подпроцесс, `assert len(models) == 2`) | **Частично.** Архитектура и Data есть (MIT), цикла нет. Данные заявлены автором: train.parquet + COCONUT | **НЕДОПУСК** | **План 0:** автор публикует цикл обучения. **План B:** два наших сида той же архитектуры из WP6. **План A:** наш FPNet Morgan-2048 в новом раннере (WP4) | средняя |
| PC-2 | v3 / `code/casmi/*` | Код pc_runner (fpnet, chem, spectra); sha совпадает с v4b | яч. 7 (V3CODE), яч. 15 | n/a, **MIT** | ДОПУСК | V3CODE направить на перенесённый код, v3 отключить | малая |
| PC-3 | `ahmedberatozer/casmi26-pubchem-tier` / `pc_mass`, `pc_off`, `pc_smiles` (105,9 млн структур) | Хранилище структур PubChem | яч. 7 `find()` (берёт самый короткий путь) | n/a | ДОПУСК | Можно отключить: `find()` сам возьмёт зеркало в dmitriigluzdov | — |
| PC-4 | dmitriigluzdov / `pc_lsid.npy`, `pc_lpmid.npy` | Приор log1p(SID) + log1p(PMID), λ 0.25, объединение с топ-200 | яч. 15 V17_PATCH | n/a, есть `build_pop.py` | ДОПУСК | — | — |
| PC-5 | код E006: CORE, V17_PATCH, RUNNER, merge/promote; константы LIB_TAU 0.9, REL_TH 600, слоты, S_TAU 6, rel 150/250 | Гейт, слоты и продвижение | яч. 15, 22, 24, 29 | n/a, Apache-2.0 | ДОПУСК | REL_TH и rel заданы в сырых единицах f·z банка A+B: при смене модели их нужно перекалибровать. S_TAU от масштаба не зависит | — |

### 2.3 Engine 2, PairTail и rank2 (яч. 12 и 34)

| # | Датасет / файл | Что это | Где грузится | Код обучения | Вердикт | Замена | Трудоёмкость |
|---|---|---|---|---|---|---|---|
| E2-1 | `prvsiyan/casmi26-fp-models-v2` / `fp_single_s2.pt`, `fp_merged_m1.pt` | FPNet prvsiyan на 6 930 бит; zlog даёт 12 из 31 базовых признаков | яч. 12 eng_runner (glob `fp_*.pt` с фильтром пути `casmi26-fp-models-v2`) | **Частично, по существу есть.** `TRAIN_SCRIPT_SRC` в ноутбуке `analog-propagation-casmi-2026-baseline` (Apache-2.0): AdamW, BCE + контраст, 63 негатива, merge_p 0.6; карточка датасета ссылается на него. Нет подготовки данных (`spec.npz`, `fp_meta`, пул), валидационного сплита и точных CLI | **РИСК** (низкий–средний) | Перезапустить опубликованный скрипт prvsiyan на нашей подготовке данных → свои `fp_single` и `fp_merged` (WP8a) | средняя (~1 день + ~8 GPU-ч) |
| E2-2 | `prvsiyan/casmi26-ranker-features` / `rank_train.npz` (142 762 × 31) | Строки pv-ранкера: 8 HGB, вес 0.88, обучаются в ноутбуке. 12 колонок посчитаны FPNet prvsiyan | яч. 12 `fit_pv_rankers` | Обучение ранкера — в ноутбуке. Сборщик строк `make_ranker3.py` не опубликован | **РИСК** (низкий–средний) | Свой драйвер строк с OOF-логитами нашей FPNet (WP8b). Временно — отключить pv-ранкер (WP3) | большая |
| E2-3 | `megayak/casmi26-simulated-ranker-rows` / `sim_rank_rows_fppair.npz` | Строки PairTail: 2 LGBMRanker, смесь 0.85/0.15, топ-1 закреплён. FP-колонки посчитаны FPNet megayak | яч. 12 (патч PairTail) | Ранкер — наш код. Запуск FPNet megayak и драйвер строк не опубликованы | **РИСК** (средний) | Убрать PairTail (−0.003 LB, измерено c2) или перегенерировать строки (WP8b). Перевод на nofp-строки бессмыслен: это те же строки, что у «нашего ранкера» | малая / большая |
| E2-4 | megayak / `sim_rank_rows_nofp.npz` (399 790 × 51) | Строки «нашего ранкера» Engine 2: 4 HGB, вес 0.12, детерминированные признаки | яч. 12 `fit_rankers` | Генератор не опубликован; моделей в строках нет (вывод из README, разбивки 51 = 31+8+5+7 и use_fp=False; сам файл не открывали) | ДОПУСК (низкий риск) | Оставить. Позже — своя регенерация (WP8b). Лицензии нет, перезаливать нельзя | — |
| E2-5 | megayak / `ours_fpnet_*.pt`, `sim_rank_rows_fp16k.npz` | FPNet megayak и строки | не грузится | нет | НЕ ГРУЗИТСЯ | Датасет нужен ради E2-4. Допустимо ли держать подключёнными неиспользуемые веса — открытый вопрос | — |
| E2-6 | `hengck23/hengck23-dreams-enveda-casmi26` (весь) | Веса DreaMS (дообучены или нет — не задокументировано), эмбеддинги, демо-код | не грузится. Но яч. 29 ищет `dreams_np_*.npy` по **всем** датасетам | нет | **НЕ ГРУЗИТСЯ, РИСК** | Отключить датасет и удалить ветку в яч. 29 | малая |
| E2-7 | `prvsiyan/coconut-casmi26-candidates`: `coco_fp/mass/meta`, `fp_bits.npy` (6 930) | COCONUT, 436 389 структур (в логе 499 133 — это вместе с bio), 6 930-битные фингерпринты RDKit. Правило отбора битов задокументировано: частота от 0.5% до 99.5% | яч. 12 `build_pool` | n/a | ДОПУСК | — | — |
| E2-8 | `prvsiyan/chebi-lipidmaps-casmi26`: `bio_*` | +62 744 структуры ChEBI и LIPID MAPS | яч. 12 | n/a | **РИСК** (16.10: лицензия CC BY-NC-SA 4.0 — share-alike; со слов prvsiyan) | собрать `bio_*` самим из ChEBI и LMSD (`scripts/build_external.py`) или `sergiomalv/casmi-chebi-lmsd-structures` (CC BY 4.0, не проверено) | малая |
| E2-9 | код `pv.py`, `pv_fp.py`, `casmi_engine.py`, `eng_runner`, патч PairTail, ячейка rank2 | Engine 2, обучение ранкеров в рантайме, смесь, rank2 | яч. 12, 34 | n/a, Apache-2.0 | ДОПУСК | Патч для чистого варианта (WP3) | малая |

### 2.4 Симуляторы ICEBERG и GLACIER (яч. 7, 22, 26, 29, 30, 31, 33)

| # | Датасет / файл | Что это | Где грузится | Код обучения | Вердикт | Замена | Трудоёмкость |
|---|---|---|---|---|---|---|---|
| SIM-1 | `casmi26-iceberg` / `ckpt/gen.pt`, `ckpt/inten.pt` | ICEBERG 2.1 msg_all (MassSpecGym), пересохранён как {hyper_parameters, state_dict} | яч. 22 `ice_runner` (подпроцесс) | **Да:** ms-pred (MIT), `configs/iceberg/msg_all`, `run_scripts/iceberg/msg_all/run_all.sh` | ДОПУСК **условно**: тензоры не сверены, в MANIFEST нет хэша источника | WP2: сверка `torch.equal` с официальными файлами Dropbox | малая |
| SIM-2 | `casmi26-glacier` / `ckpt/glacier.pt` | GLACIER MSG; sha исходного best.ckpt `5a47cecc…db11` | яч. 22 `gl_runner`; яч. 26, 30, 33 | **Да:** `run_scripts/glacier/01_train_joint.sh` | ДОПУСК **условно** | WP2 | малая |
| SIM-3 | `src/ms_pred/**` | Подмножество ms-pred, коммит 708148c2 | подпроцессы | n/a, MIT | ДОПУСК | Атрибуция | — |
| SIM-4 | `ice_runner.py`, `fuse.py`, `gl_runner.py`, `gl_fuse.py`, `shim/*` | Обёртка инференса, z-слияние, заглушки DGL, torch_scatter и LinSATNet. В раннерах дословная копия `spectra.py` его движка v6 | яч. 22, 26, 30, 33 | n/a. Лицензия датасетов «other», в описании и README лицензии кода нет (проверено 10-15) | **РИСК** (лицензия кода) | Попросить автора объявить MIT, как он сделал для v3 и v4b 13 октября. Иначе — своя обёртка (WP11) | малая / средняя–большая |
| SIM-5 | `wheels/*.whl.ice` (rdkit 2025.3.6 cp312, lightning, torchmetrics, lightning_utilities, einops) | Окружение симуляторов | яч. 7, 22 | n/a (BSD-3 / Apache / MIT) | ДОПУСК | — | — |
| SIM-6 | `eveliaveldrine/rdkit-wheels` | Резервное RDKit 2025.3.6 | **не грузится**: в логе c10 выбрано колесо из casmi26-iceberg (cp312) | n/a | НЕ ГРУЗИТСЯ | Отключить | малая |
| SIM-7 | рантайм-файлы `ice_out.json.meta.json`, `gl_out.json.meta.json` | Метаданные прогона | яч. 24; assert в яч. 29 и 31 (status, device, rdkit '2025.03.6', n_*_fail) | n/a | — | Любая замена обёртки обязана писать эти поля | — |

### 2.5 OURS (наш A4P, яч. 13 в c10 и c8)

| # | Датасет / файл | Что это | Код обучения | Вердикт | Что сделать |
|---|---|---|---|---|---|
| O-1 | `kratosyan/casmi-code` | Наш пакет (инференс A4P) | наш | ДОПУСК | Закрепить версию датасета |
| O-2 | `casmi-artifacts` / `A4P.json` + 12 бустеров | LambdaRank, 118 признаков | да: `scripts/ltr.py train`; воспроизведён на Kaggle как A4R (ΔCALIB −0.0002) | ДОПУСК | Поставлять A4R (есть лог прогона): `ltr.py` менялся после обучения A4P |
| O-3 | `A3.json` + 12 бустеров | Отбор топ-50 кандидатов для фрагментации | да (`ltr.py`), прогона на Kaggle нет | ДОПУСК | Добавить этап `a3train` |
| O-4 | `fpnet_f0..f3.pt` | Наш FPNet: Morgan-2048 в таутомерной форме, 7.1M параметров | да: `train_fpnet.py` / `fpnet_train.py`, коммит 904293b | ДОПУСК | Записать точную CLI и версию кернела или повторить обучение на Kaggle |
| O-5 | `coconut_priors.parquet` | NP-приоры COCONUT (поля NP-Classifier публикует сам COCONUT) | `build_external.py --priors` | ДОПУСК | Цитировать COCONUT и NP-Classifier |
| O-6 | `casmi-static`: `coconut`, `structures`, `lit`, `pmid_by_ik14`, `morgan2048(_taut)`, `fp_keys` | Пул и данные | наши скрипты сборки | ДОПУСК | — |
| O-7 | `A4Q*`, `gen_rank`, `gen_merge`, `piece_lib`, `popprior` | Не грузятся | наш | НЕ ГРУЗИТСЯ | Убрать из версии датасета, которую подключает финал |
| O-8 | `kratosyan/rdkit-wheel` | Резервный RDKit 2026.03.3 | n/a | ДОПУСК | — |

### 2.6 Код слияния (яч. 24, 26, 29, 30, 31, 33, 34)

| # | Что | Вердикт | Замечание |
|---|---|---|---|
| F-1 | Гейт и слоты PubChem, RRF (α 0.6, K 3), GL-рерэнк внутри одной формулы, хвост V1.1, metric-fusion, наблюдатель, факториал E005–E007 (окно 40, ice_fallback), OURS-GAP, rank2, rel150 | ДОПУСК (публичные ноутбуки, Apache-2.0; благодарности в яч. 03 и 04 сохранены) | Зависит от `chem.score_key` (E1-10, MIT) и от assert: ENG покрывает все молекулы (яч. 29), статус ICE ok (яч. 29), непустые списки PC и ENG на smoke-прогоне (яч. 31) |

### 2.7 zoli800, только c8 (яч. 13 `_zoli_run`)

| # | Датасет / файл | Что это | Код обучения | Вердикт | Что сделать |
|---|---|---|---|---|---|
| Z-1 | `casmi-v4-evidence-assets` / `public_fp/fp_merged_m1.pt`, `fp_single_s2.pt`, `fp_bits.npy` | Копия FPNet prvsiyan (размеры совпадают, sha не сверен) | как у E2-1 | **РИСК** | Убрать ZOLI. Учесть, что `--extensions` читает и хэширует эти .pt даже при `v4_rankers=[]` |
| Z-2 | `casmi-v4-release` / `public_fp_ranker.json`, `joint_ranker.json` | **Целиком** дают итоговый список zoli: веса 0.5 + 0.5, базовый ранкер с весом 0 | частично: код в релизе есть, но признаки от Z-1, а точка входа обучения не найдена | **РИСК → исключить** | Убрать ZOLI. `v4_rankers=[]` даст другую, неизмеренную модель |
| Z-3 | `casmi-v3-assets` / `models/retrieval_{morgan,morgan_refined,path}/best.pt` | Собственные энкодеры zoli | частично: команды есть в REPRODUCIBILITY_V3, скриптов у нас нет, аргументы refined-прогона не сохранены | РИСК | Скрипты — в репозиторий команды |
| Z-4 | `casmi-v3-assets` / `ranker.json` | V3-ранкер, вес 0 | частично | РИСК | Вместе с ZOLI |
| Z-5 | `analog_index`, каталоги, `pubchem_candidates.sqlite` (Zenodo 15529765, CC BY 4.0, см. provenance.json) | Данные | n/a | ДОПУСК | — |
| Z-6 | `src/*.py`, `baseline_runtime`, wheelhouse (вкл. ms_entropy в evidence-assets), offline torch | Код и окружение команды | n/a | ДОПУСК | — |
| Z-7 | `glacier_public.pt` | Не грузится: GLACIER у zoli выключен | — | НЕ ГРУЗИТСЯ | — |

**Итог по недопустимым и рискованным позициям:**
- **НЕДОПУСК** — все от ahmedberatozer: E1-1…E1-6 и PC-1.
- **РИСК:**
  - E1-8, E1-15;
  - E2-1, E2-2, E2-3, E2-6;
  - SIM-4 (лицензия кода);
  - SIM-1 и SIM-2 до сверки тензоров;
  - всё zoli.

---

## 3. Граф зависимостей

### 3.1 Схема

Цвета: красный — НЕДОПУСК, жёлтый — РИСК или условный допуск, зелёный — ДОПУСК, серый — промежуточные списки.

```mermaid
flowchart LR
  classDef bad fill:#f4c7c3,stroke:#a61b1b,color:#000
  classDef risk fill:#fde9b5,stroke:#8a6100,color:#000
  classDef ok fill:#cfe8d5,stroke:#1e6b34,color:#000
  classDef out fill:#dde3ea,stroke:#3c4a5a,color:#000

  subgraph ENG1["Engine 1 (яч. 17-20)"]
    TR["train.parquet"]:::ok
    POOL["v2-pool: pool_meta, pool_fp, fp_bits, frag"]:::ok
    FULL1["fpnet_full1.pt"]:::bad
    FEAB["fe_A / fe_B"]:::bad
    FED["fe_D (DreaMS-FT)"]:::bad
    FRAGN["fragnet stageA/B"]:::bad
    PRIOR["prior_tables"]:::risk
    DET["frag2 / analog_struct / rec_*"]:::ok
    X94["94 признака Engine.run"]
    MV["model_views (7)"]
    FAM["fragnet+frag2+derivation+analog_struct (59)"]
    RK1["ranker_v4b (160)"]:::bad
    POP1["pool_lsid/lpmid"]:::ok
    BASE(["BASE top-60"]):::out
  end
  TR --> X94
  POOL --> X94
  FULL1 --> X94
  FULL1 --> FAM
  FRAGN --> FAM
  PRIOR --> FAM
  DET --> FAM
  FEAB --> MV
  FED --> MV
  X94 --> RK1
  MV --> RK1
  FAM --> RK1
  RK1 --> BASE
  POP1 --> BASE

  subgraph PCH["PubChem-канал (яч. 15)"]
    V3["v3 fpnet_0/1"]:::bad
    PCT["PubChem tier + pc_lsid/lpmid"]:::ok
    PC(["PC: топ-25, fz_top, rel, S"]):::out
  end
  V3 --> PC
  PCT --> PC
  POOL --> PC

  subgraph ENG2["Engine 2 (яч. 12)"]
    PVFP["prvsiyan fp-models-v2"]:::risk
    RT["rank_train.npz"]:::risk
    FPP["fppair rows"]:::risk
    NOFP["nofp rows"]:::ok
    COCO["COCONUT + ChEBI/LM"]:::ok
    ZLOG["zlog -> 12 FP-признаков"]
    PV["pv-ранкер 0.88"]
    OR2["nofp-ранкер 0.12"]
    PT["PairTail 0.15"]
    ENG(["ENG top-40"]):::out
  end
  PVFP --> ZLOG
  ZLOG --> PV
  RT --> PV
  ZLOG --> PT
  FPP --> PT
  NOFP --> OR2
  COCO --> PV & OR2 & PT
  PV & OR2 & PT --> ENG

  subgraph SIMS["ICEBERG / GLACIER (яч. 22)"]
    ICEIN["вход: BASE ∪ ENG ∪ PC"]
    ICE["ICEBERG msg_all"]:::risk
    GL["GLACIER MSG"]:::risk
  end
  BASE --> ICEIN
  ENG --> ICEIN
  PC --> ICEIN
  ICEIN --> ICE & GL

  subgraph OURSG["OURS (яч. 13)"]
    OFP["fpnet_f0-3"]:::ok
    A3["A3"]:::ok
    A4P["A4P + coconut_priors"]:::ok
    OURS(["OURS top-40"]):::out
  end
  OFP --> A3 --> A4P --> OURS
  OFP --> A4P

  subgraph ZOLIG["zoli (только c8)"]
    ZFP["public_fp = копия prvsiyan"]:::risk
    ZENC["энкодеры zoli"]:::risk
    ZRK["public_fp_ranker + joint_ranker"]:::risk
    ZOLI(["ZOLI"]):::out
  end
  ZFP --> ZRK
  ZENC --> ZRK
  ZRK --> ZOLI

  FIN(["гейт lib_max + слоты/продвижение PC -> RRF(BASE, ENG 0.6) -> GL-рерэнк -> хвост -> OURS/ZOLI в пробелах (нет GL и ICE) -> rank2"]):::out
  BASE --> FIN
  PC --> FIN
  ENG --> FIN
  ICE --> FIN
  GL --> FIN
  OURS --> FIN
  ZOLI --> FIN
```

Две скрытые связи, которые на схеме легко пропустить:
1. **Множество «пробелов»** (молекулы без GL и без конечных значений ICE), где голосуют OURS и ZOLI, задаётся входом ICE, а вход ICE — это BASE ∪ ENG ∪ PC. Поэтому замена Engine 1, Engine 2 или PubChem-канала меняет, где работает OURS.
2. **GLACIER включается только при непустом словаре ICE** (яч. 22, 26, 30, 33). Вход GL строится функцией ICE, и assert в яч. 29 требует, чтобы статус ICE был ok. Убрать ICE значит выключить и GL: ориентировочно −0.01…−0.02 и падение ноутбука.

### 3.2 Каскад: что меняем → что переобучить и перекалибровать

| Меняем | Переобучить | Перекалибровать | Проверить в ноутбуке |
|---|---|---|---|
| `fpnet_full1` → наша FPNet (банк E1) | ranker_v4b, потому что меняется распределение fz_\*. Если возвращать семейства — их наборы фрагментов зависят от f·z | POOLPOP_MU 0.15, ICE_LAM, GL_LAM, RRF α/K, β OURS | glob-путь и fallback в яч. 18, sha в яч. 7 |
| `fe_A`, `fe_B`, `fe_D` → убрать | Ранкер: пропадают 7 признаков model_views | — | V1FE не вызывать: `context()` требует банки, а `model_paths=[]` падает на `np.concatenate([])` |
| fragnet и derivation → убрать | Ранкер | — | self_test derivation в яч. 18 |
| `ranker_v4b` → наш | — | Константы слияния (LIB_TAU от ранкера не зависит) | яч. 20: `C, X, info = E.run(...)`, `rank_score(X, FEATURES)`; яч. 22: `del V, E, bank`; яч. 24: `MAN[...]` |
| Обход V1FE (E1-lite) | — | — | `hooks_v1` больше не подменяет `E.generate`: сравнить ключи BASE на ~50 молекулах псевдотеста |
| `v3 fpnet_0/1` → наши | — | REL_TH 600, rel 150/250 (сырые единицы f·z). S_TAU 6 от масштаба не зависит, пока набор прохода 2 тот же | V3MOD: ровно два файла `fpnet_*.pt`; интерфейс `pc_lists.json` (разд. 4, WP4) |
| FPNet prvsiyan → наша той же архитектуры | Строки `rank_train` и `fppair` (12 FP-колонок, OOF). pv-ранкер и PairTail дообучатся в рантайме сами | Вес rank2 и PairTail — проверить на LB | Фильтр пути `casmi26-fp-models-v2` в eng_runner; имена `fp_*.pt`, в имени модели объединённого спектра должно быть «merged» |
| Engine 2 без FP (E2-S) | — | rank2 может начать вредить; меняется набор ICE_UNION | Патчи (a)–(e) из WP3 |
| Обёртка ICE/GL → наша | — | ICE_LAM и GL_LAM, если скоры не совпадут бит в бит | Контракт `out.json` (сначала всё null), поля meta для яч. 29 и 31 |
| Engine 1 → убрать | — | BASE строится из OURS и ENG, гейт lib_max — из OURS, POOLPOP неприменим | `chem.score_key` из перенесённого кода; меняются вход ICE и множество OURS-GAP |
| Наш `fpnet_f*` | A3 (fp_\*), затем A4P (fp_\* и frag_\* через A3) | β OURS | — |
| ZOLI → убрать | — | — | Отключить 6 датасетов zoli |

### 3.3 Как ноутбук ломается при заменах (чек-лист для каждой сборки)

1. **Яч. 22** выполняет `del V, E, bank` внутри try ICE. Если V нет, ICE падает, `items` не определяется, GLACIER тоже падает. **Тихо** теряется около 0.02.
2. **Яч. 24** пишет `run_manifest(families=MAN['families'])`. Без MAN кернел падает до слияния: RRF, OURS и rank2 не выполнятся.
3. **Яч. 18:** если glob `casmi26-fpnet-full1` промахнулся, ноутбук молча берёт `V4MOD/fpnet_0.pt`, то есть недопустимые веса. Нужно заменить это на assert с путём к нашей модели.
4. **`find()`** выбирает самый короткий путь среди всех датасетов. В наших новых датасетах не должно быть файлов `pool_meta.parquet`, `fp_bits.npy`, `pool_lsid.npy`, `pool_lpmid.npy`, `pc_smiles.npy`, `pc_lsid.npy`, `test.parquet`, `ranker_0.pkl`. Исключение — когда мы намеренно подменяем файл, а чужой отключаем.
5. **pc_runner** требует ровно два файла `fpnet_*.pt` в каталоге V3MOD. Модели по фолдам туда класть нельзя.
6. **Конфликт имени пакета `casmi`:** у ahmedberatozer `casmi`, и у нас `src/casmi`. Наш код запускать только подпроцессом.
7. **Яч. 29:** assert, что ENG покрывает все молекулы и что статус ICE ok. **Яч. 31** (smoke, 12 молекул): ENG, PC и ICE/GL meta должны быть непустыми и без ошибок.
8. **Яч. 29:** глобальный поиск `dreams_np_*.npy`. Ветку удалить.

---

## 4. План работ

Приоритет: P0 — нужно для Ч-мин, P1 — для Ч-полн, P2 — условно. Время — работа одного агента. Потоки можно вести параллельно. Публикация датасетов и кернелов на Kaggle — по согласию пользователя, как и раньше.

### WP0. Гигиена и «чистая» сборка — P0, 0.5–1 дня, без GPU
**Что делаем:**
- В `scripts/prepare_kaggle_e006.py` добавить allowlist для `dataset_sources`: сборка падает, если подключён датасет не из списка.
- Добавить флаги (имена предлагаемые):
  - `--clean` — отключает hengck23, eveliaveldrine, `ahmedberatozer/casmi26-pubchem-tier` и шесть датасетов zoli; удаляет ветку DreaMS в яч. 29;
  - `--no-e1`, `--e2-nofp`, `--pc-ours`, `--e1-own` — для WP3–WP7.
- Перенести MIT-код ahmedberatozer (`code/casmi`, при E1-lite без `fe_v4`) в наш датасет, например `kratosyan/casmi-e1-code`, с файлом LICENSE MIT и ссылкой на источник. После этого v3 и v4b можно не подключать. Учесть пункт 4 из 3.3 об именах файлов.
- Дополнить благодарности в яч. 03:
  - ms-pred, коммит 708148c2, MIT;
  - ICEBERG: Goldman et al., Anal. Chem. 2024; Wang et al. 2025, bioRxiv 10.1101/2025.05.28.656653;
  - GLACIER: Wang, Wang, Coley 2026, arXiv:2606.29161;
  - MassSpecGym: Bushuiev et al., NeurIPS 2024 D&B;
  - ссылки на Dropbox-чекпойнты и скрипты обучения ms-pred;
  - MIT-код ahmedberatozer;
  - ноутбуки prvsiyan, megayak, canqiang, flexonafft, obstacledeveloper, samanyu1808, antriksharya, seyitkaangunes (Apache-2.0);
  - dmitriigluzdov;
  - COCONUT (CC BY 4.0), ChEBI, LIPID MAPS, PubChem.
- Закрепить версии наших датасетов в метаданных и в docs.

**Критерий готовности:** сборка с `--clean` проходит smoke-прогон на Kaggle (12 молекул, яч. 31), и список датасетов совпадает с allowlist.

### WP1. Запросы авторам («План 0») — P0, 0.5 дня, дальше ждём ответа
Тексты вопросов — в 6.2. Отправляет пользователь. Срок ответа — 5–7 дней, остальную работу это не блокирует.
**Ценность:** если ahmedberatozer опубликует цикл обучения FPNet, `split.parquet` и сборщик строк ранкера (и код fine-tune DreaMS либо мы уберём fe_D), то E1-1…E1-6 и PC-1 станут допустимыми без переобучения. Это экономит WP6 и WP7, то есть 2–3 недели и 30–60 GPU-ч.

### WP2. Сверка ICEBERG и GLACIER — P0, 0.5 дня, кернел Kaggle на CPU с интернетом, без подключения к соревнованию
**Что делаем:**
- Скачать официальные файлы ms-pred: ICEBERG msg_all gen/inten из Dropbox `kwm35ih8tlfnshfrcq8ot` и `GLACIER_checkpoint.zip` из Dropbox `ta99j0mp1w7qzek5zvy3w`.
- Сравнить `torch.equal` по каждому тензору state_dict с `/kaggle/input/.../ckpt/*.pt`.
- Проверить, что sha256 GLACIER best.ckpt равен `5a47cecc…db11`, и что в `hyper_parameters` указан набор данных MSG, а не NIST.
- Записать хэши и URL в docs. Исправить в §1.2 docs атрибуцию префикса `5a47cecca707d3ab`: это хэш GLACIER, а не ICEBERG.

**Критерий:** совпадают все тензоры.
**Если не совпали:** это уже веса участника. Тогда берём официальный чекпойнт со своей обёрткой (WP11), что прямо разрешено.
**Вариант «убрать ICE/GL»:** −0.01…−0.02 (лестница v4: GL +0.014, ICE +0.008) и переделка ячеек 22, 26, 29, 30, 31, 33.

### WP3. Engine 2 в чистом виде (E2-S) — P0, 1 день
**Что делаем.** Набор патчей. Одно только `fp_models=[]` + `w_pv=0` роняет ноутбук.
- (a) В eng_runner: убрать вычисление `E.find('rank_train.npz')` в аргументах `E.main` и смешивать как `bl = S['ours']`.
- (b) В `casmi_engine.main`: пропустить `fit_pv_rankers` и его `score_molecules`, убрать `s_pv` из `make_submissions`.
- (c) В патче PAIRTAIL перенести якорь `del pvr\n` (там assert count == 1) или выключить PairTail.
- (d) Отключить `prvsiyan/casmi26-fp-models-v2` и `casmi26-ranker-features`.
- (e) Удалить ветку DreaMS в яч. 29.

`fp_models=[]` само по себе безопасно: FP-колонки станут нулями.

**Данные:** без изменений (`nofp`, COCONUT, bio).
**Критерий:** smoke проходит, ENG покрывает все молекулы. На псевдотесте записано изменение MRR списка ENG (ориентир по megayak: самостоятельный E2 0.337 → 0.272).
**Ожидаемая потеря в слиянии:** −0.005…−0.02 (оценка). Отдельно проверить rank2 на LB: с ослабленным ENG он может вредить.
**Вариант P:** оставить FPNet prvsiyan и `rank_train` (код обучения опубликован). Только с записанным риском (разд. 1).

### WP4. PubChem-канал на нашем FPNet (план A) — P0 для Ч-мин, 1.5–2 дня
**Что делаем:**
- Новый раннер в нашем пакете (например `src/casmi/pubchem_channel.py`), запуск подпроцессом.
- z: `casmi.fpnet_predict.predict_molecules`, среднее по `fpnet_f0..f3`.
- Фингерпринты окна: raw Morgan-2048 (`casmi.pubchem.raw_fingerprints`) на обеих сторонах. Таутомерную канонизацию делать только для топ-N, если укладываемся по времени.
- **Два этапа:** топ-5000 по f·z ∪ топ-200 по популярности → z-оценка внутри этого набора + 0.25·pop → исключить ключи пула → топ-25.
- `best_pool_fz` — тот же тип фингерпринта по `pool_meta.smiles` в окне ±10 ppm (если пусто — 30 ppm).

**Интерфейс** (менять нельзя):
- раннер выдаёт `{pc, pc_fz, pc_keys, fz_top, S, top_pop, best_pool_fz, target}`;
- `pc_keys` — ключ v14 (InChIKey14 таутомерной формы), как в `pool_meta.key`;
- для всех 12 smoke-молекул списки непустые.

**Калибровка.** Подобрать REL_TH и rel так, чтобы доли «агрессивных» и «продвинутых» молекул совпали с каналом A+B на псевдотесте: дамп `pdump` уже есть, наши FPNet на структурах псевдотеста работают как OOF. Квантили на видимых 400 молекулах смещены: они пересекаются с train.
**Критерий:** на псевдотесте MRR источника PubChem не ниже 0.015 (уровень A+B), доля продвижений совпадает; затем один LB в составе Ч-мин.
**Риск:** наш прошлый зонд v13 дал 0.007 против 0.037 у A+B, хотя сравнение там было нечистым.
**Вариант «убрать канал»:** ориентировочно −0.03…−0.045. Нужна правка assert в яч. 31.

### WP5. Сборка без Engine 1 (скелет Ч-мин) — P0, 1–1.5 дня
**Что делаем:**
- Выключить яч. 17, 18, 20.
- Строить BASE из OURS (вариант 1) или из RRF(OURS 1.0, ENG 0.6) (вариант 2). Формат: smis, keys, lib_max, scores, forms.
- В `ours_runner` (`prepare_kaggle_fusion.py`) добавить выгрузку `lib_max`: максимум библиотечного сходства по кандидатам. Сейчас выгружаются только preds и conf.
- POOLPOP выключить: он привязан к строкам v2-pool, а A4P и так учитывает PMID.
- Яч. 22: вход ICE = BASE ∪ ENG ∪ PC, без `del V, E, bank`. Яч. 24: без MAN.
- `chem.score_key` брать из перенесённого MIT-кода или заменить нашим ключом метрики.

**Критерий:** smoke ок; вариант выбран по псевдотесту и подтверждён 1–2 сабмитами на LB.

### WP6. Своя FPNet архитектуры v3/full1 (10 226 бит) для Engine 1 и PubChem-канала — P1, 3–5 дней работы, 20–40 GPU-ч
**Что делаем:**
- Перенесённые по MIT `casmi.fpnet.FPNet`, `casmi.traindata.Data` и `casmi.build.build_spec_cache`.
- **Наш цикл обучения** в новом `scripts/train_e1_fpnet.py`:
  - потери: softmax-кросс-энтропия по f·z (истинная структура против 63 негативов пула в ±10 ppm из `Data.batch`) + MSE головы элементов на log1p-счётчиках в порядке C, H, N, O, P, S, F, Cl, Br, I + по желанию BCE по битам;
  - AdamW, fp16 autocast (на T4 нет bf16), косинусное расписание, merge-аугментация p ≈ 0.3;
  - выбор чекпойнта по `window_mrr`.
- Наш `split.parquet` (sid, fold) по фолдам IK14 (`make_splits.py`).
- Новый кернел через `scripts/prepare_kaggle_e1fpnet.py` по образцу `prepare_kaggle_fpnet.py`: 2×T4, по модели на GPU. Всё считается на Kaggle: `pool_fp` весит 909 МБ, кэш спектров — несколько ГБ.

**Продукты** (одинаковый рецепт и число шагов):
- **H** — без структур симуляции, для WP7;
- **S0, S1** — на всём train: банк E1 и пара для pc_runner.

Формат чекпойнта: `{model, step, nbits=10226, d, layers, heads}`, загружается через `torch.load(weights_only=False)`.

**Данные:** только train.parquet; цели — строки `pool_fp` (рецепт фингерпринта переписывать не нужно).
**Критерий паритета:** на псевдотесте (структуры MassBank вне train, их не видела ни одна модель) `window_mrr` и MRR внутри формулы не ниже `fpnet_full1` и FPNet A минус 0.01. Оценку делать в dev-кернеле, не сабмитом. Затем план B для PubChem-канала — S0 и S1 вместо A+B: REL_TH и rel перепроверить, но масштаб будет близок.
**Вариант «убрать»:** только вместе с Engine 1: −0.03…−0.05 (v4n отдельно 0.384 против A4P отдельно 0.313).

### WP7. E1-lite: симуляция и наш ранкер на 94 признаках — P1, 5–7 дней, 10–20 ч CPU-кернелов
**Что делаем:**
- `scripts/sim_e1_rows.py` (новый) поверх перенесённых `Library`, `Pool`, `Engine(EngineCfg(generate=True))` с банком H:
  - выборка структур train с повышенным весом NP-библиотек;
  - запросы как в тесте: до 16 спектров, распределение аддуктов как в тесте;
  - класс 1 — `exclude` спектров запроса; класс 2 — `exclude_sid` всех спектров истины; класс 3 — `drop_pid` истины + генерация;
  - запись 94 FEATURES и метки по ключу v14.
- Прогон параллельными CPU-кернелами в стиле этапов `prepare_kaggle_train.py`.
- Ранкер: LightGBM lambdarank, 4 сида × ~500 раундов, CV по структурам (подкоманда `ltr.py train-e1` или `scripts/train_e1_ranker.py`). Сохранять pickle `{features, boosters: [model_to_string()]}` и обучать версией LightGBM, которую читает образ Kaggle.
- Ноутбук (`--e1-own`): банк S0 с assert на путь, без V1FE, наш RK, без sha MANIFEST, правки яч. 22 и 24. Проверить паритет генерации: `hooks_v1` против `engine.generate` на 50 молекулах.

**Критерий:**
- на псевдотесте MRR и recall@60 списка BASE не ниже текущего v4n минус 0.01 (`pdump`);
- на LB Ч-полн как минимум на 0.02 выше Ч-мин; цель — не ниже c4 минус 0.01.

**Почему без семейств:** у автора v4b (+семейства) дал 0.354 против 0.358 у v3.6 (только 94 признака), то есть семейства ≈ 0.
**Расширение P1+ (по желанию):** вернуть fragnet (свои наборы и `fit_chain` / `stageB_features`), derivation (свой сборщик приоров), model_views с нашими сидами. Ожидаемая польза ~0.

### WP8. Engine 2 полностью — P1, 4–6 дней, ~8–10 GPU-ч + CPU
**WP8a — FPNet.** Запустить **опубликованный** `TRAIN_SCRIPT_SRC` + fpmodel prvsiyan (Apache-2.0, перенести с атрибуцией) на нашей подготовке данных. Новый `scripts/build_pv_fpdata.py` готовит:
- `ds/spec.npz` `{off, mz, it, prec, ad, ins, ce, mode, six, is_val}` через `fpmodel.prep_peaks`;
- `up_train/fp_meta.pkl` `{nbits, keys}`;
- `pool_meta.pkl`, `pool_mass.npy`, `pool_fp.npy` в 6 930-битной раскладке (рецепт `fp_and_mass`, `fp_bits` из coconut-датасета);
- `is_val` по нашим фолдам IK14.

Модели: полные single и merged (merge_p 0.6) + holdout single и merged без структур симуляции; около 2 ч T4 на каждую. Убрать `opt` из чекпойнта. Имена `fp_single_ours.pt` и `fp_merged_ours.pt`, фильтр пути в eng_runner — новый.

**WP8b — строки.** `scripts/e2_rows.py` поверх `casmi_engine`:
- класс 1 — убрать **исходную библиотеку** запроса, а не только InChIKey; класс 2 — убрать все спектры истины;
- zlog считать в точности как `molecule_logits` (среднее single по спектрам и merged), на holdout-моделях;
- выход: `rank_train`-формат `{X float32 (n,31), Y, M, G}` без object-массивов и sim-формат `{X, Y, S, G, blocks}`, отсортированный по G;
- заодно собственная регенерация `nofp`.

**Критерий:**
- hardneg top-1 FPNet не ниже 0.43 (single) и 0.47 (merged) — уровень, которого megayak достиг при повторном обучении;
- MRR ENG на псевдотесте не ниже текущего минус 0.005;
- затем LB.

**Вариант «убрать FP»:** это WP3, −0.005…−0.02.

### WP9. Укрепление OURS — P1, 0.5–1 дня
- Финал на A4R: `--ours-model A4R --ours-kernel casmi-train-a4ptrain`.
- Добавить этапы `a3train` и `fpnet` в `prepare_kaggle_train.py` либо записать точные команды (FPNet — коммит 904293b).
- Закрепить версию `casmi-code`; убрать из финальной версии `casmi-artifacts` неиспользуемые A4Q, gen и popprior.

**Критерий:** на псевдотесте OURS с A4R совпадает с A4P в пределах ±0.002.

### WP10. zoli — P0, решение без работы
Исключить ZOLI из финалов: c8 сводится к c4, потеря −0.001, это ничья.
Вернуть ZOLI можно, только если zoli800:
- положит скрипты обучения в репозиторий команды;
- переобучит `public_fp_ranker` и `joint_ranker` на чистом FP (своём `clean_fp_model_v4` или нашем `fpnet_f*`);
- после этого — новая проверка на LB.

Вариант `v4_rankers=[]` не отключает файлы prvsiyan (`--extensions` их хэширует, а wheel ms_entropy лежит в evidence-assets) и даёт неизмеренную модель.

### WP11. Своя обёртка ms-pred — P2, только если автор не даст лицензию или тензоры не совпадут; 3–5 дней
- `src/casmi/msp_sim.py` с тем же API: `ice_candidates`, `build_ice_input`, `run_ice`, `rerank`, `run_gl`, `rerank_multi`.
- Контракт `out.json`: сначала всё null.
- Поля meta для яч. 29 и 31.
- Энтропийный скоринг (корзины CE по 5 эВ, токен прибора, чистка пиков) написать заново, без копирования.
- LinSATNet — MIT-пакет или своя реализация; свои заглушки DGL.

**Критерий:** ранговая согласованность внутри групп формулы (Спирмен ≥ 0.95) на 12 молекулах коммита и подвыборке псевдотеста; LB совпадает в пределах шума.

### WP12. Перекалибровка констант и выбор — P1, 1–2 дня + 3–5 сабмитов
- REL_TH, rel, POOLPOP_MU, ICE_LAM, GL_LAM, RRF α/K, β OURS, rank2 вкл/выкл.
- Сначала по псевдотесту на OOF, потом немного LB. SE на LB ≈ 0.016, поэтому всё, что не отличается заметно, считаем ничьей.

### WP13. Пакет воспроизводимости — P1, 1 день
Для каждой нашей модели — таблица «sha256 весов → версия кернела → коммит кода → данные → команда»:
- FPNet E1 ×3, FPNet E2 ×4, ранкер E1, A4R, A3, `fpnet_f*`.

Сюда же: версия датасета `casmi-train-code`, файлы сплитов. Пакет держим готовым к выдаче хостам; для приза — к публикации. Делиться им приватно вне команды нельзя.

### Сводка

| WP | Суть | Приоритет | Работа | Вычисления | Нужен для | Если не делать / убрать |
|---|---|---|---|---|---|---|
| WP0 | allowlist, перенос MIT-кода, атрибуции | P0 | 0.5–1 д | — | всего | — |
| WP1 | запросы авторам | P0 | 0.5 д | — | План 0 | — |
| WP2 | сверка ICE и GL | P0 | 0.5 д | CPU, интернет | Ч-мин | ICE/GL убрать: −0.01…−0.02 + переделка ячеек |
| WP3 | E2-S | P0 | 1 д | — | Ч-мин | — |
| WP4 | PubChem, план A | P0 | 1.5–2 д | ~1 ч | Ч-мин | канал убрать: −0.03…−0.045 |
| WP5 | BASE без Engine 1 | P0 | 1–1.5 д | — | Ч-мин | — |
| WP6 | своя FPNet v3 (H, S0, S1) | P1 | 3–5 д | 20–40 GPU-ч | WP7, план B | Engine 1 убрать: −0.03…−0.05 |
| WP7 | симуляция + ранкер E1 | P1 | 5–7 д | 10–20 ч CPU | Ч-полн | то же |
| WP8 | E2 полностью | P1 | 4–6 д | 8–10 GPU-ч + CPU | Ч-полн | E2 без FP: −0.005…−0.02 |
| WP9 | OURS на A4R | P1 | 0.5–1 д | CPU | Ч-мин/полн | — |
| WP10 | без ZOLI | P0 | 0 | — | — | −0.001 (ничья) |
| WP11 | своя обёртка ms-pred | P2 | 3–5 д | ~1 GPU-ч | при отказе | — |
| WP12 | перекалибровка | P1 | 1–2 д | 3–5 LB | Ч-полн | — |
| WP13 | пакет воспроизводимости | P1 | 1 д | — | оба финала | без него наши веса под тем же вопросом |

Бюджет GPU на Ч-полн — около 30–50 ч, то есть 1.5–2 недели квоты (~30 ч в неделю). Симуляцию гонять CPU-кернелами.

---

## 5. Финалы

### 5.1 Ч-мин: минимальный чистый финал за 2–3 дня (уровень S)

**Состав:**
- скелет E006 **без Engine 1**;
- BASE = OURS (A4R) или RRF(OURS, ENG), выбор по WP5;
- Engine 2 = E2-S: только nofp-ранкер, без FP и без PairTail;
- PubChem-канал на нашем FPNet (план A) с приором dmitriigluzdov;
- ICEBERG и GLACIER после сверки (GL-рерэнк внутри формулы, ICE как запасной);
- rank2 — по результату LB;
- хвост без DreaMS, без ZOLI.

**Датасеты:**
- соревнование;
- `ahmedberatozer/casmi26-v2-pool` (данные);
- `ahmedberatozer/casmi26-iceberg`, `casmi26-glacier`;
- dmitriigluzdov;
- prvsiyan coconut и chebi-lipidmaps;
- megayak (nofp);
- metric rdkit;
- kratosyan: casmi-code, casmi-artifacts, casmi-static, rdkit-wheel, casmi-e1-code (MIT).

**Отключаются:**
- `fpnet-full1`, v3, v4b, `pubchem-tier`;
- prvsiyan `fp-models-v2` и `ranker-features`;
- hengck23, eveliaveldrine, весь zoli.

**По дням** (два потока):
- **День 1:** WP0, WP2 (кернел сверки), WP3, начало WP5; тексты WP1 передать пользователю; WP10 (решение).
- **День 2:** WP4 (раннер и калибровка на псевдотесте), полная сборка Ч-мин на псевдотесте (`--pseudo`) и smoke на Kaggle.
- **День 3:** 2–3 сабмита на LB: Ч-мин; Ч-мин без rank2 или с другим BASE; при сбое WP4 — Ч-мин без PubChem-канала. Затем выбор.

**Чего за 2–3 дня не сделать:** Engine 1 (нужны своя FPNet и симуляция) и полный Engine 2 (нужны свои строки).

**Ожидание:** ориентир **0.34–0.40**, не измерено, то есть −0.05…−0.11 к c4 (0.450). Опорные числа: A4P отдельно 0.313; E2-nofp отдельно 0.272; ICE и GL дают около +0.02; PubChem-канал с A+B стоит +0.03…+0.045, но наш план A не проверен. Это страховка, а не цель.
**Вариант Ч-мин-P:** + FPNet prvsiyan и `rank_train` (код обучения опубликован). Оценочно +0.01…+0.03, но с записанным риском; финалом — только после ответа хоста (6.3, вопрос 1).

### 5.2 Ч-полн: полный чистый финал за 3–4 недели (уровень S)

**Состав:**
- E1-lite: наша FPNet S0 в банке, наш ранкер на 94 признаках, POOLPOP;
- PubChem-канал по плану B: наши S0 и S1, или план A, если он не хуже;
- Engine 2 полностью: наша FPNet архитектуры prvsiyan, наши строки, pv-ранкер и PairTail;
- ICE и GL (сверены, лицензия кода получена — иначе WP11);
- OURS на A4R; rank2 и rel перекалиброваны; без ZOLI.

**Этапы:**
- **Неделя 1:** запустить WP6 (сначала модель H), WP8a (4 модели, ~8 GPU-ч), WP9; итог WP1 и WP2.
- **Неделя 2:** WP8b → E2 полностью (LB); S0 и S1 → план B (псевдотест + LB); старт WP7.
- **Неделя 3:** WP7 → E1-lite (псевдотест, LB).
- **Неделя 4:** WP12, WP13, выбор финалов. Остаётся запас до ~14 декабря.

**Ожидание:** при паритете FPNet и нормальной симуляции — 0.43–0.45. Главный риск — качество симуляции для ранкера E1.

### 5.3 Ветка «План 0»
- **Если ahmedberatozer опубликует полный код** (цикл FPNet, сплит, сборщик строк ранкера, сборщики fragnet и derivation, fine-tune DreaMS), то E1-1…E1-6 и PC-1 становятся допустимыми как есть. Финал ≈ c4 или c10 без ZOLI и без hengck23, примерно 0.450. Опубликованный код всё равно стоит один раз прогнать на Kaggle: убедиться, что он воспроизводит веса.
- **Если опубликует только цикл FPNet**, допустимыми становятся FPNet (E1-1, E1-2, E1-5, PC-1). Для `ranker_v4b` и fragnet всё равно нужны их сборщики или WP7, а `fe_D` нужно убрать.

### 5.4 Выбор финалов
- c4, c8 и c10 финалом не выбирать; оставить как справочные. Новые сабмиты с недопустимыми весами не отправлять. Можно ли получить претензии за старые сабмиты — открытый вопрос, хост не ответил (745841).
- Оба финала должны быть чистыми:
  - основной — лучший Ч-полн, либо c4/c10 по Плану 0, если авторы опубликуют код;
  - запасной — вариант Ч-полн или Ч-мин.

---

## 6. Риски и открытые вопросы

### 6.1 Риски

| # | Риск | Влияние | Что делаем |
|---|---|---|---|
| R1 | Ч-мин сильно ниже c4 (−0.05…−0.11) | Высокое | Измерить на 3-й день; WP6–WP8 обязательны; параллельно План 0 |
| R2 | Наша FPNet не достигает паритета с full1 и A | Высокое: f·z — главный сигнал различения изомеров (MRR внутри формулы fz 0.639 против fr_int 0.296) | Паритет проверять на псевдотесте до симуляции; больше шагов, подбор контраста; План 0 |
| R3 | Симуляция для ранкера E1 хуже авторской (режимы классов, доля NP, гигиена декоев) | Среднее–высокое | Сравнение BASE на псевдотесте; подбор доли классов; закладываем запас |
| R4 | Квота GPU и 650 МБ локального диска | Среднее | Всё на Kaggle, симуляция на CPU-кернелах |
| R5 | Тихие поломки ноутбука (3.3): ICE/GL выключились без ошибки | Высокое | Чек-лист 3.3, smoke-assert, сравнение `n_mols_scored` |
| R6 | Тензоры ICE/GL не совпадают с официальными | Среднее | WP11 с официальным чекпойнтом |
| R7 | Нет лицензии на код обёрток ICE/GL | Низкое–среднее | Запрос автору; иначе WP11 |
| R8 | Разная трактовка уровня P (prvsiyan; строки megayak без открытого генератора) | Среднее | Вопрос хосту; в финале — уровень S |
| R9 | Подключённые, но не загружаемые недопустимые веса (FPNet megayak в датасете nofp) | Низкое | Своя регенерация nofp (WP8b), после чего megayak отключить |
| R10 | Константы подогнаны под публичный LB (SE ≈ 0.016) | Среднее | Калибровка на псевдотесте, минимум сабмитов на подбор |
| R11 | Конфликт имени `casmi`, коллизии `find()` | Среднее | Подпроцессы, правила именования (3.3, п. 4–6) |
| R12 | Паритет RDKit: таблицы и фингерпринты другой сборкой | Среднее | Всё строить RDKit 2026.03.3 (E1-16); цели FPNet — строки `pool_fp` |
| R13 | Сроки: финал ~14 декабря, объединение команд ~7 декабря — со слов участника | Среднее | Сверить с вкладкой Overview |
| R14 | Наши собственные веса без пакета воспроизводимости | Среднее | WP13; A4R вместо A4P |
| R15 | c10 ещё на LB; вклад rank2 и rel150 изменится при новых компонентах | Низкое | Перепроверить в WP12 |

### 6.2 Вопросы авторам (тексты отправляет пользователь)

> **17.10:** запросы отправлены пользователем ahmedberatozer (датасет casmi26-v4b-models / ноутбук v11), prvsiyan (ноутбук analog-propagation-casmi-2026-baseline) и megayak (датасет casmi26-simulated-ranker-rows). Ждём ответа 5–7 дней.

**ahmedberatozer** (самый ценный адресат: 13 октября он уже обновил лицензии в ответ на тред о правилах):
1. Опубликуйте, пожалуйста, скрипт обучения FPNet, из которого получены `fpnet_a.pt` и `fpnet_b.pt` (это v3 `fpnet_0/1` и v4b `fe_A/fe_B`) и `fpnet_full1.pt`: цикл, функция потерь, гиперпараметры, шаги, сиды, сборщик `split.parquet`.
2. Опубликуйте сборщики строк ранкеров (`simulate_v1ctx.py`, `replay_ctx.py`, `build_v4v1.py`, `casmi.pipeline`), а также `res_fragnet.py` (sets, countA, fitB), `res_derivation.py` и `class3_v2/priors.py`.
3. Опубликуйте `train_dreams_fp.py` для `fe_D.pt` — или подтвердите, что его можно не использовать.
4. Объявите MIT для кода обёрток в `casmi26-iceberg` и `casmi26-glacier` (`ice_runner`, `fuse`, `gl_runner`, `gl_fuse`, `shim`), как это сделано для v3 и v4b.
5. Укажите sha256 и URL исходного чекпойнта ICEBERG msg_all (gen и inten) и подтвердите, что это не NIST-версия.

**prvsiyan:**
0. (16.10) Откройте, пожалуйста, кернел `prvsiyan/casmi-fp-trainer-merged-spectra` и датасеты `casmi26-full-fingerprint-inputs`, `casmi26-spec-fp` — вероятно, там подготовка данных для FPNet Engine 2; и укажите лицензию `chebi-lipidmaps-casmi26` (сейчас CC BY-NC-SA 4.0).
1. Подтвердите, что `fp_single_s2` и `fp_merged_m1` обучены `TRAIN_SCRIPT_SRC` из ноутбука `analog-propagation-casmi-2026-baseline`, и сообщите точные CLI для каждого чекпойнта (шаги 20 000 и 24 000, merge_p, сид).
2. Опубликуйте подготовку данных: `ds/spec.npz`, `up_train/fp_meta.pkl`, файлы пула, сплит `is_val`.
3. Опубликуйте `make_ranker3.py` (сборщик `rank_train.npz`) и уточните, какая версия FPNet посчитала его FP-колонки.
4. Укажите явную лицензию датасетов `fp-models-v2` и `ranker-features`.

**megayak:**
1. Опубликуйте генератор строк (`e02_channels.py`, `e05_rank.py`) и код или конфиг повторного обучения `ours_fpnet_single_16k` и `merged_26k`.
2. Укажите лицензию на `sim_rank_rows_*`: можно ли перезаливать с атрибуцией.
3. Подтвердите, что в `sim_rank_rows_nofp.npz` нет колонок, посчитанных моделью.

**zoli800** (тиммейт, внутри команды):
1. Положите в репозиторий команды `train_retrieval_v3.py`, `train_ranker_v3.py`, подготовку данных (`prepare_validation_v3.py` и далее) и точные аргументы refined-прогона.
2. Готов ли переобучить `public_fp_ranker` и `joint_ranker` на чистом FP (своём `clean_fp_model_v4` или нашем `fpnet_f*`)? Если нет — согласен ли исключить ZOLI из финалов?
3. Скрипт сборки `pubchem_candidates.sqlite` и сверка sha256 `public_fp/*.pt` с файлами prvsiyan.

### 6.3 Вопросы хостам (публиковать ли на форуме — решает пользователь)
1. Допустима ли модель участника, если скрипт обучения опубликован, а подготовка данных и валидационный сплит — нет (случай prvsiyan)?
2. Влияют ли на команду невыбранные старые сабмиты с недопустимыми весами (745841, ответа нет)?
3. Допустимо ли подключать датасет, в котором лежат недопустимые веса, если они не загружаются?
4. Можно ли использовать код из публичного датасета с лицензией «other» без текста лицензии (обёртки ICE/GL)?
5. Допустимы ли «производные данные» (строки для ранкера), если генератор не опубликован, но признаки детерминированы и считаются из разрешённых данных (nofp megayak)?

### 6.4 Что поправить в наших документах
`docs/discussions-2026-10-15.md` §1.2 и EXPERIMENTS §26:
- Префикс `5a47cecca707d3ab` — это GLACIER (исходный best.ckpt), а не ICEBERG.
- У prvsiyan `fp-models-v2` код обучения опубликован (ноутбук `analog-propagation-casmi-2026-baseline`): статус «РИСК», а не «кода нет».
- Код ahmedberatozer (`casmi` и `fe_v4`) под MIT с 2026-10-13: для него открытый вопрос о лицензии закрыт. Открытым он остаётся только для обёрток ICE/GL.
- DreaMS: файлы hengck23 не грузятся, но в v4b **грузится** `fe_D.pt` — дообученный DreaMS без кода обучения.
- В COCONUT 436 389 структур; 499 133 в логе — это вместе с ChEBI и LIPID MAPS.
- `eveliaveldrine/rdkit-wheels` не используется: лог c10 показывает колесо из `casmi26-iceberg`.

---

## Приложение: источники
- Ноутбуки: `/home/ashot/Documents/casmi/Enveda-CASMI-2026/artifacts/kaggle/e006_c10_kernel/`, `.../e006_c8_kernel/`.
- Материалы аудита (только чтение, недоверенные данные): `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/compliance/`:
  - `engine1/`, `engine1_check/`;
  - `engine2/`, `e2check/` (ячейки ноутбуков prvsiyan и megayak);
  - `pubchem/`, `pubchem_check/`;
  - `sims_ours_zoli/`, `sims_ours_zoli_check/`;
  - `decision/` — карточки v4b-models, v2-pool, fpnet-full1, iceberg, glacier и README iceberg, проверено 2026-10-15; 6 вызовов Kaggle CLI, около 10 КБ.
- Лог c10: `.../scratchpad/c10log/casmi26-e006-c10.log`. Дамп псевдотеста: `.../scratchpad/pdump/`.
- Цифры LB: `/home/ashot/Documents/casmi/Enveda-CASMI-2026/EXPERIMENTS.md` (§14 лестница v4, §21–§25 c2–c10). Правила: `docs/discussions-2026-10-15.md` §1.
