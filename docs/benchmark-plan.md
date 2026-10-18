# Офлайн-бенчмарк timsTOF для чистой линии и подбор констант слияния (план, 18.10)

Цель: проверять варианты чистой линии офлайн, а не по LB (шум ±0.005, 5 сабмитов в день на команду), и подобрать
константы финального слияния (Optuna) на наборе, похожем на скрытый тест. Псевдотест MassBank (141 молекула) для этого
не годится: знак эффекта он ошибался предсказать минимум 4 раза — OURS во всех строках (LB −0.016, псевдотест +0.012),
rank2 (LB +0.007 вместе с rel150, псевдотест −0.006), m0→m3.

Разведка 18.10 (4 исследователя + критик, отчёты в `docs/benchmark/research-*.md`) поменяла масштаб задачи.

## 1. Находки

- **S0 и S1 (FPNet Engine 1) видели весь train, включая наши сплиты** (`src/casmi/e1/train.py:70-71`, задания без
  `--exclude-keys`). S0 — банк Engine 1 в m7/m8/m9 и слот 0 PubChem-канала, S1 — слот 1. На структурах train, которые
  не видела ни одна наша модель, прогнать **продакшн-набор моделей нельзя**: в бенчмарке S0/S1 заменяются на H
  (фолд 0 и все 5 сплитов исключены).
- **Строки ранкера Engine 2 megayak (m7, m9) содержат все 250 структур npx как запросы** (README датасета) — утечка на
  npx. В линейке m8 (наши строки casmi-e2rows-long) этого нет.
- Остальное чисто на сплитах: ранкер E1 v3 (`sim.py:254`), A4R (assert по популяциям, `scripts/ltr.py:65-76`), H,
  строки e2rows-long. Слабые оговорки: FPNet Engine 2 (pvfp-long) выбирали чекпойнт по структурам сплитов; рецепт A4R
  выбран на сплитах.
- **Библиотека спектров.** Все три движка, читающие спектры (Engine 2, OURS, Engine 1), берут `COMP/train.parquet`
  вживую; готовых кэшей со спектрами нет. Режим PSEUDO сейчас подставляет train целиком (симлинк,
  `prepare_kaggle_e006.py:369-373`) — нужен отфильтрованный train.
- **Тестоподобных молекул мало.** Настоящий timsTOF NP в train — только npx (enveda-np-examples, 250 структур), и около
  200 из них есть в MassSpecGym (ICEBERG/GLACIER их видели). nph/npo/pcl — Orbitrap/QTOF, enveda — синтетика.
  Для классов 2/3 молекулы должны быть вне MSG: на скрытом тесте у новых молекул MSG почти нет.
- **Калибровка PubChem-канала не переносится.** REL_TH 600 и продвижение rel > 150 — в сырых единицах f·z пары S0+S1;
  на бенчмарке с H их подбирать бессмысленно. **Переносятся только ранговые константы:** ALPHA, KRR, GL_LAM/ICE_LAM
  финального слияния, β OURS (пробелы/ICE/GL), окно, режим rank2, covered.
- **Переигровка слияния из дампа побайтна** (m4/m5b: контроль и вариант кернела совпали байт в байт), 0.3–0.6 с на
  пробу при 500 молекулах — Optuna на 2000 проб ≈ 10–20 мин на ядро. Но `pseudo_eval` оценивает список **до rank2**:
  после rank2 MRR m5b-pseudo 0.686, а не 0.692.
- **Дамп медленный:** ключи метрики ~10 тыс. SMILES — 81 мин в кернеле (1.6 с/SMILES). Решение: ключи офлайн с
  постоянным кэшем (точность проверена: 1200/1200 совпали с RDKit 2026.3.3 и sha `chem.py`).

## 2. Дизайн B1 (сокращённый, ~300 молекул)

| класс | что убрано | источник | ≈ молекул |
|---|---|---|---|
| 1 — известные | все строки np-examples структуры; спектры из публичных библиотек остаются | npx (timsTOF), MSG допустим | 60 |
| 2 — в пулах без спектров | все строки train структуры; копии в COCONUT/bio/PubChem остаются | nph, npo, npx вне MSG | 170 |
| 2b — только PubChem | ещё и из v2-pool, COCONUT, bio (маска в каждом движке) | pcl вне MSG, npx вне COCONUT | 30 |
| 3 — нигде | маска во всех пулах | NP-сплиты | 40 |

- Запросы: npx — все строки np-examples, положительным m/z сдвиг −0.000548 Да (как в скрытом тесте); nph/npo/pcl —
  запросы сплита, `instrument_type='timsTOF'`, настоящий прибор — в answers.csv (страты).
- Отфильтрованный train: строки по `inchikey14 ∈ (IK14 ∪ ключи метрики структур бенчмарка)` (через
  `structures.parquet`), assert «не осталось ни одной».
- Подмены моделей: банк E1 S0 → H; PubChem-канал S0+S1 → H (один, со смещением «канал слабее»); Engine 2 — линейка m8
  (наши строки) либо `--e2-nofp` на наших строках `sim_rank_rows_nofp_ours.npz`.
- Целевая функция: Σ w_c·MRR_c с весами классов LB (≈ 0.15 / 0.45 / 0.40 для 1 / 2 / 3), устойчивость — по
  нескольким наборам весов.

**Ворота до подбора.** Переигровкой одного дампа бенчмарк обязан повторить знак известных эффектов LB: OURS во всех
строках (−0.016), OURS только в пробелах (+0.007), rank2 (+, c10). Если знак OURS-везде снова неверный — стоп: бенчмарк не
лучше псевдотеста MassBank.

**Подбор.** Только ранговые константы (этап A), вложенная проверка на половинах (10 повторов × 2 половины,
стратификация по источнику, ветке и полярности), сжатие к текущим значениям, парный бутстрап. В LB уходит один вариант,
если нижняя граница CI > 0 и выигрыш ≥ +0.005.

## 3. Работы

| № | Что | Где |
|---|---|---|
| BM1 | отбор молекул (сплиты, MSG-ключи, классы), `bench_test.parquet`, `answers.csv`, список IK14 для фильтра train — CPU-кернел | новый `scripts/prepare_kaggle_bench.py`, `scripts/build_bench.py` |
| BM2 | флаги сборщика: `--bench DATASET` (подмена test и отфильтрованный train), банк E1 только H, PubChem на H, `--e2-nofp` на наших строках, маски пулов 2b/3 | `scripts/prepare_kaggle_e006.py` + золотые тесты |
| BM3 | дамп: ключи офлайн, `eng_keys`/`base_keys`/`pc_raw`/`ours_conf`/время ICE, дамп после rank2 | `PSEUDO_DUMP`, новый `scripts/pseudo_keys.py` |
| BM4 | переигровка: rank2, PubChem-гейт и опорный список, β по веткам, `--strata`; починка `error_decomp_pseudo` (covered/fill) | `scripts/pseudo_eval.py`, `scripts/error_decomp_pseudo.py` |
| BM5 | подбор: Optuna (или scipy, если Optuna не ставим), вложенные половины, бутстрап, ворота | новый `scripts/fusion_tune.py` |
| BM6 | прогон m7-H (или m8-H) на бенчмарке, ворота, подбор, одна проба LB | Kaggle T4, ~5–6 GPU-ч (ICE с потолком как в продакшне) |

## 4. Цена и риски

- ~1.5–2 дня работы и ~5–6 T4-ч на прогон (у нас до сброса 24.10 ≈ 10 ч).
- Риски: (1) мало настоящего timsTOF NP (~60), известные структуры популярны — константы потянет к «популярное и
  библиотека»; (2) неполная подмена моделей завысит движок, Optuna его перевесит; (3) N ≈ 300 — SE MRR ≈ 0.02, парные
  разности точнее; (4) бенчмарк может провалить ворота, как MassBank.

## 5. Реализация (18.10) и порядок запуска

Сделано: `scripts/build_bench.py` + `scripts/prepare_kaggle_bench.py` (кернел данных `casmi-bench`, CPU),
`scripts/prepare_kaggle_e006.py --bench / --holdout-models / --e2-nofp-ours` (маски в каждом движке, отфильтрованный
train, BENCH-HEALTH после каждого движка, контроль масок, дамп с ключами офлайн и итоговый дамп после rank2),
`scripts/pseudo_keys.py` (ключи офлайн, кэш `artifacts/pseudo/keycache.parquet`), `scripts/pseudo_eval.py` (полная
переигровка: гейт PubChem → prefusion, переупорядочивание PubChem по ICE/GL из pc_raw, опорный список, финал, rank2;
`verify()` побайтно; `mask_check`), `scripts/fusion_tune.py` (Optuna, ворота g1–g4, вложенные половины, бутстрап с
поправкой Бонферрони, проверка утечек по ключу метрики, правило решения). Ревью: 2 рецензента на компонент, исправления,
общий прогон тестов. Маски бенчмарка — уровни c2b, c3 и необязательный v2 (класс 2 только из bio: вне пула v2).

1. `python scripts/prepare_kaggle_bench.py --user kratosyan` → `kaggle kernels push -p artifacts/kaggle/casmi-bench`
   (CPU, ~15–30 мин); проверить `bench_info.json`: selection / shortfall / excluded / pubchem / test.shift_check.
2. `python scripts/prepare_kaggle_e006.py --user kratosyan --src artifacts/kaggle/e006_src/casmi26-e006-window-40-ice-fallback-true.ipynb
   --src-meta artifacts/kaggle/e006_src/kernel-metadata.json <флаги m7> --bench kratosyan/casmi-bench --holdout-models
   --e2-nofp-ours casmi-e2rows-long --slug casmi26-bench-m7h --out bench_m7h_kernel` → push с `--accelerator NvidiaTeslaT4`.
3. Скачать только `pseudo_dump.json`, `pseudo_dump_final.json`, `pseudo_dump_run.json`, `run_manifest.json` (диск!);
   `python scripts/pseudo_keys.py <dump>` → `python scripts/pseudo_eval.py --dump … --answers bench_answers.csv
   --answer-key-col metric_key --mask bench_mask.json` (verify + MRR до/после rank2 + утечки).
4. `python scripts/fusion_tune.py --dump … --answers … --answer-key-col metric_key --mask bench_mask.json --strata cls
   source_split polarity` → ворота; при PASS — подбор этапа A, отчёт; в LB — один вариант по правилу решения.
