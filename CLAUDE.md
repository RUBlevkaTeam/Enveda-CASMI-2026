# Kaggle Enveda CASMI 2026 — Molecule ID From Mass Spectra

## Задача

По тандемным масс-спектрам (MS/MS) малой молекулы предсказать её 2D-структуру (SMILES).
На каждую molecule_id отправляется до 25 кандидатов, упорядоченных по уверенности.
Метрика: MRR@25. Структуры сравниваются по InChIKey14 после канонизации таутомеров
в RDKit, то есть учитывается только связность, стереохимия игнорируется.
Code competition: решение — Kaggle-ноутбук без интернета, лимит 9 часов.
Всё внешнее (базы кандидатов, веса моделей, RDKit) подключается как Kaggle datasets.
Соревнование закрывается 2026-12-14.

### Метрика (официальный код: `src/casmi/_official_metric.py`, не редактировать)

- Сабмит: одна строка на молекулу, `molecule_id,smiles`, до 25 SMILES через `;`, лучший первым.
- Весь сабмит отклоняется при дублях molecule_id, NaN, пустой строке, > 25 догадках.
  Молекула, которой нет в сабмите, получает 0.
- Ключ: `TautomerEnumerator().Canonicalize` → `MolToInchiKey` → `[:14]`, RDKit **2026.3.3**
  (ключи решения посчитаны этой версией; другие версии канонизируют таутомеры иначе).
- В ответе может быть несколько допустимых SMILES через `,`.

## Данные (`data/`, в git не попадают; скачать: `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data`)

- train.parquet: 2 539 608 спектров, 21 row group по 131 072 строк, 3 ГБ на диске (~18 ГБ в памяти).
  Колонки: ingest_lib, normalized_smiles, inchikey, inchikey14, molecular_formula, ionization_mode,
  instrument_type, adduct, adduct_orig, precursor_mz, precursor_error_ppm, ms2_mzs,
  ms2_normalized_intensities, num_peaks, base_peak_intensity, collision_energy_ev,
  collision_energy_orig, collision_energy_orig_units.
- test.parquet: 400 молекул, 1213 спектров (molecule_id, spectrum_id, ms2_mzs,
  ms2_normalized_intensities, adduct, precursor_mz, collision_energy_*, ...), всё timsTOF.
- Скрытый тест: ~400 молекул / ~1500 спектров timsTOF.

### Проверенные факты EDA (2026-09-28)

- Видимый тест целиком — спектры из `ingest_lib == enveda-180` (1.15M спектров, 183k структур,
  timsTOF, CE 20/40/60 и суммарный "20,40,60"). У структуры в тест ушла часть (~65%) M-аддуктных
  спектров, остальные спектры (другие CE, все `[2M+...]`) лежат в train.
- enveda-180 почти не пересекается с публичными библиотеками (2.3k из 183k структур).
- `enveda-np-examples`: 250 структур timsTOF, но все они есть и в публичных библиотеках,
  другая схема CE; с видимым тестом не пересекается.
- Аддукты теста: [M+H]+ 959, [M-H]- 193, [M+CH2O2-H]- 31, [M+Na]+ 22, [M+NH4]+ 4, [M+K]+ 2, [M+Cl]- 2.
  В train 121 вариант написания аддукта ('[M-H2O+H]+', '[2M+Na]+' 190k, ...).
- Пиков: тест медиана 230 (p90 712, макс 3259), enveda-180 медиана 138, публичные библиотеки 9–57.
- precursor_error_ppm в enveda-180: медиана |ошибки| ~1 ppm; систематический сдвиг прекурсора timsTOF [M+H]+ ≈ +2.0–2.2 ppm
  (одинаков у синтетики и NP, поправка в src/casmi/features.py).
- Ключ метрики расходится с колонкой inchikey14 у ~1.6% структур; ~37% таких случаев совпадают
  с ключом другой структуры train (таутомерные дубли в пуле).
- molecular_formula может содержать заряд: 'C12H19N2O2+', 'C12H30N2+2'.

## Известные ловушки

1. Видимый test.parquet целиком содержится в train, скор на нём ~1.0 и ничего не значит.
   Никогда не использовать его для оценки.
2. Колонка inchikey расходится с ключом метрики (амид/имидные таутомеры и т.п.). Для сплитов,
   дедупликации и проверки утечек — только ключ метрики (`casmi.metric.metric_ik14`,
   предрасчёт в artifacts/structures.parquet).
3. Тестовые спектры сильно плотнее библиотечных — предобработка пиков критична.
4. Скрытый тест содержит и молекулы, которые есть в train, и совсем новые.
   Кандидаты только из train новые молекулы угадать не могут.
5. multiprocessing "spawn" не работает из кода, переданного через stdin (`python - <<EOF`):
   дети пытаются перезапустить `<stdin>`. Скрипты — только файлами с `if __name__ == "__main__"`.
6. На macOS torch и lightgbm в одном процессе падают (две копии libomp: segfault или OMP Error #15,
   порядок импорта не спасает). Логиты FPNet локально — подпроцессом (`casmi.fpnet_predict.predict_molecules`
   делает это сам); на Kaggle (Linux) — в том же процессе.
7. Фингерпринты для FPNet — только `morgan2048_taut.npy` (каноничный таутомер): SMILES train уже канонизированы
   организаторами, COCONUT/PubChem — нет, у 16% общих структур биты расходятся. `morgan2048.npy` — для аналогов.

## План

1. ✅ Бейзлайн перенесён в пакет `src/casmi/`, паритет с исходным ноутбуком побитовый
   (`scripts/parity_baseline.py`); ноутбук — тонкая обёртка `notebooks/casmi26_submission.ipynb`.
2. Честная локальная валидация (`casmi.validation`): отложенные структуры по ключу метрики,
   режимы (a) другие спектры структуры в библиотеке, (b) спектров нет, структура в пуле,
   (c) структуры нет в пуле — скор обязан быть 0 (проверка утечки).
   Основной сплит `enveda` (1500 структур из enveda-180, запросы как в тесте), вторичный `npx`.
3. Замер бейзлайна → EXPERIMENTS.md.
4. Улучшения, каждое отдельным экспериментом с замером: дополнительные сходства (modified cosine,
   spectral entropy, косинус нейтральных потерь, matched peaks); пул кандидатов + COCONUT;
   модель «спектр → Morgan fingerprint»; LightGBM lambdarank поверх признаков.

### Стратегия финальных сабмитов (решение пользователя, 2026-09-28)

Состав приватного теста неизвестен: он может быть устроен как видимый/публичный (молекулы есть в train,
режим (a)) или содержать много новых молекул (режимы (b)/(c)). Поэтому два финальных сабмита
страхуют разные сценарии:

- **A «известные молекулы»** — максимум MRR в режиме (a) сплита enveda (как видимый тест);
- **B «новые молекулы»** — максимум в (b)/(c) (пул + COCONUT, модель фингерпринтов), при разумном (a).
Каждый эксперимент оценивается по обеим осям (a) и (b)/(c); финалы — две точки этого фронта.
Если одно решение окажется лучшим по обеим осям, второй слот — другой вес смешивания сигналов.
Аудит 2026-10-05 (docs/audit-2026-10-05.md) предлагает пересмотреть схему: синтетики enveda-180 в публичной части почти
нет, публичная и приватная части, вероятно, — случайное разбиение одного набора; второй финал — структурно другой
вариант (страховка от шума LB ≈130 молекул), а не «известные/новые». Решение — за пользователем.

### Сдвиги распределений, фолды, пробы лидерборда (идеи пользователя, 2026-09-28)

- **Adversarial validation** (LightGBM, разбор по gain): классификатор «тест vs train» на признаках
  спектра (число пиков, CE, аддукт, полярность, масса, статистики интенсивностей, шум). Цели:
  найти сдвинутые признаки (причина будущего shake-up), проверить, что валидационные запросы
  неотличимы от видимого теста (AUC ≈ 0.5), отобрать самые тестоподобные строки train.
  Оговорка: видимый тест ≠ скрытый; о скрытом судим только по LB.
- **Фолды для обучения моделей** (фингерпринты, LTR): GroupKFold по ключу метрики, запросы
  сэмплируются как в тесте, режимы (a)/(b) симулируются маской; OOF-признаки для LTR.
  Сплиты `enveda`/`npx` не участвуют ни в каком обучении — это финальная проверка.
- **Пробы публичного LB** (на этапе обучения): сабмиты вариантов, заточенных под разные
  подпопуляции (например, отдавать только уверенные библиотечные совпадения, остальным — заглушку),
  чтобы оценить состав публичной части (доля «известных» молекул) и подстроить обучение.
  Лимит сабмитов в день и риск переобучиться под публичную часть — поэтому финала два.

## Правила работы

- Прежде чем писать код, смотреть в реальные данные; не угадывать названия колонок.
- Каждое изменение — замер на локальной валидации. Все результаты в EXPERIMENTS.md:
  что поменяли, MRR@25 по режимам (a)/(b)/(c), время работы.
- Ограничения Kaggle: инференс ≤ 9 часов без интернета, память ограничена (~30 ГБ CPU-ноутбук).
  Для тяжёлых шагов указывать оценку времени и памяти.
- Эксперименты — на подвыборке (`--limit 500`), полный прогон — только финальный.
- Не коммитить данные и большие артефакты (.gitignore).
- Коммиты — без строки `Co-Authored-By` и прочей атрибуции Claude.

## Окружение

- `.venv` на Python 3.12.13 (pyenv) + `rdkit==2026.3.3`. Python 3.14 не годится: wheel RDKit
  для метрики есть только под cp310–cp313. Установка: `pip install -e ".[chem,dev]"`.
- Kaggle CLI: токен в `~/.kaggle/access_token`, пользователь `kratosyan`.
- Kaggle-ресурсы: приватный dataset `kratosyan/casmi-code` (код пакета, загружается `--dir-mode zip`,
  распаковывается плоско — ноутбук ищет папку с pipeline.py и подключает её симлинком как casmi),
  приватный ноутбук `kratosyan/casmi26-submission`. Лимит — 5 сабмитов в день.
  Публикация (dataset/kernel/submit) — только по явному согласию пользователя.
- Ловушки Kaggle CLI: прерванная загрузка оставляет состояние докачки в `$TMPDIR/.kaggle/uploads/*.json`
  с протухшими токенами → все последующие загрузки этого датасета получают 403/400. Лечится удалением этих
  файлов. Статус `datasets status = ready` может относиться к старой версии — перед `kernels push` проверять
  даты файлов (`datasets files`). Лимит сабмитов сбрасывается в 00:00 UTC.
- Долгие фоновые операции (загрузки, ожидания) — только под `caffeinate -i`: Mac засыпает и рвёт соединения
  (с закрытой крышкой не помогает: расчёт идёт только в короткие пробуждения раз в 15 мин).
- Ещё ловушки Kaggle: не больше 2 GPU-сессий одновременно (третий push — «Maximum batch GPU session count»);
  `.gz` в датасете Kaggle распаковывает сам (файл без .gz); `datasets files` отдаёт страницы по 20 — проверять
  с `--page-size 200`; в статусе кернела проверять `KernelWorkerStatus.(COMPLETE|ERROR|CANCEL)`, а не слово error.
- Сторонние публичные пакеты ICEBERG/GLACIER (ahmedberatozer) пользователь разрешил; любой другой чужой код (форки
  публичных ноутбуков и т.п.) — только с явного согласия.
- Образ Kaggle для форка закреплять (`docker_image`, `GOOD_IMAGE` в prepare_kaggle_fusion.py): 2026-10-02 образ по умолчанию
  сменился, колесо RDKit cp312 у ICEBERG/GLACIER перестало ставиться — пересчёт изомеров выключился без падения ноутбука.
  В проверке вывода форка смотреть `ICE reordered N` > 0 и `ICE meta status`.
- multiprocessing на macOS: `fork` после pyarrow/OpenMP-потоков зависает — для пулов с тяжёлой инициализацией `spawn`
  + initializer (casmi.generate.generate_queries, gen_cli).

## Команды

```bash
.venv/bin/python -m pytest                                  # тесты (метрика, аддукты, библиотека, валидация)
.venv/bin/python scripts/build_cache.py --jobs 8            # кэш строк train + спектры бейзлайна (~30 с, ~4 ГБ)
.venv/bin/python scripts/build_structures.py --jobs 11      # ключи метрики + точные массы (~30 CPU-мин)
.venv/bin/python scripts/make_splits.py                     # сплиты enveda / npx → artifacts/splits
.venv/bin/python scripts/evaluate.py --method baseline --split enveda --limit 500   # dev-замер
.venv/bin/python scripts/parity_baseline.py                 # паритет с исходным ноутбуком
.venv/bin/python scripts/prepare_kaggle.py --user kratosyan   # папки датасета с кодом и ноутбука для Kaggle (публикация — вручную)
# FPNet (спектр → Morgan): фингерпринты каноничных таутомеров (~1 ч), данные (~1 мин), обучение на Kaggle 2×T4
.venv/bin/python scripts/build_fingerprints.py --jobs 11 --pubchem-lit --taut
.venv/bin/python scripts/build_fpnet_data.py --jobs 8
.venv/bin/python scripts/train_fpnet.py --data artifacts/fpnet/data --limit 20000 --folds 0 --epochs 1   # проверка кода (MPS)
.venv/bin/python scripts/prepare_kaggle_fpnet.py --user kratosyan --folds 0 1 --hours 3   # датасеты + GPU-кернел
.venv/bin/python scripts/ltr.py add-fp --tag rec2 --out-tag rec2fp --fpnet artifacts/fpnet/models   # признаки fp_*
.venv/bin/python scripts/ltr.py add-frag --tag rec2fp --out-tag rec2fpF   # фрагментация in silico (топ-50 по A3)
.venv/bin/python scripts/ltr.py add-prior --tag rec2fpF --out-tag rec2fpFP   # NP-приоры COCONUT → модель A4P
.venv/bin/python scripts/gen.py pool-tables       # генерация кандидатов: тяжёлые шаги — на Kaggle (prepare_kaggle_gen.py)
.venv/bin/python scripts/prepare_kaggle.py --user kratosyan --model A4P --pubchem-lit --static [--gen] [--ice]
```

## Структура

- `src/casmi/`: config (пути, параметры), io (чтение parquet, имена колонок), adducts (аддукты,
  массы по формуле), spectrum (предобработка), similarity, library (кэш строк + библиотека по маске),
  candidates (окно по массе), ranking, pipeline, metric (+ `_official_metric.py`), chem (ключи
  метрики массово), submission, validation, fpnet (кодирование спектров, признаки fp_*), fpnet_model (сеть,
  torch), fpnet_train (обучение по фолдам, запускается и на Kaggle), fpnet_predict (логиты молекул).
- `scripts/` — сборка артефактов, сплиты, оценка, паритет. `tests/` — pytest.
- `notebooks/casmi26_submission.ipynb` — сабмит; `notebooks/legacy/` — исходный бейзлайн (эталон паритета).
- `artifacts/` (в git не попадает): baseline_cache/, structures.parquet, splits/, results/.
