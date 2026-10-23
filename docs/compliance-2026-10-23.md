# Допуск после решения хоста 22.10: код ahmedberatozer, промежуточные данные m7/c10 (23.10)

Решение хоста (тема 751373, David Healey, 22.10, проверено в браузере 23.10): «We need the code that generates the
intermediates as well». Код нужен не только для весов, но и для промежуточных данных: строк ранкеров, банков кандидатов,
битовых масок. Побитового воспроизведения хост не требовал.

Источники проверки:
- агент-читатель кода `ahmedberatozer/casmi26-training-code` (скачан в scratchpad, только чтение, ничего не запускалось);
- агент проверки происхождения датасетов m7/c10 (карточки, списки файлов, пути `find()` в ноутбуках);
- приватный CPU-кернел `kratosyan/casmi-hashcheck` v1: SHA256 файлов весов прямо на Kaggle.

## 1. Код обучения ahmedberatozer (опубликован 19.10, MIT)

**SHA256 файлов на Kaggle совпали с README у всех весов, которые грузит c10:**

| Файл | SHA256 (начало) |
|---|---|
| `fpnet_full1.pt` | d13a3611 |
| v3 `fpnet_0.pt` = v4b `fe_A.pt` = v4b `fpnet_0.pt` | edccf479 |
| v3 `fpnet_1.pt` = v4b `fe_B.pt` | 6f60a22b |
| `fe_D.pt` | 8ae5bee2 |
| `ranker_v4b.pkl` | 6172e926 |
| `prior_tables.pkl` | 21790581 |
| fragnet `stageA.npz` | 3a501ecb |
| fragnet `stageB.txt` | 6916c25c |

Полный список хешей лежит в выходе кернела `casmi-hashcheck`.

| Артефакт | Код | Данные | Вердикт |
|---|---|---|---|
| FPNet A, B, full1 | `scripts/06_train_fpnet.py` (цикл L56-102), логи A/B/full1 | train.parquet; пул train ∪ COCONUT | ДОПУСК. У B и full1 не записан сид, команда full1 восстановлена |
| `fe_D` (DreaMS fine-tune) | `dreams_ft/review_fixes/train_dreams_fp.py`, `extract_step20k_ema.py` | train + пул; официальный DreaMS `ssl_model.ckpt` (разрешён 16.10) | УСЛОВНО: перезаворачивание EMA делалось вручную, скрипт извлечения написан задним числом |
| `ranker_v4b` | `fe_v4/simulate_v1ctx.py` → `build_feats.py` → `train_v4_ranker.py` | Симуляция на hold-out фолдах train; признаки — только его A/B/D | УСЛОВНО: лога обучения нет, скрипты правились после прогонов, выборки запросов воспроизводятся (15 701) |
| fragnet stageA/B, `prior_tables` | `fe_v4/res_fragnet.py`, `class3_v2/priors_build.py` | train, пул, COCONUT | УСЛОВНО: код правился после фитов (низкий риск) |
| `casmi26-v2-pool` | `01`, `02`, `02b`, `04`, `05`, `05b`, `09_predict.py` | train.parquet, COCONUT lite 09-2026, PubChemLite | ДОПУСК |
| `casmi26-pubchem-tier` | `02c_build_pubchem.py` пишет ровно `pc_mass`/`pc_off`/`pc_smiles` | PubChem FTP CID-SMILES, CID-Mass | ДОПУСК |

- От строк megayak, `rank_train` prvsiyan, NIST, SIRIUS и чужих промежуточных данных код ahmed не зависит (grep пуст).
- Вне c10: `casmi26-ice-ft` (дообученный ICEBERG, v5) без кода — НЕДОПУСК, мы его не грузим.

**Итог:** веса ahmed, которые грузят E006/c10, проходят условно. Пробелы касаются записей (сиды, восстановленные команды,
правки после прогонов), а не данных. Строгий хост может придраться к `fe_D` и `ranker_v4b`.

## 2. Промежуточные данные m7 / c10

| Датасет | Что читаем | Код сборки | Вердикт |
|---|---|---|---|
| dmitriigluzdov/casmi26-pubchem-popularity-prior | `pc_lsid`, `pc_lpmid`, `pool_lsid`, `pool_lpmid` | `build_pop.py` в датасете, PubChem FTP | ДОПУСК |
| ahmedberatozer/casmi26-v2-pool, casmi26-pubchem-tier | пул Engine 1, PubChem-канал | `casmi26-training-code` (§1) | ДОПУСК. Через v2-pool чисты и наши S0/S1, E1-lite |
| ahmedberatozer/casmi26-iceberg, casmi26-glacier | официальные чекпойнты MSG + обёртки | веса — ms-pred (MIT), разрешены 16.10; у обёрток нет лицензии | ДОПУСК, лицензия обёрток — РИСК (SIM-4) |
| megayak/casmi26-simulated-ranker-rows | `sim_rank_rows_nofp.npz` (m7), `sim_rank_rows_fppair.npz` (c10) | драйвера симуляции нет | **НЕДОПУСК** |
| prvsiyan/coconut-casmi26-candidates | `coco_fp`, `coco_mass`, `coco_meta.pkl`, `fp_bits.npy` (пул Engine 2, 6 930 бит) | ingestion-кода нет; рецепт `fp_and_mass` публичен, правило выбора `fp_bits` тоже (cubres legacy-v2: частота бита по структурам train в [0.005, 0.995], Apache-2.0) | **РИСК** (строго — недопуск); заменяется E2-BANKS (§4) |
| sergiomalv/casmi-chebi-lmsd-structures | `bio_fp`, `bio_mass`, `bio_meta.pkl` | нет (карточка + `stats.json`) | **РИСК** (строго — недопуск); заменяется E2-BANKS (§4) |
| prvsiyan/chebi-lipidmaps-casmi26 (c10) | `bio_*` | «producer not bound» | РИСК / НЕДОПУСК |
| prvsiyan/casmi26-ranker-features (c10) | `rank_train.npz` | FP-колонки без производителя | РИСК, ближе к недопуску |
| prvsiyan/casmi26-fp-models-v2 (c10) | FPNet Engine 2 | `train_fp3/4.py` (Apache-2.0), данные «unbound» | РИСК низкий |
| hengck23, eveliaveldrine (c10) | ничего (глоб пуст, колесо из casmi26-iceberg) | — | не грузятся, отключить |

**Каскад.** Наши строки `casmi-e2rows-long` и FPNet `casmi-pvfp-*` собраны на пуле из `coco_*` prvsiyan и `bio_*`
sergiomalv. Поэтому их допуск равен допуску этих двух датасетов.

## 3. Что делать

1. **m11** = m7 с `--e2-nofp-ours casmi-e2rows-long`, без megayak. Собран (`artifacts/kaggle/clean_m11_kernel`), пуш — после
   сброса GPU-квоты (суббота 00:00 UTC).
2. **Свои банки кандидатов Engine 2:**
   - COCONUT в формате `coco_*` с собственным `fp_bits`;
   - ChEBI + LMSD в формате `bio_*`;
   - затем пересобрать `casmi-pvfp-data` и `casmi-e2rows-long` на этом пуле.

   После этого Engine 2 m-линии свой целиком. Оценка: 1 день кода + ~10 ч Kaggle CPU.
3. **c-линия:** c11 = c10 без PairTail, без FP-моделей и pv-ранкера prvsiyan, со строками nofp на наших данных и
   sergiomalv (`artifacts/kaggle/e006_c11_kernel`). По допуску c11 равна m11 плюс условные веса ahmed. После п. 2 — c12 на
   своих банках.
4. **SIM-4:** попросить ahmedberatozer объявить лицензию (MIT) на обёртки ICEBERG/GLACIER (пишет пользователь). Иначе —
   своя обёртка (3–5 дней).

## 4. Свои банки Engine 2 (E2-BANKS)

Оба банка кандидатов Engine 2 теперь собираются нашим кодом из официальных файлов источников. Код встроен в `run.py`
кернела `casmi-e2banks`; публичным он станет вместе с кернелом (решение пользователя — до финалов). Лучше открыть
доступ к уже завершённой версии в настройках Sharing на Kaggle: кернел не перезапускается, выход и `banks_key` те же.
Повторный push с `prepare_kaggle_banks.py --public` запускает кернел заново: новая версия, новая выгрузка LMSD.
Пока кернел приватный, описания m12 / c12 называют код «our code», не «public»:

- `scripts/build_e2_banks.py` — сборщик (numpy, pandas, pyarrow, RDKit):
  - COCONUT 2026-09, полный CSV (CC0): нормализация по рецепту cubres `build_coconut.norm` (Apache-2.0);
  - ChEBI rel255 (CC BY 4.0) и LIPID MAPS LMSD (CC BY 4.0): крупнейший органический фрагмент, нейтрализация, без `*` и
    изотопов, ChEBI со звёздами ≥ 2;
  - `fp_bits.npy` — правило E2B-BITS-1 (частота бита в [0.005, 0.995] по структурам train; если таких бит не ровно
    6 930 — 6 930 бит с наибольшим min(f, 1 − f); какая ветка сработала — `fp_bits.rule_used` манифеста и
    `e2_banks.fp_bits_rule` в run_manifest.json; атрибуция m12 / c12 называет обе ветки и cubres legacy-v2);
  - оба банка без структур train, bio — ещё без ключей COCONUT; формат — ровно как у prvsiyan / sergiomalv;
  - манифест `e2banks_manifest.json`: sha256 и даты источников, sha256 файлов, счётчики, лицензии; пишется
    последним, только после `verify_banks` (до неё — `.tmp`), так что банк, не прошедший свой контракт, без манифеста
    не примет ни один потребитель.
- `scripts/prepare_kaggle_banks.py` — CPU-кернел `casmi-e2banks` (интернет, закреплённые URL и размеры).
- Цепочка: `casmi-e2banks` → `casmi-pvfp-data-ob` (`prepare_kaggle_pvfp.py --banks`) → `casmi-e2rows-ob-s*` /
  `casmi-e2rows-ob` (`prepare_kaggle_e2rows.py --banks --no-fp`) → ноутбуки m12 / c12 (`prepare_kaggle_e006.py --e2-banks`).
- Звенья сверяют банки по `banks_key`, а не по sha256 манифеста:
  - `banks_key` — sha256 канонического JSON из `nbits` и sha256 семи файлов банков по манифесту (`scripts/e2banks_key.py`;
    функция `e2banks_key` встроена дословно в pvfp-data-ob, шарды строк и ячейку E2-BANKS, тест сверяет копии);
  - ключ идёт по справкам: `pvfp/e2banks_ref.json` → `e2rows_banks_s<k>.json` → `e2rows_banks.json` (один ключ у всех
    шардов) → assert ячейки E2-BANKS → `run_manifest.e2_banks.banks_key`;
  - кроме того, pvfp-data-ob (до сборки), шарды и ячейка E2-BANKS сверяют sha256 подключённых файлов банков с
    манифестом;
  - sha256 самого манифеста пишется в справки только для сведения. В манифесте есть изменчивые поля: `created_utc`, у
    источников `downloaded_utc`, `last_modified`, `etag`, `content_length`, `final_url`.

  Поэтому перезапуск кернела банков с теми же файлами цепочку не рвёт. Другое содержимое (например, другой снимок живой
  LMSD, а значит другие `bio_*`) даёт другой ключ, и первое звено, где банки и справка расходятся, падает громко.
  Справка прежнего формата (только sha256 манифеста) отвергается с текстом «без banks_key».
- При сборке m12 / c12 кернел строк `--e2-nofp-ours` ещё проходит allowlist (`e2banks_rows_error`). Константа `BANKS` в
  `run.py` его локальной папки должна совпадать с кернелом банков; папки нет — нужен слаг `*-ob`; `casmi-e2rows` / `-lib` /
  `-long` / `-dev` — отказ.
- LMSD: архива нет, а сервер не отдаёт Last-Modified, ETag и Content-Length (проверено HEAD-запросом 23.10). Снимок
  опознаётся по sha256 файла и `downloaded_utc` в `sources.lmsd` манифеста, а также по счётчикам записей (`bio.records`,
  `bio.by_source`). Первый прогон (`casmi-e2banks` v1, VERDICT OK): LMSD 21 932 721 байт, sha256 `ab23fc71…`, в bio
  18 583 записи LMSD (EXPERIMENTS.md §34).
- Закреп снимка LMSD — следующий шаг, и одной строкой `SOURCES_CFG` его не сделать. BODY кернела банков сверяет с
  закрепом только `bytes`, а `sha256` источника всегда пишет по скачанному файлу (`member_bytes` / `member_sha256` — это
  член архива COCONUT, их сверяет сборщик); в `PINS` ключа `sha256` нет. Поэтому `SOURCES_CFG["lmsd"]["sha256"]` молча
  пропустится, LMSD останется незакреплённой. Нужна правка кода `prepare_kaggle_banks.py`:
  - в BODY — `assert rec["sha256"] == s["sha256"]`, если закреп задан;
  - `"sha256"` — в `PINS`, чтобы `--no-pins` в тестах его снимал;
  - затем закреп `sha256` и `bytes` LMSD из v1.

  Вариант слабее и без правки BODY: закреп одного `bytes` LMSD (21 932 721) текущий код уже сверяет, но тот же размер —
  ещё не то же содержимое. Оба варианта меняют `run.py` кернела `casmi-e2banks`, так что push — новая версия и новый
  прогон (~40 мин CPU). С теми же файлами цепочка уцелеет (ключ — `banks_key`). С другим снимком LMSD закреп `sha256`
  уронит уже сам кернел банков, а не звено ниже. Делать после решения по v1.
- Остаток: кернелы приватные (публикация кода — решение пользователя, см. выше); снимок LMSD не закреплён (см. выше);
  `--bench` с `--e2-banks` пока запрещён (маски бенчмарка — по банкам prvsiyan / sergiomalv).
