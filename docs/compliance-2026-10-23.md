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
| prvsiyan/coconut-casmi26-candidates | `coco_fp`, `coco_mass`, `coco_meta.pkl`, `fp_bits.npy` (пул Engine 2, 6 930 бит) | ingestion-кода нет; рецепт `fp_and_mass` публичен, правило выбора `fp_bits` не сохранено | **РИСК** (строго — недопуск) |
| sergiomalv/casmi-chebi-lmsd-structures | `bio_fp`, `bio_mass`, `bio_meta.pkl` | нет (карточка + `stats.json`) | **РИСК** (строго — недопуск) |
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
