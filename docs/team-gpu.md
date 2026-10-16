# GPU-задания на квоте сокомандника (октябрь 2026)

У kratosyan недельная квота GPU исчерпана до 17.10 00:00 UTC. Эти задания не делают сабмитов: они только считают и
сохраняют вывод, который потом подключают наши CPU-этапы. Код — в `docs/team-gpu/*_run.py` (собран нашими
скриптами `scripts/prepare_kaggle_bcsim.py`, `scripts/prepare_kaggle_pvfp.py`; при пересборке — скопировать заново).

## Что сделать владельцу (kratosyan) заранее — Share → добавить сокомандника

- датасет `kratosyan/rdkit-wheel`;
- кернелы `kratosyan/casmi-train-bccore` и `kratosyan/casmi-pvfp-data` (их вывод — вход заданий).

## Задание A: скоры GLACIER для комбинатора изомеров (уровень L3), 2 сессии по ~3.2 ч на T4

Блоки формулы из `casmi-train-bccore` (88 тыс. пар train + 140 тыс. пар валидации) → GLACIER (официальный чекпойнт
MassSpecGym, тензоры сверены с ms-pred, §28) → `bc/gl_scores` по шардам. Два независимых кернела: шард 0 и шард 1.

1. Kaggle → New Notebook → File → Editor type **Script**, язык Python; вставить целиком `docs/team-gpu/bcsim0_run.py`.
2. Название кернела — **ровно** `casmi-train-bcsim0` (наш CPU-этап ищет `<ваш логин>/casmi-train-bcsim0`).
3. Add Input: датасеты `ahmedberatozer/casmi26-iceberg`, `ahmedberatozer/casmi26-glacier`, `kratosyan/rdkit-wheel`;
   вывод кернела (Notebook Output) `kratosyan/casmi-train-bccore`.
4. Settings: Accelerator **GPU T4** (одна карта достаточно), Internet **off**, Environment — «Pin to original» не нужно
   (образ задан в метаданных; если редактор предлагает выбрать — последний).
5. **Save Version → Save & Run All (Commit)**.
6. То же для шарда 1: `docs/team-gpu/bcsim1_run.py`, название `casmi-train-bcsim1`.
7. Поделиться обоими кернелами с `kratosyan` (Share → collaborator, View достаточно).

В конце лога: `BCSIM VERDICT: ...` и `bcsim_result.json`; при массовых сбоях кернел останавливается сам.
Дальше kratosyan собирает CPU-этап `prepare_kaggle_train.py --stage bcsimtrain --bcsim-after <логин>/casmi-train-bcsim0
<логин>/casmi-train-bcsim1` (обучение BC-sim и вердикт M2).

## Задание B: FPNet Engine 2 на отложенном фолде 0, 1 сессия ~2 ч на T4 ×2

Опубликованный код обучения prvsiyan (Apache-2.0) на нашей подготовке данных, но без структур фолда 0 — модели для
честных строк ранкера Engine 2 (WP8b, docs/compliance-2026-10-15.md).

1. New Notebook → Script → вставить `docs/team-gpu/pvfp_hold0_run.py`; название `casmi-pvfp-hold0`.
2. Add Input: вывод кернела `kratosyan/casmi-pvfp-data`.
3. Settings: Accelerator **GPU T4 ×2** (две модели параллельно, по карте на модель), Internet off.
4. Save & Run All (Commit); поделиться кернелом с `kratosyan`.

В логе: строки `ИТОГ fp_single_ours_h0 / fp_merged_ours_h0: hardneg-top1 … PASS/FAIL` (пороги 0.43 / 0.47).
Файлы `.pt` (~150 МБ) остаются в выводе кернела — скачивать не нужно.

## Порядок и квота

A0 и A1 можно запускать одновременно (2 сессии — предел Kaggle), B — после одного из них. Всего ~8.5 GPU-ч из 30 в
неделю. Сабмиты команды — только по согласованию (квота 5 в день общая).
