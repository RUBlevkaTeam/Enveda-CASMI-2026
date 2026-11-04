# Аудиты недели 1 (п. 3 плана месяца): X7 / G4 / X6 и D1-L1 — записи (04.11, CPU, без сабмита)

Только счётчики: в JSON нет SMILES, `molecule_id` — `sha256(id)[:10]`, входы — имя файла и sha256. Инструмент —
`scripts/audit_submission.py` (тесты `tests/test_audit_submission.py`, дефект D1-L1 — `tests/test_d1l1_alt_key_lookup.py`).

## Итог

| триггер | срабатывает | лучшее исправление, fix / brk (pseudo + bench) | net | решение |
|---|---|---|---|---|
| X7 — дубль ключа метрики в строке | bench 2 / 300 (оба от rank2); c19, c21, pseudo — 0 | rank2 по ключу метрики: 0/0 + 1/0; дедуп без дозаполнения: 0/0 + 1/0 | 1 | не строим |
| G4 — заглушка 'CCO' в обработанной строке | pseudo 2 / 141 (обе — только 'CCO'); c19, c21, bench — 0 | FILL-EMPTY-OURS (OURS[:25]): 1/0 + 0/0 | 1 | не строим |
| X6 — один ключ на 1-м месте у разных молекул | pseudo 12.1% (8 групп, 17 молекул), bench 2.0% (3 группы, 6); c19, c21 — 0 | 1-е место у max lib_max, остальным своп 1↔2: 3/3 + 1/0 | 1 | не строим |
| D1-L1 — запасной поиск скора по alt_keys не срабатывает | окно GL: bench 10.3%, pseudo 6.3%, смоук c19 2.7% | поиск по ключу метрики: 0/0 + 8/5 (топ-1 0/0 + 1/1) | 3 | не строим, известный дефект |

Правило плана месяца (docs/month-plan-2026-10-31.md, неделя 1, п. 3): строим, если X7 или G4 срабатывает хотя бы на
1 молекуле, X6 — на ≥ 2% молекул, и на размеченных наборах fix − brk ≥ 3. X7, G4 и X6 срабатывают, но net = 1 у каждого;
у X6 даже оракул (верхняя граница, не правило) даёт 3/0 + 1/0 = 4. Сводка — `verdict.json`.

## Наборы

- **c19 v2 и c21 v1 — выход коммит-прогонов**, это последние версии и они же отправлены: sha `submission.csv`
  d3a8b890… (c19 v2) и e81af6cb… (c21 v1) совпадают с записями (`docs/c12r-records/c21/aa_vs_c19v2.txt`). Номер версии
  в `kaggle kernels output owner/slug/N` CLI 2.2.4 игнорирует (kaggle_api_extended.py:6666, 6689-6692): скачан последний
  выход, версия подтверждена только sha. Коммит обрабатывает 12 смоук-молекул; остальные 388 строк — заглушки 'CCO'
  переключателя smoke, отсеяны по `processed_ids` (в G4 они не входят: `format.placeholder_rows` = 388, все 'CCO').
  Выход скрытого прогона скачать нельзя.
- **e006-pseudo** (`kratosyan/casmi26-e006-pseudo`, 14.10): 141 молекула MassBank, сборка без rank2 / N1 / pc465;
  ответы — `artifacts/pseudo/answers.csv` (1 неразбираемый ответ считаем 0 и оставляем в знаменателе; настоящая `score()` на таком ответе падает с HostVisibleError).
  rank2 здесь — симуляция своим портом на поданном списке.
- **bench-m7h** (`kratosyan/casmi26-bench-m7h`, 22.10): 300 молекул, линия m7-H с rank2 и covered-only; ответы —
  `kratosyan/casmi-bench` (bench_answers.csv). Ячейку covered-only T14 переписал 27.10 после bench-m7h; поведение
  эквивалентно по векторам T14 (EXPERIMENTS.md:1533-1545), поэтому переигровка ядра bench сверяется побайтно.
- Размеченные наборы — прокси, не c19: e006-pseudo и bench по §46 только «знак» (EXPERIMENTS.md:1514-1518). Сборка
  c19-эквивалента на размеченном наборе невозможна: сборщик запрещает --pseudo / --bench вместе с --n1a, --own-ice,
  --e1-det, --v4b-own, --e1-mix, --pc-cand-gate (prepare_kaggle_e006.py:5881-5945).

## Подробности

**X7.** Обе строки bench создаёт ячейка rank2 (`rank2.x7_rows_created_by_rank2` = 2): она сравнивает топ-1 Engine 2 с
1-м местом и дедуплицирует по `score_key` (таутомер без снятия стерео), а метрика стерео снимает. Порт rank2 совпал с
поданным сабмитом построчно: bench 300 / 300 (статусы guess 159 / same 138 / x1_missing 3 = probe_applied), смоук c19 и
c21 400 / 400. rank2 по ключу метрики: bench 1/0 (MRR 0.60782 → 0.60809), pseudo 0/0 (66 вставок, 0 дублей).
`score_key` ≠ ключ метрики: bench 7 токенов в 5 строках, pseudo 2 в 2, смоук c19 / c21 — 0 из 300.

**G4.** Обе строки pseudo — только 'CCO' (нет ни Engine 2, ни настоящих кандидатов); у одной есть список OURS, его
1-е место — ответ (`g4_fill_ours` 1/0; это и есть известный +0.0071 флага --fill-empty-ours).

**X6.** Группы с 'CCO' на 1-м месте в X6 не считаются (это G4): у pseudo с ними 9 групп / 19 молекул (13.5%, как в
спеке), без них 8 / 17 (12.1%). Правила (своп 1↔2 у всех, кроме одной молекулы группы): max lib_max — pseudo 3/3,
bench 1/0; первый id (контроль) — 1/6 и 0/1; оракул — 3/0 и 1/0.

## D1-L1 — известный дефект, не строим

В финальном слиянии c19 / c21 (ячейка GL_COVERED_CELL `_gc_sim`, тот же образец — `_finite_coverage` в rerank_row и
`casmi.glr.fuse._value` в N1-JOINT) скор ICEBERG / GLACIER ищется по SMILES кандидата, при промахе — по
`alt_keys = score_key(s) or s`. Словари раннеров ключуются только SMILES, так что запасной поиск не срабатывает никогда
(`d1l1.alt_key_hits_shipped` = 0 и `window.*_alt_key_hits` = 0 во всех наборах). Член окна, у которого скор есть только
под другим написанием той же структуры, считается непокрытым и в covered-only стоит на месте.

| набор | члены окна GL с промахом написания | строки | ICE | переигровка = ядро | списки / топ-1 меняются | fix / brk (топ-1) | MRR shipped → ident |
|---|---|---|---|---|---|---|---|
| bench-m7h | 894 / 8645 (10.3%) | 158 / 246 | 948 / 10282 | 300 / 300 | 135 / 5 | 8 / 5 (1 / 1) | 0.61722 → 0.61758 |
| e006-pseudo | 189 / 2989 (6.3%) | 31 / 104 | 189 / 3869 | не сверяется* | 28 / 0 | 0 / 0 | 0.70491 → 0.70491 |
| смоук c19 v2 | 12 / 440 (2.7%) | 6 / 11 | 12 / 463 | 12 / 12 | 4 / 0 | — (без ответов) | — |

\* Ядро e006-pseudo старше covered-only: переигровка с логикой c19 даёт 0.70491 против 0.69132 у ядра, то есть
+0.0136 — как записанный выигрыш covered-only (+0.0137, docs/isomer-signal-plan.md:256). В спеке знаменатель pseudo был
2 709; верный — 2 989 (члены окна строк с непустым словарём GL).

Случай «GL есть, ICE пуст» (строка уходит в unrescored, GL молча игнорируется): 0 на всех наборах.

**Решение: записать и не строить, без сабмита.** fix − brk = 3 ровно на пороге, но (1) топ-1 net 0 на всех наборах
(bench 1/1, pseudo 0, смоук 0), а правки, не меняющие 1-е место, сабмита не стоят (c-line-plan:38); (2) весь перевес —
bench, а он по §46 только «знак»; fix ≥ 2·brk не выполняется (8 < 10); (3) в PKG-A/B без отдельной проверки не входит
(c-line-plan:39). Слоты A оставлены X1 и X3. Если когда-нибудь строить: база A0 / B0 (не c19 / c21), имя не c22
(занято X1), выбор написания при запасном поиске (первое конечное в порядке словаря или максимум) — отдельное решение.

## Файлы

| файл | что |
|---|---|
| `c19v2_smoke.json` | c19 v2: формат, X7 / G4 / X6, score_key, порт rank2 (сверка 400 / 400), D1-L1 (переигровка 12 / 12) |
| `c21v1_smoke.json` | c21 v1: то же без D1-L1 (словарей ICE / GL и ours_lists у c21 не скачивали) |
| `e006_pseudo.json` | e006-pseudo: + размеченные fix / brk, rank2 (симуляция), D1-L1 (без сверки) |
| `bench_m7h.json` | bench-m7h: + размеченные fix / brk, rank2 (сверка 300 / 300), D1-L1 (сверка 300 / 300) |
| `verdict.json` | сводка по правилу плана месяца |

## Как получено

Входы лежат в /dev/shm/wk1/audits (в git нет: в них SMILES и дампы): выходы `kratosyan/casmi26-e006-c19`,
`kratosyan/casmi26-e006-c21`, `kratosyan/casmi26-e006-pseudo`, `kratosyan/casmi26-bench-m7h`, `kratosyan/casmi-bench`
(`kaggle kernels output … --page-size 200`, только чтение своих кернелов); ключи bench — `artifacts/pseudo/keycache.parquet`
(RDKit 2026.03.3). Исходники gl_fuse / ice_fuse из дампов не исполнялись: переигровка своя.

```bash
A=/dev/shm/wk1/audits; L=$A/lab; R=docs/c12r-records/audit_wk1
.venv/bin/python -I scripts/audit_submission.py run $A/out_c19/submission.csv --tag c19v2_smoke \
  --processed $A/out_c19/experiment_verification.json --kernel-out $A/out_c19 --pre $A/out_c19/submission_e006.csv \
  --rank2-applied --d1l1 --d1l1-ref $A/out_c19/submission_e006.csv --score-key --jobs 8 --out $R/c19v2_smoke.json
.venv/bin/python -I scripts/audit_submission.py run $A/out_c21/submission.csv --tag c21v1_smoke \
  --processed $A/out_c21/experiment_verification.json --kernel-out $A/out_c21 --pre $A/out_c21/submission_e006.csv \
  --rank2-applied --score-key --jobs 8 --out $R/c21v1_smoke.json
.venv/bin/python -I scripts/audit_submission.py run $L/e006_pseudo/submission.csv --tag e006_pseudo \
  --answers artifacts/pseudo/answers.csv --dump $L/e006_pseudo/pseudo_dump.json --keycache artifacts/pseudo/keycache.parquet \
  --pre $L/e006_pseudo/submission.csv --d1l1 --d1l1-unverified --score-key --jobs 8 --out $R/e006_pseudo.json
.venv/bin/python -I scripts/audit_submission.py run $L/bench_m7h/submission.csv --tag bench_m7h \
  --answers $L/casmi_bench/bench_answers.csv --dump $L/bench_m7h/pseudo_dump.json --keycache artifacts/pseudo/keycache.parquet \
  --pre $L/bench_m7h/submission_e006.csv --rank2-applied --d1l1 --d1l1-ref $L/bench_m7h/submission_e006.csv \
  --score-key --jobs 8 --out $R/bench_m7h.json
.venv/bin/python -I scripts/audit_submission.py verdict $R/c19v2_smoke.json $R/c21v1_smoke.json $R/e006_pseudo.json \
  $R/bench_m7h.json --out $R/verdict.json
```

Время: 3–8 с на набор (8 процессов; ключи bench — из keycache, смоук — 1 280 SMILES считаются заново).

Ограничения переигровки D1-L1: ветки N1-JOINT, N1-GAP-GUARD и OURS-ALL не воспроизводятся (на размеченных наборах и
смоуке они неактивны); на скрытом прогоне c19 N1-JOINT идёт через `casmi.glr.fuse.rerank_multi` с тем же образцом поиска.
