# Исследования для внешней GPT-модели (CASMI 2026)

Пути указаны относительно `/home/ashot/Documents/casmi/Enveda-CASMI-2026`. Состояние на 28.10.2026.

**Где мы.** Сабмит c19 (финал A) даёт на public LB 0.443. Бронза была около 0.462 на 23.10 и 0.464 на 24.10 (EXPERIMENTS.md:1227). Разрыв около +0.02, это примерно 3 молекулы: одна молекула на rank 1 стоит 0.0079 (docs/c-line-plan-2026-10-25.md:13-16).

**Где теряем больше всего:**
- **Изомеры одной формулы.** На них приходится 0.0652 из 0.0815 ranking-потерь на CALIB, то есть 80% (docs/error-decomp/valid-A4R-2026-10-15.md:79-86). Изомерный оракул даёт +0.080 на CALIB и +0.130 на pseudotest (docs/error-decomp/pseudo-2026-10-15.md:241).
- **Скрытый класс 2 примерно вдвое труднее локального.** A4P там около 0.2–0.5, локально 0.65–0.84 (docs/audit-2026-10-05/digest.md:679).
- **Класс 3 при RR≈0.** По аудиту это 25–40% теста (digest.md:652-654), по форуму до 52% (docs/benchmark/research-splits.md:85).

Каждый бриф — это отдельный новый чат. Для science-брифов нужен режим deep research, для analytics — Python-песочница. Бриф №12 (правила) стоит запустить первым: от его ответа зависит, что вообще можно вставлять в GPT.

---

## Что можно и что нельзя давать GPT

1. **Текста Rules в репо нет.** Есть только невыполненный to-do «Вручную прочитать Rules … Winner License / External Data» с пометкой, что наши инструменты страницы Kaggle не открывают (docs/audit-2026-10-05.md:150). Правило о вставке нашего кода или данных в AI-сервис в репо **не найдено**. Пока правила не прочитаны, действуем консервативно: GPT считаем «вне команды».
2. **Приватно делиться кодом и данными вне команды нельзя.** Это ответ Kaggle staff в треде 740671 (docs/discussions-2026-10-15.md:27; README.md:140-141). Отсюда следует, что неопубликованный код в GPT не вставляем. Наш репо приватный до 30.11 (docs/c-line-plan-2026-10-25.md:104-108). До этой даты в GPT идут только псевдокод и агрегаты.
3. **Данные соревнования не загружаем.** Это train/test parquet, спектры, SMILES, `structures.parquet`, сплиты, пулы, OOF, per-molecule предсказания, `submission.csv`. Train распространяется под CC BY-NC 4.0 (docs/isomer-signal-plan.md:335), папка `data/` вне git (CLAUDE.md:22).
4. **Чужое не загружаем:**
   - k0-копии датасетов ahmed (docs/c12r-runbook.md:253) и строки megayak, у которых нет лицензии (docs/compliance-2026-10-15.md:106);
   - код zoli800 без его согласия;
   - любой непубличный материал других команд (CLAUDE.md:139-141).
5. **Clean room.** Нельзя давать GPT ICE/GL-обёртки ahmed и «грязные» документы, если ответ потом пойдёт в clean-side код (docs/own-glacier-runner.md:1-2, 59-75). Защита от переноса текста — n-gram аудит (docs/own-iceberg-runner.md:482).
6. **Артефакты из песочницы GPT недопустимы.** Это веса, константы, таблицы, списки кандидатов. Позиция хоста: «We need the code that generates the intermediates as well» (docs/compliance-2026-10-23.md:3-5). Всё, что используем, перегенерируем нашим закоммиченным кодом в логируемом Kaggle-кернеле.
7. **Каждую модель, которую предложит GPT, проверяем по правилам:**
   - NIST или обучение на нём означает дисквалификацию; исключение только GNPS-NIST14-MATCHES (docs/discussions-2026-10-15.md:25);
   - SIRIUS/CSI:FingerID запрещены (docs/public-notebooks-2026-10-23.md:261);
   - веса допустимы только вместе с кодом обучения и разрешёнными данными, ссылки на веса недостаточно (docs/discussions-2026-10-15.md:20; docs/public-notebooks-2026-10-26.md:802);
   - по MIST хост не ответил (docs/public-notebooks-2026-10-24.md:193).
8. **Неразрешённые методы.** Сходство между тестовыми спектрами разных molecule_id хост не разрешил (docs/public-notebooks-2026-10-25.md:470-472, 482). Пробинг скрытого теста отклонён как утечка (docs/c-line-plan-2026-10-25.md:144).
9. **Сроки.** Код и данные должны быть публичны «к концу соревнования». Знающее использование недопустимого, даже в невыбранном сабмите, «may impact eligibility» (docs/public-notebooks-2026-10-23.md:42, 256). У нас вехи 30.11 (публикация) и 07.12 (заморозка) (docs/c-line-plan-2026-10-25.md:104, 116).
10. **Учётные данные и настройки аккаунта.** Kaggle-токены, наш username и slug'и кернелов не передаём никогда. В аккаунте GPT отключаем обучение на чатах. Это наша рекомендация, в репо такого правила нет.

---

## Сводная таблица брифов

| № | Название | Приоритет | Цель (какой разрыв) | Ожидаемая польза | Наши затраты |
|---|---|---|---|---|---|
| 1 | science-ISO-1: допустимые изомерные ре-скореры 2023–2026 | P1 | ISO = 80% ranking-потерь, оракул +0.080 | В основном ценность решения. При GO +0.002…+0.008; P(go) 0.05–0.10 | 1–2 ч ревью; если идём дальше, 2–5 дней кода и 5–15 T4-ч |
| 2 | science-MS2DS-1: MS2DeepScore 2.0, спецификация, происхождение, скорер | P1 | Тот же изомерный разрыв; запланированный шаг №5 | Безопасный запуск. При GO +0.002…+0.008, безусловно около +0.0005 | ≈1 ч + 1–2 дня + ≈1–1.3 T4-ч |
| 3 | analytics-AN-3: перенос offline→LB, правило стекинга, расписание | P1 | Знак offline и LB совпал в 6 из 12 пар, наклон +0.26 | Отсекает работу с низким EV и принятие правок по шуму | ≈2 ч + 1–2 ч |
| 4 | analytics-AN-1: выбор финальной пары, риск DQ, полосы c21 | P1 | Пара A/B не выбрана, A содержит условные веса | Второй слот +0.0014…+0.0026; главное — не подставить оба финала под риск DQ | ≈2 ч |
| 5 | science-TIMS-CHIM: химерные/шумные спектры, H1 против H2 | P2 | Скрытый класс 2: 0.2–0.5 против 0.65–0.84 | Ценность решения при 0 GPU; если верна H2, умозрительно +0.00…+0.01 | ≈1 ч + 0.5–1 день CPU |
| 6 | science-FIORA-SPD: ускорение FIORA-OS | P2 | FIORA-OS: 1.61 cand/s при нужных ≥9–17 pred/s; покрытие [M-H]- | Делает возможным; безусловно около +0.0005…+0.0015 | ≈1 ч + 1–2 дня + ≤2 T4-ч |
| 7 | analytics-AN-2: ревью финальных ячеек | P2 | Тихие баги на top-1 стоят 0.0079 за молекулу | Около 0…+0.002, снижение риска перед заморозкой | 2–3 ч на фазу + 0.5–1 день |
| 8 | science-C3-GEN: FRIGID ≤40 с/вызов и альтернативы | P2 | Класс 3: 25–50% молекул при RR≈0 | EV эксперимента +0.001…+0.003 | 1–2 ч + 0.5–2 дня + ≈1.3 T4-ч |
| 9 | analytics-AN-4: граничные случаи ключа метрики | P3 | REPR: min0 0.033, pseudotest 0.0071 | 0…+0.004 | ≈0.5–1.5 дня CPU |
| 10 | science-TRANSD: транзиндуктивные сети аналогов | P3 | Класс 2/3 через соседей внутри теста | Неизвестно; 0 без решения хоста | ≈1 ч, дальше 2–3 дня CPU |
| 11 | analytics-AN-7: диагностические ионы из литературы | P3 | ISO; генерические фрагменты исчерпаны | Безусловно около +0.0003 | ≈1 ч + 1–2 дня CPU |
| 12 | Правила Kaggle и использование AI-сервисов **(добавлено на синтезе)** | P1 | Текста Rules в репо нет; от этого зависят №7 фаза B и все вложения | Снижение комплаенс-риска | ≈1 ч |
| 13 | Устойчивость c21/R1 к сдвигу train/serve **(добавлено на синтезе)** | P2 | c21 −0.003 ±0.009; v4 −0.017 без объяснения; перекос FPNet A и full1 | Защитная: снижает шанс потери c21 и даёт входные данные для AN-1 | ≈1 ч + 0.5 дня CPU |

---

## 1. science-ISO-1: допустимые быстрые ре-скореры изомеров одной формулы (P1)

**Зачем.** Изомеры дают 0.0652 из 0.0815 потерь на CALIB (docs/error-decomp/valid-A4R-2026-10-15.md:79-86). Все перевзвешивания существующих сигналов дали ≤0 (EXPERIMENTS.md:1611-1615). Наш контрастивный NX убит на Δiso −0.178 (EXPERIMENTS.md:1616-1624), публичный JESTR дал 0.418 (EXPERIMENTS.md:733). Нужен новый независимый сигнал: около +0.05 iso-MRR к финальному порядку внутри гейта на половину блоков (docs/isomer-signal-plan.md:205-224).

**Приложить:** только промпт. Опционально публичные ссылки на FLARE, JESTR, MVP, SpecBridge.

**Не прикладывать:** данные, пулы, предсказания, наш код, код и веса NX/ICE/GL от ahmed, строки megayak, k0-копии, код zoli800, токены.

**Что хотим получить:**
- таблицу из 14 колонок, включая «чем отличается от провалившейся попытки 1»;
- топ-3 с рецептом обучения на разрешённых данных, оценкой без утечки и заранее зафиксированными гейтами;
- список отклонённых методов с причинами.

**Как проверим и превратим в сабмит:**
1. Сами перепроверяем лицензию и страницу с данными обучения.
2. Пишем карточку EXPERIMENTS с гейтом около +0.05 iso-MRR. Оценка на enveda_bb, R3+ NP-пулах и NP-OUT-clean по конвенциям §3 из isomer-signal-plan.
3. Обучаем нашим кодом в логируемом кернеле, не больше 15 T4-ч, к ~20.11.
4. При GO делаем ячейку после covered-only (plug-in 1, словарь в форме GL_SCORES) со своим флагом, `test_cXX_diff_vs_c19`, A/A и одним сабмитом как вето.
5. Если GO нет к 20.11, линию закрываем: код уже не успеть опубликовать к 30.11.

**Риски:**
- скрытый NIST означает DQ;
- цифры на MassSpecGym завышены запоминанием;
- GPT может перепутать цифры и лицензии;
- перенос offline→LB слабый (наклон +0.26), хотя скрининг по iso-MRR знак LB предсказывал (docs/c-line-plan-2026-10-25.md:225).

```text
You are helping a team in the public Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra" (closes 2026-12-14). Do deep web research of the 2023–2026 literature and code. Open every GitHub, Zenodo, HuggingFace and paper page yourself. Return a shortlist of methods that can re-rank same-formula structural isomers from tandem mass spectra, each checked for admissibility.

COMPETITION (public facts)
- Input per molecule: 1–16 Bruker timsTOF MS/MS spectra, CE 20/40/60 eV plus summed spectra, with the precursor m/z.
  - Adducts in the visible test: [M+H]+ ~79% of spectra, [M-H]- ~16%, the rest [M+Na]+, [M+NH4]+, [M+CH2O2-H]- and others.
  - Masses 157–1159 Da. Natural products and their analogs. No MS1, no ion mobility, no CCS.
  - Spectra are dense: median ~230 peaks, versus 9–57 in public libraries.
- Output: up to 25 ranked SMILES. Metric: MRR@25 on InChIKey[:14] after RDKit 2026.03.3 RemoveStereochemistry + TautomerEnumerator().Canonicalize, so only 2D connectivity counts.
- Hidden test ~400 molecules. Offline Kaggle notebook: ≤9 h on 2×T4 (16 GB) or CPU, ~30 GB RAM. A new re-scorer may use ≤30 min at inference.
- Training budget: ~30 T4-h/week. A trained model must exist by ~20 Nov 2026, and its training code must be public by 30 Nov.

HARD ADMISSIBILITY RULES
- NIST spectral libraries, and anything trained on them, mean disqualification. The only exception is GNPS-NIST14-MATCHES.
- SIRIUS and CSI:FingerID are forbidden. Proprietary data is forbidden; open non-commercial licences are fine.
- Pretrained weights are allowed only if their training code AND permitted training data are public. A link to the weights is not enough.
- Host-approved: official MassSpecGym checkpoints of ICEBERG/GLACIER, DreaMS (Zenodo 10997887), MS2DeepScore, FIORA-OS, FRIGID (official release), DiffMS, DualLGD, and chemical LMs pretrained on PubChem. MIST: allowed by the host on 26.10 (docs/public-notebooks-2026-10-31.md:464).
- We treat METLIN-trained models as inadmissible (our conservative policy).
- We may train our own model from public code on permitted data:
  - public GNPS/MassBank/MoNA/MSnLib without NIST parts;
  - MassSpecGym;
  - the competition's CC BY-NC training set: ~2.54M spectra, including ~1.15M timsTOF spectra of ~183k synthetic-library structures, which are almost disjoint from public libraries.

OUR PIPELINE (where a new signal plugs in)
- Candidates come from a spectral library, COCONUT and PubChem within 5 ppm, grouped into same-formula 'blocks'.
- Signals in use: library cosine, analog propagation (Tanimoto to spectral neighbours), a spectrum→Morgan-fingerprint network, rule-based bond-cut fragmentation, LightGBM LambdaRank, ICEBERG/GLACIER (MassSpecGym checkpoints) re-ranking inside blocks, and reciprocal-rank fusion of two engines.
- A new signal would be applied as a gated re-order inside the same-formula groups of the final top-25.

MEASURED BOTTLENECK
- In 86–97% of fingerprint-model failures, a same-formula isomer sits at rank 1. Ranking errors are ~17× more frequent than the answer missing from the candidates.
- The answer's block has a median of 56–200 candidates, and the answer is usually 2nd–4th in it.
- Isomer oracle: +0.080 MRR on our validation mix, +0.130 on a MassBank pseudotest.
- In-block isomer-MRR on blocks covered by GLACIER: GLACIER 0.638, our current fused order 0.768.
- On natural-product blocks outside MassSpecGym: GLACIER 0.454, our LTR 0.687, random 0.230.
- Re-weighting or learning a combination of existing signals gave ≤0.
- To move the LB by +0.015, a new signal must add ≈+0.05 isomer-MRR over the current fused order, inside a gate covering about half of the blocks.
- Throughput bar: ≥9–17 (candidate, adduct, CE) scores per second, i.e. ~20–30k scores in ≤1800 s.

ALREADY TRIED — do not re-recommend without a specific new argument
1. A contrastive (InfoNCE) spectrum-embedding vs structure-fingerprint tower, trained on the competition data plus COCONUT against ~63 same-mass decoys.
   - In-block isomer-MRR 0.529 vs 0.802 for our LTR; −0.178 vs GLACIER.
   - It looked good only on timsTOF synthetic blocks (+0.034).
   This is the closest analogue of FLARE/JESTR/CMSSP. For every cross-modal retriever you recommend, explain concretely what it does differently and why it should not fail the same way.
2. A public JESTR fusion scored 0.418 on the LB, against a ~0.44 baseline.
3. Our multi-spectrum bi-encoder with hard isomer decoys: 0.90 isomer-MRR in-fold, 0.38–0.42 on real candidate blocks, LB −0.015.
4. A contrastive isomer loss on the fingerprint model: 0.723→0.731, no downstream effect.
5. DreaMS embeddings as a kNN similarity: worse than cosine (0.113 vs 0.156).
6. FIORA-OS: 1.61 candidates/s in our hands (handled separately).
7. ICEBERG fine-tune on timsTOF: ≈0 expected.
8. CFM-ID 4: METLIN concerns.
Models trained on MassSpecGym memorise its structures, so published MSG numbers overstate generalisation.

WHAT TO SEARCH
- Cross-modal retrievers: FLARE, JESTR, MVP, CMSSP and successors.
- DreaMS-based bridges: SpecBridge.
- Forward models: MARASON and newer ms-pred releases, MassFormer, GRAFF-MS, SCARF, 3DMolMS, ESP. Many are trained on NIST20; check each one.
- Subformula encoders (MIST, MIST-CF) retrained by us on permitted data.
- MS transformers: MSBERT, CSU-MS2, LSM-MS2.
- 2025–2026 results on the MassSpecGym 'retrieval with formula-matched candidates' (bonus) challenge.
- CASMI 2022 analyses.
- Papers that evaluate positional or regio-isomer discrimination specifically.

DELIVERABLE (exact format)
1. A Markdown table, one row per method, with these columns:
   - name; year + arXiv/DOI; mechanism (1 line);
   - best reported formula-matched retrieval number (benchmark, split, metric, value, table/figure);
   - isomer-specific result or 'not reported';
   - training data and NIST status, with a quoted sentence and URL;
   - code licence (exact text, URL); weights licence (URL) or 'none'; training code public (y/n, URL);
   - inference speed per candidate (reported or estimated — say which); polarity support;
   - T4-hours to retrain on ~1–2M spectra;
   - why its errors could be independent of GLACIER and of fingerprint prediction;
   - how it differs from failed attempt 1.
2. A top-3 shortlist ranked by (expected in-block isomer gain on dense timsTOF NP spectra) × (feasibility by 20 Nov). For each give:
   - model size and a training recipe from permitted sources;
   - same-formula negative sampling;
   - a leak-free evaluation on structures outside its training data;
   - an expected isomer-MRR with reasoning;
   - pre-registered go/no-go gates.
3. Rejected methods with one-line reasons (NIST, no code, speed, licence).

Rules:
- Cite every number with the table or figure it comes from.
- Write 'not reported' rather than estimating silently.
- Quote licences from the page itself. Mark any licence or training-data claim you could not verify on the page as UNVERIFIED.
```

---

## 2. science-MS2DS-1: MS2DeepScore 2.0 — спецификация инференса, происхождение, изомерный скорер (P1)

**Зачем.** Это следующий запланированный изомерный сигнал (#5, после 31.10) и единственный ещё не убитый (EXPERIMENTS.md:1625). Открытые вопросы:
- веса 416 МБ, вероятно, в legacy-pickle;
- влияние на изомеры неизвестно (docs/isomer-signal-plan.md:99);
- голосование аналогов насыщено: v2 даёт 0.752–0.755 против 0.757 (EXPERIMENTS.md:551-552).

Гейт: +0.02 к cosine-аналогу и выше GL на NP-OUT-clean (docs/isomer-signal-plan.md:274).

**Приложить:** только промпт. Опционально публичные статьи MS2DeepScore 2.0 / MS2Query и URL Zenodo.

**Не прикладывать:** `src/casmi/analogs.py` (приватный до 30.11; формулы в промпте хватает), списки ключей MSnLib/MS2DS, любые данные и пулы, код сокомандников, токены.

**Что хотим получить:**
- разделы A–F: таблица слоёв, набросок кода примерно на 100 строк, тест эквивалентности;
- вердикт по происхождению с цитатами;
- таблица затрат и памяти;
- 2–4 варианта скорера с выводом;
- гейты с MDE;
- одно фальсифицируемое предсказание.

**Как проверим и превратим в сабмит.** После сброса квоты 31.10:
1. Пишем clean-room инференс по спецификации.
2. Конвертируем веса только в изолированном Kaggle-кернеле (opcode scan). Паритет с ms2deepscore 2.5.x (препринт: 2.5.3; поправка 04.11): cos ≥ 0.9999.
3. Эмбеддинги библиотеки считаем в логируемом кернеле, который публикуется к 30.11.
4. Прогоняем M1/M2 (≈0.3 + 1 T4-ч) на стратах enveda_bb и MS2DS-OUT, не больше 4 конфигураций.
5. При GO собираем c19 + `--ms2ds-iso` (plug-in 1, бюджет ≤1800 с, fallback), A/A и один сабмит как вето.

Избегаем Zenodo 17826815: сплит и seed не опубликованы (docs/isomer-signal-plan.md:333).

**Риски:**
- утечка: NP-OUT и pseudotest видны MS2DS, чистые только enveda_bb и MS2DS-OUT;
- pickle вне изоляции не открываем;
- GPT может ошибиться в слоях, поэтому тест эквивалентности обязателен;
- Tanimoto соседей может быть плоским по изомерам.

```text
You are an expert in MS/MS spectral-similarity models (MS2DeepScore, MS2Query, Spec2Vec). You are helping a team in the public Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra" (closes 2026-12-14).

COMPETITION
- Per unknown molecule: 1–16 Bruker timsTOF MS/MS spectra, CE 20/40/60 eV plus summed spectra, mostly [M+H]+ and [M-H]-, 157–1159 Da, natural products and analogs.
- Submit up to 25 ranked SMILES. Metric: MRR@25 on InChIKey[:14] after RDKit 2026.03.3 tautomer canonicalization.
- Offline Kaggle inference: ≤9 h, 2×T4, ~4 vCPU, ~30 GB RAM.
- Rules:
  - NIST data, or anything trained on it, means disqualification (the only exception is GNPS-NIST14-MATCHES).
  - Proprietary data is forbidden.
  - Weights need public training code and permitted training data.
  - Any precomputed intermediate (e.g. library embeddings) must ship with its generating code.
  - The hosts approved MS2DeepScore.

OUR SITUATION
- Analog propagation today: for a query spectrum q, take the top-K library spectra L_k by cosine. Each candidate c scores s(c) = Σ_k w(sim(q, L_k))·Tanimoto(c, S_k), where S_k is the structure of L_k.
  - K=10 with cosine raised MRR on a 'structure absent from library' split from 0.168 to 0.561.
  - K=100 with cubic weights gave nothing (0.752–0.755 vs 0.757).
  - DreaMS embeddings as the similarity were worse than cosine (0.113 vs 0.156).
- Reference library: ≈2.54M spectra, ≈275k structures. Per-structure embeddings of 500 dims in fp16 ≈ 275 MB would fit.
- The dominant error is a same-formula isomer ranked above the truth. The answer is usually 2nd–4th inside a block of median 56–200 candidates. An isomer oracle is worth +0.08 MRR on our validation mix. Neighbour Tanimoto to two isomers is often nearly equal.
- Evaluation pools:
  - (i) a timsTOF synthetic-library pool: 1,375 molecules, 1,432 multi-member blocks; a forward simulator scores in-block isomer-MRR 0.882 there vs 0.861 for our LTR;
  - (ii) natural-product blocks outside MassSpecGym: 276 blocks, 142 with simulator scores; simulator 0.454, LTR 0.687, random 0.230.
- To be worth a submission, a new signal must add ≈+0.05 isomer-MRR over our current order inside a gate covering about half the blocks.

TASKS
(A) INFERENCE SPEC for the MS2DeepScore 2.0 model on Zenodo record 14290920 (training/validation/test split: record 13934470).
- Name the matchms/ms2deepscore tag or commit that produced it, and whether PyPI 2.11.0 loads it unchanged.
- Document:
  - preprocessing: peak filters, m/z range, binning and number of bins, intensity transform, normalisation;
  - metadata inputs and their exact encoding (precursor m/z, ionisation mode, others);
  - layers with shapes and activations, and dropout/batchnorm behaviour at inference;
  - embedding size;
  - the similarity formula;
  - cross-polarity handling;
  - the exact released file format (pickle of a custom class? state_dict? settings JSON?);
  - whether torch.load(weights_only=True) works, and if not, the minimal safe conversion (restricted unpickler or opcode scan → safetensors) in an isolated job;
  - the parameter names.
- Give a ~100-line PyTorch/numpy inference sketch from the spec, and an equivalence test against the official package (cosine ≥ 0.9999 on public spectra).
- Do not guess file formats; write 'not found'.
(B) PROVENANCE. On the actual pages, verify and quote with URLs:
- the code, weights and split licences;
- the exact training libraries (which GNPS sub-libraries; MassBank, MoNA, MSnLib?);
- any NIST-derived part;
- whether a newer MS2DeepScore model exists whose training data is not published (we would avoid it; we believe record 17826815 is one — check).
Give a verdict.
(C) COST. Estimate CPU preprocessing and T4 embedding time for 2.54M spectra (or per-structure averages for 275k structures) and for ~1,500 queries. Estimate fp16 memory and the cost of neighbour search by GPU matmul (FAISS not guaranteed). Recommend what to precompute in a separate, public, logged job.
(D) SCORER DESIGN. Design 2–4 isomer-aware variants of s(c). Directions:
- MS2DS-weighted neighbours;
- position-sensitive structure kernels (atom-pair, topological torsion, MCES/myopic-MCES as in MassSpecGym, MCS alignment);
- neighbours whose precursor mass differs from q by a known modification (CH2, O, hexose, acyl…), applying that modification hypothesis to candidate–neighbour pairs;
- only neighbours with a different formula from the block;
- aggregation across spectra/adducts/CEs;
- a calibrated probabilistic combination.
Do the math under a simple model: the truth T and a neighbour N differ by one modification; the isomer I differs from T by moving one substituent. For each kernel, derive when E[s(T)] − E[s(I)] > 0 and what neighbour density is needed. Give per-query complexity. Say which variant is least redundant with a spectrum→fingerprint model.
(E) GATES. Propose pre-registered gates with power analysis on pools (i)/(ii). State your assumed SD of per-block paired reciprocal-rank differences, and the leakage control (strata of structures outside the MS2DS training split).
(F) LITERATURE. Give published numbers on MS2DS/MS2Query analog search, and any evidence on separating same-formula or positional isomers, with citations.

DELIVERABLE
- Sections A–F: layer table, code sketch, equivalence test; quotes with URLs and a verdict; cost/memory table; formulas with derivation; gate table with MDE; literature table.
- One falsifiable prediction, e.g. 'variant X beats cosine-weighted Tanimoto voting by ≥0.02 isomer-MRR on blocks whose best neighbour has MS2DS ≥ 0.8'.
- Mark anything you could not verify as UNVERIFIED.
```

---

## 3. analytics-AN-3: перенос offline→LB, правило стекинга, расписание на 6 недель (P1)

**Зачем.** Знак offline и LB совпал в 4 из 15 пар в эпоху форков и в 6 из 12 пар калибровки. Наклон +0.26 [−0.56, +0.92] (docs/c-line-plan-2026-10-25.md:170-226; EXPERIMENTS.md:1215-1219). GLOBAL-правки: 6 из 6 отрицательные. GATED: 5 из 5 ≥ −0.001 (EXPERIMENTS.md:1244-1246). Все оставшиеся пункты стоят +0.000…+0.008, это ниже MDE 0.015–0.033. Правило solo/bundle задано вручную (EXPERIMENTS.md:1218-1219).

**Приложить:** только агрегаты из промпта (таблицы C1/C2 из docs/c-line-plan-2026-10-25.md).

**Не прикладывать:** любые per-molecule данные (ответы pseudotest, d_i, OOF), сплиты, спектры, сабмиты, имена кернелов, чужие артефакты, токены.

**Что хотим получить:**
- таблицу расписания с EV, P(go) и затратами;
- код модели переноса с апостериорной таблицей;
- сравнение правил приёмки и пороги по f;
- топ-3 риска;
- одну строку с вероятностью закрыть разрыв.

**Как проверим и применим.** Код GPT перезапускаем локально. Изменённые пороги и порядок работ записываем в §3 docs/c-line-plan-2026-10-25.md и в карточки EXPERIMENTS. Собственного сабмита нет.

**Риски:** n мало (12–30 пар), классы присвоены задним числом. Часть значений LB получена до пересчёта 14–15.10 (EXPERIMENTS.md:116-117). Возможна ложная точность.

```text
You are a quantitative research lead advising a small Kaggle team on how to spend its last ~6 weeks. Use your Python sandbox (numpy/scipy only; PyMC if available) and show code.

PUBLIC CONTEXT
- Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra". Closes 14 Dec 2026; we freeze on 7 Dec; all code and data must be public by 30 Nov.
- Task: rank up to 25 candidate structures per unknown molecule from MS/MS spectra. Metric: MRR@25 on 2D connectivity.
- ~400 hidden molecules: public LB ≈127 (one molecule at rank 1 = 0.0079; scores shown to 0.001), private ≈273. The LB is deterministic.
- Our public score is 0.443; bronze ≈0.462–0.464. The gap is ≈+0.02, about 3 molecules.

NOISE AND BASE RATES
- SD(ΔLB) ≈ 0.043·sqrt(f), where f = fraction of molecules whose top-1 changes. MDE (α 0.05, power 0.8) = 2.49·SD = 0.015/0.024/0.033 at f = 2/5/10%. Empirical single-edit noise ≈0.007 (public single edits SD 0.0083).
- Mature-pipeline edits: mean LB Δ −0.0037; 28 of 41 non-zero edits negative.
- 'Global' edits (can change top-1 everywhere): 6/6 negative, mean −0.016. 'Gated' edits (act only where a component is silent, or do not touch rank 1): 5/5 ≥ −0.001, mean +0.003. Classes were assigned after the fact.
- Current protocol:
  - one change per submission against a fixed base;
  - LB as veto: pass if Δ ≥ −0.004; −0.012 < Δ < −0.004 kept only for bug/compliance fixes or gated edits with a mechanism; veto if Δ ≤ −0.012; compliance edits vetoed only at Δ ≤ −0.020;
  - edits that do not change top-1 are not submitted alone (the whole rank-2 slot is worth 0.024);
  - solo submission needs offline ≥+0.015 with CI > 0 (or validation-mix ≥+0.01); +0.005…+0.015 goes to a bundle;
  - at most 2–3 LB-decided edits in the final.

DATA 1 — offline vs public-LB deltas (harness | change | offline Δ | LB Δ)
CALIB = weighted mix of local validation splits; pseudo = 140-molecule external public-library set; bench = 300-molecule benchmark; CV = ranker cross-validation; npx_c/npex = single local splits; external = other teams' public A/B.
CALIB | feature set revision | +0.020 | −0.018
CALIB | add spectrum→fingerprint model | +0.010 | +0.022
CALIB | add in-silico fragmentation + priors | +0.021 | +0.039
local | candidate generation | +0.035 | +0.003
CALIB | popularity/provenance features | +0.0042 | −0.007
local | generation, top-60 | +0.035 | −0.003
npx_c | instrument token | +0.038 | −0.005 (repeat −0.001)
CALIB-sim | final simulator reorder hygiene, var. 1 | +0.007 | −0.010
CALIB-sim | var. 2 | +0.007 | −0.028
pseudo/bench | our list as global vote, weight 0.39 | −0.009/+0.010 | −0.005
pseudo/bench | our list only where simulators are silent | +0.0005/+0.001 | +0.007
pseudo/bench | our list as global vote, weight 1.0 | +0.012/+0.013 | −0.016
pseudo | simulators in final reorder | −0.031 | −0.015
pseudo iso-MRR | multi-spectrum isomer network | −0.011 | −0.015
pseudo | rank-2 insertion + PubChem promotion | −0.0096 | +0.007
bench | remove rank-2 insertion | +0.0094 | +0.001
pseudo | clean minimal build | −0.03 | −0.123
pseudo | clean build step 3 | −0.006 | +0.034
pseudo | clean build step 4 | +0.031 | +0.027
pseudo | fingerprint-model bank composition | +0.0001 | 0.000
CV | ranker v3 | +0.011 | +0.006
CV | ranker v4 (more data) | +0.0015 | −0.017
CV | fingerprints in engine 2 (a) | positive, value not recorded | −0.004
hard-negative eval | fingerprints in engine 2 (b) | +0.026 | −0.010
npex | class balancing | +0.104 | −0.011
external | tree depth 7 | +0.004 | −0.006
external (3 pipelines) | proxy simulator for no-[M+H]+ | +0.008 | +0.001
external | PubChem join | +0.011 | −0.042
authors | FP-model variant / decoder | +0.018 / +0.040 | −0.009 / −0.021

DATA 2 — candidate work items (our estimates; challenge them)
- R: retrain two third-party components as compliance insurance. E[ΔLB] −0.003 ± 0.009; ≈8 T4-h + 8–13 CPU-h; due 22 Nov.
- S: MS2DeepScore-based isomer scorer. +0.002…+0.008 if it passes its gates; P(go) 0.05–0.10; ≈1.3 T4-h + 1–2 days.
- F: FIORA simulator as isomer scorer. Blocked by speed (1.6 candidates/s vs 9–17 predictions/s needed). If fast enough: P(mix gate) ≈0.35, then +0.002…+0.008; 1–2 days + ≤1.5 T4-h.
- N: a new literature isomer re-scorer trained by us. P(go) ≤0.05–0.10; 5–15 T4-h + 2–5 days.
- G: GLACIER timsTOF fine-tune. +0.0006…+0.001 unconditional, +0.0025 if submitted (P 0.25); ≈14 T4-h.
- E: rebuild one engine's ranker rows. +0.003 [−0.005, +0.009]; CPU only.
- D: de-novo generation for molecules in no database. +0.001…+0.003; P(GO) 0.1–0.2; 10–17 T4-h plus a speed fix (138 s/call now, ≤40–60 s needed).
- P: PubChem candidates through our ranker. +0.0005…+0.001; 16–17 CPU-h.
- H: metric-key representation hedge. 0…+0.007; sign unknown; CPU.
- C: rule-based class-3 edit generation behind a gate. ≈+0.002 real (+0.0077 simulated; simulation overstates ~4.4×).
- T: 'trace harness' of paired per-molecule differences on the 140-molecule set. 0.5 day CPU; value of information only.
- Q: compliance work (publication, attribution, pins). Mandatory by 30 Nov.

CONSTRAINTS
- ~30 T4-h/week, ≤2 concurrent GPU sessions, 5 submissions/day.
- The binding constraint is probably person-days and the 30 Nov publication deadline, not GPU — check this.
- Final private score = max of two selected submissions.

TASKS
1. Transfer model. Fit an errors-in-variables or hierarchical Bayesian model of LB Δ given offline Δ, with harness and gated/global as covariates.
   - Report posterior P(ΔLB > 0) and E[ΔLB] per harness at offline Δ = +0.005, +0.01, +0.02, +0.04.
   - Be explicit about the small n and post-hoc classes.
2. Stacking rule. With a hierarchical prior on true edit effects (separately for gated and global) and LB observation = true effect + N(0, σ(f)):
   - give the posterior mean and P(true < 0) after observing Δ, for f ∈ {2, 5, 10}%;
   - compare four acceptance rules — (i) the current thresholds, (ii) mechanism only, ignoring the LB, (iii) LB Δ > 0, (iv) offline gate only;
   - report the expected private gain and P(net harm) when stacking k = 1…6 accepted edits.
   Then confirm or revise the solo/bundle thresholds.
3. Schedule. Build an EV-optimal schedule to 7 Dec, with explicit 'stop doing X' recommendations and value of information (which cheap measurement would most change the plan).
4. Say which items are below LB resolution and should be bundled or dropped.

DELIVERABLE
(a) Table: item | EV (public-LB units) | P(go) | T4-h | CPU-h | person-days | submissions | recommended week | stop/go criterion.
(b) The transfer model: code, posterior table, 5-line summary.
(c) The stacking-rule comparison table and the recommended thresholds by f.
(d) The top 3 risks.
(e) One honest line: the probability that this plan closes a +0.02 gap.
State every assumption.
```

---

## 4. analytics-AN-1: выбор финальной пары под шумом LB и риском DQ, полосы для c21 (P1)

**Зачем.** A = c19 (0.443) содержит условные веса fe_D и ranker_v4b. Кандидаты на B: c21 = c12-R (к 22.11, −0.003 ±0.009) или m12 (0.392).
- Второй слот стоит +0.0014…+0.0026, а при B = m12 около +0.0001 (docs/c-line-plan-2026-10-25.md:117-125).
- Если нарушение аннулирует всю команду, такой хедж слабый.
- Полосы Δ_R для c21 надо зафиксировать до 22.11.

**Приложить:** только агрегаты из промпта и пересказ формулировки хоста «may impact eligibility».

**Не прикладывать:** submission.csv, per-molecule ранги и OOF, данные, slug'и кернелов и датасетов, наш username, код и веса ahmed, строки megayak/prvsiyan, k0-копии, токены.

**Что хотим получить:**
- таблицу решений (p × режим × полоса Δ_R → пара и ожидаемый прирост);
- таблицу P(bronze) от истинного MRR;
- код на numpy;
- топ-5 чувствительностей.

**Как применим.** Полосы записываем в §5 docs/c-line-plan-2026-10-25.md до сабмита c21 и применяем, когда станет известен его public score. Финалы выбираем вручную до 07.12. Собственного сабмита нет.

**Риски:**
- предположение о случайном разбиении на public/private не проверено;
- ρ не измерено;
- p — это суждение, отсюда сетка значений;
- моделирование shake-up спекулятивно.

```text
You are a statistician helping a Kaggle team choose its two final submissions. Use your Python sandbox (numpy only), show the code, and give numeric results.

PUBLIC CONTEXT
- Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra". Closes 14 Dec 2026; finals are selected before 7 Dec.
- Up to 25 ranked structures for each of ~400 hidden molecules. Metric: MRR@25 (InChIKey first block after RDKit stereo removal + tautomer canonicalization).
- Split: public ≈127 molecules (~31%), private ≈273. All three novelty classes are in both parts; assume a random split.
- The public LB is deterministic. Scores are shown to 0.001. One molecule entering or leaving rank 1 on the public part = 0.0079.
- A team is ranked by the better of its two finals on the private part. Other teams' public scores are maxima over many submissions (winner's curse).

NOISE MODEL (check it)
- Two builds differ in top-1 for a fraction f of molecules. SD of their public-score difference ≈ 0.043·sqrt(f) (0.006/0.0095/0.0135 at f = 2/5/10%). MDE ≈ 2.49·SD. Private SD ≈ 0.68 × public SD; SD(private − public) ≈ 1.21 × public SD (corrected 04.11).
- Single edits to our mature pipeline: public Δ SD ≈0.007 (0.0083), mean −0.0037, 28 of 41 non-zero edits negative.
- A forum estimate: SE of the difference of two submissions ≈0.016.

OUR BUILDS (public LB)
- A = 0.443: our best documented build; three consecutive single-edit variants all scored exactly 0.443.
- R = A with two third-party learned components retrained by us on permitted data, using the authors' MIT training code (a spectrum feature model, and a LightGBM LambdaRank ranker that averages 4 boosters over 160 features).
  - Expected Δ vs A = −0.003 ± 0.009; f unknown.
  - A similar ranker swap changed reciprocal rank in 2.8% of offline query groups (5.9% in natural-product classes).
  - An earlier ranker retrain with only +0.0015 offline gain scored −0.017 on public.
- M = a structurally different clean build without any third-party weights: 0.392.

COMPLIANCE
- A contains two third-party weight files with conditional admissibility. Their training code is public, but the code that generated some intermediates was edited after fitting, and the host has not ruled. R removes both.
- Host: knowingly using inadmissible artifacts 'may impact eligibility'. Whether a violation voids one submission or the whole team is unknown.
- Our protocol vetoes a compliance edit only if its public Δ ≤ −0.020. Per-molecule probing of the hidden test is excluded. A McNemar-style paired check on public top-1 changes is an allowed option for R only.

LEADERBOARD
- Public medal lines: 23 Oct bronze 0.462 / silver 0.464 / gold 0.471; 24 Oct bronze 0.464 / silver 0.465 / gold 0.473 (3,966 teams).
- Public frontier 0.467–0.468; top ≈0.50. Private lines unknown.

TASKS
1. Second-slot value. Model private score = public score + split noise (+ a true-effect term for R). Simulate E[max(priv_A, priv_B)] − E[priv_A] for B ∈ {R, M} as a function of f, true Δ and the per-molecule correlation ρ between builds. Reproduce or refute our estimates: +0.0014…+0.0026 when B ≈ A in quality, ≈+0.0001 for B = M.
2. DQ risk. Add p = probability that A's conditional components are ruled inadmissible, under two regimes: (i) only submissions containing them are voided; (ii) the whole team is voided.
   - Grid: p ∈ {0, 0.05, 0.1, 0.2, 0.4}; true Δ_R ∈ {−0.012, −0.008, −0.004, 0, +0.004}.
   - For pairs {A,R}, {A,M}, {R,M}: give expected private score and P(private ≥ T) for T ∈ {0.45, 0.46, 0.47}.
3. Shake-up. With other teams' public scores modelled as best-of-m (m ∈ {10, 50, 200}) with per-submission noise ≈0.007:
   - give the distribution of the private bronze line relative to the public one;
   - give our P(private ≥ bronze line) as a function of our true MRR (0.44–0.47);
   - show sensitivity to the number of teams near the line.
4. Hedge. As a function of ρ and the expected-score gap, when does a structurally different hedge raise P(medal) over taking the two highest-expected builds?
5. Bands. We will submit R exactly once and see public Δ_R. Give a pre-registered rule mapping Δ_R bands to the pair to select, corrected for A having been chosen among equal-scoring builds. Say whether the McNemar check or any other submission (no per-molecule probing) would improve the decision.

DELIVERABLE
(a) A one-page decision table: rows p × regime, columns Δ_R bands, cells = recommended pair and expected private gain vs {A,M}.
(b) A P(bronze) vs true-MRR table under the shake-up model.
(c) Full numpy code with parameters at the top (≤200 lines).
(d) The 5 assumptions that change the answer most, with a sensitivity number for each.
Be numeric and explicit about every assumption.
```

---

## 5. science-TIMS-CHIM: почему скрытый класс 2 вдвое труднее (H1 против H2) (P2)

**Зачем.** На скрытом классе 2 A4P около 0.2–0.5, на локальных сплитах 0.65–0.84 (docs/audit-2026-10-05/digest.md:656, 679). Какая гипотеза верна, не выяснено (:692):
- H1: малоизвестные натуральные продукты в больших изомерных окнах;
- H2: химерные или загрязнённые спектры из экстрактов.

Шум видимого теста: пол 9–50 counts, у 13.6% спектров base peak < 3e4 (:787). Любая предобработка всех запросов — это GLOBAL-правка, а они шли 6 из 6 в минус (EXPERIMENTS.md:1244-1246).

**Приложить:** только промпт, все числа в нём агрегатные.

**Не прикладывать:** спектры test/train, строки np-examples, per-molecule выходы, наш код предобработки, токены.

**Что хотим получить:**
- таблицу свидетельств с цитатами;
- заранее зафиксированную диагностику H1/H2 с порогами;
- псевдокод гейтированной предобработки;
- критерии фальсификации H2.

**Как проверим и превратим в сабмит:**
1. Локальная диагностика на CPU: np-examples против библиотечных спектров тех же структур из train, плюс статистики качества видимого теста.
2. Если подтверждается H2, делаем гейтированный флаг на пути спектра запроса.
3. Проверяем, что он не вредит на enveda_bb и даёт прирост на np-examples.
4. Один сабмит c19 + `--q-clean` как вето.
5. Если подтверждается H1, линию закрываем.

**Риски:**
- np-examples — несовершенный прокси: все 250 есть в публичных библиотеках, схема CE другая (CLAUDE.md:35-43);
- subformula-фильтр связывает предобработку с гипотезой о формуле;
- гейт обязателен;
- пробинг скрытого теста недопустим.

```text
You are helping a team in the public Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra": identify molecules from Bruker timsTOF MS/MS spectra and submit up to 25 ranked SMILES. Metric: MRR@25 on 2D connectivity.

QUESTION
Why might natural-product MS/MS spectra in the hidden test be about twice as hard as library spectra of the same kind of molecules? What gated preprocessing could recover the loss?

CONTEXT
- Hidden test: ~400 molecules, ~1500 spectra, 1–16 per molecule, 157–1159 Da, 'natural molecules and their analogs', probably from extracts.
  - The format is reportedly closer to a public example set: up to 17 spectra and 9 adducts per molecule, including [M-H2O+H]+, and CE strings like '20;50'.
  - Files contain only MS2 peaks, precursor m/z, adduct and CE: no MS1, no ion mobility, no CCS.
  - [M+H]+ precursors in the vendor's library show a +2.0–2.2 ppm offset, which we correct.
- Spectra are dense: median ~230 peaks (p90 ~712, max ~3259) vs 9–57 in public libraries.
- Visible (synthetic-library) timsTOF test spectra: absolute noise floor 9–50 counts (median 25). 13.6% have a base peak < 3×10^4 counts, and about half of their peaks lie within 3× the floor.
- For molecules whose structure is in a database but has no reference spectrum, our models reach MRR ≈0.65–0.84 on local held-out library splits, but the LB-consistent estimate on the hidden test is ≈0.2–0.5.
- Hypotheses:
  - H1: obscure NPs in very large same-formula isomer windows;
  - H2: chimeric or contaminated spectra (co-isolated precursors in PASEF windows, in-source fragments, background ions).
- Scorers: a spectrum→fingerprint network trained mostly on public Orbitrap/QTOF spectra plus timsTOF spectra of a synthetic screening library; GLACIER/ICEBERG forward simulators; cosine; bond-cut fragment explanation.
- Data we can use locally:
  - ~250 public timsTOF NP example spectra with known structures (all also present in public libraries, with a different CE scheme);
  - ~1.15M timsTOF spectra of a synthetic library;
  - public GNPS/MassBank/MoNA (no NIST).
- Lesson: preprocessing applied to every query is a 'global' edit, and 6 of 6 global edits to our pipeline lost on the LB. Any algorithm must therefore be gated: act only on spectra flagged as low-quality or chimeric.

RESEARCH
1. Quantitative literature on chimeric-MS2 prevalence in DDA of complex extracts, specifically timsTOF DDA-PASEF: isolation widths, and dependence on precursor intensity and sample complexity. Cite numbers.
2. Detecting or cleaning chimeric/noisy MS2 without MS1, and the effect on identification. Cover:
   - subformula-consistency filtering and the explained-intensity fraction;
   - neutral-loss consistency;
   - absolute and relative intensity floors;
   - cross-CE peak consistency;
   - isotope cues inside MS2;
   - 2022–2026 MS2 denoisers.
3. Documented timsTOF vs Orbitrap/QTOF MS2 differences that would hurt models trained on the latter: nominal CE, CE ramping with mobility, peak density, low-mass noise.
4. A pre-registered diagnostic discriminating H1 from H2 using only the data above. Example statistics:
   - explained-intensity fraction under the true formula's subformulas;
   - fraction of intensity above the precursor m/z;
   - peak count vs CE;
   - cross-CE consistency.
   Compare the timsTOF NP examples with library spectra of the same compounds.
5. One preprocessing algorithm (exact steps and defaults), with a per-spectrum quality score and a gate that switches it on only for flagged spectra.

DELIVERABLE
(a) Evidence table: claim | number | instrument | sample type | citation (DOI/URL).
(b) The diagnostic, with explicit thresholds and a decision rule.
(c) Pseudocode for the gated preprocessing, with defaults and expected effect.
(d) What result would falsify H2.
Cite everything; write 'not found' where the literature is silent.
```

---

## 6. science-FIORA-SPD: FIORA-OS с 1.61 cand/s до ≥9–17 pred/s при точном паритете (P2)

**Зачем.** FIORA-OS — единственный одобренный изомерный сигнал с, вероятно, независимыми ошибками, который покрывает и [M-H]-, где GL молчит (34 из 400 видимых молекул без [M+H]+; docs/isomer-signal-plan.md:57). Линию остановили только из-за скорости:
- 1.61 cand/s, то есть 4.8 pred/s, а нужно ≥9–17;
- GPU работает так же, как CPU, значит узкое место — подготовка строк на CPU (EXPERIMENTS.md:1577-1589).

Открыть F0 заново может только пользователь (:1588).

**Приложить:** только промпт. GPT сам читает публичный репо FIORA (MIT).

**Не прикладывать:** нашу вендорную копию FIORA, код и выходы кернела F0, списки ключей MSnLib/MS2DS, кандидаты и спектры pseudotest, любые данные, токены.

**Что хотим получить:**
- карту горячих точек с file:line;
- разделение на кэшируемое (только структура) и зависящее от условий;
- таблицу оптимизаций с набросками кода;
- скрипты профилирования, паритета и бенчмарка;
- список ловушек;
- проверенные цифры из SI и лицензии;
- go/no-go.

**Как проверим и превратим в сабмит.** Только если пользователь откроет F0:
1. Правим нашу закреплённую вендорную копию, атрибуцию MIT сохраняем.
2. Повторяем smoke на тех же 400 кандидатах (≈0.4 T4-ч). Проходной балл: ≥9 pred/s и паритет cos ≥ 0.9999.
3. F1 (≤1.5 T4-ч) и F2 с заранее зафиксированными гейтами, на стратах MSnLib-OUT, GO-neg при n ≥ 30.
4. При GO — ячейка после covered-only с бюджетом ≤1800 с и fallback, один сабмит как вето.

**Риски:**
- дрейф паритета обесценивает валидацию;
- не ясно, покрывает ли одобрение хоста OS v1.0.0 или только v0.1.0 из статьи (docs/isomer-signal-plan.md:328-336);
- MSnLib пересекается с train;
- на NP FIORA может быть слабее GL: CASMI22+ 0.24 против 0.38, но там ICEBERG был обучен на NIST.

```text
You are a performance engineer for PyTorch / PyTorch-Geometric + RDKit inference. You are helping a team in the public Kaggle code competition "Enveda CASMI 2026". We want the open-source FIORA MS/MS fragmentation predictor as an extra re-scorer for same-formula isomer candidates, inside an offline Kaggle notebook.

TARGET
- GitHub BAMeScience/fiora, MIT licence, tag v1.1.0 (commit e19ef82).
- Model 'OS v1.0.0' (fiora_OS_v1.0.0_state.pt, ~13.4M parameters), which the authors say was trained only on the public MSnLib library.
- Allowed: only the open-source (OS) models. NIST-trained FIORA variants and the online service are forbidden.

REQUIREMENTS
- ≈20,000–30,000 (candidate, adduct, CE) predictions in a stage budget of ≤1,800 s, i.e. ≥9–17 predictions/s.
- Hardware: Kaggle notebook with 2×T4 16 GB, ~4 vCPU, ~30 GB RAM. Verify the current Kaggle spec.
- Inputs: [M+H]+ and [M-H]-, CE 20/40/60 eV. Candidates are same-formula blocks of ~11–71 members, up to ~1,100 Da.
- Output must stay numerically equal to stock FIORA: cosine ≥ 0.9999 per prediction and identical peak m/z lists after rounding to 1e-4.

MEASURED WITH STOCK CODE ON A KAGGLE T4 (400 real candidates × 2 adducts × 3 CEs)
- 1.61 candidates/s = 4.8 predictions/s; 1.71 with batching; 1.44 on CPU only.
- GPU and CPU outputs identical (cosine ≥ 0.999999999997), so the time is per-row CPU preparation (parsing, fragment/edge enumeration, featurization, metadata encoding, peak assembly), not the GNN.

TASKS
1. Read the source at e19ef82. Trace one prediction: SMILES parsing, fragmentation and edge enumeration, atom/bond featurization, PyG Data construction, metadata encoding (CE, adduct, instrument), forward pass, spectrum assembly. Cite file:line, and give measured or estimated time shares.
2. Split the work into structure-only parts (cacheable across adducts, CEs and repeated calls) and condition-dependent parts.
3. Rank optimisations by expected speed-up per engineering hour. For each give: expected factor, parity risk, effort, and a function-level code sketch written by you that names the FIORA function it replaces. Consider:
   - per-structure caching of the fragment graph;
   - building each graph once and batching CE/adduct as a tensor dimension;
   - vectorised featurization;
   - removing repeated RDKit sanitisation, AddHs and canonicalisation;
   - a 4-worker 'spawn' pool for preparation feeding one GPU consumer;
   - PyG Batch forwards; torch.inference_mode;
   - fewer host↔device copies; less per-row Python object churn.
4. Give a profiling script (cProfile + torch.profiler) we can run on Kaggle on 400 candidates, and a parity test on ≥200 candidates.
5. If your sandbox can pip-install fiora, rdkit, torch and torch_geometric, run the profile on ~50 natural-product SMILES you fetch from PubChem yourself (300–900 Da: flavonoid glycosides, alkaloids, terpenoids; 3 CEs × 2 adducts). Otherwise say 'static analysis only'.
6. List pitfalls with file:line: unsupported adducts silently mapped to a default, CE units and normalisation, the instrument-type field.
7. Double-check, from the FIORA paper and SI, these numbers as we read them: CASMI16+ 0.40 vs 0.55 ICEBERG; CASMI16− 0.48 vs 0.14 CFM-ID; CASMI22+ 0.24 vs 0.38 ICEBERG. Say which ICEBERG checkpoint (training data) was used. Also confirm on the repo pages the licence of the OS weights and their training data.
8. Give an honest go/no-go on reaching ≥9 predictions/s on 4 vCPU + 1 T4 without changing the model.

DELIVERABLE
(1) A hot-spot map with file:line.
(2) The structure-only vs condition-dependent split.
(3) An optimisation table: change | factor | parity risk | effort h | code sketch.
(4) The profiling script, parity test and micro-benchmark (Python; deps fiora, rdkit, torch, torch_geometric; no network).
(5) The pitfall list.
(6) Verified SI numbers and licence quotes with URLs.
(7) The go/no-go judgement.
```

---

## 7. analytics-AN-2: ревью финальных ячеек на баги ранжирования, ключей и недетерминизма (P2)

**Зачем.** Тихий баг на top-1 стоит 0.0079 за публичную молекулу, а весь слот rank 2 — 0.024 (docs/c-line-plan-2026-10-25.md:13, 38). Commit-прогоны проверяют только 12 молекул. Поводы для ревью:
- рядом живут несколько ключей идентичности (score_key и metric_identity);
- уже были тихие отказы: ICE выключился после смены образа (EXPERIMENTS.md:659-661, 1568-1576);
- ячейка covered-only считает z-score по смеси None и float (scripts/prepare_kaggle_e006.py:2107-2190).

**Приложить:**
- **Фаза A (сейчас):** только дословные ячейки из ПУБЛИЧНЫХ ноутбуков линии E006 (Apache-2.0), около 300–400 строк, с подписью источника и версии. Это metric_identity/safe_extend/assert_monotone, metric_fusion, скелет rerank_row, ячейка rank2 и публичный гейт PubChem/pc465. Копировать из публичных источников, а не из нашего c19: там наши правки.
- **Фаза B:** только после публикации репо 30.11 или по явному решению пользователя. Наши `GL_COVERED_CELL` (scripts/prepare_kaggle_e006.py:2107-2190), `ours_metric_fusion3` + OURS-GAP (:419-450) и правки PC-CAND-GATE.

**Не прикладывать:**
- наш неопубликованный код без явного OK пользователя;
- код Engine 1, веса и манифесты ahmed, ICE/GL-обёртки (clean room, docs/own-glacier-runner.md:1-2, 59-75);
- внутренности casmi-glr/icr;
- спектры, SMILES, дампы кандидатов, submission.csv, логи с molecule_id;
- код zoli800;
- токены, slug'и, username.

**Что хотим получить:** таблицу находок (ID, место, категория, серьёзность, игрушечный репродьюсер, diff, pytest) и список «выглядит неправильно, но верно» — отдельно по фазам.

**Как проверим и превратим в сабмит:**
1. Каждую находку переводим в pytest в `tests/test_prepare_e006.py` и проверяем, что она воспроизводится на нашем коде.
2. Если находка меняет top-1, проверяем её на 12-молекульном commit-прогоне и на компонентных дампах pseudotest (`--pseudo` заблокирован с --n1a/--own-ice/--e1-det).
3. Собираем cXX = c19 + флаг фикса, A/A через `compare_aa.py`, один сабмит класса (a): проходит при Δ ≥ −0.004, вето при Δ ≤ −0.012.
4. Фиксы, затрагивающие только хвост, отдельного сабмита не получают и идут только в одобренный пользователем финальный бандл.
5. Фаза B должна завершиться до 07.12.

**Риски:** вставка нашего кода в AI-сервис правилами в репо не урегулирована (см. бриф №12). Будут ложные срабатывания. Каждый патч переписываем сами. Ожидаемая польза около 0: 2,113 тестов проходят, c19 побайтно детерминирован (EXPERIMENTS.md:1629, 1782).

```text
You are a senior Python reviewer. Review the code excerpts pasted at the end. They come from a public Kaggle inference notebook lineage (Apache-2.0). Do not redesign the pipeline. Find defects and prove each one with a runnable reproducer.

WHAT THE CODE DOES
Kaggle "Enveda CASMI 2026": rank up to 25 candidate structures per unknown molecule.
- The metric scores 1/rank of the first guess whose canonical key matches the answer. The key is the InChIKey first block after RDKit RemoveStereochemistry and TautomerEnumerator().Canonicalize, pre-gated on heavy-atom composition (element counts without H, ignoring charge, over all fragments).
- Repeated guesses of the same key gain nothing. Invalid SMILES still occupy a rank.

Per molecule (~400 per hidden run; smoke runs use 12):
1. Inputs: `first` = engine-1 ranked SMILES (top 40); `eng` = engine-2 ranked SMILES (top 40); optionally a third list.
2. Weighted reciprocal-rank fusion: weight/(3 + r), one vote per 'metric identity' = (14-char key, heavy-atom composition), window 40.
3. `rerank_row` may reorder candidates inside same-formula groups using simulator scores: a dict candidate (or alternate key) → float or None.
4. A 'rank-2' cell inserts engine-2's top-1 at rank 2 when it differs from rank 1. It sits in a try/except that falls back to the previous output.
5. A PubChem gate inserts PubChem-only candidates at fixed slots (2/4/6/8/10, or 4/8/…/20) when the library match is weak (< 0.9), and can promote one to rank 1.
6. `safe_extend` keeps the first occurrence of each metric identity and fills to 25.

CHECKLIST (report on every item)
1. Ranking invariants. Can any step drop a candidate, emit two strings with the same metric identity, unintentionally demote the previous rank-1, or emit more than 25? Is `assert_monotone` applied where needed?
2. Key consistency. Find lookups that use a different key than dedup does (raw SMILES vs score_key vs metric identity), so that a score or vote is silently lost for an alternate spelling of the same molecule.
3. Determinism. Look for set/dict iteration order over strings (PYTHONHASHSEED), unstable sorts with ties, float ties after z-scoring, and multiprocessing result order.
4. Numerics. z-scores with < 2 values, zero variance, NaN/inf/None, mixed int/float/bool (bool is an int), −0.0.
5. Window boundaries: 40 vs 25, and formula groups straddling the window edge.
6. Broad try/except blocks that silently change the result.
7. Formula grouping: charges, salts, multi-fragment SMILES, explicit H, isotopes. Could isomers be split, or different formulas merged?
8. Paths that differ between 12 and 400 molecules: empty lists, negative-mode-only molecules, missing simulator output, stage timeouts.

DELIVERABLE
1. A findings table: ID | excerpt + line | category | severity (top-1-changing / tail-only / cosmetic) | minimal toy reproducer | why it matters | minimal patch as unified diff | pytest test.
   Toy inputs could be 'CCO' vs 'OCC', 'c1ccccc1' vs 'C1=CC=CC=C1', 'CC(=O)N' vs 'CC(O)=N', 'CC(=O)[O-].[Na+]', or a scores dict with None/NaN/True.
2. A list of things that look wrong but are fine, with reasons.
No finding without a reproducer. If RDKit is unavailable in your sandbox, mock the key function and say so.

[PASTE EXCERPTS BELOW, each labelled with its public source notebook and version]
```

---

## 8. science-C3-GEN: генератор для класса 3 — FRIGID ≤40 с/вызов и допустимые альтернативы (P2)

**Зачем.** Класс 3 — это 25–50% скрытого теста при RR≈0, самая большая сырая потеря. FRIGID — единственная ветка, способная в принципе дать ≥+0.01: центр +0.006, p10 +0.002, p90 +0.012, P(≥0.01) ≈0.17. Но K1 провален: 138 с/вызов (p90 260 с) при гейте 60 с. План прямо говорит, что A2-1 не окупает ~16 T4-ч, если K1 > 40 с (docs/class3-plan.md:17-31). Когда истина сгенерирована, RR ≈0.61 (:46-53).

**Приложить:** только промпт. Опционально публичные ссылки на статьи FRIGID, DiffMS, DualLGD.

**Не прикладывать:** наши class-3 кернелы, код gen3 и выходы симуляций, собранный бандл ассетов FRIGID, exclude-list, любые SMILES/спектры/сплиты/предсказания, код сокомандников, токены.

**Что хотим получить:**
- карту горячих точек;
- таблицу оптимизаций;
- скрипт профилирования и A/B;
- go/no-go для ≤40 с и ≤60 с;
- таблицу альтернатив с проверенными лицензиями и статусом NIST;
- одну рекомендацию с арифметикой MRR.

**Как проверим и превратим в сабмит.** Только по новому решению пользователя открыть A2 (docs/class3-plan.md:31):
1. Правим обёртку вокруг официального релиза и повторяем A2-0 (≤1.3 T4-ч). Цель K1 ≤40 с, плюс замер K2.
2. A2-1 (10–17 T4-ч) — отдельное решение пользователя.
3. При GO: c19 + гейтированная ячейка вставки для класса 3 (детектор AUC 0.94; EXPERIMENTS.md:998-1001), один сабмит как вето.
4. Код публичен к 30.11.

**Риски:**
- меньше шагов или сэмплов режет recall;
- 2 попадания из 2 в отладке — анекдот;
- только официальный релиз (docs/public-notebooks-2026-10-23.md:255);
- симуляция завышает примерно в 4.4 раза;
- слот rank 2 уже занят rank2-ячейкой.

```text
You are an ML-systems engineer experienced with discrete diffusion language models and de-novo molecule generation from mass spectra. You are helping a team in the public Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra" (closes 2026-12-14).

COMPETITION
- Bruker timsTOF MS/MS spectra of natural products and analogs: 157–1159 Da, mostly [M+H]+ / [M-H]-, CE 20/40/60 eV.
- Up to 25 ranked SMILES per molecule. Metric: MRR@25 on InChIKey[:14] after RDKit tautomer canonicalization.
- Offline Kaggle notebook: ≤9 h shared with other stages, 2×T4 16 GB, ~4 vCPU.
- Rules:
  - NIST data, or anything trained on it, means disqualification.
  - Proprietary data is forbidden; open non-commercial licences are allowed.
  - Weights need public training code and permitted data.
  - Approved generators: FRIGID (official release only — no mirrors), DiffMS (Zenodo 15122968), DualLGD (Zenodo 20281201).

FACTS
- A substantial share of hidden molecules (estimates 25–50%) is in no public database. Our retrieval scores ≈0 on them.
- Our analog-edit generation (1–2 edits to database 'parents') contains the truth in only 7.0–7.5% of simulated novel cases. Simulated generation gains overstate the LB ~4.4×.
- When the truth is generated, our ranker gives it reciprocal rank ≈0.61. The bottleneck is generating the right structure.
- A detector flags 'novel' queries with AUC 0.94 (TPR 0.80 at FPR 0.10).
- FRIGID (official release, CC BY-NC weights): a masked discrete diffusion LM over SAFE strings, conditioned on a 4096-bit Morgan radius-2 fingerprint (verify whether it also conditions on the formula). We supply the fingerprint from our own spectrum→fingerprint network.
  - CPU debug: 2 queries × 16 samples found the truth in both (anecdotal).
  - On a T4: 138 s per call (p90 260 s) for 128 samples of mean length ~64 tokens. fp16: 139 s with identical top-1, so arithmetic is not the bottleneck. We suspect the per-step Python loop, host↔device syncs, and CPU-side SAFE→SMILES decoding/repair.
- Targets: ≤40 s per call including decoding, dedup and scoring (a hard ceiling of 60 s); ~180 calls on the hidden test.
- Our prior if FRIGID were fast enough: +0.006 MRR (p10 +0.002, p90 +0.012).

TASKS
(A) SPEED-UP. Find the official FRIGID paper and code; cite repo and commit. Map, with file:line:
- number of denoising steps and the noise schedule; sampler type;
- whether it uses MDLM caching (skip the network call when no token changes), first-hitting sampling, τ-leaping or ReMDM-style samplers;
- batch shapes; .item()/.cpu() syncs; how the conditioning is computed;
- the SAFE decoding and RDKit repair/validation loop.
Propose speed-ups ranked by expected factor and quality risk:
- fewer steps (cite published quality-vs-steps curves for masked diffusion LMs);
- efficient exact samplers; one forward per step for all samples;
- removing syncs; caching the conditioning; torch.compile or CUDA graphs on a T4;
- a 4-process decoding pool overlapping GPU sampling;
- early InChIKey dedup; length bucketing;
- 64 instead of 128 samples (estimate the recall loss from any top-k-vs-samples curve).
Provide a profiling script and an A/B protocol on ≥50 queries with fixed seeds: s/call, oracle recall@k of the true structure, mean max-Tanimoto, stock vs optimised.
(B) ALTERNATIVES 2023–2026. Cover DiffMS, DualLGD, MADGEN, MSNovelist, Spec2Mol, MS2Mol, FlowMS, retrieval-augmented or 'edit-from-nearest-analog' generators, and test-time tuning. Table columns:
- benchmark (MassSpecGym de novo, NPLIB1, CANOPUS): top-1/top-10 exact match and Tanimoto, with table refs;
- formula-conditioned?;
- inference time per spectrum and the GPU used;
- training data and NIST status (quote + URL);
- code and weights licences verified on the page;
- training code public?;
- retraining cost.
(C) RECOMMENDATION. Pick one generator and configuration, and show the arithmetic for the expected MRR change. Assume:
- novel share s ∈ {0.25, 0.40, 0.50}; detector TPR 0.80 / FPR 0.10;
- the best generated candidate is inserted at rank r ∈ {2, 3, 5} for flagged queries;
- an existing answer at rank k ≥ r that gets pushed down loses 1/k − 1/(k+1); state how often you assume that happens;
- P(truth among samples) and P(truth ranked first among samples) come from (A)/(B).
Mark every extrapolation. Write 'not reported' rather than guessing.

DELIVERABLE
(1) A hot-spot map with file:line.
(2) An optimisation table: change | factor | quality risk | effort.
(3) The profiling and A/B script.
(4) An honest go/no-go for ≤40 s and ≤60 s without retraining.
(5) The alternatives table with cited numbers and verified licences and NIST status.
(6) The recommendation with arithmetic for s = 0.25/0.40/0.50.
```

---

## 9. analytics-AN-4: граничные случаи ключа метрики под RDKit 2026.03.3 (P3)

**Зачем.** Потери на представлении измерены:
- min0: REPR 5 молекул, потеря 0.033, из них 4 микроцистина. Наш кандидат из train-пула был в имидной форме, ответ MassBank — в амидной (EXPERIMENTS.md:914-920);
- pseudotest: 1 молекула, 0.0071 (docs/error-decomp/pseudo-2026-10-15.md:248);
- ключ метрики расходится с inchikey14 у ~1.6% структур, ~37% из них совпадают с ключом другой структуры (CLAUDE.md:46-47).

На скрытом тесте риск, вероятно, обратный: ответы в нормализации train против наших амидных кандидатов (EXPERIMENTS.md:917-920).

**Приложить:** только пересказ метрики хоста (5 строк) и агрегаты из промпта.

**Не прикладывать:** SMILES и ID ответов pseudotest, normalized_smiles из train, structures.parquet, пулы, кандидатов, submission.csv, нашу копию кода метрики.

**Что хотим получить:**
- механизм с file:line в исходниках RDKit;
- таблицу таксономии;
- pytest и функцию `alt_forms()`;
- формулу решения с break-even p;
- правило детектора.

**Как проверим и превратим в сабмит:**
1. pytest локально в `.venv` с rdkit 2026.3.3.
2. p оцениваем локально, данные не покидают машину: доля форм-чувствительных структур в normalized_smiles train и в наших пулах COCONUT/PubChem.
3. Если EV > 0, делаем `--repr-hedge` после rank2 (plug-in 5).
4. Если правка трогает только хвост, она идёт только в бандл, одобренный пользователем (docs/c-line-plan-2026-10-25.md:38). Отдельный сабмит-вето — только если меняется top-1.
5. `src/casmi/_official_metric.py` не трогаем.

**Риски:**
- в песочнице GPT не будет RDKit 2026.3.3;
- p неопределённо;
- хеджи съедают хвостовые ранги;
- пробинг формата ответов исключён (docs/c-line-plan-2026-10-25.md:144).

```text
You are an RDKit and cheminformatics expert.

CONTEXT (public)
Kaggle competition "Enveda CASMI 2026": submit up to 25 ranked SMILES per unknown molecule. The host-published metric maps each SMILES (guess and answer alike) to a key:

    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)   # default parameters
    key = Chem.MolToInchiKey(canonical)[:14]

- RDKit is pinned to 2026.3.3; the host warns other versions canonicalize tautomers differently.
- A guess is compared only if its heavy-atom composition (element counts excluding H, ignoring charge, over all fragments) equals the answer's.
- An answer may list several acceptable SMILES. Score = 1/rank of the first matching guess. Invalid and duplicate guesses still occupy ranks.

OBSERVATIONS (aggregate)
(a) For ~1.6% of library structures the metric key differs from the stored standard-InChIKey first block. ~37% of those collide with another structure's key.
(b) Large cyclic peptides (microcystin-type): a candidate written in imidic-acid form (–C(O)=N–) got a different key than the amide-form answer, although the standard InChI is identical. This happened for 4 of ~140 molecules in one external set. For small molecules the two forms collapse to one key. One flavylium-cation vs quinoidal-base case occurred too.
(c) The organisers' structure normalisation, which hidden answers probably share, keeps some imidic-acid forms. Our candidates from other databases are usually amide-form. This is unverified.
(d) Tautomer canonicalization costs 0.05–0.4 s per polyphenol-sized molecule.
(e) Rank profile: ~39% of molecules have the answer at rank 1, ~3% at rank 2, and ranks 3–25 together add ~0.02–0.03 MRR.

TASKS
1. Mechanism. Read the RDKit source at release 2026.03.x and cite file:line: Code/GraphMol/MolStandardize/Tautomer.cpp/.h, the transform catalog, the canonical scoring function, the defaults (MaxTautomers, MaxTransforms, remove-stereo flags).
   - Explain exactly when Canonicalize returns a result that depends on the input tautomer (enumeration truncation, scoring ties).
   - Estimate the size or number of amide bonds at which amide/imidic stops being unified.
   - Check the 2024–2026 release notes for behaviour changes.
2. Taxonomy. List pairs of representations of the same compound that get different keys under this pipeline. Cover:
   - tautomer-limit cases (peptides, polyketide keto/enol, lactam/lactim, amidines/guanidines, nucleobases);
   - resonance and charge-separated forms (N-oxides, nitro, ylides, betaines, zwitterions, flavylium/anhydrobase, enolates);
   - salts and multi-component SMILES; metal complexes;
   - isotopes, radicals, aromaticity edge cases;
   - phosphate/sulfate protonation.
   For each class give 1–2 example pairs of well-known public compounds, whether standard InChI unifies them, whether the canonicalizer is expected to, and the rough prevalence among natural products.
3. Tests. If your sandbox can install RDKit, verify with SMILES you fetch from PubChem yourself (microcystin-LR, cyclosporin A, rutin, a flavylium anthocyanin, a nucleoside; 2–3 input forms each). Report the version and per-molecule runtime, and note that results must be rechecked under 2026.3.3. Otherwise write code only. Provide:
   - a self-contained pytest file asserting the expectations;
   - a function `alt_forms(smiles) -> list[str]` returning plausible alternative representations with a different key (imidic↔amide, InChI round-trip, charge neutralisation/resonance, salt handling).
4. Policy. If we insert an alternative form of our rank-k candidate at rank k+1 (or swap it in at rank k):
   - gain = P(c is the answer) · p(answer stored in the alternative form) · 1/(k+1);
   - cost = every later guess moves down one rank.
   Derive the expected net gain as a function of P, p, k and the profile in (e). Give the break-even p, and say when swapping beats inserting.
5. A cheap detector for 'form-sensitive' candidates (amide/enol counts, heavy-atom thresholds), with expected recall and runtime.

DELIVERABLE
(1) The mechanism, with RDKit file:line.
(2) A taxonomy table: class | example pair SMILES | InChI same? | canonicalizer unifies? | NP prevalence | hedge-worthy?
(3) The pytest file and alt_forms().
(4) The decision formula, break-even p and recommended policy.
(5) The detector rule with its runtime.
```

---

## 10. science-TRANSD: транзиндуктивные сети аналогов внутри теста (P3, только после решения хоста)

**Зачем.** Генерацию кандидатов от соседей внутри теста и совместное назначение никогда не проверяли (docs/audit-2026-10-05/digest.md:689). Цель — неоднозначность класса 2 и отсутствие нужного «родителя» для класса 3: одна правка от правильного родителя покрывает 63–65% структур (docs/class3-plan.md:74-76). Плотность рёбер низкая: общая формула только у 7.2% структур в np-examples, сосед в пределах ±3 ppm у 14.5% (digest.md:791). Хост не ответил в тредах 751373 Q2 и 752297 (docs/public-notebooks-2026-10-25.md:470-482).

**Приложить:** только промпт.

**Не прикладывать:** тестовые спектры, любые per-molecule списки и скоры, код пайплайна, чужие посты сверх сказанного в промпте, токены.

**Что хотим получить:**
- таблицу методов с приростами и лицензиями;
- псевдокод;
- вывод break-even с числовой таблицей;
- офлайн-план с правилом остановки (< 0.008, digest.md:785);
- уточняющие вопросы хосту.

**Как применим:**
1. Уточнение пишем в существующие треды 752297/751373, новый тред не открываем.
2. Параллельно оцениваем p и f на симулированных сериях аналогов (CPU).
3. Только при разрешении хоста и пройденных гейтах: CPU-постпроцессор после rank2 (plug-in 5), гейт на низкую уверенность, один сабмит как вето.
4. Если решения хоста нет к ~20.11, линию закрываем.

**Риски:** использование без решения хоста может «impact eligibility» даже в невыбранном сабмите. Ложные рёбра распространяют ошибки. Симуляция завышает примерно в 4.4 раза.

```text
You are helping a team in the public Kaggle code competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra". Treat this as a design study: we will use it only if the competition host rules that inference may use similarity between test spectra of different molecules.

CONTEXT
- ~400 hidden molecules (natural products and analogs, 157–1159 Da), 1–16 Bruker timsTOF MS/MS spectra each. We submit up to 25 ranked SMILES per molecule. Metric: MRR@25 on InChIKey[:14] after RDKit tautomer canonicalization.
- This step must be CPU-only and take a few minutes. We already have a scored candidate list per molecule (25–60 candidates) from retrieval, fingerprint prediction and forward simulators.
- Estimated composition:
  - 13–20% have library spectra;
  - 40–60% are in a structure database without spectra (mostly lost to same-formula isomer confusion);
  - 25–50% are in no database. For these, one chemical edit to the right 'parent' reaches 63–65% of structures, but the parent is usually missing.
- The organisers describe the set as 'natural molecules and their analogs', so it may contain analog series.
- Measured hints:
  - only 7.2% of structures in a 250-molecule public timsTOF NP example set share a formula with another;
  - 14.5% of molecules in a visible synthetic-library test set have a precursor neighbour within ±3 ppm.

TASKS
1. Literature review (2016–2026) of network-based annotation propagation, with reported gains (top-1 improvement), the conditions behind them (network density, similarity thresholds, anchor accuracy) and failure modes. Cover:
   - NAP; MolNetEnhancer;
   - ZODIAC (method only — SIRIUS software is forbidden for us, but paper algorithms may be reimplemented);
   - NetID; MetDNA/MetDNA3; SNAP-MS; ConCISE;
   - FBMN with library propagation;
   - CRF/MRF or Bayesian joint annotation.
   For each give the code licence verified on its page.
2. Typical numbers for NP extract datasets: the fraction of features in a connected component at modified-cosine ≥ 0.7; edge precision (P[linked spectra differ by one modification]); a ranked list of frequent biotransformation mass differences with formulas.
3. Design:
   (a) edges from MS/MS similarity (modified cosine, neutral-loss spectra or learned embeddings) plus a precursor Δm matching a known modification;
   (b) a joint objective — unary = our current scores; pairwise = consistency between the candidate pair's structural difference and the observed Δm (MCS or edit match); an exclusivity term (one 2D structure cannot answer two molecules);
   (c) generation from in-test neighbours: from a confident anchor (library match or large score margin), apply the modification implied by Δm at plausible sites, and insert the results only into low-confidence lists.
   Give the inference algorithm (ICM, loopy BP, or exhaustive search per component) and its complexity.
4. Math. Let p = edge precision, a = anchor top-1 accuracy, f = fraction of molecules in components with an anchor, q = P(implied edit at the right site gives the truth). Derive the expected MRR change from re-ranking and from generation, and the break-even region. Plug in literature values, and also the low edge densities above.
5. An offline validation plan using simulated analog series built from public structures, with a kill rule (e.g. stop if the simulated gain is < 0.008 MRR).
6. 2–3 sharp yes/no follow-up questions for the host that remove any ambiguity about admissibility.

DELIVERABLE
- A methods table: method | year | mechanism | dataset | reported gain | conditions | code licence (URL).
- Pseudocode for edges, the joint objective and neighbour-seeded generation.
- The break-even derivation with a small numeric table.
- The validation plan with its kill rule.
- The host questions.
Cite sources; mark assumptions.
```

---

## 11. analytics-AN-7: диагностические ионы и нейтральные потери из литературы как изомерный сигнал (P3)

**Зачем.** ISO — 80% ranking-потерь (docs/error-decomp/valid-A4R-2026-10-15.md:79-86), а генерические признаки фрагментов исчерпаны:
- BC-core L1 дал ΔCALIB +0.0000 (EXPERIMENTS.md:924-931);
- MetFrag-like v2: 0.7102 против 0.7096 (EXPERIMENTS.md:549-550).

Знания о связях и позициях заместителей (C- против O-гликозидов, RDA-ионы флавоноидов, позиционные маркеры кофеилхинных кислот) в `src/casmi/blockgate.py:55-66` отсутствуют. Это дёшево и требует только CPU.

**Приложить:** только промпт.

**Не прикладывать:** спектры, кандидаты, пулы, ключи ответов, наши значения признаков и OOF, сплиты, чужой код, токены.

**Что хотим получить:**
- CSV правил с DOI, цитатой и флагом verified;
- псевдокод скоринга;
- оценку покрытия;
- watch-list ложных срабатываний и план абляции.

**Как проверим и превратим в сабмит:**
1. Сами выборочно проверяем DOI. Правила коммитим как цитируемый исходник: SMARTS + формулы, массы считает наш код.
2. Правдоподобия по правилам подгоняем нашим кодом на разрешённых публичных данных в логируемом кернеле или публичным скриптом. Таблица из GPT без генерирующего кода была бы недопустимым intermediate (docs/compliance-2026-10-23.md:3-5).
3. Оцениваем в-блочный iso-MRR на enveda_bb и NP-OUT, планка около +0.05 внутри гейта.
4. При GO — CPU-ячейка после covered-only и один сабмит как вето. Публикация к 30.11.

**Риски:** выдуманные DOI или формулы ионов. Низкое покрытие малоизвестных NP. P(go) ≤0.05 (наша оценка).

```text
You are an expert in natural-product tandem mass spectrometry (ESI-MS/MS, CID on QTOF and timsTOF).

CONTEXT (public)
Kaggle code competition "Enveda CASMI 2026": rank candidate structures for unknown molecules from 1–16 timsTOF MS/MS spectra per molecule.
- Mostly natural products, 157–1,159 Da.
- [M+H]+ dominant; also [M−H]−, [M+Na]+, [M+NH4]+, formate and water-loss adducts.
- CE 20/40/60 eV and stepped CE.
Most errors are same-elemental-formula isomers ranked above the truth.

FEATURES WE ALREADY HAVE (a learned combiner over them gave zero gain)
- library cosine, entropy and neutral-loss similarity;
- analog-neighbour Tanimoto;
- a spectrum→Morgan-fingerprint network;
- combinatorial bond-cut fragmentation (single and double cuts, ±2 H, 10 ppm) with explained-intensity fractions, and differences in uniquely explained intensity between block members;
- NP-likeness;
- ICEBERG/GLACIER simulated spectra.
Generic 'explained intensity' is exhausted. We need linkage- and position-specific diagnostic ions and neutral losses. Examples:
- C- vs O-glycosides (0,2X/0,3X cross-ring losses of 120/90 Da vs aglycone release with −162);
- glycosylation position in flavonoids;
- flavone vs isoflavone vs flavanone vs chalcone vs aurone RDA ions;
- acylation position; mono-/di-caffeoylquinic acid positional isomers;
- aporphine vs protoberberine markers; ortho effects;
- sulfate vs phosphate; saponin sugar sequencing.

TASKS
1. Compile 40–100 rules from peer-reviewed literature, preferring rules that separate same-formula isomers. Each rule needs:
   - a SMARTS for the substructure context; polarity and adduct;
   - the diagnostic product-ion formula or neutral-loss formula (formulas, not masses);
   - typical CE range and relative-intensity class;
   - the isomer pairs it discriminates; counter-indications;
   - a DOI, plus a short quoted sentence from that paper's abstract or page that supports the rule. Only include rules whose DOI you opened. Mark any rule you could not verify as UNVERIFIED rather than dropping the flag.
   Cover flavonoids and glycosides, phenylpropanoids and chlorogenic acids, alkaloids, terpenoids and saponins, coumarins, xanthones, anthocyanins, lipids, and cyclic peptides.
2. Scoring. Score candidate c on spectra Q as Σ_rules match(c, rule) × log-likelihood ratio of observing (or not observing) the diagnostic ion.
   - Explain how to estimate per-rule likelihoods ourselves from a labelled public spectral library.
   - Explain how to combine multiple spectra and CEs.
   - Explain how to avoid double counting with generic explained-intensity features.
3. Coverage. Estimate from the literature what fraction of NP same-formula blocks would trigger at least one discriminating rule.
4. Give a false-positive watch-list, and an ablation design against a generic bond-cut score inside the block.

DELIVERABLE
(1) CSV text with columns: rule_id, np_class, smarts, polarity, adduct, ion_or_loss_formula, ce_range, intensity_class, discriminates, counter_indications, doi, quote, verified(y/n).
(2) Scoring pseudocode.
(3) The coverage estimate with justification.
(4) The false-positive list and the ablation plan.
```

---

## 12. Правила Kaggle и использование AI-сервисов (P1) (добавлено на синтезе)

**Зачем.** Текста Rules в репо нет. В to-do от 05.10 записано, что Rules надо прочитать вручную, потому что наши инструменты страницы Kaggle не открывают (docs/audit-2026-10-05.md:150). Правило о вставке нашего кода или данных в AI-сервис **не найдено**. Единственный ориентир — 740671 «нельзя делиться приватно вне команды» (docs/discussions-2026-10-15.md:27). От этого зависят фаза B брифа №7 и вообще всё, что мы прикладываем. Открыт и вопрос, аннулирует ли нарушение один сабмит или всю команду (docs/c-line-plan-2026-10-25.md:117-125); он нужен для брифа №4.

**Приложить:** только промпт. Номера публичных тредов и slug соревнования публичны.

**Не прикладывать:** наш username, slug'и кернелов и датасетов, наш код, данные, токены.

**Что хотим получить:**
- таблицу «вопрос | дословная цитата | URL | дата | вердикт (разрешено / запрещено / не урегулировано)»;
- список неурегулированных вопросов в формате да/нет для хоста.

**Как применим:**
1. Каждую цитату сверяем на странице сами.
2. Записываем в docs/compliance-*.md.
3. По результату решаем, открывать ли фазу B брифа №7 до 30.11, и обновляем раздел «Что можно и что нельзя давать GPT».
4. Вопросы хосту — только в существующие треды.

**Риски:** GPT может не отрендерить страницы Kaggle (JS, логин). Тогда пользователь читает вручную по чек-листу из ответа. Пересказ без цитаты не считается доказательством.

```text
You are helping a Kaggle team check the official rules of a competition before deciding how it may use AI assistants. Browse the public pages yourself and quote them verbatim (short quotes, with URL and date). Do not paraphrase a rule without a quote.

PAGES TO OPEN
- The Kaggle competition "Enveda CASMI 2026 — Molecule ID from Mass Spectra" (slug: enveda-CASMI26-molecule-id-mass-spectra): Rules tab, Overview, Evaluation, Data tab (data licence), Code requirements.
- Kaggle's general Competition Rules / Terms of Use and any Kaggle policy on AI assistants or LLM use in competitions.
- Public discussion threads of this competition with host or Kaggle-staff answers. Known thread ids: 740671, 742265, 748882, 750330, 750612, 751373, 752297. Also search the forum for: external data, pretrained models, private sharing, AI / LLM / ChatGPT, winner license, reproducibility, eligibility, disqualification.

QUESTIONS (answer each with quote + URL, or 'not addressed')
1. Private sharing: what exactly counts as privately sharing code or data outside a team? Does any rule or staff answer address pasting a team's own unpublished code, or excerpts of it, into a third-party AI service?
2. Competition data: under which licence is the data released? May it (or derived per-molecule outputs) be uploaded to a third-party service?
3. AI-generated code: any requirement to disclose it, or any restriction on it?
4. Winner License: which licence must winning code carry? How does it interact with third-party components under MIT, Apache-2.0, CC BY 4.0 and CC BY-NC (e.g. non-commercial model weights)?
5. External data and models: the exact 'External Data' clause (e.g. 'reasonably accessible to all', minimal cost); deadline by which external data/models/code must be public; requirement that weights come with training code.
6. Final scoring: is the private score the better of two selected submissions?
7. Consequences: does using an inadmissible artifact void only the affected submission or the whole team? Do non-selected submissions count?
8. Transductive use: does any rule or answer address using similarity between test samples of different ids at inference?

DELIVERABLE
(1) A table: question | verbatim quote (≤2 sentences) | URL | date/author (host, Kaggle staff, or rules page) | verdict: allowed / forbidden / not addressed.
(2) For every 'not addressed' item, one sharp yes/no question we could post in an existing thread.
(3) A list of pages you could not open (login/JS) so we can read them manually.
Never infer a rule that is not quoted.
```

---

## 13. Устойчивость c21/R1 к сдвигу train/serve до подгонки ранкера (P2) (добавлено на синтезе)

**Зачем.** c21 = c19 + `--v4b-own` — единственная сборка в календаре (к 22.11), ожидаемо −0.003 ±0.009 (EXPERIMENTS.md:1645). Прецедент: ранкер v4 при OOF +0.0011 (SE 0.0002) потерял на LB −0.017. Причина не разобрана: RR менялся у 2.8% групп (5.9% в NP), а P(Δ ≤ −0.017) при равном качестве оценена в 0.2%…~12% (EXPERIMENTS.md:1203-1214; OPEN 5). Известный перекос: банк симуляции обучен на FPNet A, а в рантайме работает full1. В c12-R это не меняется (docs/c12r-runbook.md:212, строка 18). R1 обучается на sim1x: 15,701 запрос, из них 11,086 с истиной (docs/c12r-runbook.md:36-42).

**Приложить:** только агрегаты из промпта. Код ahmed публичный (MIT), но описания рецепта хватает.

**Не прикладывать:** k0-копии и манифесты, строки ранкера, OOF, фичи, наш код c12-R, slug'и кернелов, токены.

**Что хотим получить:**
- чек-лист диагностик дрейфа: PSI/KS по признакам, adversarial AUC sim-строк против строк, построенных как в рантайме;
- заранее зафиксированные офлайн-критерии для R1 против v4b: согласие top-1, ранговая корреляция, ожидаемое f;
- набор вариантов «не меняя рецепт» и «как отдельная c-line правка» с оценкой эффекта на дисперсию LB;
- код на numpy/scipy.

**Как применим:**
1. Диагностики гоняем локально или на CPU-кернеле до k8/c21.
2. Офлайн-критерии фиксируем в EXPERIMENTS и передаём в полосы брифа №4.
3. Рецепт R1 не трогаем: это compliance-ретрейн. Любой вариант вроде «признаки обучения на full1» — отдельная правка cXX vs c19 с одним сабмитом.
4. Пробинг теста исключён (docs/c-line-plan-2026-10-25.md:144).

**Риски:** монотонные ограничения раньше дали около 0 (docs/ROADMAP.md:97, 138). Больше данных того же рецепта не рычаг: 54k→90k запросов дали +0.001 (EXPERIMENTS.md:1213). Есть риск задержать k8.

```text
You are an expert in learning-to-rank under distribution shift (LightGBM LambdaRank, sim-to-real). Use your Python sandbox (numpy/scipy) and show code. This is a review and diagnostics design; no data will be shared.

CONTEXT (aggregate, public competition "Enveda CASMI 2026": rank up to 25 candidate structures per unknown molecule from MS/MS spectra; MRR@25; public LB ≈127 molecules, one molecule at rank 1 = 0.0079; LB used only as a veto)
- Component: a LightGBM LambdaRank ranker = mean of 4 boosters over 160 features. Features come from several 'families' (structure derivation, fragmentation, analog-structure similarity, outputs of spectrum→fingerprint models).
- We are retraining it for compliance with the original author's public MIT training code and recipe, on simulated queries built from permitted library data: 15,701 queries, 11,086 with the true structure among candidates. Any deviation from the recipe would be a separate, separately-tested change.
- Train/serve skew: training features use fingerprint model 'A'; at inference the pipeline uses a different fingerprint model 'full1'. The original author's ranker was trained the same way.
- History:
  - ranker v3 (54k simulated queries): CV +0.011, LB +0.006;
  - ranker v4 (90k queries, same recipe, new seed): CV +0.0015, LB −0.017. Offline v4 − v3 = +0.0011 (SE 0.0002); reciprocal rank changed in 2.8% of groups (5.9% in natural-product classes), almost all via the truth entering or leaving rank 1. Probability of a −0.017 drop at equal quality was estimated at 0.2%–~12% depending on unmeasured factors. The ranker's raw score is only used through within-molecule z-scores and ranks downstream.
  - monotone constraints in an earlier ranker gave ≈0.
- Expected public Δ of the retrained build vs current: −0.003 ± 0.009.

TASKS
1. Diagnose: list concrete offline checks for train/serve skew we can run on our own data: per-feature PSI/KS between training rows and rows built the runtime way (full1), adversarial-validation AUC with feature importances, per-family ablation of the skewed features, calibration of the score gap between rank 1 and 2. Give thresholds that would mean 'material skew'.
2. Pre-registered comparison of the retrained ranker R1 vs the original on held-out simulated and real-library queries: top-1 agreement, Kendall tau on the top-25, expected fraction f of molecules whose top-1 changes, and a decision rule (with numbers) for 'R1 is equivalent' given LB SD ≈ 0.043·sqrt(f).
3. Is the v4 −0.017 more consistent with noise or with a mechanism? Give a likelihood comparison under stated assumptions, and which cheap offline measurement would discriminate.
4. Robustness options, split into (a) inside the recipe (seeds, booster averaging, early-stopping choices allowed by the recipe) and (b) separate changes (training features computed with full1, query-group reweighting toward test-like queries, stronger regularisation, rank-only feature transforms). For each: expected effect on mean and variance of LB Δ, cost, and a falsifiable offline gate.
5. Literature: LTR under covariate shift / sim-to-real; cite 3–6 sources with what they measured.

DELIVERABLE
(1) Diagnostic checklist with thresholds and numpy/scipy code (functions taking arrays; no data).
(2) The R1-vs-original decision rule with numbers.
(3) The v4 analysis (5 lines + code).
(4) Options table: option | in-recipe? | E[ΔLB] | effect on variance | cost | gate.
(5) Citations. State every assumption.
```

---

## Что делать с ответами

1. **Каждое утверждение проверяем локально до любых действий.** Цифры сверяем с таблицей или рисунком первоисточника. «UNVERIFIED» считаем как «не существует». Ответ GPT не подменяет карточку EXPERIMENTS с заранее записанными гейтами.
2. **Лицензию и данные обучения смотрим на оригинальной странице сами.** Это лицензия кода и весов и состав данных: нет ли NIST (DQ, docs/discussions-2026-10-15.md:25), METLIN, SIRIUS. Веса берём только с публичным кодом обучения и разрешёнными данными (docs/discussions-2026-10-15.md:20). Атрибуция: полный текст MIT, для CC BY пометка «modified», источник в cell 0 и в EXPERIMENTS.md (docs/c12r-runbook.md:561-566; docs/compliance-2026-10-15.md:325-334).
3. **Скачанный и сгенерированный код локально не импортируем.** Каждое скачивание кладём в отдельную пустую папку, наши скрипты держим в другой, читаем через `python -I` с путями в аргументах. Pickle открываем только в изолированном Kaggle-кернеле. Код от GPT переписываем сами по clean room, для обёрток делаем n-gram аудит (docs/own-iceberg-runner.md:482).
4. **Артефакты из песочницы GPT не используем.** Это веса, константы, таблицы, списки. Всё перегенерируем нашим закоммиченным кодом в логируемом кернеле (docs/compliance-2026-10-23.md:3-5). Публикация к 30.11, заморозка 07.12 (docs/c-line-plan-2026-10-25.md:104, 116).
5. **Одно изменение на сабмит против c19.** Своё имя флага, `E006_LINE` + `test_cXX_diff_vs_c19`, карточка до сборки, A/A через `compare_aa.py` (docs/c-line-plan-2026-10-25.md:22, 40-41). Правки, затрагивающие только хвост, отдельного сабмита не получают (:38).
6. **LB только как вето:**
   - Δ ≥ −0.004 — проходит;
   - −0.012 < Δ < −0.004 — оставляем только для фиксов багов и комплаенса или гейтированных правок с механизмом;
   - Δ ≤ −0.012 — вето;
   - для compliance-правок вето только при Δ ≤ −0.020 (docs/c-line-plan-2026-10-25.md:22-41).

   Константы под public LB не подбираем (docs/discussions-2026-10-15.md:117). Пробинг скрытого теста исключён (docs/c-line-plan-2026-10-25.md:144).
