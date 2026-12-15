# marvin_casmi (1-е место CASMI 2026): разбор De novo SMILES Writer

Репозиторий: `/mnt/raid/ashot/casmi/third_party_ro/marvin_casmi` (тег `v13-winning-submission`), только чтение,
ничего не запускалось. Все ссылки вида `путь:строка` — на файлы этого репо.
Пути модулей: старые `casmi.X` → новые по таблице `src/casmi/_moved.py` (напр. `casmi.aligned` →
`src/casmi/models/aligned`, `casmi.denovo` → `src/casmi/models/denovo`, `casmi.writer` → `src/casmi/models/writer`,
`casmi.absent` → `src/casmi/models/absent`, `casmi.v8_unify` → `src/casmi/pipeline/v8_unify`).

---

## 0. Карта победного пути (что из writer-кода реально исполняется)

Kernel `casmi-arm-v13-v8contract` (`kaggle/v13_v8contract/kernel-metadata.json`, 1×/2× T4, GPU, internet off),
датасеты: `casmi-assets`, `casmi-isomers-morgan2`, `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix`, `casmi-torch-site`,
**`casmi-writer-c2-slotfill-safe-nr`** (writer release), `casmi-package-v7`, `casmi-v13-v8contract`.

Поток:

1. `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py:1628-1661` — **Stage A**: запускается `writer/w1.py`
   (`--release WRITER --source src-writer --test data/test --work TREE/writer/work -- --mode ranker --out
   TREE/writer/stage_a_submission.csv`). Это замороженный релиз W1 (`casmi.submit`) с врезанным между ранжированием и
   выдачей шагом writer'а.
2. `kaggle/writer/w1.py:383-402` — хук `submit.top_answers` → `staged()` (`w1.py:199`) → запускает
   `casmi.aligned.serve` отдельным процессом на GPU-шард (`serve_all`, `w1.py:135`).
3. `src/casmi/models/aligned/serve.py:433` `served_answers(...)` — ядро writer-стадии: шортлист, likelihood-фьюжн,
   **де-ново декод 512 draws**, вставка написанных структур, slot-fill. Пишет `work/slot_fill.parquet`,
   `work/written.parquet`, `work/ranked.parquet`, `report.json`.
4. `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py:1663` → **Stage B**: `scripts/v8_release/run_v8_stage.py`
   (CLI собирается в `_build_v8_stage_cmd`, `casmi_arm_v13_v8contract.py:325-379`), который читает
   `writer/work/slot_fill.parquet` + `ranked.parquet`, считает физику (Forward v4.5/v5/v6, E2E-v2, TreeCross-v3),
   и вызывает `scripts/v8_release/serve_v8_on_v7fix.py --arm arm2` → `casmi.v8_unify.decision.score_bundle` →
   `issue_top25_from_scores`.

Аргументы writer-релиза (в `casmi-writer.json`, сам датасет в репо отсутствует; значения зафиксированы в
примере сборки `kaggle/build_assets.py:64-67` и в тесте `tests/kaggle/test_kaggle_assets.py:806,815`):

```
policy=slot_fill  weight=2  top=500  draws=512  insert=50  bias=-0.5
aprime=aprime/best.pt   slot-fill=slot_fill.json   f0=f0/f0.pt
```

`casmi.absent.slotfill.check_stage` (`src/casmi/models/absent/slotfill.py:103-112`) жёстко требует, чтобы
`(weight, top, draws, insert, bias)` релиза совпадали с теми, под которые фитились веса slot-fill — т.е. эти пять
чисел «вшиты» в релиз.

**Не в победном пути** (отдельные более ранние/поздние линии, код присутствует): `kaggle/writer/c3_*.py` +
`casmi.aligned.c3_issuance/c3_placement/c3_v7_placement/c3_wide_placement/c3_s2_router` (v7-линия «C3-issuance»),
`casmi.v33.live_writer / writer_arbiter / writer_union` и `casmi.v35` (линия после v13, см. results/2026-W50),
`casmi.writer.specgen/specgen_v4` (генератор синтетических спектров — использовался при **обучении**, в v13-инференсе
флаг `--specgen-v4-ckpt` не передаётся), `casmi.writer.dpo`, `casmi.writer.isorefine`,
`casmi.denovo.fast_decode.GuidedDecodeWorkspace` + `casmi.writer.constrained.FormulaConstrainedGrammar`
(guidance/строгая грамматика — линия c3/v33, в Stage A не вызывается).

---

## 1. Архитектура writer-модели

Класс: `Writer` — `src/casmi/models/aligned/writer.py:235`. Конфиг: `WriterConfig` — `writer.py:134-165`.

### 1.1 Конфигурация (дефолты; релизная — внутри чекпойнта, его в репо нет)

* `d=512, heads=8, ffn_mult=4`; `enc_layers=6` (энкодер спектра), `dec_layers=8` (декодер SMILES);
* `vocab=52, pad=0`, `max_len=162` токенов SMILES;
* `spectra=9` сканов на запрос; `peaks=118` слотов пиков (`LOSSLESS_PEAKS=182` при `lossless`, `writer.py:25`,
  подставляется в `wtrain.py:483`); `alts=ALTS=4` аннотаций иона на пик (`.../aligned/annotate.py:9`), `d_alt=128`;
* `mass_bands=32` (sin/cos-банки масс), `adducts=32`, `energies` = 1 либо `MAX_CE_VALUES=6`
  (`src/casmi/core/spectra.py:25`);
* флаги вариантов: `lossless`, `context`, `context_v2`, `formula_head`, `board`, `parent_context`.

Релизный вариант линии `analog_v5_24k` (по журналам W48/W49): `lossless=True`, `context=4` слота аналогов,
`context_v2=True`, `formula_head=True`, pack с 128 пиками на скан (`wpack2_p128_guarded`).
Число параметров в репо нигде не записано; по дефолтам конфига грубая оценка энкодер+декодер ≈ 6·12d² + 8·15d² ≈ 50M
плюс эмбеддинги/пик-энкодер/контекст — т.е. десятки миллионов (точное значение **не подтверждено**).

### 1.2 Энкодер спектра — токенизация (writer.py:425-525 `encode`)

Память энкодера = `1 + spectra + peaks` токенов (`WriterConfig.memory`, `writer.py:162`):

* **1 токен формулы** (`_formula_token`, `writer.py:381`): `Linear(2·N_ELEMENTS + 2·mass_bands → d)` поверх
  `count_features(formula)` (= `sign·log1p|c|` и `c/32`, `src/casmi/models/denovo/model.py:32`) и
  `MassFeatures(mono-масса формулы)` — sin/cos по 32 лог-равномерным периодам 0.02…2000 Да (`writer.py:167-176`,
  при `lossless` самый короткий период 1e-3).
* **9 токенов сканов** (`spec`, `writer.py:434-437`): `Linear([CE-признаки, MassFeatures(precursor_mz)] → d)`
  + `Embedding(adduct)` + обучаемый `slot`-эмбеддинг номера скана (+ `source`-эмбеддинг «измеренный/синтетический»,
  если `sources>1`). CE: при `energies==1` — `[log1p(ce)/5, known]`; при 6 — усреднённые по известным CE
  `log1p` + `MassFeatures(ce)` (периоды 8…1000) + доля известных (`_energies`, `writer.py:416-423`).
  Неизвестный аддукт кодируется как `s_adduct=-1` (маска), неизвестный CE — NaN → `known=0`.
* **до 118/182 токенов пиков** (`writer.py:439-476`): один токен на пик. Признаки пика:
  * `alt`: до `ALTS=4` химических аннотаций — для каждой `count_features(ion_formula)`,
    `count_features(formula − ion)` (нейтральная потеря), ppm-ошибка `/100`, one-hot «вид» (изотопный тип,
    `ISO_KINDS=6` при lossless, иначе 2) → `Linear(... → d_alt=128)` + обучаемый `alt_rank`, замаскировано по
    числу реальных совпадений `p_n`; аннотации считаются numba-функцией `annotate_top` /`annotate_top_iso`
    (`src/casmi/models/aligned/annotate.py:24+`) **относительно формулы-гипотезы** в пределах ppm-допуска;
  * `MassFeatures(p_mz)` и `MassFeatures(precursor_mz − p_mz)`;
  * интенсивность `w = sqrt(I/I_base)` (`pack.top_peaks`, `src/casmi/models/aligned/pack.py:43-55`) и `log(w)/4`;
  * при `lossless` дополнительно: нормированное распределение пика по сканам (`p_sw`), доля сканов, где пик
    присутствует, std интенсивности внутри группы одного аддукта, и `breakdown`-поправка (`spec_w − spec_p`);
  * `+ Embedding(p_n)` (число подошедших аннотаций, `fits`, `MAX_MATCHES+1`).
* **контекст-слоты (`context=4`)**: `encode_context` (`writer.py:527-599`) — до 4 «аналогов» (измеренные соседи:
  их SMILES-токены, формула, Δформула/Δмасса к запросу, пулы пиков «сохранённые/сдвинутые/необъяснённые»),
  отдельный мини-энкодер шириной `d_ctx=d/2`, с сигмоидным гейтом и zero-init выходом; читается декодером через
  `ContextAttention` на нечётных слоях (`ctx_layer_idx = range(1, dec_layers, 2)`, `writer.py:305`).
* `lossless` энкодер — `RotaryEncoderBlock` (`writer.py:74`) с RoPE **по m/z** (периоды 5e-3…2000 Да,
  `ROTARY_PERIODS`, `writer.py:26`; фазовая таблица `_phase_table`), применяется только к токенам пиков/сканов.
* Маска памяти: формула всегда видна, скан виден если `s_adduct>=0`, пик — если слот `!= ABSENT(255)`.

Вывод: **спектр кодируется как набор аннотированных пиков в контексте гипотезы о формуле**; аннотации (подформулы
ионов, потери, ppm) — явная химическая «предобработка», а не только m/z.

### 1.3 Декодер SMILES

* Токенизация: регексп `TOKEN` в `src/casmi/models/denovo/tokens.py:12` (`[...]`, `Br`, `Cl`, `%nn`, буква, цифра,
  символ связи/кольца). Словарь `Vocab` = `(<pad>, <bos>, <eos>) + sorted(tokens)`
  (`tokens.py:65-90`), строится по корпусу с порогом частоты (`min_token_count=200`,
  `src/casmi/models/denovo/corpus.py:224`); дефолт `vocab=52`.
* SMILES канонизируются **без стереохимии** (`stereo_free` + `MolToSmiles`, `tokens.py:37-47`).
* Декодер: 8 × `DecoderBlock` (`src/casmi/models/denovo/model.py:95`): causal self-attn (RMS-norm q/k) →
  cross-attn к памяти энкодера → FFN `ReLU²`; zero-init выходных проекций.
* Вход позиции: `token_emb + position_emb(max_len=162) + Linear(count_features(remaining))`, где
  **`remaining` = счётчики тяжёлых атомов формулы минус уже выписанные** (`writer.py:601-615, 673`) — модель на
  каждом шаге знает «остаток формулы».
* Выход: `Linear(d → vocab)` с **tied weights** к `token`-эмбеддингу (`writer.py:296-297`).
* Голова формулы (`FormulaHead`, `writer.py:211-232`, 2 блока, `d_f=256`): авторегрессивно по элементам
  предсказывает счётчики (cap 192) из «слепой» памяти (`encode_blind_for_formula`, `writer.py:676`) — используется
  для `--formula-rescue` (подбор формулы, когда её нет в кандидатах). В Stage A v13 **не вызывается**
  (`serve.py` её не трогает); в Stage B есть опциональные `--fh-writer-ckpt/--fh-index-dir`, но
  `_build_v8_stage_cmd` их не передаёт; при этом `fh_*`-фичи в бандле обнулены (`hyp_fh_weight: 0.0`,
  `w_fh_m: 0.0` — `configs/v13_v8contract_cleanlib_bundle.json`).

### 1.4 Условие на формулу и constrained decoding

* Формула — **жёсткое условие**: токен формулы в памяти + `remaining` на каждом шаге.
* Маска допустимых токенов при сэмплинге (`DecodeWorkspace._probabilities`,
  `src/casmi/models/denovo/fast_decode.py:58-67`):
  ```
  allowed = (atoms[token] <= remaining).all(-1)      # нельзя превысить бюджет тяжёлых атомов
  allowed[pad] = allowed[bos] = False
  allowed[eos] = (remaining == 0).all(-1)            # закончить можно только исчерпав формулу
  logits = logits.masked_fill(~allowed, -inf); logp = log_softmax(logits)
  ```
  Т.е. **число тяжёлых атомов каждого элемента гарантировано точно**; водороды/валентности/кольца — нет
  (поэтому часть draws оказывается невалидной или с другой формулой, см. §3).
* Более строгая грамматика (`FormulaConstrainedGrammar`, `src/casmi/models/writer/constrained.py`: инкрементальный
  ref-count колец, диапазон [H_min,H_max], бюджет H по терминальным атомам, нейтральность заряда, lookahead по длине)
  существует, но подключена только к `GuidedDecodeWorkspace` (`fast_decode.py:235+`, параметр `strict_smiles`) —
  **в победном Stage A не используется**. Её выигрыш измерен: доля валидных draws с правильной формулой
  61.7 % → 75.0 % на z_np и 62.6 % → 75.1 % на np500, +26…32 % уникальных структур, при этом на 4.8 % **быстрее**
  немаскированного декода (`results/2026-W48.md:616`).
* Условия на массу как отдельного ограничения нет — масса входит только через формулу и признаки пиков.

---

## 2. Обучение writer'а

Точка входа: `python -m casmi.aligned.wtrain` (`src/casmi/models/aligned/wtrain.py`), обёртки
`scripts/aligned/trunk.sh` (с нуля) и `scripts/aligned/branch.sh` (ветка+decay от чекпойнта `stepN.pt`).

### 2.1 Данные

* **Pack измеренных спектров** `casmi.aligned.pack` (`src/casmi/models/aligned/pack.py:183` `build`):
  из общего `SpectrumStore` берутся только high-res сканы с ≥`MIN_PEAKS=3` пиками и |ppm| ≤ 20
  (`pack.py:114-141`), роли `train/s1/eval` разводятся жёстко: все спектры eval-запросов и их «зеркала»
  (`train_excluded_spectra.npy`, `val_spectra.npy`, `train_excluded_mols.npy`) исключаются из train
  (`pack.py:118-124`, assert «a {name} query spectrum is a training spectrum»).
  На скан сохраняются топ-`PEAKS=64` (или 128 при lossless, `pack.py:32-33`) пиков по интенсивности,
  вес `sqrt(I/I_base)`, и предвычисленные аннотации (`p_alt/p_err/p_kind/p_n`).
* **Корпус для prior** `casmi.denovo.corpus` (`src/casmi/models/denovo/corpus.py:202+`):
  все NP-структуры (COCONUT ∪ LOTUS по флагам) + **8 000 000** случайно взятых PubChem-строк
  (`--pubchem 8_000_000`, `corpus.py:224`), без eval-истин, без «recent» time-split, с отбрасыванием
  эквивалентов по metric-key/формуле (`exclude_equivalents`) и неподдерживаемых элементов/длины > 160 токенов.
* **Prior-строки внутри pack** (`pack.build_prior`, `pack.py:313-345`): токены корпуса + канонические написания
  каталожных истин классов C1/C2 (`CATALOGUED=("C1","C2")`, `pack.py:31`, функция `catalogued`), с проверкой
  утечки по metric-key (`held_out_rows`).
* **Синтетические спектры** (`recipe.synth`, напр. `data/aligned/synth2`, `synth_v5_clean`): спектры,
  предсказанные форвард-моделью (`casmi.writer.specgen`, `SpecGenWriter`) для структур **без измеренных спектров**;
  в батче они идут отдельным «источником» (`sources=2`, `source`-эмбеддинг zero-init).
* **Контекст-аналоги**: `recipe.analog_store` (`casmi.aligned.analog_store`), для каждого запроса — ближайшие
  измеренные соседи; при синтезе — `synth_analog`.

### 2.2 Батч и лосс

`Bucket(length, queries, alone, synth)` (`src/casmi/models/aligned/wdata.py:33-73`):
`BUCKETS = (Bucket(56,256,384), Bucket(88,160,240), Bucket(162,88,128))`,
`SYNTH_BUCKETS = (56:192/192/192, 88:120/120/120, 162:64/64/64)`,
`HEAVY_SYNTH_BUCKETS = (56:192/192/192, 88:72/120/168, 162:16/64/112)`.
Три потока строк в одном батче: `queries` (измеренный спектр), `synth` (синтетический спектр), `alone`
(**только формула, без спектра** — это и есть обучение `p(mol | formula)`, безусловного «приора»).

Лосс (`TrainStep._body`, `wtrain.py:155-180`): teacher-forcing cross-entropy по токенам,
`teacher_sums` (`writer.py:816`) даёт (сумма NLL, число токенов) на строку; `group_losses` (`wtrain.py:137`)
агрегирует по трём группам и лосс = **сумма трёх per-token средних**:
```
loss = mean_nll(queries) + mean_nll(synth) + mean_nll(formula_only)
```
(при `synth>0` и `queries != synth` — с пропорциональными весами `2·q/(q+s)` и `2·s/(q+s)`, `wtrain.py:166-170`),
плюс `formula_loss_weight=0.25 · CE(FormulaHead)` если включена голова формулы (`wtrain.py:172`).
Автокаст bf16, FP32-логиты, градиенты пишутся вручную (`write_grads`), шаг под CUDA-graph (`GraphedStep`).

То есть **одна и та же сеть** учит `p(SMILES | spectra, formula)` и `p(SMILES | formula)` — второе через строки
`alone` с памятью из одного токена формулы (`encode_formula`, `writer.py:411`).

### 2.3 Аугментации

* **Случайные написания SMILES**: `SPELLINGS=16` (`pack.py:34`) — на молекулу хранится канон + до 16 различных
  написаний со случайным порядком атомов (`random_smiles`, `tokens.py:50`; `_spell`, `pack.py:57-82`).
  При выборке: с вероятностью 0.5 берётся канон, иначе случайное написание
  (`spelling_draws`, `wdata.py:767-770`).
* **Аугментация пиков** (`draw_aug`, `wdata.py:581`, `aug_rate=0.5`): случайные capы/пороги интенсивности на слот,
  дроп изотопов.
* `ce_drop_p` (напр. 0.15) — дропаут энергии столкновения; `single_scan_p` — обучение на одном скане;
  `np_share` — доля NP-строк (trunk.sh: **0.85**); `min_bucket2_p` — минимальная доля длинного бакета.

### 2.4 Расписание (trunk.sh:4-12 и `Recipe`, wtrain.py:50-99)

```
steps 60000, schedule wsd, decay 3000, warmup 500, lr 3e-4 → 0,
optimizer "normuon" (muon_lr 0.005, muon_wd 0.05), weight_decay 0.01,
ema_steps 1000, eval_every 3000, keep_every 3000, workers 4,
synth=data/aligned/synth2, np_share 0.85, seed 0, cull_patience 1000
```
`branch.sh` делает дообучение: `steps = step(ckpt) + decay(3000)`, `ema_steps=300`, min_lr_frac 0.
Длительность по журналам: вариант `analog_v4_24k` — 24k шагов WSD (`results/2026-W48.md:265`);
A′-чекпойнт в примере релиза — `runs/aligned/ab/novel-z-a1` шаг 15000 (`place.py:33` ссылается на
`eval_lists/v1/q_aprime_step15000`).

### 2.5 Контроль утечек

`casmi.aligned.holdout` (`NOVEL_Z = data/aligned/holdouts/novel_z.parquet`, `holdout.py:20`): структуры удерживаются
по metric-key, скелету, «спектральным близнецам» (cos ≥ 0.99, Δprecursor ≤ 0.01 Да) и синтетической близости
(Tanimoto 0.6); пулы `z_np / z_other / z_series / z_mate` (`holdout.py:23-28`) — на них меряется де-ново reach.

---

## 3. Сэмплинг (де-ново генерация)

Вызов: `serve.written()` — `src/casmi/models/aligned/serve.py:143-184`.

```
decoder = Decoder(served.model, served.vocab)             # width=512 по умолчанию (reach.py:86)
samples = decoder.read(counts, hypothesis_rows(...), draws=512, todo)
```

* **Кто декодируется (`todo`)**: запросы, у которых формула парсится и есть ≥1 скан с известным аддуктом
  (`serve.py:154-157`).
* **Формула**: ровно одна на запрос — формула top-1 кандидата текущего ранжирования
  (`top_formulas`, `serve.py:122`; в `served_answers` — `formulas = top_formulas(ranked)`, `serve.py:447`).
  Если формула неверна, де-ново ничем не поможет (жёсткое ограничение).
* **Условие**: `hypothesis_rows` (`wdata.py:1744`) — пики запроса (до 9 сканов, до 64/128 пиков на скан,
  `Acquired.of`, `pack.py:174`), **переаннотированные под эту формулу**.
* **Сэмплинг**: `DecodeWorkspace(..., method="sample", temperature=1.0, graph_chunk=CHUNK=23)`
  (`reach.py:112-118`, `fast_decode.py:17-50`).
  * `width = 512` параллельных цепочек, `rounds = ceil(draws/width) = 1` → **ровно 512 draws на запрос**;
  * **чистое ancestral sampling при T=1.0**, никакого top-k/top-p/beam; `multinomial` по
    `softmax(log_softmax(masked_logits)/T)` (`fast_decode.py:67,99`);
  * маска по остатку формулы (см. §1.4); `score` = сумма `logp` выбранных токенов = log p(последовательность);
  * весь декод — CUDA Graph по 23 шага, батч 512 на 1 запрос, память энкодера подменяется между запросами
    (`update_memory`, `fast_decode.py:154`); пачками по `ENCODE=64` запросов на один прогон энкодера (`reach.py:104`).
  * RNG: `self.ws.rng.manual_seed(0)` один раз на процесс (`reach.py:115`) — т.е. поток случайности **общий для
    всех запросов шарда**; докстринг `w1.py:201` утверждает «decode seeded by its qid», код этого не делает →
    расхождение документации и кода (шардирование по GPU теоретически меняет draws).
* **Постобработка одного запроса** (`structures()`, `reach.py:37-50`, в пуле процессов `_keyed`, `serve.py:127`):
  1. берутся только завершённые цепочки (`done`, т.е. дошедшие до `<eos>` с нулевым остатком);
  2. дедуп по **точной строке токенов** → `distinct_spellings`;
  3. RDKit-парсинг, проверка **полной формулы (включая H!)** против ожидаемой
     (`_canonical_formula`, `src/casmi/models/denovo/chemistry.py:23`) → отбрасываются невалидные/несходящиеся
     (`valid_spellings`);
  4. разные написания одной молекулы схлопываются по каноническому SMILES, их скоры **складываются в
     log-space**: `score(mol) = logsumexp_i log p(spelling_i)` (`reach.py:48`);
  5. сортировка по этому скору по убыванию → `place` 1..N, `distinct` = число различных структур;
  6. дедуп по **InChIKey14** (`Chem.MolToInchiKey(...)[:14]`, `serve.py:137-139`), первый (лучший) выигрывает.
* Таблица `written.parquet`: `qid, ik14, smiles, formula, sampled (=log-sum-exp скор), place, distinct`
  + флаги `row` (структура уже есть в полном ранжировании) и `listed` (есть в шортлисте top-500)
  (`serve.py:474-479`).
* Затем для **каждой написанной структуры** считаются likelihood'ы `writer`/`prior` тем же writer'ом
  (`likelihoods(..., spelled=True, prior=True)`, `serve.py:177`) — `spelled=True` значит, что берётся ровно
  та строка, которую выдал writer, без перенаписывания.

Отчёт (`serve.py:179-183`) фиксирует: `draws`, `decoded_queries`, `distinct_spellings`, `valid_spellings`,
`structures`, `structures_per_decoded_query`, `decode_gpu_s`, `decode_gpu_s_per_query`, `precision`.

Стоимость: комментарий `w1.py:65-66` — «512 draws ≈ 1.2 GPU-s на T4 v7», что приравнено к чтению 2000 строк
кандидатов (0.5 мс/строка) — отсюда `QUERY_ROWS=2000` в балансировке шардов (`w1.py:103-110`).

**Почему 512, а не больше**: прямой замер — `c2` на 1024 draws вместо 512 даёт по reach +0.0004 RR@25
[-0.0001,+0.0011], но член `ln(distinct)` в правиле вставки тогда отнимает −0.0024 → **итого ≈ −0.002**
(`results/2026-W48.md:23`).

---

## 4. PMI-ранжирование: log p(mol|spec) − log p(mol)

Обе величины даёт **одна и та же сеть**, различается только память энкодера:

`Scorer.forward` — `src/casmi/models/aligned/score.py:106-137`:
```
memory, mask            = model.encode(formula, **evidence)        # спектр + формула
with_spectra            = model.read(tokens, owner, formula, memory, mask, ctx...)   # NLL канонического написания
alone, alone_mask       = model.encode_formula(formula)            # память = 1 токен формулы, спектра НЕТ
formula_only            = teacher_sums(model.decode(inputs, remaining, alone[owner], alone_mask[owner]), ...)
return stack([with_spectra_nll, formula_only_nll, n_tokens])
```

`aggregate` — `score.py:439-447`:
```
writer        = logsumexp_over_spellings(-nll_cond)      # по всем написаниям кандидата
writer_canon  = -nll_cond(каноническое написание)
writer_prior  = -nll_formula_only(каноническое написание)
writer_pmi    = writer_canon - writer_prior
```
Документация величин: `score.py:858-864` — `own = log p(canonical spelling | spectra, formula)`,
`prior = log p(structure | formula)` (без спектра), `pmi = «что добавил спектр»`.

В Stage A (`serve.likelihoods`, `serve.py:82-119`) колонки именуются `writer ← writer_canon`,
`prior ← writer_prior`; PMI считается ниже по течению:

* в правиле вставки: `pmi = writer − prior` (`insert_columns`, `serve.py:242`);
* в slot-fill фичах: `pmi = q − prior`, плюс `pmi_gap = pmi − max_pmi(запрос)` и флаг `pmi_missing`
  (`src/casmi/models/absent/slotfill.py:40,57-66`).

Важные детали:
* **нормировки по длине нет** — используются суммарные log-вероятности (число токенов `n_tokens` считается, но в
  скор не входит); сравнение всегда внутри одного запроса и одной формулы, где длины близки;
* PMI доступен **только для строк, формула которых совпадает с обслуживаемой формулой запроса**: в
  `served_answers` prior считается отдельным проходом только для `served_formula`-подмножества
  (`serve.py:454-459`), остальным ставится `prior = null` → `pmi_missing = 1`;
* каталожные кандидаты скорятся по **каноническому написанию** (`write_candidates(..., random=0)`,
  `serve.py:97`, `score.py:256`), написанные writer'ом — по своей строке (`spelled=True`);
* нечитаемые (неспеллируемые) кандидаты получают `writer = NaN → null` и в фьюжн не вмешиваются
  (`serve.py:101-104`);
* чтение организовано как `ListReader`/`ScoreStep` — статические батчи трёх длин
  `BUCKETS = (56×512, 88×320, 162×176)` (`score.py:79`), CUDA-graph, fp16 на T4.

### 4.1 Фьюжн с каталожным скором (политика `fused`, она же первая половина `slot_fill`)

`fuse` (`serve.py:192-209`) → `casmi.fusion.fused` (`src/casmi/pipeline/fusion.py:46-50`):
внутри группы `GROUP = (qid, formula)`:
```
combined = z(score) + weight · z(writer),  weight = 2 (аргумент релиза)
```
затем `reordered` **переставляет исходные скоры** по новому порядку (ранк-сохраняющая перестановка), так что
абсолютные значения шкалы ранжирования не ломаются. Также строится `b = z(score) + z(writer)` на уровне
шортлиста — это «высота» каталожной строки для вставки (`serve.py:464-466`).

### 4.2 Правило вставки написанных структур (`answers_insert`, serve.py:249-272)

Фичи и **зашитые коэффициенты** (`serve.py:231-235`):
```
INTERCEPT = 3.7737586981521156,  BIAS(default) = -0.5,  WITHIN = 100
INSERT = { wc_gap: +0.13478697270282972,   # writer − лучший writer каталожной строки (null → -30)
           pmi:    -0.01987577647756663,   # writer − prior
           wl:     +0.5922097994390323,    # log p(сэмпла), clip(-15, 0)
           ln_rank:-0.09615821821573287,   # ln(place) среди написанных
           margin: -0.07138574764891861,   # sampled − max(sampled) по запросу
           ln_n:   -0.2615642470798772,    # ln(distinct)
           top_row:-0.48780848281353933,   # есть ли написанная структура, совпавшая с top-1 шортлиста
           bmax:   +0.7310908970016654,    # max b по группе
           no_wc:  -0.20862852148318814 }  # writer отсутствует
s = Σ w_i·f_i + INTERCEPT + bias
```
Кандидаты: написанные структуры, которых **нет в шортлисте** (`~listed`) и `place <= WITHIN=100`, первые
`insert = 50` по `place` (`serve.py:252-253`).
Место вставки: `k = #{строки группы с b ≥ s}` → структура встаёт непосредственно **выше k-й каталожной строки**
(позиция `at = ats[k] − 0.5`, либо в хвост, `serve.py:260-264`). Итоговый порядок = сортировка по `at`,
новый «скор» = `−позиция` (`serve.py:272`).

Это ровно тот механизм, который в журнале назван «inserting written structures with one bias»:
e180 C3 **+0.374**, pub C3 +0.041 поверх fused W1+writer, цена на C1/C2 < 0.003, headline 0.5681 → 0.5765
(`results/2026-W47.md:14`, пометка «in-sample bias»).

### 4.3 Slot-fill (политика релиза) — `serve.served_slot_fill`, serve.py:393-417

1. `insert_candidates` даёт вставляемые структуры; `slot_fill_rows` (`serve.py:293-308`) строит «сырую» таблицу
   одной строкой на выданную позицию: для каталожных — `written=False, member=(in_pubchem|in_coconut|in_lotus),
   generated=(флаг guided-генерации), s=score, q=writer, prior`, для написанных — `written=True, member=False,
   q=writer, prior, sampled, w_rank=place`; плюс `release = итоговый скор после вставки`.
2. `distinct_rows` (`serve.py:335-354`) — дедуп внутри запроса сначала по «скелету»
   (`casmi.structure.skeleton`), и только для конфликтующих — по дорогому metric-key (таутомер-канонический
   InChIKey14, `src/casmi/core/chem.py:205-215`); лишние строки выбрасываются из выдачи.
3. **A′ (независимый writer)**: `Served.load(fill.aprime)` — второй чекпойнт writer'а, обученный на другом
   hold-out («novel-z-a1»), считает `a = log p(...)` для всех строк (отдельно для каталожных и написанных,
   `serve.py:399-405`).
4. **F0**: независимая форвард-модель (`casmi.one.fserve.f0_scores`, `src/casmi/models/one/fserve.py:122`) —
   лог-правдоподобие спектра для каждого кандидата; подключается, если веса slot-fill читают `f0*`
   (`serve.py:410-414`, проверка в `slot_filled`, `serve.py:361`).
5. `casmi.absent.slotfill.serve` (`src/casmi/models/absent/slotfill.py:131-146`):
   * фичи (`features`, `slotfill.py:33-67`): `hyp = ~member | written`, `is_write`, `generated`,
     `q_gap`, `pmi_gap`, `f0_gap`, `a_gap`, `f0_rank`, `a_rank`, `sampled_gap`, `log_w_rank`, `s_gap`,
     `log_rank_w1`, `*_missing`;
   * скор гипотез `m = design(features, names) @ coef` (линейная модель, веса из `slot_fill.json`;
     варианты и группы фич — `src/casmi/models/absent/place.py:38-60`, релиз — вариант `indep`:
     `kind+writer+pmi+w1+indep`, т.е. использует и writer, и PMI, и F0, и A′);
   * **`refill`** (`slotfill.py:110-128`): множество позиций, занятых гипотезами, **фиксировано** — меняется только
     то, какая гипотеза какую позицию займёт (сортировка гипотез по `m` против отсортированных release-позиций).
     То есть slot-fill **никогда не переходит между каналами** (каталог ↔ гипотезы) — это прямо подтверждено
     в журнале: «slot fill never crosses channels» (`results/2026-W48.md:615`).
6. Результат пишется в `work/slot_fill.parquet` (`serve.py:415`) — это вход Stage B.

Измеренный вклад slot-fill: **+0.0098 [+0.0055, +0.0142]** на S2o-nbL (`results/2026-W47.md:245,259`).

---

## 5. Классы c1/c2/c3 и как писанные кандидаты попадают в топ-25

### 5.1 Определения классов (это классы **оценочного сплита**, не кластеры данных)

`src/casmi/core/data/splits.py:23`: `CLASS_MIX = {"C1": 0.16, "C2": 0.45, "C3": 0.39}`; назначение классов —
случайное разбиение молекул пула (`assign`, `splits.py:36-41`), после чего:
* **C1** — спектр того же соединения есть в библиотеке (для C1-запросов из train удаляются сами спектры и их
  «зеркала», `splits.py:146-151`), т.е. «библиотечный матч» возможен;
* **C2** — соединение есть в базе кандидатов (PubChem/COCONUT/LOTUS), но его спектров в обучении нет
  (`train_excluded_mols`, `splits.py:144-145`);
* **C3** — соединение **вырезается из набора кандидатов**: `src/casmi/core/eval/candidates.py:214-220`
  — `cands.filter(~(qid in c3 & is_true))`, т.е. «внекаталожная» молекула, её можно получить **только генерацией**
  (writer/guided-edits).
Пулы: `np` (Enveda NP examples), `e180` (Enveda-180), `pub` (публичные библиотеки).
Веса «доски» для оценки: `BOARD_CLASS_WEIGHTS = {C1: 0.18, C2: 0.57, C3: 0.25}` и 8 ячеек pool×cls
(`src/casmi/pipeline/v8_unify/board_gate.py:14-30`); в фите Arm2 используется
`eff_mix = {C1: 0.16, C2: 0.45, C3: 0.39·damping}` (`decision.py:3042`).

Внутри slot-fill/Arm терминология иная и важная:
* `member` — строка-кандидат из каталога (`in_pubchem|in_coconut|in_lotus`);
* `written` — структура, написанная writer'ом;
* `generated` — структура, порождённая **комбинаторными правками** (`casmi.generate.guided`:
  11 правок-типов `attach/redox/move`, `src/casmi/models/generate/guided.py:27-31`) — это не нейросетевой writer;
* `hyp = ~member | written` — «канал гипотез» (внекаталожные): туда попадают и написанные, и guided-строки,
  не найденные в каталоге.

### 5.2 Stage A: как написанное попадает в выдачу

Суммарно: шортлист top-500 → фьюжн внутри формулы (weight 2) → вставка ≤50 написанных структур по правилу
`INSERT` → дедуп по скелету/metric-key → slot-fill переставляет гипотезы по их позициям → `slot_fill.parquet`.
Выдача Stage A (`submit.top_answers` → 25 SMILES) — только промежуточный CSV, **в сабмит не попадает**
(`casmi_arm_v13_v8contract.py:16-21`: Stage A пишет только в `TREE/writer/stage_a_submission.csv`).

### 5.3 Stage B, Arm 2: «interleaving catalogue vs de novo via 6-feature absence gate»

`casmi.v8_unify.decision.score_bundle` (`src/casmi/pipeline/v8_unify/decision.py:3233-3254`), `arm="arm2"`:

1. **Arm1 (внутри формулы)** `apply_to_slots` (`decision.py:1911-2095`):
   * каталожным строкам считается физический скор (5 движков:
     `engine_cols = [e2e_score, e2e_v2_score, tc_rag, tc_v3_norag, fwd_v13_family]`,
     веса `[0.22, 0.18, 0.12, 0.08, 0.40]` — отсюда имя арма `full5_22_18_12_8_40_v8arm2`,
     `configs/v13_v8contract_cleanlib_bundle.json`);
   * **написанным строкам физику не считают** (`score_written_hyp_phys: false`, `decision.py:1940-1947`:
     `p_phys_q` заполняется только для `~written`);
   * гипотезам скор `m` = slot-fill-скор + `hyp_f0_extra·f0_gap` (+0.0309) + `hyp_f0_rank_extra·f0_rank` (−0.1684)
     (+ физика только для «listed hypotheses», `np.where(is_lh, ...)`, `decision.py:2055-2068`);
   * `refill` снова перераспределяет позиции гипотез.
2. **Arm2 — два канала и ворота отсутствия** (`Arm2CrossChannelInterleave`, `decision.py:2642-2965`):
   * канал `member` ранжируется по Arm1-скору → `rank_ch`, `gap_ch = clip((s − s_top)/sd, −6, 0)` с
     монотонной огибающей; канал `hyp` — по `m`, аналогично;
   * внутриканальные лог-вероятности: `raw = τ·gap − γ·log(rank)`, нормировка softmax по **первым
     `channel_norm_k = 25` строкам канала** (`decision.py:2946-2960`);
   * **ворота отсутствия** π (на запрос): `π = sigmoid(pi_bias + Σ w_i·f_i)` по **6 фичам**
     (`pi_feature_names`, релизные значения из `configs/v13_v8contract_cleanlib_bundle.json`):

     | фича | вес | смысл |
     |---|---|---|
     | `inc_slot1_hyp` | +1.0437 | гипотеза уже стоит выше лучшей каталожной строки (после slot-fill) |
     | `inc_rank_adv` | +0.5397 | log-преимущество ранга гипотезы над каталогом (clip ±3) |
     | `f0_hm_gap` | +0.4466 | (F0 лучшей гипотезы − F0 лучшего члена)/5, clip ±3 |
     | `e2e_p_absent_c` | +0.2464 | предсказанная E2E вероятность «истины нет в каталоге» − 0.5 |
     | `s2_m1_margin_z` | −0.1862 | z-отрыв top-1 каталога от top-2 (уверенный каталог → π вниз) |
     | `h1_m_level` | +0.4442 | уровень скора лучшей гипотезы /3 |

     `pi_bias = +0.33597`, `τ_m = 1.3919, γ_m = 0.8180, τ_h = 1.8912, γ_h = 1.1259`,
     `anchor_col = s2`, `e2e_only_p_absent = true`.
   * итоговый скор строки:
     ```
     log P(row) = [hyp]  log π      + log p_hyp(row)
                  [memb] log(1 − π) + log p_member(row)
     ```
     — это и есть «перемешивание» каталога и де-ново: один общий порядок получается из двух независимо
     нормированных ранжирований, взвешенных воротами π.
3. **Выдача top-25**: `issue_top25_from_scores` (`src/casmi/pipeline/v8_unify/replay.py:75-145`) — сортировка по
   итоговому скору, дедуп по metric-key (таутомер-канонический InChIKey14) внутри запроса,
   голова 60 строк, добор при нехватке; затем `verify_submission_csv`
   (`scripts/v8_release/run_v8_stage.py:216-272`) — 1..25 SMILES, все парсятся, нет дублей metric-key.
4. Публикация только при `nan_scores == 0`, `duplicate_metric_keys == 0` и совпадении sha256/размера
   (`casmi_arm_v13_v8contract.py:1361-1438`).

Измеренный вклад канала гипотез в v11/v13-линии: W1 C3 **0.60408 (+0.02024, SIG), hyp@1 = 63.4 %**
(`results/2026-W49.md:125`); «Joint {Novel C3 ∪ DB Top-5} verifier» — disj_1713 0.69929 → 0.70653
(`results/2026-W48.md:409`).

### 5.4 Более ранняя C3-линия (не в v13)

`casmi.aligned.c3_issuance.issue` (`src/casmi/models/aligned/c3_issuance.py:58-93`) + `c3_placement.Placement`:
вместо общего скоринга — явный «план слотов»: для допущенных запросов (`acquire`: нужен домен qtof/timstof или
известный CE, плюс `p_absent`) генерированные ключи вставляются в фиксированные слоты `SLOTS` поверх инкумбента с
проверкой на повтор metric-key. Использовалась в `kaggle/writer/c3_{,v7_,wide_}pipeline.py` (v7-кернелы).

---

## 6. Ограничения инференса на Kaggle (T4, 9 ч)

* Общий бюджет: `LIMIT_S = 9·3600` (`casmi_arm_v13_v8contract.py:76`); Stage B получает
  `budget = LIMIT_S − 20 мин − прошедшее`, при `< 600 с` — фейл-клоуз (`casmi_arm_v13_v8contract.py:1487-1490`);
  Stage B запускается в своей process group и убивается по таймауту (`:1517-1525`).
* **Защита квоты**: `DEFAULT_COMMIT_STUB_ONLY = True` — коммит без `KAGGLE_IS_COMPETITION_RERUN` выполняет только
  60-секундный preflight под `SIGALRM(60)` (манифесты, sha256, syntax-compile `run_v8_stage.py`, реальная
  parse-only проверка argparse-CLI), пишет заглушку `CCO` и выходит (`:694-962`).
* **Точность**: на T4 bf16 нет → `amp_dtype` возвращает **fp16** (`src/casmi/core/device.py:6-9`);
  весь writer-инференс (и декод, и чтение) идёт под `autocast(fp16)`
  (`fast_decode.py:95`, `score.py:142,151`), FP32 — только по явному `fp32=True`.
  В Stage B дополнительно `configure_fp16()` (`run_v8_stage.py:199-200`).
* **CUDA Graphs + статические батчи**: `GraphedStep`/`StaticBatch` для чтения (`score.py:138-152`),
  `DecodeWorkspace.capture` c `graph_chunk=23` шагов на граф и отдельным «остатком» (`fast_decode.py:121-152`);
  графы переиспользуются между запросами через `update_memory` (копирование K/V памяти в первый слот).
  Пул памяти графов общий (`torch.cuda.graph_pool_handle`, `serve.py:64-66`).
* **Компиляционный кэш**: `kaggle/writer/compile_cache.py` — восстановление/экспорт
  `torch.compiler.save_cache_artifacts()` (`compile_cache.py:158-172`) с привязкой к
  (релиз writer'а, torch/triton/cuda/python/arch/GPU) — `runtime_binding`/`writer_binding`;
  архив подключается датасетом `casmi-writer-compiler.json` и восстанавливается **до** импорта
  `casmi.aligned.serve` (`compile_cache.py:176-186`). В kernel это ветка
  `CASMI_WRITER_COMPILER_ARCHIVE` (`casmi_arm_v13_v8contract.py:1608-1614`).
* **Шардирование по GPU**: `w1.py:103-110` `shards()` — жадная балансировка запросов по стоимости
  (`строки + QUERY_ROWS`), по процессу на GPU (`CASMI_WRITER_SHARDS`, по умолчанию `torch.cuda.device_count()`),
  каждому — свой `CUDA_VISIBLE_DEVICES` (`devices`, `w1.py:118-126`); результаты склеиваются
  (`answers/written/slot_fill`, `w1.py:231-238`; `collect_slot_fill` в Stage B, `run_v8_stage.py:79-92`).
* **Батчинг чтения**: три бакета длин `(56×512, 88×320, 162×176)` (`score.py:79`), префетч батчей в потоке
  (`_prefetch_batches`, `score.py:603`), `plan/_pack` формируют записи по группам запросов (`score.py:459-540`).
* **Деградация**: если writer-стадия падает или прочитала < `MIN_READ = 0.5` запросов, Stage A откатывается на
  ранжирование релиза и пишет это в ledger (`w1.py:62,283-287,338-349`); но Stage B в v13 **fail-closed** —
  при любом откате Stage A публикация запрещена (`casmi_arm_v13_v8contract.py:1453-1456`).
* Замеренная стоимость (журналы): v8-release целиком 11 288 с (3.14 ч), из них Stage A — 10 303 с (91.3 %),
  после оптимизаций прогноз Stage A на 2×T4 ≈ 4 080 с холодного / 3 600 с тёплого (`results/2026-W49.md:7`).
  Декод: 524 запроса × 512 попыток = 268 288 токенных путей за 96 с (`results/2026-W47.md:114`).

---

## 7. Сводка измеренных чисел по writer'у (только из репозитория)

| что | число | источник |
|---|---|---|
| writer w0 vs forward-readout, RR@25 внутри формулы на шортлисте W1 | .542 vs .460, paired +.082 [.066,.100] | `results/2026-W47.md:5` |
| reach@128 для e180 C3 (де-ново достижимость) | .925 | `results/2026-W47.md:5` |
| фьюжн W1+writer, headline | .5415 → .558 (w0) → .574 (c2) | `results/2026-W47.md:10` |
| `np_share=0.85` в обучении, S1 «other» | .528 → .626 | `results/2026-W47.md:10` |
| вставка написанных структур (bias) | e180 C3 +.374, pub C3 +.041, C1/C2 < .003; headline .5681 → .5765 | `results/2026-W47.md:14` |
| slot-fill поверх S2o-nbL | +.0098 [+.0055,+.0142] | `results/2026-W47.md:245,259` |
| 1024 draws вместо 512 | ≈ −.002 суммарно | `results/2026-W48.md:23` |
| v4_24k: S1 own.rr.sel .7955 (+.0470 к v3_synth); C3 де-ново @512 (np500) r@1 .1320, r@25 .3460, r@512 .4100 (205/500), canon MRR@25 .1622, PMI .0415; clean_z r@25 .1843, r@512 .2683 (198/738) | — | `results/2026-W48.md:265` |
| v5b (HEAVY_SYNTH_BUCKETS + min_bucket2_p .12, 42 % synth) | W1 boardw +2q .75672 → .76511 (+.00839); S1 dev PMI .6487 → .6966 | `results/2026-W48.md:331` |
| FormulaConstrainedGrammar v2 (не в v13) | валидных с нужной формулой 61.7 % → 75.0 % (z_np), 338.5 мс/запрос | `results/2026-W48.md:616` |
| W1 blind C3 rescue, 512 draws | reach 399/531 (75.1 %); writer-only ΔMRR безусловно −0.0027 (вытеснение −0.1004, спасение +0.0977), с воротами (p_absent ≥ .45) **+0.03442** | `results/2026-W48.md:333` |
| v11-unify (предшественник v13) | W1 C3 .60408 (+.02024 SIG), hyp@1 63.4 % | `results/2026-W49.md:125` |
| slot-fill append (frozen) | W1 disjoint C3 .59790 → .59989, +.00198 [−.00587,+.01013] — гейт не пройден | `results/2026-W48.md:546` |

Заявленных в README «+0.084 Private от внекаталожных молекул» в `results/*.md` этого тега **нет** — приватные
результаты в журналах репозитория не зафиксированы (тег сделан до раскрытия). Числа выше — публичные/офлайн-панели.

Критично для интерпретации: безусловная вставка написанных структур в журнале **отрицательна** (−0.0027),
положительной она становится только под воротами отсутствия (`p_absent ≥ 0.45 & margin ≥ 0` → +0.0344).
Т.е. ценность де-ново writer'а почти целиком в **правильном гейтинге**, а не в самой генерации.

---

## 8. Повторный разбор ключевых формул (компактно)

```
# 1. Де-ново предложение (на запрос, формула F = формула top-1 ранжирования)
for 512 draws:  s_t ~ p(token | prefix, spectra, F),  маска: atoms(token) <= remaining, eos iff remaining == 0
score(spelling) = Σ_t log p(s_t)
score(mol)      = logsumexp_{spellings of mol} score(spelling)        # reach.py:48
place(mol)      = ранг по score(mol);  distinct = #mol

# 2. Likelihood'ы (та же сеть)
q      = log p(canonical(mol) | spectra, F)       # writer_canon
prior  = log p(canonical(mol) | F)                # writer_prior, память = один токен формулы
pmi    = q - prior                                # score.py:446

# 3. Фьюжн каталога (внутри (qid, formula))
combined = z(stage2_score) + 2 · z(q)             # fusion.py:49, weight = 2

# 4. Вставка написанных (Stage A)
s = 3.77376 + bias(-0.5)
    + 0.13479·wc_gap - 0.01988·pmi + 0.59221·wl - 0.09616·ln(place)
    - 0.07139·margin - 0.26156·ln(distinct) - 0.48781·top_row + 0.73109·bmax - 0.20863·no_wc
вставка выше k-й каталожной строки, k = #{b_i >= s},  b = z(score) + z(q)

# 5. Slot-fill (переставляет только гипотезы по уже занятым позициям)
m = Σ coef_j · feat_j(q_gap, pmi_gap, f0_gap, a_gap, f0_rank, a_rank, sampled_gap,
                      log_w_rank, s_gap, log_rank_w1, is_write, generated, *_missing)

# 6. Stage B, Arm2 (кросс-канальное перемешивание)
raw_ch   = τ_ch · gap_ch - γ_ch · log(rank_ch)                  # τ_m 1.392 γ_m 0.818 | τ_h 1.891 γ_h 1.126
log p_ch = raw_ch - logsumexp(первые 25 строк канала)
π        = sigmoid(0.33597 + [1.0437, 0.5397, 0.4466, 0.2464, -0.1862, 0.4442] · x_6)
score    = log π + log p_hyp    (гипотеза)   |   log(1-π) + log p_member   (каталог)
```

---

## 9. Что переносимо к нам

Отсортировано по отношению «польза / стоимость переноса».

1. **PMI-ранжирование одной сетью.** Самое дешёвое и самое воспроизводимое: обучить seq2seq-декодер SMILES
   с двумя режимами памяти — «спектр+формула» и «только формула» — в одном лоссе (их `alone`-поток), и считать
   `pmi = log p(mol|spec,F) − log p(mol|F)`. Не нужна вторая модель, не нужна калибровка шкал; у нас это
   немедленно даёт признак для реранка внутри формулы. Ключ: обе величины берутся на **одном и том же написании**
   (каноническом), без нормировки на длину, сравнение только внутри запроса.
2. **Жёсткое ограничение декода по остатку формулы** (`atoms(token) <= remaining`, `eos` только при нулевом
   остатке). 20 строк кода, полностью снимает класс ошибок «не та формула» по тяжёлым атомам и даёт
   самостоятельный смысл скорам draws. Следующий шаг (если упрёмся в долю валидных) — их
   `FormulaConstrainedGrammar` (валентности/H-бюджет/кольца): измеренные +13 п.п. валидных **без замедления**.
3. **Схлопывание написаний через logsumexp и дедуп по InChIKey14 на уровне предложения.** Мы это делали грубее;
   их порядок операций (строка → формула-проверка в RDKit → канон → logsumexp → ik14-first-wins) стоит скопировать
   дословно, он же даёт бесплатные диагностики `distinct_spellings / valid_spellings / distinct`.
4. **Аугментация случайными написаниями с P(канон)=0.5** и хранением до 16 написаний на молекулу — дешёвая
   регуляризация декодера; у них она в паке, не в рантайме (нет RDKit в горячем цикле).
5. **Ворота отсутствия вместо безусловной вставки.** Главный урок: сам по себе де-ново канал в их же замерах
   отрицателен (−0.0027), а с воротами +0.034. Нам нужен **калиброванный p(absent) на запрос** и явное
   разделение на два канала с независимой нормировкой (softmax по top-25 внутри канала) — это 6 признаков и
   логистическая регрессия, обучаемая на family-OOF, а не ещё одна большая модель.
6. **Инвариант «slot-fill не переходит между каналами»**: сначала фиксируем множество позиций, отданных
   гипотезам, и только потом переставляем гипотезы между этими позициями. Это ограничивает худший случай
   (вытеснение каталожных истин) и делает вклад измеримым отдельно от эффекта «больше гипотез».
7. **Независимые скореры для гипотез (A′ + F0).** Второй writer, обученный с другим hold-out, плюс форвард-модель —
   их `indep`-вариант slot-fill; у нас есть и forward-модель, и возможность обучить второй декодер. Важно, что
   A′/F0 применяются **и к написанным, и к каталожным** строкам, иначе признак `*_gap` несравним.
8. **Инженерия инференса под T4**: CUDA-graph на 23 шага декода (не на один), ширина 512 = один батч на запрос,
   подмена K/V памяти энкодера между запросами, fp16-автокаст, три статических бакета длин, экспорт/восстановление
   `torch.compiler` cache-artifacts с привязкой к (torch, triton, cuda, arch, GPU). Это напрямую переносится в наши
   Kaggle-кернелы и даёт порядок ускорения декода без изменения модели.
9. **Балансировка шардов по стоимости** (`rows + QUERY_ROWS`, где `QUERY_ROWS` — эмпирический «курс» декода к
   чтению кандидатов) — простой и правильный способ делить запросы между GPU, когда стоимость запроса
   двухкомпонентная.
10. **Протокол оценки де-ново**: hold-out по metric-key **и** по скелету **и** по «спектральным близнецам»
    (cos ≥ 0.99, Δprecursor ≤ 0.01 Да) и по Tanimoto-близости к синтетике; пулы z_np/z_other/z_series/z_mate;
    метрики `reach@{1,10,128,1000}`, `valid_share`, `complete_share`. Без этого числа де-ново reach
    систематически завышены (их же замер: исключение серий роняет write@512 с .428 до .099 —
    `results/2026-W47.md:36`).

Чего **не** стоит копировать: зашитые численные коэффициенты вставки (`INTERCEPT/INSERT`) и веса Arm2 — они
фитились на их панелях и помечены «in-sample bias»; политику `written` (только написанные структуры) — она
в релизе не использовалась; и всю v7-линию `c3_issuance/c3_placement` со слотовыми планами — её заменил
единый кросс-канальный скоринг.
