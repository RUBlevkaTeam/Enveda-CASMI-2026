# Разбор 1-го места CASMI 2026: IsoFormer (e2e, e2e_v2) и TreeCross (tc_rag, tc_v3_norag)

Репозиторий: `/mnt/raid/ashot/casmi/third_party_ro/marvin_casmi` (тег v13-winning-submission), только чтение, ничего не запускалось.
Пути ниже даны относительно корня репо. Старые имена `casmi.X` отображаются на новые пути через `src/casmi/_moved.py`
(`casmi.isoformer` → `casmi.models.isoformer`, `casmi.treecross` → `casmi.models.treecross`, `casmi.v8_unify` → `casmi.pipeline.v8_unify`, `casmi.omni` → `casmi.models.omni`).

Обозначения: **[код]** — проверено по коду; **[журнал Wxx:N]** — число из `results/2026-Wxx.md`, строка N; **[вывод]** — моя интерпретация.
Чекпойнтов и data/ в репо нет, поэтому точные конфиги весов победных моделей неизвестны. Где пишу «дефолт», имею в виду значение по умолчанию из dataclass/argparse.

---

## 0. Что именно крутится в победном сабмите (Stage B)

Цепочка вызовов: `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py:330-376` → `scripts/v8_release/run_v8_stage.py` → `scripts/v8_release/serve_v8_on_v7fix.py`.

| колонка в ансамбле | модель | где запускается | TTA | RAG |
|---|---|---|---|---|
| `e2e_score` (+ `e2e_p_absent`) | IsoFormer-E2E **v10.2** на Omni-v5-cascade backbone (`engines/e2e/ema_fixed.pt` + `engines/e2e_backbone/ema_5176.pt` из package-v7) | `serve_v8_on_v7fix.py:848-951` → `isoformer/serve.py:score_packed` | `fast_v1` | да, live library |
| `e2e_v2_score` | **E2E-v2-10xData-ZeroCE** (`--e2e-v2-ckpt`) | `serve_v8_on_v7fix.py:953-1056` | `fast_v2_step_e3_nan` | да, тот же live library |
| `tc_rag` | **TreeCross-v7b-rag** (`engines/treecross/ema_fixed.pt` из package-v7) | `serve_v8_on_v7fix.py:1058-1099` → `serve_engines.py:1076 score_treecross_tta_live` | `prod_v1` (3 вида; `tc_tta=True` по умолчанию, флаг `--no-tc-tta` в v13 не передаётся) | да, LibrarySidecar |
| `tc_v3_norag` | **TreeCross-v3** (`--tc-v3-ckpt`), RAG-ствол = TC-v2-10xData-ZeroCE | `serve_v8_on_v7fix.py:1101-1135` | нет (`tta_enabled=False`) | **нет** (`library_sidecar=None`) |

Что `e2e` = v10.2, следует из журнала: в leave-one-out аудите стека v13 он назван «E2E-v10.2 (-0.00654 BMG if cut)» [журнал W49:160]. Версия `e2e-v10-cascade-omni-v5` прописана дефолтом в `scripts/kaggle/c3_stage_v7_bundle.py:32-36,55-58`; бандл допускает горячую замену.

Финальная фьюжн-формула (`configs/v13_v8contract_cleanlib_bundle.json`, `pure_physics`):
`engine_cols=[e2e_score, e2e_v2_score, tc_rag, tc_v3_norag, fwd_v13_family]`, `weights=[0.22,0.18,0.12,0.08,0.40]`.
Комбинация (`src/casmi/pipeline/v8_unify/decision.py:1081-1120`): для каждого движка берётся z-score внутри запроса, `z_within_group(..., clip_val=4.5)`. Если движок покрывает не все строки (`align_partial_coverage`), его z переносится в масштаб опорного движка с полным покрытием: `mu_r + sd_r*z`. Затем считается взвешенная сумма. Итого на IsoFormer приходится 0.40, на TreeCross 0.20, на forward-семейство 0.40.

Arm2 (решает, вставлять ли «написанные» гипотезы) использует `e2e_p_absent`:
`e2e_p_absent_c = clip(p_absent_top1,0,1) − 0.5` (`decision.py:2841`), вес 0.246 в логите π (`bundle.json: arm2_cross_channel.pi_weights[3]=0.24635827702976149`, `e2e_only_p_absent=true`).
Тот же аудит отмечает, что отказ от legacy `e2e_p_absent` давал +0.00058 BMG [журнал W49:160], то есть вклад p_absent в финале околонулевой.

IsoDiff, SpecDuel и e2s в победном пути не участвуют: в бандле `w_specduel_resid=0.0`, блока `isodiff_arbitration` нет.
`casmi.e2s` — это только инфраструктура упаковки и матчинга (`e2s/kpack.py`, `gpumatch.py`, `ktrain.keys_of`), моделью не является.

---

## 1. IsoFormer: «axial comparative transformer»

Код: `src/casmi/models/isoformer/model.py` (2475 строк).

### 1.1 Это голова поверх физического forward-бэкбона

IsoFormer не автономный энкодер. Он работает поверх **Omni** (`casmi.models.omni`) — forward-модели «молекула → фрагменты/формулы → спектр», которая выдаёт лог-правдоподобие спектра для каждого кандидата и таблицу рёбер «пик ↔ формула фрагмента».
`BackboneOut` (`isoformer/backbone.py:37-85`) содержит:
- токены атомов `tok_h` из графового трансформера Omni с SPD/bond-биасами, `MAX_SPD=16` (`forward/data.py:240`);
- `pair_code`;
- `row_state` — состояния строк-формул фрагментов;
- `spec_ll` — LL спектра для каждого инстанса;
- `table: EdgeTable` — peak, table_row, iso, col, log_share, dmz, ppm, gate;
- `log_rho`, `omni_r_cell` и т.д.

Итоговый скор кандидата **[код model.py:2250-2258]**:

```
eff_n    = S_tot / (1 + S_tot/scan_sat)            # scan_sat = 8.0 (дефолт)
w_eff_q  = w_ll(q) * eff_n                         # w_ll = 2*sigmoid(MLP(q_summary, pmz, log1p S)) ∈ (0,2)  [1696]
ll_avg   = Σ_s rho_s * all_scan_ll[c,s]            # rho = softmax по сканам из rho_head  [1691]
score[c] = w_eff_q * ll_avg[c]  +  r_iso[c]        # физика + выученная остаточная поправка
```

Иначе говоря, score = (перевзвешенная по сканам и запросу) физическая LL плюс выученный дискриминативный остаток `r_iso`.
Комбинацию в журнале называют E2E, бэкбон частично размораживается (`unfreeze_backbone_mode="full"`, `backbone_lr_scale=0.15` в train_10x).

### 1.2 Оси тензора: запрос × кандидаты × пики

Основной тензор: `h[B_q, K, P, d]` (запросы-бэги × кандидаты × пики × признаки), `d_model=192`, `n_heads=6` по дефолту (`model.py:59-62`).

1. **Кодирование спектра** (`_encode_query_bag`, `model.py:1614-1697`).
   - Каждый пик описывается Fourier-признаками m/z и нейтральной потери, `n_fourier=16`, плюс веса, ранг и т.п. (`PEAK_RAW_IN=4*16+6`).
   - К этому добавляются эмбеддинги аддукта, полярности и CE. CE-признаки (`_ce_features`, `model.py:245`): есть/нет, mean, min, max, число энергий, флаг stepped, pmz, sin/cos.
   - Затем `q_layers=3` блока `PeakAttnBlock` (`model.py:720`): self-attention по пикам всего бэга (все сканы одного запроса). Внутри используется
     - **MassRoPE** (`model.py:548`): ротационное позиционное кодирование по массе, фаза считается от m/z;
     - **scan-pair bias** (`_scan_pair_features`, `model.py:272`): тот же аддукт, та же полярность, ΔCE, |ΔCE|, флаги stepped.
   - Пики выбираются из объединения сканов: квота `p_max // S` на скан, остаток добирается по интенсивности (`isoformer/data.py:855-872`). На инференсе `p_max_eval=256`, `s_max=12`.
   - Перед паком сканы режутся до `--max-scans 16`. Отбор стратифицированный: сортировка по (полярность, аддукт, mean CE, −n_peaks) и равномерный `linspace` (`serve_engines.py:187-225`).

2. **Клетка (кандидат c, пик p)** (`model.py:2079`): `cell = cell_q(q_peak) + stream_a + stream_b`.
   - `stream_a` (`_stream_a_edges`, `1699-1782`) — сообщения от рёбер Omni: какие формулы фрагментов этого кандидата объясняют пик и с какими log_share, Δm, ppm, gate, а также ψ-признаки `has_grid`, `log_mass`, `n_edges`, `log w`.
   - `stream_b` — **PeakAtomCross** (`model.py:935-1050`): cross-attention «пик → атомы кандидата».
     - Ключи — токены атомов из GraphAdapter, это дообучаемый слой поверх `tok_h` Omni с SPD/bond-биасом (`model.py:293`).
     - Есть опция `frag_atom_mask`: биас логитов по вероятности того, что атом входит во фрагмент пика.
     - Кроме выхода внимания подаётся `lse_proj(log-sum-exp)`, то есть «насколько пик вообще нашёл атомы».
   - Дополнительно:
     - `comp_proj(_hard_ctx_competition)` (`1784`) — reach, rel log-mass относительно лучшего кандидата в контексте, uniq-hit (пик объясняет только этот кандидат);
     - `ann_proj` — субформульная аннотация.
   - Молекула в итоге кодируется **графом**: атомные токены Omni + GraphAdapter, плюс фрагментные формулы из Omni-lattice. Fingerprint используется только во вспомогательных головах (`fp_sidecar`, `MolContrastiveHead`, count-FP при `mol_contrastive_fp`).

3. **AxialLayer** (`model.py:864-933`), `ax_layers=3`. Порядок внутри слоя:
   - (a) **внимание по оси пиков** внутри каждого кандидата: `h.reshape(B_q*K, P, d)`, MassRoPE + scan-bias;
   - (b) **CandComparativeBlock** (`805-861`) — **внимание по оси кандидатов** при фиксированном пике: `x.permute → (B_q*P, K, d)`;
   - (c) опционально PeakAtomCross ещё раз (`axial_peak_atom`);
   - (d) FFN.

   Поэтому модель и называют «axial comparative transformer»: аксиальное внимание поочерёдно по пикам и по кандидатам-изомерам. Каждый кандидат «видит», как тот же пик объясняют конкуренты.

   Детали сравнительного внимания (`CandComparativeBlock.forward`, `818-861`):
   - маска `kv_ok = (ctx_mask & cand_valid) | eye`: кандидат смотрит только на **контекст** и на себя;
   - `ctx_mask` = top-`ctx_k=32` кандидатов по `max_member mean LL` от Omni (`isoformer/data.py:978-989`);
   - опционально структурный биас `_compute_struct_bias` (`1460-1480`): MLP от cos-сходства CLS-эмбеддингов молекул (sim, sim², sim>0.7, eye) плюс биас «одна формула» (`same_formula_bias`);
   - при K>128 на инференсе используется компактное внимание `_compact_candidate_attention` (`770`) с `context_size=ctx_k`; в победном пути K≤96, так что ветка не срабатывает.

4. **Readout** (`2165-2244`).
   - Пулинг по пикам: attention-pool с биасом `pool_attn_w*log w`.
   - Пулинг по сканам: mean, soft-min (`−LSE(−x)`) и soft-max по скан-эмбеддингам. Есть опция dead-scan-veto: скан, объясняющий <10% интенсивности при наличии «хорошего» скана ≥25%, исключается (`_dead_scan_veto_mask`, `212`).
   - `post_pool_proj` → (+`fit_summary_proj` — 6 признаков объяснённости, `1798`) → (+intensity_physics, contrastive, omni_readout, ev, library_donor) → **`post_cand`** (ещё один CandComparativeBlock уже на векторах кандидатов, `2237`) → `readout_head` → `r_iso`.

**Выход:** скаляр на кандидата. Нормировка — softmax по списку: при обучении listwise CE по кандидатам бэга (раздел 5), на инференсе сырые скоры, которые затем z-нормируются внутри запроса в фьюжне.

### 1.3 Голова p_absent: вероятность, что правильного нет в списке

`_compute_absent_logit` (`model.py:1845-1907`).

Вход MLP `absent_head` (LN → Linear(2d+16 → d) → GELU → Linear → 1, последний слой zero-init):
- `q_summary` спектра;
- `top_repr = Σ p_ctx·pooled`: ожидаемое по softmax(score) представление топ-кандидатов;
- `top_fit` и 10 скаляров:
  - лучшая объяснённость, минимальная необъяснённость, лучшая аннотированность;
  - `r_iso` и LL у «ожидаемого топа»;
  - маржа top1–top2;
  - энтропия распределения;
  - `w_eff`, `log n_ctx`, `log n_scans`.

К результату добавляются дельты от intensity_physics и library_donor (`absent_delta`, `library.py:463`).

Формула «нулевого кандидата» (null-class):

```
z_absent = LSE_ctx(score).detach() + Δ_abs                     # model.py:1907
p_absent = σ(z_absent − LSE_all(score))                         # p_absent_from_scores, model.py:235;
                                                                # на сервинге bag_absent_probabilities, eval.py:714-735
```

Если ctx совпадает со всем списком, то `p_absent = σ(Δ_abs)`. Голова выучивает «насколько вероятен лишний (K+1)-й класс». `.detach()` у LSE не даёт этому члену двигать скоры кандидатов.

**Калибровка.** Пост-хок калибровки (Platt, temperature) в коде нет. Калибровка достигается обучением:
- `stage3_bag_loss` (`loss.py:184-280`) — CE по K+1 логитам `[scores, z_absent]` с целевым индексом K для бэгов без истины, плюс BCE на `logit_abs = z − LSE` с весом `absent_bce_weight=0.5`;
- в обучающих бэгах доля «absent» `x10_absent_frac=0.15` (`train_10x.py:100`): в таких бэгах истина удаляется из кандидатов (`specuni/expanded_data.py:992-995, 2436-2441`);
- метрики `p_absent_pos_mean`/`p_absent_neg_mean` и `absent_acc` только логируются.

**Нюансы сервинга [код]:**
- При TTA `z_absent` берётся из stock-вида, а LSE считается по TTA-скорам (`serve.py:729-734` использует `iso_cols[:,0]`, это TTA-score). Получается смесь stock и TTA.
- При чанкинге p_absent для всего запроса берётся из **чанка 0** (top-96 по слейту) (`merge_chunked_e2e_scores`, `serve_engines.py:139-142`).
- Для e2e_v2 p_absent не используется (`absent_col=None`, `serve_v8_on_v7fix.py:999`).

### 1.4 max-candidates=96 и anchor=16

`chunk_e2e_slate` (`serve_engines.py:71-120`) и `merge_chunked_e2e_scores` (`123-184`).

- Слейт кандидатов запроса — объединение top-64 по `release` и top-64 по `s2` (`select_top64_union`, `serve_engines.py:50-68`; `--top-k 64`), то есть до 128 на запрос.
- Кандидаты сортируются по (release↓, s2↓, ik14).
- Чанк 0 = первые 96. Каждый следующий чанк = 16 «якорей» (top-16 по тому же порядку) + следующие 80 кандидатов (`step = max_chunk − anchor`).
- Каждый чанк скорится отдельно. Скоры зависят от состава списка (ctx, сравнительное внимание, softmax-контекст p_absent), поэтому прямо сравнивать скоры разных чанков нельзя.
- Сшивка: для каждого запроса `shift = median(score_c0(anchor) − score_ci(anchor))` по общим якорям, и к «новым» кандидатам чанка i прибавляется `shift`.
- Цель — держать K ≤ 96 ради VRAM на T4 (в журнале FP16 3.18–3.52 GiB при K=64 для E2E-v2 [журнал W49:102]) и при этом не терять кандидатов. Якоря дают общую шкалу между чанками.
- По журналу расширение 96→128 на Stage A почти ничего не добавляет: «K=96->128 (96/16/16) recovers only +1 H1 (142->143) … +5 W1 C2» [журнал W49:153].

---

## 2. TTA: stepped/zero-CE, fast_v1, fast_v2_step_e3_nan

Код: `src/casmi/models/isoformer/tta.py`.

Набор «видов» (`E2EViewSpec`, `tta.py:47-59`):
- сдвиг масс `delta_ppm`;
- расширение допуска `sigma_scale`;
- преобразование CE (`transform_ce_slots`, `196-236`):
  - `fill_nan` — подставить CE, если его нет;
  - `shift`;
  - `step_nan` — у stepped-скана стереть CE;
  - `step_idx` — stepped-скан превратить в single-CE с j-й по возрастанию энергией;
  - `nan` — стереть CE везде;
  - `step_low_pi` / `step_high_pi` — перевесить смесь энергий (`_override_stepped_log_pi`, `353`);
- подавление «травы» (`transform_grass_peaks`, `239-285`):
  - `soft`: `w·r²/(r²+τ)`, где r = w/w_max скана;
  - `clip`: оставить пики с r² ≥ τ или топ-8;
  - `power`;
- `veto_dead_scans`.

Есть два класса видов:
- **полный вид** (`evaluate_e2e_view`) прогоняет и Omni, и IsoFormer заново;
- **LL-only вид** (`evaluate_e2e_ll_only_view`, `1052-1119`) пересчитывает только эмиссию и LL Omni с изменёнными ppm/σ/CE/весами, а `r_iso`, `rho`, `w_eff` берёт из stock-«якоря» (`capture_stock_anchor`). Такой вид дешёвый.

Логика смешивания: `score_e2e_tta_prod_v1` (`tta.py:1385-1629`). Каждый запрос относят к режиму по числу известных CE его сканов:
- `is_nan_q` — CE нет совсем (zero-CE);
- `is_single_q` — одна энергия;
- `is_step_q` — есть скан с ≥2 энергиями (stepped);
- `has_e2_q` — есть скан с ≥3 энергиями.

| режим | prod_v1 | **fast_v1** (e2e, победа) | fast_v2_step_e3 | **fast_v2_step_e3_nan** (e2e_v2, победа) |
|---|---|---|---|---|
| база для всех | `s_sig3`: LL-only, σ×3, −2 ppm | то же | то же (не считается, если в батче только stepped) | то же |
| NaN-CE | 0.5·sig3 + 0.5·LL-only(grass_soft 0.01 + σ×3 −2ppm) | то же | то же | то же |
| single-CE | 0.5·sig3 + 0.5·**полный** grass_soft_01 (score, ll, r_iso) | 0.5·sig3 + 0.5·LL-only grass-soft-sig3 | как fast_v1 | как fast_v1 |
| stepped | 0.4·sig3 + 0.3·step_low_pi + 0.3·step_nan (полные виды, r_iso тоже усредняется) | то же | среднее полных видов step_e0, step_e1 (+step_e2, если ≥3 энергий) | среднее **{step_e0, step_e1, [step_e2], step_nan}** |

(`tta.py:1580-1628`; `p_absent`/`z_absent` берётся из stock, см. 1.3.)

**Идея stepped/zero-CE.** Stepped-скан — суперпозиция нескольких CE. Модель, обученная в основном на single-CE, ломается на stepped. Поэтому stepped-скан «разворачивается» в виды, в каждом из которых скан притворяется single-CE с одной из своих энергий, плюс вид без CE. Затем виды усредняются.
Zero-CE означает, что при обучении CE у 45% запросов маскируется (`ce_drop_prob=0.45`, `mask_ce_by_query`, `omni/model.py:314-329`). Модель умеет работать без CE, поэтому вид `step_nan` осмыслен.

**Цифры:**
- E2E-TTA prod_v1: «1.653x stock / +238 ms/q on 5090». EnvNP-250 +.00798*; NP500-K128 +.00234 (**fast_v1 +.00411***). SwapGuard K64 perm .09939→.09722 PASS (fast_v1 +.00401* / perm .09653). TreeCross-TTA prod_v1: NP500 +.00945*, SwapGuard perm .10047 FAIL → .09940 PASS [журнал W48:617].
- fast_v2_step_e3_nan дал GO «FOR E2E-v2 ONLY». Сравнение «E2E-v2 … stepped (158q: e012_nan25 K128 0.38331 +0.01405 vs stock / +0.01591 vs fast_v1 …; pooled 349q stepped NP +0.01182 vs stock / +0.01085* SIG vs fast_v1)», SwapGuard «right 0.64578, perm 0.09941<=0.100, rho 0.13257», стоимость «~0.15-0.6m / 400q on 2xT4» [журнал W49:110]. Для SpecUni и Forward-v5 тот же приём был NO-GO, там же.
- Ускорение Stage B: «E2E-v2 6.00x mean … (63.9s->10.7s …), 0/32 Top-25 flips» [журнал W49:144].

**TreeCross-TTA prod_v1** (`treecross/tta.py:387-391`): 0.40·stock + 0.35·(grass_clip_01 + dead-scan veto) + 0.25·grass_soft_01. Молекулярный кэш общий для всех видов (`encode_treecross_molecules`). RAG-голова применяется к h_base каждого вида с теми же весами (`treecross/eval.py:654-722`).

---

## 3. e2e (v10.2) против e2e_v2 (10xData-ZeroCE)

| | e2e = E2E-v10.2 | e2e_v2 = E2E-v2-10xData-ZeroCE |
|---|---|---|
| бэкбон | Omni-v5-cascade `ema_5176.pt`, sha `12f3d221…` (`train_10x.py:62-63`) | тот же бэкбон, дообучается (`unfreeze_backbone_mode="full"`, `backbone_lr_scale=0.15`, `emission 0.05`, L2-SP 0.002) |
| инициализация | Omni-v5-Cascade 1ep → E2E v10-cascade → v10.2 с `--s3-perm-weight 0.25` [журнал W48:350] | **warm start из v10.2**: `DEFAULT_INIT_E2E="runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt"` (`train_10x.py:64`) |
| данные | Omni-юниты + Stage-3 списки (`lists-s3-strict`) + library sidecar | то же **плюс «10x data»**: `V4ExpandedBagSource` из SpecUni (238k–300k owners масштаба V4-корпуса). Цикл батчей `10x_s3 ×6 : 10x_donor ×2 : s3_rag ×2` (`train_10x.py:554-557`) |
| CE | — | `ce_drop_prob=0.45` по запросам (ZeroCE) |
| денойз | — | `denoise_mode="ABC"` (`specuni/denoise.py:50-68`: удаление «звона» около пиков, пиков выше pmz, фильтр дефекта массы) |
| бэги | — | 6 бэгов/шаг × 32 кандидата × до 6 сканов, absent 15%, cross-formula 50%, hard-Tanimoto 50% (`train_10x.py:96-103`) |
| шаги/оптимизатор | — | 5000 шагов, NorMuon (lr 2e-4, muon 2e-3), cosine, EMA 0.996 |
| TTA на сервинге | fast_v1 | fast_v2_step_e3_nan |
| p_absent | используется в Arm2 | не используется |
| вес в ансамбле | 0.22 | 0.18 |

Результаты E2E-v2: «PASSES SwapGuard solo (perm=0.09554/0.09651, rho=0.10306/0.11807 …) … H1 0.60315 (+0.01909 vs v10.2 …), NP500 0.72894 (+0.00797 …); NP500-ZeroCE 0.65222 (+0.01496 vs v10.2 …)» [журнал W49:102].
В аудите v13: без E2E-v2 «-0.00147, SG FAIL without it» [журнал W49:160]. Значит, e2e_v2 нужен в том числе для того, чтобы ансамбль проходил SwapGuard.
Следующая итерация E2E-v3 на libopen2 провалила SwapGuard (perm 0.10405 / 0.10626) и была отвергнута [журнал W49:137].

Лоссы train_10x (`train_10x.py:1246-1324`):
- donor-юниты: `isoformer_loss` (qce=1.0, gauge 0.12, truth_gauge 0.18, hard_aux 0.5, r_only 0.5) + intensity/contrastive aux 0.25 + gen 0.08;
- s3/10x-бэги: `stage3_bag_loss` (absent_bce 0.5, ll_att 0.5 со scale 0.30, s3_gauge 0.10) + `s3_r_iso_perm_loss` 0.25 (truth 1.25, var 1.0, cov 0.5) + `s3_con_perm_gauge` 0.20 + lib_aux 0.30.

---

## 4. TreeCross: деревья фрагментации × спектр

Код: `src/casmi/models/treecross/model.py` (2260 строк). По дефолту `TreeCrossConfig` (`model.py:34-91`): d_spec 384 × 6 слоёв, d_mol 256 × 6, d_cross 256 × 3 слоя, 8 голов, p_max 96, s_max 6, a_max 80.
Размер TC-v2-10x-zeroce: «33.07M» [журнал W49:74].

### 4.1 «Дерево фрагментации» — комбинаторные фрагменты, а не SIRIUS-дерево

- **Фрагменты молекулы** (`inverse/fragments.py:24-56`, `core/fragments.py`): перечисляются все связные компоненты после разрыва до `MAX_CUTS=3` связей, не более `MAX_FRAGMENTS=8192`. Если лимит переполнен, k уменьшается. Это подход в духе MetFrag. Каждый фрагмент хранится как 128-битная маска атомов, масса = Σ(масса элемента + nH·mH).
- **Сопоставление фрагмента пику** (`match_fragments`, `inverse/fragments.py:104+`): по каждой дельте аддукта и сдвигу водородов dH ∈ [−2..2] (`MAX_DH=2`) с допуском `TOL_PPM`/`TOL_ABS` выбирается лучший фрагмент.
  - Выход: `frag_code` = (число разрезов, dH) — `N_FRAGMENT_CODES = 1+2·(3+1)·5`;
  - `frag_stat` — 3 статистики;
  - `frag_atoms[c,p,:]` — маска атомов фрагмента, объясняющего пик p у кандидата c.
  - На инференсе `max_cuts=2`, `a_max=96` (`treecross/eval.py:51`).
- **Древесная структура** задаётся парными биасами между пиками одного кандидата:
  - **FragTreePairBias** (`model.py:806-836`): для пары пиков (i,j) по атомным маскам считаются containment i⊂j, j⊂i, Jaccard, «комплементарность» (непересекающиеся фрагменты, вместе покрывающие молекулу, то есть фрагмент + нейтральная потеря), both. MLP переводит их в биас на голову внимания. Так кодируется отношение родитель/потомок дерева фрагментации без явного построения дерева.
  - **MISTPairBias** (`742-803`): по субформульной аннотации пиков (без структуры) — формула i ⊂ формула j, равенство, разности по ключевым элементам и галогенам, ΔRDBE, log-отношение интенсивностей, ΔCE. Это MIST-подобное «формульное дерево».
  - **NeutralLossPairBias** (`618-740`, опция): 55 признаков по разностям масс пиков относительно таблицы типичных нейтральных потерь + triangle-update.

### 4.2 Архитектура cross-attention

1. **Спектр**: `MultiScanBagEncoder` (`368-616`). Пики всех сканов идут через Fourier → MLP + adduct/pol/scan-cond. Далее 6 PeakAttnBlock (MassRoPE, scan-pair bias, опционально NL-bias). Опционально `latent_ce_est`: CE оценивается из энергии скана и pmz, `σ·1.2` (`427-451`).
   Выход: per-peak `qp` и глобальный `z_spec`.
2. **Молекула**: `GraphTowerNoLeak` (`311-365`) — графовый трансформер forward-модели (`MoleculeEncoder`) с глобальным токеном. Глобальный токен засевается **count-FP** через `NormalizedFpEncoder` (bit dropout 0.30). Выход: атомные состояния, `z_mol`, матрица связей.
3. **Токен (кандидат, пик)** (`_score_cross`, ~`1676-1720`): `x = q_in(qp) + ann_in(аннотация) + frag_code_emb + frag_stat_in + frag_pool`, где `frag_pool = proj[mean(атомы внутри фрагмента), mean(атомы вне), признаки разорванных связей in/out]` (+`cleaved_in`, `_cleaved_bond_features`, `1465`), плюс опционально `intensity budget` и yield-head.
4. **TreeCrossAxialLayer** (`1109-1322`), 3 слоя. Последовательность внутри слоя:
   - **p2a**: cross-attention пик → атомы кандидата, опционально с биасом `p2a_hit_bias·frag_mask`, чтобы пик смотрел на «свои» атомы;
   - **self-attn по пикам** с MassRoPE и `pair_bias = MIST + FragTree (+NL)`;
   - FFN;
   - **a2p**: обратный поток атомы → пики с `hit_bias·frag_maskᵀ` + **BondNeighborAttn** (внимание по соседям по связям) + FFN (кроме последнего слоя);
   - опционально **сравнительный блок** по кандидатам (`FormulaCandComparativeBlock` — только внутри одной формулы — или общий CandComparativeBlock).
5. **Readout**: пулинг пиков по 4 головам → `+ atom_delta_proj(Δатомов)` → `+ budget_proj(13 признаков бюджета интенсивности)` → (RAG-добавка) → `post_cand` → `score_head`.
   Отдельно есть bi-encoder скор `tc_bi = z_spec·z_mol` (InfoNCE в обучении), в ансамбль v13 он не входит.

### 4.3 RAG-версия (tc_rag) и RAG-free (tc_v3_norag)

- **RAG устроен как поздняя голова поверх замороженного ствола.**
  - `score_panel_with_cache` сначала считает no-RAG скор и кэширует `h_base` для каждого вида TTA (`treecross/eval.py:560-623`).
  - Затем `apply_rag_head` (`treecross/rag.py:295-354`): `h = h_base + LibraryDonorReadout(evidence).pooled → post_cand → score_head (+ r_lib)`.
  - В журнале это «frozen-backbone v8b-rag vs v7b-rag» [журнал W48:403]. Скрипта обучения RAG-головы TreeCross в теге нет: есть только лоссы `compute_rag_aux_loss`, `compute_analog_zero_mean_loss` (`rag.py:357-426`) и инференс.
- **Что извлекается.** Референсные спектры из **публичного корпуса команды** `TREE/data/corpus/spectra_store` + `structures.parquet`. Поиск даёт Stage-A гибридный поиск (`data/test/work/analogs.parquet`: qid, mol_id, lib_row, sim). Сборка: `build_live_library` (`isoformer/library_live.py:353-409`) → `live_donors` (`182-341`):
  - донорами становятся top-`donor_width=25` различных ключей (InChIKey14/metric_key) по `sim`;
  - для первых 4 (`DONOR_WIDTH=4`) строится выравнивание пиков (direct, shifted, loss);
  - остальные идут «хвостом» без пиковой матрицы.
- **Признаки донора** (`library.py:31-53, 486-700`):
  - косинусы, Δprecursor, тот же аддукт, суммы выравнивания по пикам;
  - для пары (кандидат, донор): Tanimoto структур, вектор разницы элементов, ошибка массы, та же формула, их произведения;
  - Flash-энтропийное сходство;
  - флаги `same_key` (структура донора совпадает с кандидатом) и `same_metric_key`.
- **Каналы.**
  - **analog** — доноры с *другой* структурой: «похожий спектр + похожая молекула → кандидат правдоподобнее». Маска `analog_ok = pair_valid & ~same_key & ~same_metric_key` (`library.py:551-552`).
  - **exact** — донор с той же структурой, что у кандидата (`exact_ok = same_key`).
- **RAG-free**: `tc_v3_norag` — отдельный чекпойнт TreeCross-v3, запускается с `library_sidecar=None` и без TTA (`serve_v8_on_v7fix.py:1109-1120`). Его ствол — TC-v2-10xData-ZeroCE («bit-exact NoRAG==TC-v2», [журнал W49:107]): 238k V4-clean owners / 1.60M сканов, SpecDenoise ABC, NL-pair-bias + triangle, LatentCE, ce_drop 0.45, 8k шагов [журнал W49:74]. Help-строка флага: «100% library-free NoRAG» (`run_v8_stage.py:296`).

### 4.4 Почему RAG не утечка и не шорткат (механизмы в коде)

1. **Карантин копий.** `quarantine_donors` (`isoformer/library_copy.py`): любой референсный спектр, который является копией тестового — subset-копия пиков или почти идентичный по косинусу ≥ ICOS при совпадении полярности и precursor ±0.05 Da — вычёркивается из доноров (`library_live.py:221-228`). Это закрывает утечку через ту же запись, лежащую и в библиотеке, и в тесте.
2. **Независимость источника для exact.** `_same_ion` (`library_live.py:161-179`): `exact_eligible` требует тот же аддукт, |Δprecursor| ≤ 0.02 Da **и другую библиотеку-источник** (`qlib != rlib`). Опционально exact гейтится C1-матчером (`require_c1_gate`); в v13 этот флаг не передаётся.
3. **Исключения ключей.** `expand_exclusions_via_structures` (`library_live.py:32-146`) удаляет доноров по глобальным и per-qid ключам и mol_id. В v13 списки не переданы, но механизм есть.
4. **Разделение каналов.** Analog-канал не может видеть доноров с той же структурой, что у кандидата. «Узнать ответ по ключу» он не может, только по сходству.
5. **Dropout библиотеки при обучении**: независимый `keep_analog`/`keep_exact` на бэг с p=`library_dropout` (0.45 в IsoFormer stage3 по дефолту, 0.20 в train_10x, `rag_dropout=0.25` и `rag_c1_dropout=0.45` в TreeCross) (`library.py:543-548`). Модель обязана работать и без библиотеки.
6. **Обнуление среднего analog-поправки.** `compute_analog_zero_mean_loss` (`rag.py:357-373`) штрафует ненулевое среднее `r_lib_analog` по кандидатам, то есть библиотека не может сдвигать «уровень» списка.
7. **Отдельный RAG-free движок** в ансамбле (`tc_v3_norag`) и физическая основа `ll_weighted` в IsoFormer.
8. **RAG-SwapGuard**: при перестановке спектров доноров пересчитывают по *переставленному* спектру («Real shifted-spectrum NP500 sidecar for RAG SwapGuard», `specuni/eval.py:1490`; «authentic shifted np500_perm sidecar» [журнал W49:162]). RAG не может протащить сигнал правильного спектра.
9. В журнале зафиксированы аудиты «V4 leak» и «embargo» с инвалидацией чекпойнтов при обнаружении утечки: «pre-audit f09d9676ab checkpoints INVALIDATED & DELETED after embargo audit found 692 V4 / 38 H2 canonical metric_key NP-rival leaks …» [журнал W49:162].

Числа TreeCross:
- TC-v3-sev2-rag standalone «NP500-k128 0.57492 … W1 strict 0.42982 … live H1 0.50215 / NP500 0.57330» [журнал W49:107].
- TC-v4 (не вошёл в v13): «SwapGuard FIXED (0.09409 PASS, med_rho 0.00618 vs TC-v2/v3 0.10198 FAIL)» [журнал W49:108]. **TC-v3 сам по себе SwapGuard не проходил** (0.10198). В ансамбль он вошёл с весом всего 0.08, и SwapGuard проверялся на всём фьюжне. [вывод]
- TreeCross-v8-comp vs v7: «NP500-K128 RAG 0.54913->0.57327» (v7b-rag → v8b-rag) [журнал W48:403]. То есть v7b-rag, который стоит в package-v7, — более ранняя модель.

---

## 5. Обучение

### 5.1 Данные и разбиения

- **Корпус**: `data/corpus/structures.parquet` (mol_id, key=InChIKey14/metric_key, smiles, formula) + спектры. Сплиты задаются **по молекулам и ключам** (`core/holdout.py`): `train_excluded_mols.npy`, `train_excluded_spectra.npy`, `val_spectra.npy`, `queries.parquet`. `held_out_keys` = ключи запросов ∪ исключённые молекулы, а их digest вшивается в чекпойнт (`split_binding`, `require_kept_from`).
- **Валидационные панели** по журналу:
  - W1 (strict_2736, disjoint_1713, классы C1/C2/C3, EnvNP);
  - NP500 (500 запросов, «V4-embargoed»);
  - H1 (154 запроса, 100% Zero-CE, Orbitrap);
  - H2 (407 запросов, **запечатанный one-shot гейт**, «v4_leak=0»);
  - BMG — взвешенный «board-matched» скаляр (`v8_unify/board_gate.py:283`).
- **Списки Stage-3** (`lists-s3-strict`, `Stage3Pack`, `stage3_data.py`): реальные top-K кандидаты из пайплайна (для теста их строит Stage A writer) с метками `is_true/is_edit/is_wrong_formula`, бэгами без истины и evidence-каналами `("ana_wmean","lib_sim_max","writer_pmi","s1p_xe")` (`stage3_data.py:28`).
- **Donor-юниты (Omni matching)**: группа одной формулы, K_mem=3 «владельца» (разные изомеры со своими спектрами), 32 общих кандидата (`train_10x.py:665-748`).

### 5.2 Hard negatives: изомеры той же формулы

`V4ExpandedBagSource.sample_bag` (`specuni/expanded_data.py:950-1050`) и `_sample_10x_donor`:
1. **Tanimoto-hard**: для каждого owner заранее майнятся top-24 той же формулы по Morgan2-2048 Tanimoto (`_mine_topk_tanimoto_same_formula`, `43+`; индекс `data/cache/specuni_tanimoto_hard_v4_k24`). Доля в негативах той же формулы — `tanimoto_hard_frac=0.5`.
2. **Корпусные изомеры** той же формулы (`corp_grp_*`), до `max_corpus_neg=6`.
3. **«Universe»-изомеры** (`data/e2s/kmine2/universe.parquet`, группы по формуле; судя по журналу, PubChem-подобная база изомеров) добирают остаток. Ключи из блок-листа (held-out) отфильтрованы (`expanded_data.py:679-699`).
4. **Cross-formula**: с вероятностью 0.5 резервируются 3–7 мест под соседние формулы (`expanded_data.py:994`).
5. Дедупликация идёт по ключу (`seen_kh`), чтобы тот же InChIKey14 не попал в негативы. В TreeCross-лоссе кандидаты с тем же хешем, что у истины, исключаются из знаменателя (`losses.py:181-184`).

Для TreeCross (`TreeCrossTrainConfig`, `treecross/train.py:68-191`): 24 мульти-owner группы × k_mem=2 + 6 single-owner, 16 кандидатов, `max_corpus_rivals=4`, hard rivals, массово-сбалансированная выборка по бинам масс, `ce_dropout=0.5`, `single_scan_prob 0.35`, `trunc_prob 0.4`, `use_v4_copy_veto=True`, 28k шагов (у v2-10x — 8k).

### 5.3 Лоссы — listwise плюс «матчинг» и анти-шорткат регуляризаторы

**IsoFormer, donor-юниты** — `isoformer_loss` (`loss.py:55-118`) → `omni.objective.matching` (`omni/objective.py:54-78`). Юнит: K спектров (разные изомеры) × C общих кандидатов.
- `cce` — listwise CE по кандидатам, но на **donor-centred** скорах: `z = ll − w·mean_{других запросов}(ll/w) + r − mean_{других}(r)` (`donor_centred`, `objective.py:47-51`). Из скора кандидата вычитается его средний скор против *чужих* спектров, и любая «популярность» или априорность кандидата сокращается.
- `qce` — обратное направление: для каждого кандидата-истины, какой из K спектров ему соответствует (CE по строкам, `query_scores`). Получается двусторонний матчинг, похожий на CLIP внутри формулы.
- `gauge` (`objective.py:123-133`, `loss.py:26-52`) — штраф за ненулевое среднее `r_iso` по столбцу (по запросам) для не-истинных клеток. Остаток `r_iso` не должен содержать независимый от спектра сдвиг кандидата.
- `hard_ce` (aux 0.5) — CE только по hard-колонкам (top-8 по LL); `r_only` — CE на одном `r_iso`.

**IsoFormer, бэги** — `stage3_bag_loss` (`loss.py:184-280`): (K+1)-классовая CE с нулевым классом + BCE absent; опционально `ll_att` (CE на `0.3·ll.detach() + r_iso`) и `s3_gauge` (среднее r² у не-истин).

**Train-time SwapGuard** `s3_r_iso_perm_loss` (`loss.py:365-448`) с `_forward_perm_r_iso` (`model.py:2322+`):
- спектры сдвигаются на 1 по батчу (`roll(1)`, то есть берётся чужой спектр); кандидаты остаются свои (top-32 с приоритетом истины);
- `l_var` — разброс `r_iso` под чужим спектром, нормированный на разброс под своим;
- `l_truth = z²` — истина не должна выделяться при чужом спектре;
- `l_cov` — корреляция «свой ↔ чужой» → 0;
- исключаются кандидаты, совпадающие с истиной другого бэга.

**TreeCross** — `compute_treecross_loss` (`treecross/losses.py:137+`), веса из `TreeCrossTrainConfig`:
- `ce_match` = 0.5·CE на **LOO-центрированных** скорах (вычитается среднее того же кандидата по другим спектрам группы, только внутри одной формулы) + 0.5·CE на `score + poe.detach()`;
- **PoE-голова** (`poe_head`, вес 0.5) учится на `score.detach()+poe` и впитывает априор кандидата, чтобы основной скор оставался спектрально-зависимым;
- `qce` 0.5;
- off-diag gauge 0.20 / truth gauge 0.35;
- **perm-лоссы** на скорах с переставленными спектрами (`perm_q_idx`): `perm_var` 0.05, `perm_pair` 0.40 (два разных чужих спектра не должны согласованно ранжировать), `perm_cov` 0.25 (корреляция с правильным);
- `xform` 0.15 (маржа 2.5: истина под своим спектром должна быть выше среднего под чужим);
- bi-encoder InfoNCE 0.6 (+iso 0.6, +perm 0.4);
- yield KL 0.35 / quartet 0.20;
- aux_peak 0.10.

### 5.4 SwapGuard: где и как считается

- **Код гейта**: `src/casmi/pipeline/v8_unify/replay.py:26-27` (`SWAPGUARD_PERM_CAP = 0.100`, `SWAPGUARD_RHO_CAP = 0.250`), `load_swapguard_tables` (`743-799`), `evaluate_swapguard` (`802-828`). Используется в `board_gate.py:390-400`. Варианты для отдельных моделей: `isoformer/eval.py:1386-1435` (perm gate по умолчанию 0.11, с `median_rho_score` и `median_rho_r_iso`) и `specuni/eval.py:1207-1281`.
- **Протокол**: панель NP500 — 500 запросов, кандидаты из DB-пула. Отбор top-64 по пропозеру `kin2` (`specuni/eval.py:1221-1229`). Две таблицы с **одинаковыми кандидатами**:
  - `table` — с правильными спектрами;
  - `table_perm` — спектры каждого запроса заменены спектрами другого запроса.
  - Пропозер для perm-таблицы тоже пересчитывается на переставленных спектрах. Есть защита: «Refusing to score permuted table … with non-permuted proposal: right-spectrum proposal nomination inflates uniform-random MRR@25 above 0.12» (`isoformer/eval.py:459-464`).
  - Генератор перестановки лежит в data-артефакте `data/tmp/verifier_20261122/np500/table_perm/queries.parquet`, в репо его кода нет. В журнале упоминаются «closed-Kuhn k128 SwapGuard» и «shifted» спектры [журнал W49:162,164]. [вывод] Скорее всего, это назначение (Кун) спектров между запросами с близкими precursor.
- **Метрики**:
  - `perm_mrr` = MRR@25 на переставленной таблице. Должно быть ≤ 0.100, примерно на уровне случайного ранжирования K=64: «within random CI vs uniform .10099» [журнал W48:350], «uniform .10103» [журнал W48:351].
  - `median_rho` — медиана по запросам Spearman(score_right, score_perm) по общим кандидатам. Должно быть ≤ 0.25.
  - PASS = обе метрики в пределах.
- **Применение**: гейт стоит на каждом движке, на каждом фьюжн-арме и на финальном бандле. Финал: «SwapGuard 0.67161/0.09691/0.12816 PASS» (right/perm/rho) [журнал W49:155]. Кандидаты с PASS по качеству, но FAIL по SwapGuard отвергались: E2E-v11 phys-v1/v2 [журнал W48:618-619], E2E-v10.3 [W48:349], E2E-v3 [W49:137].

---

## 6. Ключевые числа (только найденные)

| что | число | источник |
|---|---|---|
| v13 cleanlib финал (внутр. панели) | BMG 0.77262, W1 0.74076, H1 0.55767, NP500 0.83368, SG 0.67161/0.09691/0.12816 | W49:155 |
| Вклад E2E-v10.2 в v13 (LOO) | −0.00654 BMG при удалении | W49:160 |
| Вклад E2E-v2 в v13 (LOO) | −0.00147 BMG, без него SG FAIL | W49:160 |
| legacy e2e_p_absent | удаление даёт +0.00058 BMG | W49:160 |
| E2E-v2 solo | SG perm 0.09554/0.09651, rho 0.10306/0.11807; H1 0.60315; NP500 0.72894; NP500-ZeroCE 0.65222 | W49:102 |
| E2E v10.2 | table_perm .09939, median_rho_r_iso .0474; NP500 .6526, H1 .2377, W1 .4754 | W48:350 |
| E2E-TTA prod_v1/fast_v1 | 1.653x стоимость; NP500-K128 fast_v1 +.00411*; SG perm .09939→.09653 | W48:617 |
| step_e3_nan для E2E-v2 | stepped pooled 349q +0.01085* vs fast_v1; SG perm 0.09941, rho 0.13257 | W49:110 |
| TC-v2-10x-zeroce | 33.07M, 238k owners / 1.60M сканов, 8k шагов 15.89m; NoRAG W1 strict .28822 | W49:74 |
| TC-v3 (RAG) | NP500-k128 0.57492; W1 strict 0.42982; SG solo 0.10198 FAIL (по записи TC-v4) | W49:107, W49:108 |
| TreeCross-TTA prod_v1 | NP500 +.00945*; SG .10047 → .09940 | W48:617 |

---

## Что переносимо к нам

Соревнование закрыто 15.12, поэтому всё ниже — для пост-мортема и будущих задач ранжирования структур по MS/MS. Наш пост-мортем: стекинг на публичном слое развалился на private. У победителя ровно наоборот: принципиальные модели плюс жёсткий SwapGuard на каждом шаге.

1. **SwapGuard как обязательный гейт (самое ценное).**
   - Для каждого движка и для финального фьюжна считать MRR@25 на той же таблице кандидатов, но с чужими спектрами (желательно с близким precursor; пропозер кандидатов тоже на чужих спектрах).
   - Порог — уровень случайного ранжирования (≈0.10 при K=64) и медианный Spearman(right, perm) ≤ 0.25.
   - Дёшево, ловит шорткаты через априор кандидата (популярность, «похоже на NP» и т.п.), которые на публичном LB выглядят как прирост. Для RAG доноров обязательно пересчитывать по переставленному спектру.
2. **Score = физическая LL + выученный остаток**, и остаток регуляризуется на спектральную зависимость:
   - donor-centred / LOO-центрирование: вычитать средний скор кандидата против чужих спектров той же формулы;
   - gauge-штраф на столбцовое среднее;
   - PoE-голова, которая впитывает априор на detach;
   - train-time perm-лосс с `roll(1)` спектров по батчу.

   Всё это переносится на наш любой cross-encoder почти без изменения архитектуры.
3. **Двусторонний матчинг внутри формулы** (CE по кандидатам + CE по спектрам, qce) на юнитах «K изомеров одной формулы со своими спектрами × общий список кандидатов». Это прямо оптимизирует различение изомеров — главную трудность метрики InChIKey14.
4. **Сравнительное (аксиальное) внимание по кандидатам**: кандидат видит, как тот же пик объясняют top-32 конкурента по LL. Плюс признаки «уникального объяснения пика» (reach, rel-logmass, uniq-hit) и «post_cand» на пуле. Для нас это дешёвый апгрейд пер-кандидатного скорера до listwise.
5. **p_absent через нулевой класс**: `p = σ(Δ)` с `z = LSE(scores).detach() + Δ`. Обучать CE по K+1 + BCE на 15% бэгов, из которых истина выкинута. Полезно для решения, когда добавлять генеративные или «написанные» кандидаты. Но у них в финале вклад ≈0 (W49:160), так что ожидания скромные.
6. **CE-режимная TTA:**
   - stepped-сканы разворачиваются в виды single-CE по каждой энергии + вид без CE, потом усредняются;
   - для zero-CE/single — дешёвые LL-only виды с σ×3 и −2 ppm и «grass-soft» (`w·r²/(r²+0.01)`);
   - dead-scan veto.

   Требует, чтобы модель обучалась с CE-dropout (~0.45 по запросам), иначе виды без CE бессмысленны.
7. **Hard negatives**:
   - ~50% той же формулы из top-24 Morgan2 Tanimoto (майнинг заранее);
   - корпусные изомеры + «universe» по формуле;
   - с вероятностью 0.5 — 3–7 соседних формул;
   - дедуп по InChIKey14.

   Сопоставимо с нашим, но явная доля Tanimoto-hard и cross-formula — проверяемые ручки.
8. **Чанкинг длинных списков с якорями**: чанк 0 = top-96, дальше 16 якорей + 80 новых; сшивка медианным сдвигом по якорям. Решает OOM на T4 для listwise-моделей, когда скоры зависят от состава списка.
9. **Фрагментные биасы для пиков**:
   - MetFrag-подобные фрагменты (≤3 разреза, ±2 H) → маска атомов на пик → биасы containment/Jaccard/complement между пиками и p2a-hit-bias;
   - MIST-подобные субформульные биасы.

   Структурная индуктивность без SIRIUS, всё считается на CPU numba-кодом.
10. **Гигиена RAG**: карантин копий (subset/cosine), exact только из независимого источника с тем же аддуктом и Δprecursor ≤ 0.02 Da, analog-канал без доноров с тем же ключом, library dropout 0.2–0.45, zero-mean штраф на analog-поправку, отдельный RAG-free движок в ансамбле.
11. **Фьюжн**: z-score внутри запроса (clip 4.5) + фиксированные веса, никаких бустингов на публичном слое. Веса подбирались на внутренних панелях с одноразовым запечатанным H2-гейтом. Совпадает с выводом нашего пост-мортема.

Чего в репо нет и что пришлось бы восстанавливать самим:
- чекпойнты и точные конфиги e2e/e2e_v2/TC;
- скрипт генерации `table_perm`;
- скрипт обучения RAG-головы TreeCross;
- данные `universe.parquet` и Tanimoto-индекс.
